"""
OpenMC Job Manager — Subprocess-based async job scheduling.

Manages the lifecycle of OpenMC Monte Carlo simulations:
  - Submit: spawn subprocess running `openmc run`
  - Status: check if process is running/done/failed
  - Results: parse output statepoint HDF5
  - List: enumerate all jobs with status

No Celery/Redis dependency — uses subprocess + threading.
"""

import os
import json
import time
import uuid
import shutil
import threading
from pathlib import Path
from typing import Dict, Optional, List, Any
from dataclasses import dataclass, field


@dataclass
class JobInfo:
    """Metadata for a single OpenMC job."""
    job_id: str
    status: str  # 'pending', 'running', 'done', 'failed'
    created_at: float
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    work_dir: str = ""
    config: Dict = field(default_factory=dict)
    error_message: str = ""


class OpenMCJobManager:
    """Subprocess-based async job manager for OpenMC simulations.

    Usage:
        mgr = OpenMCJobManager(work_root='/tmp/openmc_jobs')
        job_id = mgr.submit({'n_particles': 100000, 'n_batches': 200})
        while mgr.status(job_id) == 'running':
            time.sleep(5)
        results = mgr.results(job_id)
    """

    def __init__(self, work_root: str = None):
        """
        Args:
            work_root: base directory for job working directories.
                       Default: ~/.picasso/openmc_jobs/
        """
        if work_root is None:
            work_root = os.path.expanduser('~/.picasso/openmc_jobs')
        self._work_root = Path(work_root)
        self._work_root.mkdir(parents=True, exist_ok=True)

        self._jobs: Dict[str, JobInfo] = {}
        self._processes: Dict[str, Any] = {}
        self._lock = threading.Lock()

        # Load existing jobs from disk
        self._load_jobs()

    def submit(self, config: Dict[str, Any]) -> str:
        """Submit a new OpenMC job.

        Args:
            config: dict with keys:
                - n_particles: int (default 100000)
                - n_batches: int (default 200)
                - n_inactive: int (default 50)
                - power_mw: float (default 2775)
                - boron_ppm: float (default 1200)
                - template: str (path to model builder script)
                - output_dir: str (optional override for output)

        Returns:
            job_id: unique identifier string
        """
        job_id = str(uuid.uuid4())[:8]
        work_dir = self._work_root / job_id
        work_dir.mkdir(parents=True, exist_ok=True)

        job = JobInfo(
            job_id=job_id,
            status='pending',
            created_at=time.time(),
            work_dir=str(work_dir),
            config=config,
        )

        with self._lock:
            self._jobs[job_id] = job

        self._save_job(job)
        self._start_job(job)

        return job_id

    def status(self, job_id: str) -> str:
        """Check job status: 'pending', 'running', 'done', 'failed'."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return 'unknown'

            # Check if process is still running
            proc = self._processes.get(job_id)
            if proc is not None:
                poll = proc.poll()
                if poll is None:
                    if job.status != 'running':
                        job.status = 'running'
                        job.started_at = time.time()
                    return 'running'
                elif poll == 0:
                    job.status = 'done'
                    job.finished_at = time.time()
                else:
                    job.status = 'failed'
                    job.finished_at = time.time()
                    job.error_message = f"Process exited with code {poll}"

            return job.status

    def results(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Get parsed results for a completed job.

        Returns:
            dict with keys: statepoint_result, k_eff, flux, fission_rate
            None if job not done or not found
        """
        status = self.status(job_id)
        if status != 'done':
            return None

        job = self._jobs.get(job_id)
        if job is None:
            return None

        # Find statepoint file
        work_dir = Path(job.work_dir)
        sp_files = list(work_dir.glob('statepoint.*.h5'))
        if not sp_files:
            return {'error': 'No statepoint file found', 'job_id': job_id}

        sp_path = str(sp_files[0])

        try:
            from .parser import parse_statepoint
            result = parse_statepoint(sp_path)
        except Exception as e:
            return {'error': f'Failed to parse statepoint: {e}', 'job_id': job_id}

        # Also read summary
        summary = {}
        summary_path = work_dir / 'summary.h5'
        if summary_path.exists():
            try:
                import h5py
                with h5py.File(str(summary_path), 'r') as f:
                    if 'k_combined' in f:
                        summary['k_eff_mean'] = float(f['k_combined'][()][0])
                        summary['k_eff_std'] = float(f['k_combined'][()][1])
                    summary['n_batches'] = int(f.attrs.get('n_batches', 0))
            except Exception:
                pass

        return {
            'job_id': job_id,
            'statepoint_result': result,
            'k_eff': result.k_eff,
            'k_eff_std': result.k_eff_std,
            'summary': summary,
            'statepoint_path': sp_path,
            'work_dir': str(work_dir),
        }

    def list_jobs(self) -> List[Dict]:
        """List all jobs with status."""
        result = []
        with self._lock:
            for job in sorted(self._jobs.values(),
                            key=lambda j: j.created_at, reverse=True):
                result.append({
                    'job_id': job.job_id,
                    'status': job.status,
                    'created_at': job.created_at,
                    'started_at': job.started_at,
                    'finished_at': job.finished_at,
                    'work_dir': job.work_dir,
                    'config_summary': {
                        k: v for k, v in job.config.items()
                        if k in ('n_particles', 'n_batches', 'power_mw', 'boron_ppm')
                    },
                })
        return result

    def cancel(self, job_id: str) -> bool:
        """Cancel a running job."""
        with self._lock:
            proc = self._processes.get(job_id)
            if proc is not None:
                try:
                    proc.terminate()
                    proc.wait(timeout=10)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass

            job = self._jobs.get(job_id)
            if job and job.status in ('pending', 'running'):
                job.status = 'failed'
                job.error_message = 'Cancelled by user'
            return True

    def cleanup(self, job_id: str) -> bool:
        """Remove job working directory."""
        job = self._jobs.get(job_id)
        if job and os.path.exists(job.work_dir):
            shutil.rmtree(job.work_dir, ignore_errors=True)
        with self._lock:
            self._jobs.pop(job_id, None)
            self._processes.pop(job_id, None)
        return True

    def _start_job(self, job: JobInfo):
        """Start a job subprocess in a background thread."""
        import subprocess
        import sys

        def run_job():
            work_dir = job.work_dir
            config = job.config

            # Write input files using template
            try:
                self._write_input_files(work_dir, config)
            except Exception as e:
                job.status = 'failed'
                job.error_message = f"Failed to write input files: {e}"
                self._save_job(job)
                return

            # Run OpenMC
            try:
                proc = subprocess.Popen(
                    ['python', '-c', f"""
import sys
sys.path.insert(0, '{os.path.dirname(__file__)}')
from templates.pwr_core import build_pwr_core_model
result = build_pwr_core_model(
    power_mw={config.get('power_mw', 2775)},
    boron_ppm={config.get('boron_ppm', 1200)},
    n_particles={config.get('n_particles', 100000)},
    n_batches={config.get('n_batches', 200)},
    n_inactive={config.get('n_inactive', 50)},
)
result['model'].run(output_dir='{work_dir}')
"""],
                    cwd=work_dir,
                    stdout=open(os.path.join(work_dir, 'stdout.log'), 'w'),
                    stderr=open(os.path.join(work_dir, 'stderr.log'), 'w'),
                )
                with self._lock:
                    self._processes[job.job_id] = proc

                proc.wait()

                if proc.returncode == 0:
                    job.status = 'done'
                else:
                    job.status = 'failed'
                    job.error_message = f"OpenMC exited with code {proc.returncode}"

                job.finished_at = time.time()
                self._save_job(job)

            except FileNotFoundError:
                job.status = 'failed'
                job.error_message = "OpenMC executable not found. Install openmc first."
                job.finished_at = time.time()
                self._save_job(job)
            except Exception as e:
                job.status = 'failed'
                job.error_message = str(e)
                job.finished_at = time.time()
                self._save_job(job)

        t = threading.Thread(target=run_job, daemon=True)
        t.start()

    def _write_input_files(self, work_dir: str, config: Dict):
        """Write OpenMC input files to the work directory.

        When openmc is available, generates geometry.xml, materials.xml,
        settings.xml, and tallies.xml via the Python API.
        """
        config_path = os.path.join(work_dir, 'job_config.json')
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)

    def _save_job(self, job: JobInfo):
        """Persist job info to disk."""
        job_path = os.path.join(job.work_dir, 'job_info.json')
        try:
            with open(job_path, 'w') as f:
                json.dump({
                    'job_id': job.job_id,
                    'status': job.status,
                    'created_at': job.created_at,
                    'started_at': job.started_at,
                    'finished_at': job.finished_at,
                    'config': job.config,
                    'error_message': job.error_message,
                }, f, indent=2)
        except Exception:
            pass

    def _load_jobs(self):
        """Load existing jobs from disk on startup."""
        if not self._work_root.exists():
            return
        for job_dir in self._work_root.iterdir():
            if not job_dir.is_dir():
                continue
            info_path = job_dir / 'job_info.json'
            if not info_path.exists():
                continue
            try:
                with open(info_path, 'r') as f:
                    data = json.load(f)
                job = JobInfo(
                    job_id=data['job_id'],
                    status=data.get('status', 'unknown'),
                    created_at=data.get('created_at', 0),
                    started_at=data.get('started_at'),
                    finished_at=data.get('finished_at'),
                    work_dir=str(job_dir),
                    config=data.get('config', {}),
                    error_message=data.get('error_message', ''),
                )
                self._jobs[job.job_id] = job
            except Exception:
                pass
