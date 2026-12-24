"""Shared setup and stateful engine evaluation for Picasso experiments.

Provides two things that every experiment script needs:

1. Portable ``sys.path`` setup — the scripts previously hardcoded
   ``/mnt/d/workspace/picasso/src/...`` which broke after the code moved
   into ``pwr-verify/``.  Paths are now derived from this file's location.

2. ``StatefulEngineEvaluator`` — evaluates the 5 detection engines with
   *persistent per-engine state*.  This fixes a correctness bug where the
   experiment scripts re-instantiated ``DynamicResponseEngine``,
   ``SpatialCouplingEngine`` and ``EquipmentEngine`` inside the per-timestep
   loop, discarding their internal ring buffers (derivative regression,
   cross-correlation, transport-delay history, rolling Cv/U_sg).  With fresh
   engines each step, the dynamic / spatial / equipment residuals could never
   accumulate enough history to fire correctly.
"""
import os
import sys

# ---------------------------------------------------------------------------
# 1. Path setup (must run before importing the engine modules below)
# ---------------------------------------------------------------------------
_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # pwr-verify/src
_PROJ = os.path.dirname(_SRC)                                        # pwr-verify

for _sub in ('simulator', 'engine', 'attacks'):
    _p = os.path.join(_SRC, _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)


def results_dir(name):
    """Return (and create) the results directory for an experiment."""
    d = os.path.join(_PROJ, 'results', name)
    os.makedirs(d, exist_ok=True)
    return d


def src_path():
    """Return the ``pwr-verify/src`` directory."""
    return _SRC


# ---------------------------------------------------------------------------
# 2. Stateful engine evaluator
# ---------------------------------------------------------------------------
from residual_engine import ResidualEngine
from dynamic_response import DynamicResponseEngine
from spatial_coupling import SpatialCouplingEngine
from equipment import EquipmentEngine
from attribution import ALL_RESIDUALS

# Meta-flags returned by the engines are *not* physical residuals and must not
# be treated as alarms (e.g. ``pinn_available`` is always True once the PINN
# models load, and ``spatial_availability`` reports data completeness).  Without
# filtering these, the false-positive rate would read ~100% and the ablation's
# "unique detection" would be polluted by the availability flag rather than by
# real residuals.
_PHYSICAL_RESIDUALS = set(ALL_RESIDUALS)

# ODE-only mode (PICASSO_ENGINES=ode): drop the PINN engine so every experiment
# can run the 4-engine / 28-residual ODE configuration without per-script edits.
ODE_ONLY = os.environ.get('PICASSO_ENGINES', '').strip().lower() == 'ode'
PINN_RESIDUALS = {r for r in ALL_RESIDUALS if r.startswith('r_pinn_')}

try:
    from pinn_engine import pinn_engine
    PINN_AVAILABLE = True
except Exception:
    pinn_engine = None
    PINN_AVAILABLE = False


class StatefulEngineEvaluator:
    """Evaluates the 5 detection engines with persistent per-engine state.

    Parameters
    ----------
    active : tuple[str]
        Which engines to evaluate.  Used by the ablation study to evaluate
        engine subsets (e.g. ``('static', 'spatial')``).

    Methods
    -------
    step(sv, dt) -> (residuals, epsilons, alarms)
        Advance one timestep and return the merged dicts.
    run_df(df, end_idx, stride) -> (residuals, epsilons, alarms)
        Warm the engines up through the timeline (with a stride for speed)
        and return the state at the final timestep ``end_idx``.
    """

    def __init__(self, active=('static', 'dynamic', 'spatial', 'equipment', 'pinn')):
        if ODE_ONLY:
            active = tuple(e for e in active if e != 'pinn')
        self.active = set(active)
        self.static = ResidualEngine() if 'static' in self.active else None
        self.dynamic = DynamicResponseEngine() if 'dynamic' in self.active else None
        self.spatial = SpatialCouplingEngine() if 'spatial' in self.active else None
        self.equipment = EquipmentEngine() if 'equipment' in self.active else None
        self.pinn = pinn_engine if ('pinn' in self.active and PINN_AVAILABLE) else None
        self.prev_sv = None

    def step(self, sv, dt=0.01):
        residuals, epsilons, alarms = {}, {}, {}
        if self.static is not None:
            r, e, a = self.static.evaluate(sv)
            residuals.update(r); epsilons.update(e); alarms.update(a)
        if self.dynamic is not None:
            r, e, a = self.dynamic.evaluate(sv, self.prev_sv, dt)
            residuals.update(r); epsilons.update(e); alarms.update(a)
        if self.spatial is not None:
            r, e, a = self.spatial.evaluate(sv)
            residuals.update(r); epsilons.update(e); alarms.update(a)
        if self.equipment is not None:
            r, e, a = self.equipment.evaluate(sv)
            residuals.update(r); epsilons.update(e); alarms.update(a)
        if self.pinn is not None:
            r, e, a = self.pinn.evaluate(sv)
            residuals.update(r); epsilons.update(e); alarms.update(a)
        self.prev_sv = sv

        # Keep only physical residuals (drop availability meta-flags).
        residuals = {k: v for k, v in residuals.items() if k in _PHYSICAL_RESIDUALS}
        epsilons = {k: v for k, v in epsilons.items() if k in _PHYSICAL_RESIDUALS}
        alarms = {k: v for k, v in alarms.items() if k in _PHYSICAL_RESIDUALS}
        return residuals, epsilons, alarms

    def run_df(self, df, end_idx=None, stride=4):
        """Warm up through the timeline and return the final engine state.

        Steps the engines through ``df`` (every ``stride``-th row for speed)
        so their internal buffers are populated, then evaluates exactly at
        ``end_idx`` (default: the last row).  The returned ``alarms`` dict
        reflects a fully warmed-up engine at the final timestep, matching the
        paper's binary-detection definition ("at simulation end, at least one
        expected residual is in alarm state").
        """
        n = len(df)
        if end_idx is None or end_idx >= n:
            end_idx = n - 1

        residuals = epsilons = alarms = {}, {}, {}
        for i in range(1, end_idx, stride):
            sv = {col: float(df.iloc[i][col]) for col in df.columns}
            dt = float(df.iloc[i]['time'] - df.iloc[max(0, i - stride)]['time'])
            residuals, epsilons, alarms = self.step(sv, dt)

        # Final exact evaluation at the target end index.
        sv = {col: float(df.iloc[end_idx][col]) for col in df.columns}
        dt = float(df.iloc[end_idx]['time'] - df.iloc[max(0, end_idx - 1)]['time'])
        residuals, epsilons, alarms = self.step(sv, dt)
        return residuals, epsilons, alarms
