"""
Test CheckpointManager — best save, periodic save, resume, load_latest.
"""
import os
import sys
import tempfile
import shutil
import torch
import torch.nn as nn
import pytest

sys.path.insert(0, '/mnt/d/workspace/picasso/src')
from pinn_framework.checkpoint import CheckpointManager


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 2)

    def forward(self, x):
        return self.fc(x)


@pytest.fixture
def tmp_dir():
    d = tempfile.mkdtemp()
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def model_opt():
    model = TinyModel()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=10)
    return model, opt, sched


class TestCheckpointBestSave:
    """Best-model save logic."""

    def test_save_best_first_time(self, tmp_dir, model_opt):
        model, opt, sched = model_opt
        ckpt = CheckpointManager(tmp_dir, best_metric_name='val_loss',
                                 best_mode='min', periodic_interval=10)

        ckpt.save_best(5, model, opt, sched, {'val_loss': 0.5}, best_metric=0.5)
        assert os.path.exists(os.path.join(tmp_dir, 'best_model.pth'))

    def test_save_best_only_improves(self, tmp_dir, model_opt):
        model, opt, sched = model_opt
        ckpt = CheckpointManager(tmp_dir, best_metric_name='val_loss',
                                 best_mode='min', periodic_interval=10)

        ckpt.save_best(1, model, opt, sched, {'val_loss': 0.5}, best_metric=0.5)
        ckpt.save_best(2, model, opt, sched, {'val_loss': 0.6}, best_metric=0.6)

        loaded = torch.load(os.path.join(tmp_dir, 'best_model.pth'), weights_only=False)
        assert loaded['epoch'] == 1  # still the first save

    def test_save_best_overwrites_on_improvement(self, tmp_dir, model_opt):
        model, opt, sched = model_opt
        ckpt = CheckpointManager(tmp_dir, best_metric_name='val_loss',
                                 best_mode='min', periodic_interval=10)

        ckpt.save_best(1, model, opt, sched, {'val_loss': 0.5}, best_metric=0.5)
        ckpt.save_best(2, model, opt, sched, {'val_loss': 0.3}, best_metric=0.3)

        loaded = torch.load(os.path.join(tmp_dir, 'best_model.pth'), weights_only=False)
        assert loaded['epoch'] == 2

    def test_save_best_max_mode(self, tmp_dir, model_opt):
        model, opt, sched = model_opt
        ckpt = CheckpointManager(tmp_dir, best_metric_name='accuracy',
                                 best_mode='max', periodic_interval=10)

        ckpt.save_best(1, model, opt, sched, {'accuracy': 0.8}, best_metric=0.8)
        ckpt.save_best(2, model, opt, sched, {'accuracy': 0.75}, best_metric=0.75)

        loaded = torch.load(os.path.join(tmp_dir, 'best_model.pth'), weights_only=False)
        assert loaded['epoch'] == 1


class TestCheckpointPeriodicSave:
    """Periodic save and pruning."""

    def test_periodic_save_creates_files(self, tmp_dir, model_opt):
        model, opt, sched = model_opt
        ckpt = CheckpointManager(tmp_dir, periodic_interval=2, keep_last_n=3)

        ckpt.save_periodic(2, model, opt, sched, {'loss': 1.0}, best_metric=1.0)
        assert os.path.exists(os.path.join(tmp_dir, 'ckpt_epoch_2.pth'))

    def test_periodic_save_skips_off_interval(self, tmp_dir, model_opt):
        model, opt, sched = model_opt
        ckpt = CheckpointManager(tmp_dir, periodic_interval=5, keep_last_n=3)

        ckpt.save_periodic(3, model, opt, sched, {'loss': 1.0}, best_metric=1.0)
        assert not os.path.exists(os.path.join(tmp_dir, 'ckpt_epoch_3.pth'))

    def test_periodic_prunes_old(self, tmp_dir, model_opt):
        model, opt, sched = model_opt
        ckpt = CheckpointManager(tmp_dir, periodic_interval=1, keep_last_n=3)

        for ep in [1, 2, 3, 4, 5]:
            ckpt.save_periodic(ep, model, opt, sched, {'loss': 1.0}, best_metric=1.0)

        files = [f for f in os.listdir(tmp_dir) if f.startswith('ckpt_epoch')]
        assert len(files) == 3
        assert 'ckpt_epoch_1.pth' not in files
        assert 'ckpt_epoch_2.pth' not in files
        assert 'ckpt_epoch_5.pth' in files


class TestCheckpointResume:
    """Resume from checkpoint."""

    def test_load_best(self, tmp_dir, model_opt):
        model, opt, sched = model_opt
        ckpt = CheckpointManager(tmp_dir)
        ckpt.save_best(10, model, opt, sched, {'val_loss': 0.1}, best_metric=0.1)

        new_model = TinyModel()
        epoch = ckpt.load_best(new_model, device='cpu')
        assert epoch == 10
        assert torch.allclose(new_model.fc.weight, model.fc.weight)

    def test_load_latest_prefers_periodic(self, tmp_dir, model_opt):
        model, opt, sched = model_opt
        ckpt = CheckpointManager(tmp_dir, periodic_interval=1, keep_last_n=5)

        ckpt.save_best(5, model, opt, sched, {'val_loss': 0.1}, best_metric=0.1)
        ckpt.save_periodic(10, model, opt, sched, {'val_loss': 0.05}, best_metric=0.05)

        new_model = TinyModel()
        new_opt = torch.optim.SGD(new_model.parameters(), lr=0.01)
        result = ckpt.load_latest(new_model, new_opt, None, device='cpu')
        assert result is not None
        epoch, best_metric, history = result
        assert epoch == 10

    def test_load_latest_falls_back_to_best(self, tmp_dir, model_opt):
        model, opt, sched = model_opt
        ckpt = CheckpointManager(tmp_dir)

        ckpt.save_best(5, model, opt, sched, {'val_loss': 0.1}, best_metric=0.1)

        new_model = TinyModel()
        new_opt = torch.optim.SGD(new_model.parameters(), lr=0.01)
        result = ckpt.load_latest(new_model, new_opt, None, device='cpu')
        assert result is not None
        epoch, best_metric, history = result
        assert epoch == 5

    def test_load_returns_none_if_nothing_saved(self, tmp_dir, model_opt):
        model, opt, sched = model_opt
        ckpt = CheckpointManager(tmp_dir)
        result = ckpt.load_latest(model, opt, None, device='cpu')
        assert result is None

    def test_list_checkpoints(self, tmp_dir, model_opt):
        model, opt, sched = model_opt
        ckpt = CheckpointManager(tmp_dir, periodic_interval=2, keep_last_n=5)

        ckpt.save_best(1, model, opt, sched, {}, 1.0)
        ckpt.save_periodic(2, model, opt, sched, {}, 1.0)
        ckpt.save_periodic(4, model, opt, sched, {}, 1.0)

        files = ckpt.list_checkpoints()
        basenames = [os.path.basename(f) for f in files]
        assert 'best_model.pth' in basenames
        assert len(files) == 3
