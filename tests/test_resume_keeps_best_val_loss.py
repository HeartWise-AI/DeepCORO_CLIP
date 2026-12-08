"""Regression test: checkpoints carry the best validation loss so a resumed run keeps the true best epoch.

Before this fix, a resumed run started with best_val_loss = inf, so its first epoch always counted as a new best
and _save_checkpoint deleted the real best_model_epoch_*.pt.
"""

import os
import tempfile
from unittest.mock import Mock

import torch

from runners.linear_probing_runner import LinearProbingRunner


def _bare_runner(output_dir: str) -> LinearProbingRunner:
    runner = object.__new__(LinearProbingRunner)  # skip __init__: only checkpoint I/O is under test
    runner.output_dir = output_dir
    runner.linear_probing = torch.nn.Linear(2, 1)
    runner.optimizer = None
    runner.lr_scheduler = None
    runner.scaler = None
    runner.loss_fn = Mock(spec=[])
    runner.best_val_loss = 0.25
    runner.best_epoch = 3
    runner.wandb_wrapper = Mock()
    runner.wandb_wrapper.is_initialized.return_value = False
    return runner


def test_checkpoint_stores_best_val_loss_and_epoch():
    with tempfile.TemporaryDirectory() as tmp:
        runner = _bare_runner(tmp)
        runner._save_checkpoint(epoch=5, metrics={})
        path = os.path.join(tmp, "models", "checkpoint_epoch_5.pt")
        ck = torch.load(path, map_location="cpu", weights_only=True)  # must stay loadable without pickled code
        assert ck["best_val_loss"] == 0.25
        assert ck["best_epoch"] == 3
        assert ck["epoch"] == 5
