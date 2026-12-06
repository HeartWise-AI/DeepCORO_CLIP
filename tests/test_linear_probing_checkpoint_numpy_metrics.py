"""Weights-only checkpoint loads in linear probing still accept saved numpy metric values."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from projects.linear_probing_project import LinearProbingProject


def _project(device) -> LinearProbingProject:
    project = LinearProbingProject.__new__(LinearProbingProject)
    project.config = SimpleNamespace(device=device)
    return project


def test_checkpoint_with_numpy_metrics_loads(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.pt"
    torch.save(
        {
            "linear_probing": {"head.weight": torch.ones(2)},
            "epoch": 3,
            "best_val_loss": np.float64(0.25),
            "val_auc": np.float32(0.75),
            "best_epoch": np.int64(2),
        },
        path,
    )

    loaded = _project(torch.device("cpu"))._load_checkpoint(str(path))

    assert torch.equal(loaded["linear_probing"]["head.weight"], torch.ones(2))
    assert loaded["best_val_loss"] == pytest.approx(0.25)
    assert loaded["val_auc"] == pytest.approx(0.75)
    assert loaded["best_epoch"] == 2


def test_checkpoint_with_an_arbitrary_object_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.pt"
    torch.save({"config": SimpleNamespace(lr=1e-3)}, path)

    with pytest.raises(Exception, match="weights_only|Unsupported global"):
        _project(torch.device("cpu"))._load_checkpoint(str(path))


def test_checkpoint_saved_with_numpy_1_scalar_name_loads(tmp_path: Path) -> None:
    """A NumPy 1 checkpoint names the scalar constructor ``numpy.core.multiarray.scalar``."""
    import io
    import zipfile

    saved = tmp_path / "saved.pt"
    torch.save({"best_val_loss": np.float64(0.5)}, saved)
    legacy = tmp_path / "legacy.pt"
    with zipfile.ZipFile(saved) as source, zipfile.ZipFile(legacy, "w") as target:
        for item in source.infolist():
            data = source.read(item.filename)
            if item.filename.endswith("data.pkl"):
                data = data.replace(b"numpy._core.multiarray\n", b"numpy.core.multiarray\n")
                assert b"numpy.core.multiarray\n" in data or np.__version__.startswith("1.")
            target.writestr(item, data)

    loaded = _project(torch.device("cpu"))._load_checkpoint(str(legacy))

    assert loaded["best_val_loss"] == pytest.approx(0.5)
