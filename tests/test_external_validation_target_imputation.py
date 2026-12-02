"""Missing external-validation targets must be rejected, not scored as zeros.

``DEEPCORO_RUN_MODE=val`` and ``auto`` currently create every absent model
target and replace blank target cells with 0.0 before auto mode chooses
validation. These tests call that sequence and then the dataset, confusion
matrix, and prediction export that consume the table. They fail while those
zeros are still written.
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from sklearn.metrics import confusion_matrix

from dataloaders.video_dataset import VideoDataset, custom_collate_fn
from runners.linear_probing_runner import LinearProbingRunner
from scripts import external_validation as ev
from utils.enums import MetricTask
from utils.metrics import compute_confusion_matrix_metrics, compute_regression_metrics

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = {
    "stenosis": ROOT / "config/linear_probing/stenosis/docker_base_config.yaml",
    "mace": ROOT / "config/linear_probing/MACE/docker_base_config_mace.yaml",
    "cathef": ROOT / "config/linear_probing/CathEF/docker_base_config_cathef.yaml",
    "deeprv": ROOT / "config/linear_probing/DeepRV/docker_base_config_deeprv.yaml",
}
MODES = ["val", "auto"]


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text))


def _message_text(exc: BaseException) -> str:
    if isinstance(exc, SystemExit):
        return "" if exc.code is None else str(exc.code)
    return str(exc)


def _is_missing(value: object) -> bool:
    if isinstance(value, str):
        return value.strip() == ""
    return bool(pd.isna(value))


def _is_zero_label(value: object) -> bool:
    if _is_missing(value):
        return False
    if isinstance(value, (bool, np.bool_)):
        return not bool(value)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return number == 0.0


def _files(root: Path) -> set[Path]:
    if not root.exists():
        return set()
    return {path for path in root.rglob("*") if path.is_file()}


def _load_config(config_path: Path) -> dict:
    with config_path.open() as handle:
        return yaml.safe_load(handle)


def _present_value(label: str, *, zero: bool = False) -> object:
    if label.endswith("_stenosis") and not label.endswith("_binary"):
        return 0 if zero else 90
    if label.endswith("_calcif_binary"):
        return 0 if zero else 1
    if label.endswith("_cto") or label.endswith("_thrombus"):
        return False if zero else True
    return 0 if zero else 1


def _manifest(tmp_path: Path, rows: list[dict[str, object]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    dicom_paths = []
    for uid in frame["StudyInstanceUID"].astype(str):
        dicom_path = tmp_path / f"{uid}.dcm"
        dicom_path.write_bytes(b"")
        dicom_paths.append(str(dicom_path))
    frame.insert(0, "DICOMPath", dicom_paths)
    csv_path = tmp_path / "input.csv"
    frame.to_csv(csv_path, index=False)
    loaded = pd.read_csv(csv_path)
    ev.validate_input_dataframe(loaded)
    return loaded


def _complete_rows(labels: list[str], study_ids: list[str]) -> list[dict[str, object]]:
    prototype = {label: _present_value(label) for label in labels}
    prototype["prox_lcx_stenosis"] = 0
    return [{"StudyInstanceUID": study_id, **prototype} for study_id in study_ids]


def _stenosis_rows(labels: list[str]) -> tuple[list[dict[str, object]], list[str]]:
    omitted = ["mid_rca_stenosis", "mid_rca_stenosis_binary"]
    blank = [
        "prox_lad_stenosis",
        "prox_lad_stenosis_binary",
        "prox_lad_calcif_binary",
        "prox_lad_cto",
        "prox_lad_thrombus",
    ]
    known = {label: _present_value(label) for label in labels if label not in omitted}
    diseased = dict(known)
    diseased["prox_lad_stenosis"] = "  "
    for label in blank:
        if label != "prox_lad_stenosis":
            diseased[label] = np.nan
    rows = [
        {"StudyInstanceUID": "known-disease", **known},
        {"StudyInstanceUID": "blank-disease", **diseased},
    ]
    return rows, omitted + blank


def _binary_rows(labels: list[str], omitted: str, blank: str) -> tuple[list[dict], list[str]]:
    known = {label: _present_value(label) for label in labels if label != omitted}
    diseased = dict(known)
    diseased[blank] = np.nan
    rows = [
        {"StudyInstanceUID": "known-disease", **known},
        {"StudyInstanceUID": "blank-disease", **diseased},
    ]
    return rows, [omitted, blank]


def _case_rows(model: str, labels: list[str]) -> tuple[list[dict], list[str]]:
    if model == "stenosis":
        return _stenosis_rows(labels)
    if model == "mace":
        return _binary_rows(labels, "mace_non_fatal_mi_binary", "mace_binary")
    if model == "cathef":
        return _binary_rows(labels, "y_true_cat", "Value")
    if model == "deeprv":
        known = dict.fromkeys(labels, 1)
        diseased = dict.fromkeys(labels, np.nan)
        rows = [
            {"StudyInstanceUID": "known-disease", **known},
            {"StudyInstanceUID": "blank-disease", **diseased},
        ]
        return rows, list(labels)
    raise AssertionError(model)


def _assert_no_placeholder_zeros(
    original: pd.DataFrame,
    current: pd.DataFrame,
    targets: list[str],
) -> None:
    fabricated = []
    for label in targets:
        if label not in current.columns:
            continue
        if label not in original.columns:
            if current[label].map(_is_zero_label).any():
                fabricated.append(label)
            continue
        for before, after in zip(original[label].tolist(), current[label].tolist(), strict=True):
            if _is_missing(before) and _is_zero_label(after):
                fabricated.append(label)
                break
    assert not fabricated, f"placeholder zeros written for {fabricated}"


def _prepare_environment(monkeypatch: pytest.MonkeyPatch, mode: str, config_path: Path) -> None:
    monkeypatch.setenv("DEEPCORO_RUN_MODE", mode)
    monkeypatch.setenv("DEEPCORO_BASE_CONFIG", str(config_path))


def _run_validation_preprocess(
    frame: pd.DataFrame,
    config_path: Path,
) -> tuple[pd.DataFrame, str]:
    processed = ev.preprocess_dataset(frame)
    run_mode = ev.resolve_deepcoro_run_mode(processed, config_path=config_path)
    return processed, run_mode


def _score_table(
    processed: pd.DataFrame,
    config: dict,
    tmp_path: Path,
    heads: list[str],
) -> str:
    frame = processed.copy()
    filenames = []
    for uid in frame["StudyInstanceUID"].astype(str):
        video_path = tmp_path / f"{uid}.avi"
        video_path.write_bytes(b"")
        filenames.append(str(video_path))
    frame["FileName"] = filenames
    frame["Split"] = "val"
    table_path = tmp_path / "df_preprocessed_filtered.csv"
    frame.to_csv(table_path, index=False, sep="α")

    dataset = VideoDataset(
        data_filename=str(table_path),
        split="val",
        target_label=list(config["target_label"]),
        datapoint_loc_label="FileName",
        num_frames=2,
        backbone="default",
        mean=0.0,
        std=1.0,
        rand_augment=False,
        resize=8,
        multi_video=bool(config.get("multi_video", False)),
        groupby_column=str(config.get("groupby_column", "StudyInstanceUID")),
        num_videos=1,
        shuffle_videos=False,
        random_stride=False,
    )
    batch = []
    order = []
    for fnames, outcome in zip(dataset.fnames, dataset.outcomes, strict=True):
        sample_names = fnames if dataset.multi_video else [fnames]
        order.append(Path(sample_names[0]).stem)
        if dataset.multi_video:
            video = np.zeros((1, 2, 4, 4, 3), dtype=np.uint8)
            batch.append((video, outcome, sample_names))
        else:
            video = np.zeros((2, 4, 4, 3), dtype=np.uint8)
            batch.append((video, outcome, sample_names[0]))
    collated = custom_collate_fn(batch, labels_map=config.get("labels_map"))

    head_task = {
        name: MetricTask(config["head_task"][name])
        for name in heads
        if name in config["head_task"]
    }
    reports = []
    accumulated_preds = {}
    accumulated_targets = {}
    for head, task in head_task.items():
        if head not in collated["targets"]:
            continue
        targets = collated["targets"][head].detach().cpu().float().reshape(-1)
        if task == MetricTask.REGRESSION:
            preds = torch.full((len(order),), 90.0)
            metrics = compute_regression_metrics(
                preds, targets, head, mode="val", compute_ci=False
            )
            reports.append(f"{head}: true={targets.tolist()} mae={metrics[f'val/{head}_mae']}")
        else:
            preds = torch.tensor([0.1 if "blank" in tag else 0.9 for tag in order])
            metrics = compute_confusion_matrix_metrics(
                preds.numpy(),
                targets.numpy().astype(int),
                threshold=0.5,
            )
            counts = confusion_matrix(
                targets.numpy().astype(int),
                (preds.numpy() > 0.5).astype(int),
                labels=[0, 1],
            )
            tn, _fp, fn, _tp = counts.ravel()
            reports.append(
                f"{head}: true={targets.tolist()} tn={int(tn)} fn={int(fn)} "
                f"sensitivity={metrics['recall']}"
            )
        accumulated_preds[head] = preds.reshape(-1, 1)
        accumulated_targets[head] = targets.reshape(-1, 1)

    runner = SimpleNamespace(
        config=SimpleNamespace(head_task=head_task),
        output_dir=str(tmp_path / "scores"),
        best_epoch=0,
        device="cpu",
    )
    LinearProbingRunner._save_predictions(
        runner,
        mode="val",
        epoch=0,
        accumulated_names=order,
        accumulated_preds=accumulated_preds,
        accumulated_targets=accumulated_targets,
    )
    exported = pd.read_csv(tmp_path / "scores" / "predictions" / "val_predictions_epoch_0.csv")
    preview = {
        f"{head}_true": exported[f"{head}_true"].tolist()
        for head in head_task
        if f"{head}_true" in exported.columns
    }
    reports.append(f"order={order} exported_true={preview}")
    return "; ".join(reports)


def _expect_rejection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mode: str,
    model: str,
) -> None:
    config_path = CONFIGS[model]
    config = _load_config(config_path)
    labels = list(config["target_label"])
    rows, named_columns = _case_rows(model, labels)
    _prepare_environment(monkeypatch, mode, config_path)
    frame = _manifest(tmp_path, rows)
    original = frame.copy(deep=True)
    repo_tmp = ROOT / "tmp"
    before_repo = _files(repo_tmp)
    before_case = _files(tmp_path)

    try:
        processed, run_mode = _run_validation_preprocess(frame, config_path)
    except (Exception, SystemExit) as exc:
        message = _message_text(exc)
        unnamed = [column for column in named_columns if column not in _tokens(message)]
        assert not unnamed, f"error did not name {unnamed}: {message}"
        _assert_no_placeholder_zeros(original, frame, labels)
        assert _files(repo_tmp) == before_repo
        assert _files(tmp_path) == before_case
        return

    evidence = _score_table(processed, config, tmp_path, named_columns)
    pytest.fail(f"{model} {mode} imputed missing targets and selected {run_mode}. {evidence}")


@pytest.mark.parametrize("model", list(CONFIGS))
@pytest.mark.parametrize("mode", MODES)
def test_missing_targets_are_rejected_before_scoring(monkeypatch, tmp_path, mode, model):
    _expect_rejection(monkeypatch, tmp_path, mode, model)


@pytest.mark.parametrize("model", list(CONFIGS))
@pytest.mark.parametrize("mode", MODES)
def test_recorded_zero_targets_still_validate(monkeypatch, tmp_path, mode, model):
    config_path = CONFIGS[model]
    labels = ev.get_deepcoro_target_labels(config_path)
    _prepare_environment(monkeypatch, mode, config_path)
    rows = _complete_rows(labels, ["known-zero"])
    if "prox_lcx_stenosis" not in labels:
        rows = [{"StudyInstanceUID": "known-zero", **dict.fromkeys(labels, 0)}]
    frame = _manifest(tmp_path, rows)
    original = frame.copy(deep=True)
    processed, run_mode = _run_validation_preprocess(frame, config_path)

    assert run_mode == "val"
    for label in labels:
        source = label.replace("_binary", "")
        # A supplied stenosis binary label is kept as recorded; only an absent one is derived
        derived = (
            label.endswith("_stenosis_binary")
            and source in original.columns
            and label not in original.columns
        )
        if derived:
            expected = int(float(processed[source].iloc[0]) > 70)
            assert int(processed[label].iloc[0]) == expected
            continue
        if label.endswith("_cto") or label.endswith("_thrombus"):
            expected = int(bool(original[label].iloc[0]))
            assert int(processed[label].iloc[0]) == expected
            continue
        assert float(processed[label].iloc[0]) == float(original[label].iloc[0])


def test_inference_does_not_invent_target_labels(monkeypatch, tmp_path):
    config_path = CONFIGS["stenosis"]
    labels = ev.get_deepcoro_target_labels(config_path)
    _prepare_environment(monkeypatch, "inference", config_path)
    rows, _named = _stenosis_rows(labels)
    frame = _manifest(tmp_path, rows)
    original = frame.copy(deep=True)
    processed, run_mode = _run_validation_preprocess(frame, config_path)

    assert run_mode == "inference"
    _assert_no_placeholder_zeros(original, processed, labels)
    assert "mid_rca_stenosis" not in processed.columns
    blank = processed.loc[processed["StudyInstanceUID"] == "blank-disease", "prox_lad_stenosis"]
    assert blank.map(_is_missing).all()


def test_default_mode_does_not_invent_target_labels(monkeypatch, tmp_path):
    config_path = CONFIGS["mace"]
    labels = ev.get_deepcoro_target_labels(config_path)
    monkeypatch.delenv("DEEPCORO_RUN_MODE", raising=False)
    monkeypatch.setenv("DEEPCORO_BASE_CONFIG", str(config_path))
    rows, _named = _case_rows("mace", labels)
    frame = _manifest(tmp_path, rows)
    original = frame.copy(deep=True)
    processed, run_mode = _run_validation_preprocess(frame, config_path)

    assert run_mode == "inference"
    _assert_no_placeholder_zeros(original, processed, labels)
    assert "mace_non_fatal_mi_binary" not in processed.columns
