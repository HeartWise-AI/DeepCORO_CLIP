"""Calcification grade words must be scored with the checkpoint's label definition.

The stenosis checkpoint defines calcif_binary as moderate or severe disease:
none and mild are negative. A validation spreadsheet that uses those words is
read by external validation, mapped in preprocess_dataset, copied into the
exported tables, and, in validation mode, loaded as the binary targets the
confusion-matrix metrics compare against. These tests fail until none and mild
are stored as 0, moderate and severe as 1, and an unrecognized grade stays
missing instead of being scored.
"""

from __future__ import annotations

import csv
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from dataloaders.video_dataset import VideoDataset, custom_collate_fn
from utils.external_validation_constants import BINARY_COLUMNS
from utils.metrics import compute_confusion_matrix_metrics

ROOT = Path(__file__).resolve().parent.parent
DOCKER_CONFIG = ROOT / "config" / "linear_probing" / "stenosis" / "docker_base_config.yaml"
THRESHOLDS = ROOT / "config" / "inference" / "zcb8cu0l_thresholds.json"
PUBLISHED_CALCIF_DEFINITION = (
    "moderate or severe calcification, or calcified nodule, in the report; "
    "none or mild is negative"
)
GRADE_TO_LABEL = {
    "none": 0,
    "mild": 0,
    "moderate": 1,
    "severe": 1,
}
UNRECOGNIZED_GRADE = "trace"
CALCIF_COLUMNS = [column for column in BINARY_COLUMNS if column.endswith("_calcif_binary")]


def _stub_heartwise_statplots() -> None:
    package = types.ModuleType("heartwise_statplots")
    metrics = types.ModuleType("heartwise_statplots.metrics")
    metrics.MetricsComputer = object
    metrics.ClassificationMetrics = object
    package.metrics = metrics
    sys.modules["heartwise_statplots"] = package
    sys.modules["heartwise_statplots.metrics"] = metrics


def _stub_orion() -> None:
    for name in list(sys.modules):
        if name == "orion" or name.startswith("orion."):
            del sys.modules[name]
    package = types.ModuleType("orion")
    models = types.ModuleType("orion.models")
    utils_pkg = types.ModuleType("orion.utils")
    training = types.ModuleType("orion.utils.video_training_and_eval")
    training.perform_inference = lambda *args, **kwargs: None
    package.models = models
    package.utils = utils_pkg
    sys.modules["orion"] = package
    sys.modules["orion.models"] = models
    sys.modules["orion.utils"] = utils_pkg
    sys.modules["orion.utils.video_training_and_eval"] = training


def _load_external_validation():
    try:
        import heartwise_statplots.metrics  # noqa: F401
    except ImportError:
        _stub_heartwise_statplots()
    try:
        import orion.utils.video_training_and_eval  # noqa: F401
    except Exception:
        _stub_orion()
    from scripts import external_validation as external_validation

    return external_validation


ev = _load_external_validation()


def _published_definition() -> None:
    document = json.loads(THRESHOLDS.read_text())
    assert document["label_definitions"]["calcif_binary"] == PUBLISHED_CALCIF_DEFINITION


def _grade_rows() -> list[dict[str, str]]:
    rows = []
    for grade in (*GRADE_TO_LABEL, UNRECOGNIZED_GRADE):
        row = {"study": grade}
        for column in CALCIF_COLUMNS:
            row[column] = grade
        rows.append(row)
    blank = {"study": "blank"}
    for column in CALCIF_COLUMNS:
        blank[column] = ""
    rows.append(blank)
    return rows


def _expected_label(study: str) -> float:
    if study == "blank":
        # Blank labels are never imputed (validation mode rejects them before scoring)
        return float("nan")
    if study == UNRECOGNIZED_GRADE:
        return float("nan")
    return float(GRADE_TO_LABEL[study])


def _labels_match(actual, expected: float) -> bool:
    if pd.isna(expected):
        return pd.isna(actual)
    if pd.isna(actual):
        return False
    return int(actual) == int(expected)


def _mismatch_report(frame: pd.DataFrame) -> list[str]:
    mismatches = []
    for row in _grade_rows():
        stored = frame.loc[frame["StudyInstanceUID"] == row["study"]].iloc[0]
        expected = _expected_label(row["study"])
        for column in CALCIF_COLUMNS:
            actual = stored[column]
            if not _labels_match(actual, expected):
                mismatches.append(
                    f"{row['study']} {column}: expected {expected}, stored {actual!r}"
                )
    return mismatches


def _write_grade_csv(path: Path, video_dir: Path) -> None:
    fieldnames = ["DICOMPath", "StudyInstanceUID", *CALCIF_COLUMNS]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in _grade_rows():
            video_path = video_dir / f"{row['study']}.avi"
            video_path.write_bytes(b"")
            writer.writerow(
                {
                    "DICOMPath": str(video_path),
                    "StudyInstanceUID": row["study"],
                    **{column: row[column] for column in CALCIF_COLUMNS},
                }
            )


@pytest.fixture()
def validation_tables(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPCORO_RUN_MODE", "val")
    # Label mapping only: these partial frames omit most targets, which validation
    # mode now rejects (tests/test_external_validation_target_imputation.py).
    monkeypatch.setattr(ev, "validate_deepcoro_targets", lambda df, target_labels: None)
    video_dir = tmp_path / "videos"
    video_dir.mkdir()
    source_csv = tmp_path / "input.csv"
    _write_grade_csv(source_csv, video_dir)

    source = pd.read_csv(source_csv)
    ev.validate_input_dataframe(source)
    preprocessed = ev.preprocess_dataset(source)
    assert ev.resolve_deepcoro_run_mode(preprocessed, DOCKER_CONFIG) == "val"
    preprocessed["Split"] = "val"
    preprocessed["FileName"] = preprocessed["DICOMPath"]

    filtered = tmp_path / "df_preprocessed_filtered.csv"
    preprocessed.to_csv(filtered, index=False, sep="α")
    ev.export_csv_artifacts(tmp_path / "results", [("tmp", filtered)])
    exported = pd.read_csv(
        tmp_path / "results" / "csv_artifacts" / "tmp__df_preprocessed_filtered.csv",
        sep="α",
        engine="python",
    )

    dataset = VideoDataset.__new__(VideoDataset)
    dataset.filename = str(filtered)
    dataset.datapoint_loc_label = "FileName"
    dataset.multi_video = True
    dataset.groupby_column = "StudyInstanceUID"
    dataset.view_column = None
    dataset.tabular_columns = None
    filenames, outcomes, target_indices, _views = VideoDataset.load_data(
        dataset,
        "val",
        CALCIF_COLUMNS,
    )
    assert target_indices is not None
    config = yaml.safe_load(DOCKER_CONFIG.read_text())
    batch = []
    studies = []
    for group_paths, outcome in zip(filenames, outcomes, strict=True):
        studies.append(Path(group_paths[0]).stem)
        batch.append((np.zeros((1, 2, 2, 2, 3), dtype=np.uint8), outcome, group_paths))
    collated = custom_collate_fn(batch, labels_map=config["labels_map"])
    return {
        "preprocessed": preprocessed,
        "exported": exported,
        "studies": studies,
        "targets": collated["targets"],
        "config": config,
    }


def test_docker_stenosis_config_scores_calcification_columns(validation_tables):
    _published_definition()
    config = validation_tables["config"]
    configured = [column for column in config["target_label"] if column.endswith("_calcif_binary")]
    assert configured == CALCIF_COLUMNS
    for column in CALCIF_COLUMNS:
        assert config["head_task"][column] == "binary_classification"
        assert config["labels_map"][column] == {"normal": 0, "abnormal": 1}


def test_saved_and_exported_validation_tables_match_calcification_definition(validation_tables):
    _published_definition()
    saved = _mismatch_report(validation_tables["preprocessed"])
    exported = _mismatch_report(validation_tables["exported"])
    assert saved == [] and exported == [], (
        "validation tables rewrote calcification labels:\n"
        + "\n".join(f"saved {line}" for line in saved)
        + "\n"
        + "\n".join(f"exported {line}" for line in exported)
    )


def test_validation_metrics_score_mild_calcification_as_negative(validation_tables):
    _published_definition()
    studies = validation_tables["studies"]
    study_index = {study: index for index, study in enumerate(studies)}
    for column in CALCIF_COLUMNS:
        targets = validation_tables["targets"][column].float()
        scored_targets = []
        scored_predictions = []
        for grade, expected in GRADE_TO_LABEL.items():
            actual = targets[study_index[grade]]
            assert not torch.isnan(actual), f"{grade} {column} was dropped from scoring"
            scored_targets.append(float(actual.item()))
            scored_predictions.append(0.9 if expected == 1 else 0.1)

        # Same NaN drop as LinearProbingRunner._compute_heads_metrics. Predictions
        # follow the published definition; recall is the reported sensitivity
        # and treats class 1 as disease.
        metric_targets = torch.tensor(scored_targets, dtype=torch.float32)
        valid = ~torch.isnan(metric_targets)
        metrics = compute_confusion_matrix_metrics(
            preds=np.array(scored_predictions, dtype=np.float64),
            targets=metric_targets[valid].numpy(),
            threshold=0.5,
        )
        assert metrics["recall"] == 1.0, (
            f"{column} counted mild calcification as disease (recall={metrics['recall']})"
        )
        assert metrics["specificity"] == 1.0, (
            f"{column} counted none as disease (specificity={metrics['specificity']})"
        )


def test_unrecognized_calcification_grade_is_not_scored(validation_tables):
    _published_definition()
    studies = validation_tables["studies"]
    study_index = {study: index for index, study in enumerate(studies)}
    for column in CALCIF_COLUMNS:
        actual = validation_tables["targets"][column].float()[study_index[UNRECOGNIZED_GRADE]]
        assert torch.isnan(actual), (
            f"{UNRECOGNIZED_GRADE} {column} was scored as {actual.item()} instead of missing"
        )


def test_numeric_calcification_labels_are_preserved(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPCORO_RUN_MODE", "val")
    # Label mapping only: these partial frames omit most targets, which validation
    # mode now rejects (tests/test_external_validation_target_imputation.py).
    monkeypatch.setattr(ev, "validate_deepcoro_targets", lambda df, target_labels: None)
    video_dir = tmp_path / "videos"
    video_dir.mkdir()
    rows = []
    for study, label in (("numeric_negative", 0), ("numeric_positive", 1)):
        video_path = video_dir / f"{study}.avi"
        video_path.write_bytes(b"")
        row = {"DICOMPath": str(video_path), "StudyInstanceUID": study}
        for column in CALCIF_COLUMNS:
            row[column] = label
        rows.append(row)
    source = pd.DataFrame(rows)
    ev.validate_input_dataframe(source)
    preprocessed = ev.preprocess_dataset(source)
    for column in CALCIF_COLUMNS:
        stored = preprocessed.set_index("StudyInstanceUID")[column]
        assert int(stored["numeric_negative"]) == 0
        assert int(stored["numeric_positive"]) == 1
