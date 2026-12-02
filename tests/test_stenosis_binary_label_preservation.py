"""Stenosis binary labels from an external-validation CSV must be scored as supplied.

`preprocess_dataset` rewrites every `*_stenosis_binary` column from the percent
column with a strict greater-than-70 test and stores a missing percent as 0.
These tests follow that frame through the saved and exported validation tables
into the targets the binary metrics compare against. They fail until a supplied
binary label is kept, a derived label uses the published cutoff (at least 70
percent, at least 50 for the left main), and a missing percent stays missing.
"""

from __future__ import annotations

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
from utils.metrics import compute_confusion_matrix_metrics

ROOT = Path(__file__).resolve().parent.parent
DOCKER_CONFIG = ROOT / "config" / "linear_probing" / "stenosis" / "docker_base_config.yaml"
THRESHOLDS = ROOT / "config" / "inference" / "zcb8cu0l_thresholds.json"
LEFT_MAIN_CUTOFF = 50
OTHER_SEGMENT_CUTOFF = 70
SEGMENT_COLUMNS = {
    "left_main": "left_main_stenosis",
    "prox_lad": "prox_lad_stenosis",
    "prox_rca": "prox_rca_stenosis",
    "mid_rca": "mid_rca_stenosis",
}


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


def _published_cutoffs() -> dict[str, int]:
    document = json.loads(THRESHOLDS.read_text())
    assert (
        document["label_definitions"]["stenosis_binary"]
        == "report stenosis >= 70 percent; left main >= 50 percent"
    )
    cutoffs = {}
    for name, entry in document["thresholds"].items():
        if not name.endswith("_stenosis_binary") or entry.get("output") != "stenosis_binary":
            continue
        segment = name[: -len("_stenosis_binary")]
        cutoffs[segment] = int(entry["label_cutoff_percent"])
    assert cutoffs["left_main"] == LEFT_MAIN_CUTOFF
    other_cutoffs = [cutoff for segment, cutoff in cutoffs.items() if segment != "left_main"]
    assert other_cutoffs
    assert set(other_cutoffs) == {OTHER_SEGMENT_CUTOFF}
    return cutoffs


def _rows() -> list[dict]:
    # Binary cells left as None are absent and must be derived. A present 0 or 1
    # is the label the spreadsheet supplied and must be kept.
    return [
        {
            "study": "lm60",
            "left_main_stenosis": 60,
            "left_main_stenosis_binary": 1,
            "prox_lad_stenosis": 70,
            "prox_lad_stenosis_binary": 1,
            "prox_rca_stenosis": 70,
            "prox_rca_stenosis_binary": None,
            "mid_rca_stenosis": None,
            "mid_rca_stenosis_binary": None,
        },
        {
            "study": "lm70",
            "left_main_stenosis": 70,
            "left_main_stenosis_binary": 1,
            "prox_lad_stenosis": 69,
            "prox_lad_stenosis_binary": 0,
            "prox_rca_stenosis": "70%",
            "prox_rca_stenosis_binary": None,
            "mid_rca_stenosis": "",
            "mid_rca_stenosis_binary": 1,
        },
        {
            "study": "lm50",
            "left_main_stenosis": 50,
            "left_main_stenosis_binary": None,
            "prox_lad_stenosis": 71,
            "prox_lad_stenosis_binary": None,
            "prox_rca_stenosis": 69,
            "prox_rca_stenosis_binary": None,
            "mid_rca_stenosis": None,
            "mid_rca_stenosis_binary": None,
        },
        {
            "study": "lm49",
            "left_main_stenosis": 49,
            "left_main_stenosis_binary": None,
            "prox_lad_stenosis": 0,
            "prox_lad_stenosis_binary": None,
            "prox_rca_stenosis": None,
            "prox_rca_stenosis_binary": None,
            "mid_rca_stenosis": 10,
            "mid_rca_stenosis_binary": 0,
        },
        {
            "study": "supplied_negative",
            "left_main_stenosis": 90,
            "left_main_stenosis_binary": 0,
            "prox_lad_stenosis": 90,
            "prox_lad_stenosis_binary": 0,
            "prox_rca_stenosis": 0,
            "prox_rca_stenosis_binary": 0,
            "mid_rca_stenosis": 80,
            "mid_rca_stenosis_binary": 0,
        },
        {
            "study": "lm0",
            "left_main_stenosis": 0,
            "left_main_stenosis_binary": 0,
            "prox_lad_stenosis": None,
            "prox_lad_stenosis_binary": None,
            "prox_rca_stenosis": None,
            "prox_rca_stenosis_binary": 1,
            "mid_rca_stenosis": None,
            "mid_rca_stenosis_binary": None,
        },
    ]


def _expected_binary(row: dict, segment: str) -> float:
    binary_column = f"{segment}_stenosis_binary"
    supplied = row[binary_column]
    if supplied is not None and supplied != "":
        return float(supplied)
    percent = row[SEGMENT_COLUMNS[segment]]
    if percent is None or percent == "":
        return float("nan")
    parsed = ev._parse_stenosis_value(percent)
    if pd.isna(parsed):
        return float("nan")
    cutoff = LEFT_MAIN_CUTOFF if segment == "left_main" else OTHER_SEGMENT_CUTOFF
    return float(parsed >= cutoff)


def _labels_match(actual, expected: float) -> bool:
    if pd.isna(expected):
        return pd.isna(actual)
    if pd.isna(actual):
        return False
    return int(actual) == int(expected)


def _mismatch_report(frame: pd.DataFrame, study_column: str = "StudyInstanceUID") -> list[str]:
    mismatches = []
    for row in _rows():
        stored = frame.loc[frame[study_column] == row["study"]].iloc[0]
        for segment in SEGMENT_COLUMNS:
            column = f"{segment}_stenosis_binary"
            expected = _expected_binary(row, segment)
            actual = stored[column]
            if not _labels_match(actual, expected):
                mismatches.append(
                    f"{row['study']} {column}: expected {expected}, stored {actual!r}"
                )
    return mismatches


@pytest.fixture()
def validation_tables(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPCORO_RUN_MODE", "val")
    # Label mapping only: these partial frames omit most targets, which validation
    # mode now rejects (tests/test_external_validation_target_imputation.py).
    monkeypatch.setattr(ev, "validate_deepcoro_targets", lambda df, target_labels: None)
    video_dir = tmp_path / "videos"
    video_dir.mkdir()
    source_rows = []
    for row in _rows():
        video_path = video_dir / f"{row['study']}.avi"
        video_path.write_bytes(b"")
        source_rows.append(
            {
                "DICOMPath": str(video_path),
                "FileName": str(video_path),
                "StudyInstanceUID": row["study"],
                **{column: row[column] for column in row if column != "study"},
            }
        )
    source = pd.DataFrame(source_rows)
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
        [f"{segment}_stenosis_binary" for segment in SEGMENT_COLUMNS],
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


def test_saved_and_exported_validation_tables_keep_stenosis_labels(validation_tables):
    _published_cutoffs()
    config = validation_tables["config"]
    for segment in SEGMENT_COLUMNS:
        column = f"{segment}_stenosis_binary"
        assert column in config["target_label"]
        assert config["head_task"][column] == "binary_classification"
    saved = _mismatch_report(validation_tables["preprocessed"])
    exported = _mismatch_report(validation_tables["exported"])
    assert saved == [], "preprocessed validation table rewrote stenosis labels:\n" + "\n".join(
        saved
    )
    assert exported == [], "exported validation table rewrote stenosis labels:\n" + "\n".join(
        exported
    )


def test_validation_metrics_compare_against_uncorrupted_stenosis_labels(validation_tables):
    _published_cutoffs()
    studies = validation_tables["studies"]
    for segment in SEGMENT_COLUMNS:
        column = f"{segment}_stenosis_binary"
        targets = validation_tables["targets"][column].float()
        expected_by_study = {row["study"]: _expected_binary(row, segment) for row in _rows()}
        scored_targets = []
        scored_predictions = []
        for index, study in enumerate(studies):
            expected = expected_by_study[study]
            actual = targets[index]
            if pd.isna(expected):
                assert torch.isnan(actual), (
                    f"{study} {column} missing label was scored as {actual.item()}"
                )
                continue
            assert int(actual.item()) == int(expected), (
                f"{study} {column} metric target {actual.item()} != {expected}"
            )
            scored_targets.append(int(expected))
            scored_predictions.append(0.9 if expected == 1 else 0.1)

        # Same NaN drop as LinearProbingRunner._compute_heads_metrics, then the
        # confusion-matrix recall that validation reports as sensitivity.
        metric_targets = torch.tensor(scored_targets, dtype=torch.float32)
        valid = ~torch.isnan(metric_targets)
        metrics = compute_confusion_matrix_metrics(
            preds=np.array(scored_predictions, dtype=np.float64),
            targets=metric_targets[valid].numpy(),
            threshold=0.5,
        )
        assert metrics["recall"] == 1.0, f"{column} counted a positive stenosis as negative"
        assert metrics["specificity"] == 1.0, f"{column} counted a negative stenosis as positive"
