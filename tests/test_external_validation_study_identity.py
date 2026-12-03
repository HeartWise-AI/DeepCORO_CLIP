"""Study identity for the Docker external-validation batch.

A row in the operator CSV is scored as the study id written in that row.
These tests require the file's own DICOM study identifier to be that id,
the study to be ordered by study date plus series time, and a stent in one
coronary artery to mark only later runs of that artery as post-treatment.
"""

import importlib.util
import os
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
import pytest
import yaml
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CATHEF_CONFIG = (
    PROJECT_ROOT
    / "config"
    / "linear_probing"
    / "CathEF"
    / "docker_base_config_cathef.yaml"
)
VICTIM_STUDY_UID = "1.2.840.999999.100"
ATTACKER_STUDY_UID = "1.2.840.999999.200"

# Orion 08cbe82695f7c0baff7adc0c3fe6b4da2b43fee3
# orion/utils/video_training_and_eval.py _get_predicted_classes.
# The Docker image clones Orion without a pin; this is the rule that turns
# head probabilities into the *_class columns external_validation renames.
ORION_BINARY_THRESHOLD = 0.5


def _predicted_classes(pred_array, num_classes):
    pred_array = np.asarray(pred_array)
    if num_classes <= 2:
        return (pred_array >= ORION_BINARY_THRESHOLD).astype(int)
    return np.argmax(pred_array, axis=1)


def _install_import_stubs():
    metrics = types.ModuleType("heartwise_statplots.metrics")

    class ClassificationMetrics:
        AUC = "auc"
        AUPRC = "auprc"
        SENSITIVITY = "sensitivity"
        SPECIFICITY = "specificity"
        F1_SCORE = "f1"

    class MetricsComputer:
        @staticmethod
        def compute_classification_metrics(**kwargs):
            return {}

    metrics.ClassificationMetrics = ClassificationMetrics
    metrics.MetricsComputer = MetricsComputer
    package = types.ModuleType("heartwise_statplots")
    package.metrics = metrics
    sys.modules["heartwise_statplots"] = package
    sys.modules["heartwise_statplots.metrics"] = metrics

    orion = types.ModuleType("orion")
    orion_models = types.ModuleType("orion.models")
    orion_utils = types.ModuleType("orion.utils")
    vte = types.ModuleType("orion.utils.video_training_and_eval")
    vte.perform_inference = lambda *args, **kwargs: None
    vte.os = os
    orion_models.MultiOutputHead = object
    orion.models = orion_models
    orion.utils = orion_utils
    orion_utils.video_training_and_eval = vte
    sys.modules["orion"] = orion
    sys.modules["orion.models"] = orion_models
    sys.modules["orion.utils"] = orion_utils
    sys.modules["orion.utils.video_training_and_eval"] = vte


def _load_external_validation(tmp_path, monkeypatch):
    # monkeypatch restores the working directory after the test; a bare
    # os.chdir leaked tmp_path into later tests that open tests/config/*.yaml.
    monkeypatch.chdir(tmp_path)
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    _install_import_stubs()
    name = "scripts.external_validation"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name,
        PROJECT_ROOT / "scripts" / "external_validation.py",
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


def _load_video_dataset():
    spec = importlib.util.spec_from_file_location(
        "video_dataset_identity_under_test",
        PROJECT_ROOT / "dataloaders" / "video_dataset.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_cine(path, study_uid, study_date, series_time, pixel):
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.12.1"
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = generate_uid()

    dataset = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    dataset.is_little_endian = True
    dataset.is_implicit_VR = False
    dataset.SOPClassUID = file_meta.MediaStorageSOPClassUID
    dataset.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    dataset.StudyInstanceUID = study_uid
    dataset.SeriesInstanceUID = generate_uid()
    dataset.Modality = "XA"
    dataset.StudyDate = study_date
    dataset.SeriesDate = study_date
    dataset.SeriesTime = series_time
    dataset.Rows = 16
    dataset.Columns = 16
    dataset.SamplesPerPixel = 1
    dataset.PhotometricInterpretation = "MONOCHROME2"
    dataset.BitsAllocated = 8
    dataset.BitsStored = 8
    dataset.HighBit = 7
    dataset.PixelRepresentation = 0
    frame_count = 4
    dataset.NumberOfFrames = str(frame_count)
    frames = np.full((frame_count, 16, 16), pixel, dtype=np.uint8)
    dataset.PixelData = frames.tobytes()
    dataset.save_as(str(path), enforce_file_format=True)
    return path


def _study_uid(path):
    return str(pydicom.dcmread(path).StudyInstanceUID)


def _vaso_frame(manifest, labels_by_dicom, head_structure):
    """Build the dataframe Orion's format_dataframe_predictions returns.

    Probabilities stand in for the VasoVision forward pass. Class ids are
    then produced by the same threshold and argmax Orion applies before
    external_validation renames ``*_class`` columns.
    """
    filenames = []
    per_head = {head: [] for head in head_structure}
    for dicom_path in manifest["DICOMPath"].astype(str):
        filenames.append(manifest.loc[manifest["DICOMPath"].astype(str) == dicom_path, "FileName"].iloc[0])
        labels = labels_by_dicom[dicom_path]
        for head, num_classes in head_structure.items():
            chosen = int(labels[head])
            if num_classes <= 2:
                per_head[head].append(float(chosen))
            else:
                one_hot = [0.0] * num_classes
                one_hot[chosen] = 1.0
                per_head[head].append(one_hot)

    frame = pd.DataFrame({"filename": filenames})
    for head, num_classes in head_structure.items():
        probabilities = per_head[head]
        if num_classes <= 2:
            frame[f"pred_{head}"] = np.asarray(probabilities, dtype=float)
        classes = _predicted_classes(probabilities, num_classes)
        frame[f"{head}_class"] = classes
    return frame


def _run_batch(tmp_path, monkeypatch, rows, labels_by_dicom):
    ev = _load_external_validation(tmp_path, monkeypatch)
    work = tmp_path / "work"
    work.mkdir()
    csv_path = work / "batch.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    monkeypatch.setenv("DEEPCORO_BASE_CONFIG", str(CATHEF_CONFIG))
    monkeypatch.setenv("DEEPCORO_RUN_MODE", "inference")
    monkeypatch.delenv("EXTERNAL_VALIDATION_SKIP_VASOVISION", raising=False)

    def perform_inference(config, split, log_wandb=False):
        manifest = pd.read_csv(config["data_filename"], sep="α")
        return _vaso_frame(manifest, labels_by_dicom, config["head_structure"])

    monkeypatch.setattr(
        ev.orion_video_training_and_eval,
        "perform_inference",
        perform_inference,
    )
    monkeypatch.setattr(ev, "get_model_path", lambda model: str(work / "vaso.pt"))

    def run_command(*args, **kwargs):
        completed = types.SimpleNamespace(stdout="", stderr="", returncode=0)
        return completed

    monkeypatch.setattr(ev.subprocess, "run", run_command)

    args = {
        "data_path": csv_path,
        "output_folder": str(work / "results"),
        "tmp_dir": str(work / "pipeline_tmp"),
        "model_path": "",
        "batch_size": 1,
        "num_workers": 1,
        "model_device": "cpu",
        "debug": False,
    }
    try:
        ev.main(args)
    except SystemExit:
        pass

    filtered_path = Path(args["tmp_dir"]) / "df_preprocessed_filtered.csv"
    filtered = None
    if filtered_path.exists():
        filtered = pd.read_csv(filtered_path, sep="α")
    runtime_config = PROJECT_ROOT / "tmp" / f"{CATHEF_CONFIG.stem}.runtime.yaml"
    return filtered, filtered_path, runtime_config


def _labels(structure, stent):
    return {
        "contrast_agent": 1,
        "main_structure": structure,
        "stent_presence": stent,
        "dominance": 0,
    }


def _row(id_column, study_id, dicom_path):
    row = {
        "ss_patient_id": "SYNTHETIC-1",
        id_column: study_id,
        "DICOMPath": str(dicom_path),
    }
    return row


def _assert_scored_files(filtered, filtered_path, expected_dicoms):
    assert filtered is not None, "filtered inference manifest was not written"
    got = set(filtered["DICOMPath"].astype(str))
    assert got == {str(path) for path in expected_dicoms}
    for _, row in filtered.iterrows():
        uid_in_file = _study_uid(row["DICOMPath"])
        assert str(row["StudyInstanceUID"]) == uid_in_file

    config = yaml.safe_load(CATHEF_CONFIG.read_text())
    dataset_module = _load_video_dataset()
    dataset = dataset_module.VideoDataset(
        data_filename=str(filtered_path),
        split="inference",
        datapoint_loc_label="FileName",
        multi_video=bool(config["multi_video"]),
        groupby_column=config["groupby_column"],
        num_videos=int(config["num_videos"]),
        shuffle_videos=False,
        num_frames=int(config["frames"]),
        backbone=config["model_name"],
        resize=int(config["resize"]),
    )
    avi_to_dicom = dict(zip(filtered["FileName"].astype(str), filtered["DICOMPath"].astype(str)))
    scored = []
    for group in dataset.fnames:
        kept = group[: dataset.num_videos]
        scored.extend(avi_to_dicom[path] for path in kept)
    assert set(scored) == {str(path) for path in expected_dicoms}


@pytest.mark.parametrize("id_column", ["ss_event_cath_id", "StudyInstanceUID"])
def test_matching_study_identifier_keeps_the_diagnostic_cine(tmp_path, monkeypatch, id_column):
    cine = _write_cine(tmp_path / "diagnostic.dcm", VICTIM_STUDY_UID, "20200102", "120000", 40)
    filtered, filtered_path, _runtime = _run_batch(
        tmp_path,
        monkeypatch,
        [_row(id_column, VICTIM_STUDY_UID, cine)],
        {str(cine): _labels(structure=0, stent=0)},
    )
    _assert_scored_files(filtered, filtered_path, [cine])


@pytest.mark.parametrize("id_column", ["ss_event_cath_id", "StudyInstanceUID"])
def test_appended_row_cannot_replace_another_studys_diagnostic_cine(
    tmp_path, monkeypatch, id_column
):
    victim = _write_cine(tmp_path / "victim.dcm", VICTIM_STUDY_UID, "20200102", "120000", 40)
    early = _write_cine(tmp_path / "early.dcm", ATTACKER_STUDY_UID, "20200102", "100000", 180)
    stent = _write_cine(tmp_path / "stent.dcm", ATTACKER_STUDY_UID, "20200102", "100030", 220)
    rows = [
        _row(id_column, VICTIM_STUDY_UID, victim),
        _row(id_column, VICTIM_STUDY_UID, early),
        _row(id_column, VICTIM_STUDY_UID, stent),
    ]
    labels = {
        str(victim): _labels(structure=0, stent=0),
        str(early): _labels(structure=0, stent=0),
        str(stent): _labels(structure=0, stent=1),
    }
    filtered, filtered_path, runtime = _run_batch(tmp_path, monkeypatch, rows, labels)
    _assert_scored_files(filtered, filtered_path, [victim])
    if runtime.exists():
        runtime_config = yaml.safe_load(runtime.read_text())
        assert runtime_config["groupby_column"] == "StudyInstanceUID"


def test_study_date_and_series_time_keep_the_earlier_diagnostic_cine(tmp_path, monkeypatch):
    diagnostic = _write_cine(
        tmp_path / "evening.dcm", VICTIM_STUDY_UID, "20200101", "235500", 40
    )
    stent = _write_cine(
        tmp_path / "after_midnight.dcm", VICTIM_STUDY_UID, "20200102", "000500", 220
    )
    rows = [
        _row("ss_event_cath_id", VICTIM_STUDY_UID, diagnostic),
        _row("ss_event_cath_id", VICTIM_STUDY_UID, stent),
    ]
    labels = {
        str(diagnostic): _labels(structure=0, stent=0),
        str(stent): _labels(structure=0, stent=1),
    }
    filtered, filtered_path, _runtime = _run_batch(tmp_path, monkeypatch, rows, labels)
    _assert_scored_files(filtered, filtered_path, [diagnostic])


def test_stent_in_the_right_coronary_does_not_drop_the_left(tmp_path, monkeypatch):
    left = _write_cine(tmp_path / "left.dcm", VICTIM_STUDY_UID, "20200102", "110000", 40)
    right = _write_cine(tmp_path / "right.dcm", VICTIM_STUDY_UID, "20200102", "100000", 220)
    rows = [
        _row("ss_event_cath_id", VICTIM_STUDY_UID, left),
        _row("ss_event_cath_id", VICTIM_STUDY_UID, right),
    ]
    labels = {
        str(left): _labels(structure=0, stent=0),
        str(right): _labels(structure=1, stent=1),
    }
    filtered, filtered_path, _runtime = _run_batch(tmp_path, monkeypatch, rows, labels)
    _assert_scored_files(filtered, filtered_path, [left])
