"""MONOCHROME1 angiograms must be stored in display polarity before scoring.

DICOM MONOCHROME1 means the lowest stored sample is white. MONOCHROME2 means
the lowest stored sample is black. External validation converts every DICOM
path in the input sheet and hands those AVIs to vessel classification and
DeepCORO. These tests fail while both tags are written with the stored samples.
"""

import os
import subprocess
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STUDY_MONOCHROME1 = "1.2.840.999999.301"
STUDY_MONOCHROME2 = "1.2.840.999999.302"
PHOTOMETRIC_BY_STUDY = {
    STUDY_MONOCHROME1: "MONOCHROME1",
    STUDY_MONOCHROME2: "MONOCHROME2",
}
SERIES_BY_STUDY = {
    STUDY_MONOCHROME1: "100000.00",
    STUDY_MONOCHROME2: "200000.00",
}
DARK_MAX = 40.0
BRIGHT_MIN = 200.0
FRAME_COUNT = 4
FRAME_SIZE = 64

_REPO_ARTIFACTS = (
    "df_preprocessed.csv",
    "df_preprocessed_filtered.csv",
    "df_vaso_info.csv",
    "docker_base_config.runtime.yaml",
)


def _write_split_cine(path: Path, photometric: str, study_uid: str, series_time: str) -> None:
    """Left half stored as 0, right half stored as 255, for every frame."""
    pixels = np.zeros((FRAME_COUNT, FRAME_SIZE, FRAME_SIZE), dtype=np.uint8)
    pixels[:, :, FRAME_SIZE // 2 :] = 255
    sop_uid = generate_uid()
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.12.1"
    file_meta.MediaStorageSOPInstanceUID = sop_uid
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = generate_uid()

    dataset = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    dataset.SOPClassUID = file_meta.MediaStorageSOPClassUID
    dataset.SOPInstanceUID = sop_uid
    dataset.StudyInstanceUID = study_uid
    dataset.SeriesInstanceUID = generate_uid()
    dataset.Modality = "XA"
    dataset.PhotometricInterpretation = photometric
    dataset.SamplesPerPixel = 1
    dataset.Rows = FRAME_SIZE
    dataset.Columns = FRAME_SIZE
    dataset.BitsAllocated = 8
    dataset.BitsStored = 8
    dataset.HighBit = 7
    dataset.PixelRepresentation = 0
    dataset.NumberOfFrames = FRAME_COUNT
    dataset.StudyDate = "20240101"
    dataset.SeriesTime = series_time
    dataset.PixelData = pixels.tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    dataset.save_as(path, enforce_file_format=True)


def _half_means(path: str) -> list[tuple[float, float]]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise AssertionError(f"could not open video {path}")
    halves = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        mid = frame.shape[1] // 2
        halves.append((float(frame[:, :mid].mean()), float(frame[:, mid:].mean())))
    capture.release()
    if not halves:
        raise AssertionError(f"video has no frames: {path}")
    return halves


def _assert_display_polarity(path: str, photometric: str) -> None:
    """Stored 0 is white for MONOCHROME1 and black for MONOCHROME2."""
    for left, right in _half_means(path):
        if photometric == "MONOCHROME1":
            assert left > BRIGHT_MIN, (path, photometric, left, right)
            assert right < DARK_MAX, (path, photometric, left, right)
        else:
            assert left < DARK_MAX, (path, photometric, left, right)
            assert right > BRIGHT_MIN, (path, photometric, left, right)


def _stub_torch_if_missing() -> None:
    try:
        import torch  # noqa: F401

        return
    except ImportError:
        pass

    class _Module:
        def __init__(self, *args, **kwargs):
            pass

    nn = types.ModuleType("torch.nn")
    nn.Module = _Module
    nn.Conv3d = lambda *args, **kwargs: _Module()
    nn.Linear = lambda *args, **kwargs: _Module()
    nn.Dropout = lambda *args, **kwargs: _Module()
    nn.Sequential = lambda *args, **kwargs: _Module()

    class _ModuleDict(dict):
        def __init__(self, mapping=None, **kwargs):
            super().__init__(mapping or {})

    nn.ModuleDict = _ModuleDict
    functional = types.ModuleType("torch.nn.functional")
    functional.relu = lambda value: value
    nn.functional = functional
    modules = types.ModuleType("torch.nn.modules")
    modules.utils = types.ModuleType("torch.nn.modules.utils")
    torch = types.ModuleType("torch")
    torch.nn = nn
    torch.Tensor = object
    torch.load = lambda *args, **kwargs: {}
    backends = types.ModuleType("torch.backends")
    cuda_backend = types.ModuleType("torch.backends.cuda")
    cuda_backend.is_built = lambda: False
    backends.cuda = cuda_backend
    torch.backends = backends
    cuda = types.ModuleType("torch.cuda")
    cuda.is_available = lambda: False
    torch.cuda = cuda
    sys.modules["torch"] = torch
    sys.modules["torch.nn"] = nn
    sys.modules["torch.nn.functional"] = functional
    sys.modules["torch.nn.modules"] = modules
    sys.modules["torch.nn.modules.utils"] = modules.utils
    sys.modules["torch.backends"] = backends
    sys.modules["torch.backends.cuda"] = cuda_backend
    sys.modules["torch.cuda"] = cuda


def _install_import_stubs() -> None:
    _stub_torch_if_missing()
    if "heartwise_statplots" not in sys.modules:
        package = types.ModuleType("heartwise_statplots")
        metrics = types.ModuleType("heartwise_statplots.metrics")
        metrics.MetricsComputer = type("MetricsComputer", (), {})
        metrics.ClassificationMetrics = type("ClassificationMetrics", (), {})
        sys.modules["heartwise_statplots"] = package
        sys.modules["heartwise_statplots.metrics"] = metrics

    orion = sys.modules.get("orion")
    if orion is None or not hasattr(orion, "datasets"):
        orion = types.ModuleType("orion")
        orion.datasets = types.ModuleType("orion.datasets")
        orion.models = types.ModuleType("orion.models")
        orion.utils = types.ModuleType("orion.utils")
        orion.models.MultiOutputHead = object
        sys.modules["orion"] = orion
        sys.modules["orion.datasets"] = orion.datasets
        sys.modules["orion.models"] = orion.models
        sys.modules["orion.utils"] = orion.utils

    if "orion.utils.video_training_and_eval" not in sys.modules:
        training = types.ModuleType("orion.utils.video_training_and_eval")
        training.MultiOutputHead = object
        training.build_model = lambda *args, **kwargs: None
        training.load_dataset = lambda *args, **kwargs: None
        training.perform_inference = lambda *args, **kwargs: None
        training.os = os
        sys.modules["orion.utils.video_training_and_eval"] = training


def _load_external_validation():
    _install_import_stubs()
    from scripts import external_validation as external_validation

    return external_validation


def _cleanup_repo_artifacts() -> None:
    workspace_tmp = PROJECT_ROOT / "tmp"
    for name in _REPO_ARTIFACTS:
        artifact = workspace_tmp / name
        if artifact.exists():
            artifact.unlink()
    if workspace_tmp.is_dir() and not any(workspace_tmp.iterdir()):
        workspace_tmp.rmdir()
    log_path = PROJECT_ROOT / "app.log"
    if log_path.exists():
        log_path.unlink()


@pytest.fixture(autouse=True)
def _remove_validation_artifacts():
    yield
    _cleanup_repo_artifacts()


@pytest.mark.parametrize("photometric", ["MONOCHROME1", "MONOCHROME2"])
def test_process_dicom_video_writes_display_polarity(tmp_path: Path, photometric: str) -> None:
    source = tmp_path / "study" / "IM0001.dcm"
    _write_split_cine(source, photometric, STUDY_MONOCHROME1, SERIES_BY_STUDY[STUDY_MONOCHROME1])
    output = tmp_path / "videos"
    output.mkdir()

    from utils.dicoms import process_dicom_video

    avi_path, _series_time, kind = process_dicom_video(str(source), str(output))
    assert kind == "video"
    assert avi_path
    _assert_display_polarity(avi_path, photometric)


@pytest.mark.parametrize("photometric", ["MONOCHROME1", "MONOCHROME2"])
def test_process_single_dicom_writes_display_polarity(tmp_path: Path, photometric: str) -> None:
    source = tmp_path / "study" / "IM0001.dcm"
    _write_split_cine(source, photometric, STUDY_MONOCHROME1, SERIES_BY_STUDY[STUDY_MONOCHROME1])
    output = tmp_path / "videos"
    output.mkdir()
    external_validation = _load_external_validation()

    dicom_path, avi_path, _series_time, success, reason = (
        external_validation.process_single_dicom((str(source), str(output)))
    )
    assert dicom_path == str(source)
    assert success
    assert reason == "video"
    _assert_display_polarity(avi_path, photometric)


def test_external_validation_scores_display_polarity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mono1 = tmp_path / "mono1" / "IM0001.dcm"
    mono2 = tmp_path / "mono2" / "IM0001.dcm"
    _write_split_cine(mono1, "MONOCHROME1", STUDY_MONOCHROME1, SERIES_BY_STUDY[STUDY_MONOCHROME1])
    _write_split_cine(mono2, "MONOCHROME2", STUDY_MONOCHROME2, SERIES_BY_STUDY[STUDY_MONOCHROME2])
    manifest = tmp_path / "input.csv"
    pd.DataFrame(
        {
            "DICOMPath": [str(mono1), str(mono2)],
            "StudyInstanceUID": [STUDY_MONOCHROME1, STUDY_MONOCHROME2],
        }
    ).to_csv(manifest, index=False)

    monkeypatch.delenv("EXTERNAL_VALIDATION_SKIP_VASOVISION", raising=False)
    monkeypatch.setenv("DEEPCORO_RUN_MODE", "inference")
    try:
        import multiprocessing as mp

        mp.set_start_method("fork")
    except RuntimeError:
        pass

    external_validation = _load_external_validation()
    scored_files: list[str] = []
    commands: list[str] = []

    def perform_inference(config, split="inference", log_wandb=False):
        table = pd.read_csv(config["data_filename"], sep="α", engine="python")
        root = config.get("root") or "."
        rows = []
        for _, row in table.iterrows():
            label = config.get("datapoint_loc_label") or "FileName"
            file_name = os.path.join(root, os.fspath(row[label]))
            scored_files.append(file_name)
            rows.append(
                {
                    "filename": file_name,
                    "contrast_agent_class": 1,
                    "main_structure_class": 0,
                    "stent_presence_class": 0,
                    "dominance_class": 0,
                }
            )
        return pd.DataFrame(rows)

    def fake_run(command, *args, **kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")

    external_validation.orion_video_training_and_eval.perform_inference = perform_inference
    monkeypatch.setattr(external_validation.subprocess, "run", fake_run)
    monkeypatch.setattr(
        external_validation,
        "get_model_path",
        lambda model: str(tmp_path / "vaso.pt"),
    )

    work = tmp_path / "work"
    results = tmp_path / "results"
    try:
        external_validation.main(
            {
                "data_path": manifest,
                "output_folder": str(results),
                "tmp_dir": str(work),
                "model_path": "",
                "batch_size": 2,
                "num_workers": 1,
                "model_device": "cpu",
                "debug": False,
            }
        )
    except SystemExit as exc:
        log_path = PROJECT_ROOT / "app.log"
        detail = log_path.read_text(errors="replace")[-4000:] if log_path.exists() else ""
        raise AssertionError(f"external validation exited {exc.code}\n{detail}") from exc

    assert scored_files, "vessel classification did not open a converted video"
    assert commands, "DeepCORO was not started"
    filtered = work / "df_preprocessed_filtered.csv"
    assert filtered.is_file()
    runtime_path = PROJECT_ROOT / "tmp" / "docker_base_config.runtime.yaml"
    runtime_config = yaml.safe_load(runtime_path.read_text())
    assert runtime_config["data_filename"] == "tmp/df_preprocessed_filtered.csv"
    assert runtime_config["datapoint_loc_label"] == "FileName"

    scored = pd.read_csv(filtered, sep="α", engine="python")
    seen = set()
    for _, row in scored.iterrows():
        study_uid = row["StudyInstanceUID"]
        photometric = PHOTOMETRIC_BY_STUDY[study_uid]
        seen.add(study_uid)
        _assert_display_polarity(row["FileName"], photometric)
    assert seen == set(PHOTOMETRIC_BY_STUDY)

    preprocessed = pd.read_csv(work / "df_preprocessed.csv", sep="α", engine="python")
    by_dicom = dict(zip(preprocessed["DICOMPath"], preprocessed["FileName"], strict=True))
    for opened in scored_files:
        matched = [by_dicom[str(mono1)], by_dicom[str(mono2)]]
        assert opened in matched
        study_uid = STUDY_MONOCHROME1 if opened == by_dicom[str(mono1)] else STUDY_MONOCHROME2
        _assert_display_polarity(opened, PHOTOMETRIC_BY_STUDY[study_uid])
