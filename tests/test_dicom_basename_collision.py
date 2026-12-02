"""Study identity must survive DICOM-to-AVI conversion in external validation.

Two angiograms that share a basename are distinct studies. Conversion into one
temporary directory has to keep each study's pixels, acquisition time, and
vessel score with that study's identifiers, or reject the batch before a model
runs. Returning an existing basename as a successful conversion crosses them.
"""

import importlib.util
import multiprocessing as mp
import os
import subprocess
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STUDY_A = "1.2.840.999999.100"
STUDY_B = "1.2.840.999999.200"
PIXEL_BY_STUDY = {STUDY_A: 0, STUDY_B: 255}
SERIES_BY_STUDY = {STUDY_A: "100000.00", STUDY_B: "200000.00"}
DARK_MAX = 40.0
BRIGHT_MIN = 200.0

_REPO_ARTIFACTS = (
    "df_preprocessed.csv",
    "df_preprocessed_filtered.csv",
    "df_vaso_info.csv",
    "docker_base_config.runtime.yaml",
)


def _write_cine(path: Path, pixel: int, series_time: str, study_uid: str) -> None:
    frames, height, width = 4, 32, 32
    pixels = np.full((frames, height, width), pixel, dtype=np.uint8)
    sop_uid = generate_uid()
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.7.2"
    file_meta.MediaStorageSOPInstanceUID = sop_uid
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = generate_uid()

    dataset = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    dataset.SOPClassUID = file_meta.MediaStorageSOPClassUID
    dataset.SOPInstanceUID = sop_uid
    dataset.StudyInstanceUID = study_uid
    dataset.SeriesInstanceUID = generate_uid()
    dataset.Modality = "XA"
    dataset.PhotometricInterpretation = "MONOCHROME2"
    dataset.SamplesPerPixel = 1
    dataset.Rows = height
    dataset.Columns = width
    dataset.BitsAllocated = 8
    dataset.BitsStored = 8
    dataset.HighBit = 7
    dataset.PixelRepresentation = 0
    dataset.NumberOfFrames = frames
    dataset.StudyDate = "20240101"
    dataset.SeriesTime = series_time
    dataset.PixelData = pixels.tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    dataset.save_as(path, enforce_file_format=True)


def _mean_brightness(path: str) -> float:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise AssertionError(f"could not open video {path}")
    samples = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        samples.append(float(frame.mean()))
    capture.release()
    if not samples:
        raise AssertionError(f"video has no frames: {path}")
    return sum(samples) / len(samples)


def _assert_brightness(path: str, pixel: int) -> None:
    brightness = _mean_brightness(path)
    if pixel == 0:
        assert brightness < DARK_MAX, (path, brightness)
    else:
        assert brightness > BRIGHT_MIN, (path, brightness)


def _score_for_pixel(pixel: int) -> int:
    return 0 if pixel == 0 else 1


def _install_import_stubs() -> types.ModuleType:
    """Import external_validation without the Docker-only Orion package init."""
    if "heartwise_statplots" not in sys.modules:
        package = types.ModuleType("heartwise_statplots")
        metrics = types.ModuleType("heartwise_statplots.metrics")
        metrics.MetricsComputer = type("MetricsComputer", (), {})
        metrics.ClassificationMetrics = type("ClassificationMetrics", (), {})
        sys.modules["heartwise_statplots"] = package
        sys.modules["heartwise_statplots.metrics"] = metrics

    orion = sys.modules.get("orion")
    if orion is None:
        orion = types.ModuleType("orion")
        orion.datasets = types.ModuleType("orion.datasets")
        orion.models = types.ModuleType("orion.models")
        orion.utils = types.ModuleType("orion.utils")
        orion.models.MultiOutputHead = object
        sys.modules["orion"] = orion
        sys.modules["orion.datasets"] = orion.datasets
        sys.modules["orion.models"] = orion.models
        sys.modules["orion.utils"] = orion.utils

    vte = sys.modules.get("orion.utils.video_training_and_eval")
    if vte is None:
        vte = types.ModuleType("orion.utils.video_training_and_eval")
        vte.MultiOutputHead = object
        vte.build_model = lambda *args, **kwargs: None
        vte.load_dataset = lambda *args, **kwargs: None
        vte.perform_inference = lambda *args, **kwargs: None
        sys.modules["orion.utils.video_training_and_eval"] = vte
    return vte


def _files_selected_for_inference(split: str, config: dict) -> list[str]:
    """File list Orion's Video_inference builds before the forward pass.

    HeartWise-AI/Orion 08cbe82695f7c0baff7adc0c3fe6b4da2b43fee3
    `orion/datasets/video_inference.py` joins `root` with `data_filename`,
    reads the alpha-separated table, and appends each existing FileName whose
    Split matches. `format_dataframe_predictions` then stores that path in
    `filename`. The class below is the brightness of those frames.
    """
    root = config.get("root") or "."
    data_path = os.path.join(root, os.fspath(config["data_filename"]))
    table = pd.read_csv(data_path, sep="α", engine="python")
    filename_index = list(table.columns).index(config.get("datapoint_loc_label") or "FileName")
    try:
        split_index = list(table.columns).index("Split")
    except ValueError:
        table["Split"] = split
        split_index = list(table.columns).index("Split")

    selected = []
    for _, row in table.iterrows():
        file_name = os.path.join(root, os.fspath(row.iloc[filename_index]))
        if pd.isna(file_name) or file_name == "":
            continue
        file_mode = str(row.iloc[split_index]).lower()
        if split in ["all", file_mode] and os.path.exists(file_name):
            selected.append(file_name)
    if not selected:
        raise ValueError(f"No files found for split {split}")
    return selected


def _perform_inference(split, config, log_wandb=False, metrics=None, best_metrics=None):
    rows = []
    for file_name in _files_selected_for_inference(split, config):
        brightness = _mean_brightness(file_name)
        pixel = 0 if brightness < DARK_MAX else 255
        rows.append(
            {
                "filename": file_name,
                "contrast_agent_class": 1,
                "main_structure_class": _score_for_pixel(pixel),
                "stent_presence_class": 0,
                "dominance_class": 0,
                "pred_contrast_agent": brightness,
            }
        )
    return pd.DataFrame(rows)


def _load_external_validation():
    vte = _install_import_stubs()
    vte.perform_inference = _perform_inference
    from scripts import external_validation as external_validation

    external_validation.orion_video_training_and_eval.perform_inference = _perform_inference
    return external_validation


def _paired_studies(root: Path) -> tuple[Path, Path, Path]:
    dark = root / "study_a" / "IM0001.dcm"
    bright = root / "study_b" / "IM0001.dcm"
    _write_cine(dark, PIXEL_BY_STUDY[STUDY_A], SERIES_BY_STUDY[STUDY_A], STUDY_A)
    _write_cine(bright, PIXEL_BY_STUDY[STUDY_B], SERIES_BY_STUDY[STUDY_B], STUDY_B)
    manifest = root / "input.csv"
    pd.DataFrame(
        {
            "DICOMPath": [str(dark), str(bright)],
            "StudyInstanceUID": [STUDY_A, STUDY_B],
        }
    ).to_csv(manifest, index=False)
    return dark, bright, manifest


def _assert_manifest_identity(frame: pd.DataFrame) -> None:
    assert {"StudyInstanceUID", "FileName"}.issubset(frame.columns)
    seen = set()
    for _, row in frame.iterrows():
        study_uid = row["StudyInstanceUID"]
        if study_uid not in PIXEL_BY_STUDY or pd.isna(row["FileName"]):
            continue
        seen.add(study_uid)
        _assert_brightness(row["FileName"], PIXEL_BY_STUDY[study_uid])
        if "DICOMPath" in frame.columns:
            assert Path(row["DICOMPath"]).parent.name == (
                "study_a" if study_uid == STUDY_A else "study_b"
            )
        if "SeriesTimes" in frame.columns and pd.notna(row["SeriesTimes"]):
            assert float(row["SeriesTimes"]) == float(SERIES_BY_STUDY[study_uid])
        if "main_structure" in frame.columns and pd.notna(row["main_structure"]):
            assert int(row["main_structure"]) == _score_for_pixel(PIXEL_BY_STUDY[study_uid])
    return seen


def _alpha_frames(paths: list[Path]) -> list[pd.DataFrame]:
    frames = []
    for path in paths:
        if path.is_file():
            frames.append(pd.read_csv(path, sep="α", engine="python"))
    return frames


@pytest.fixture(autouse=True)
def _remove_validation_artifacts():
    yield
    _cleanup_repo_artifacts()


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


def test_second_study_does_not_reuse_the_first_studys_video(tmp_path: Path) -> None:
    dark, bright, _manifest = _paired_studies(tmp_path)
    output = tmp_path / "videos"
    output.mkdir()

    from utils.dicoms import process_dicom_video

    first = process_dicom_video(str(dark), str(output))
    second = process_dicom_video(str(bright), str(output))

    returned = ((dark, PIXEL_BY_STUDY[STUDY_A], first), (bright, PIXEL_BY_STUDY[STUDY_B], second))
    for _source, pixel, (avi_path, _series_time, kind) in returned:
        if kind == "video":
            assert avi_path
            _assert_brightness(avi_path, pixel)

    successful = [item for item in returned if item[2][2] == "video"]
    if len(successful) == 2:
        assert successful[0][2][0] != successful[1][2][0]
        _assert_brightness(successful[0][2][0], successful[0][1])
        _assert_brightness(successful[1][2][0], successful[1][1])


def test_existing_foreign_video_is_not_a_successful_conversion(tmp_path: Path) -> None:
    dark = tmp_path / "study_a" / "IM0001.dcm"
    _write_cine(dark, 0, SERIES_BY_STUDY[STUDY_A], STUDY_A)
    output = tmp_path / "videos"
    output.mkdir()
    foreign = output / "IM0001.avi"
    writer = cv2.VideoWriter(
        str(foreign),
        cv2.VideoWriter_fourcc("M", "J", "P", "G"),
        30.0,
        (32, 32),
    )
    white = np.full((32, 32, 3), 255, dtype=np.uint8)
    for _frame in range(4):
        writer.write(white)
    writer.release()

    from utils.dicoms import process_dicom_video

    avi_path, _series_time, kind = process_dicom_video(str(dark), str(output))
    if kind == "video":
        _assert_brightness(avi_path, 0)


def test_same_source_converted_twice_keeps_that_sources_pixels(tmp_path: Path) -> None:
    dark = tmp_path / "study_a" / "IM0001.dcm"
    _write_cine(dark, 0, SERIES_BY_STUDY[STUDY_A], STUDY_A)
    output = tmp_path / "videos"
    output.mkdir()

    from utils.dicoms import process_dicom_video

    first = process_dicom_video(str(dark), str(output))
    second = process_dicom_video(str(dark), str(output))
    for avi_path, _series_time, kind in (first, second):
        assert kind == "video"
        _assert_brightness(avi_path, 0)


def test_parallel_workers_do_not_publish_one_video_for_both_studies(tmp_path: Path) -> None:
    dark, bright, _manifest = _paired_studies(tmp_path)
    output = tmp_path / "videos"
    output.mkdir()
    external_validation = _load_external_validation()
    jobs = [(str(dark), str(output)), (str(bright), str(output))]

    context = mp.get_context("fork")
    with context.Pool(processes=2) as pool:
        results = list(pool.imap(external_validation.process_single_dicom, jobs))

    pixels = {str(dark): 0, str(bright): 255}
    successful_paths = []
    for dicom_path, avi_path, _series_time, success, reason in results:
        if not success:
            assert reason != "video"
            continue
        assert reason == "video"
        _assert_brightness(avi_path, pixels[dicom_path])
        successful_paths.append(avi_path)

    if len(successful_paths) == 2:
        assert successful_paths[0] != successful_paths[1]
        for dicom_path, avi_path, _series_time, success, _reason in results:
            if success:
                _assert_brightness(avi_path, pixels[dicom_path])


def _load_video_dataset():
    spec = importlib.util.spec_from_file_location(
        "dicom_collision_video_dataset",
        PROJECT_ROOT / "dataloaders" / "video_dataset.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("skip_vasovision", [False, True])
def test_external_validation_does_not_score_one_study_as_the_other(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    skip_vasovision: bool,
) -> None:
    _dark, _bright, manifest = _paired_studies(tmp_path)
    if skip_vasovision:
        monkeypatch.setenv("EXTERNAL_VALIDATION_SKIP_VASOVISION", "true")
    else:
        monkeypatch.delenv("EXTERNAL_VALIDATION_SKIP_VASOVISION", raising=False)
    monkeypatch.setenv("DEEPCORO_RUN_MODE", "inference")

    external_validation = _load_external_validation()
    calls = []

    def fake_run(*args, **kwargs):
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, stdout="ok", stderr="")

    monkeypatch.setattr(external_validation.subprocess, "run", fake_run)
    monkeypatch.setattr(
        external_validation,
        "get_model_path",
        lambda model: str(tmp_path / "vaso.pt"),
    )

    work = tmp_path / "work"
    results = tmp_path / "results"
    exit_code = None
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
        exit_code = exc.code
    finally:
        workspace_tmp = PROJECT_ROOT / "tmp"
        mirrored = list(workspace_tmp.glob("*.csv")) if workspace_tmp.exists() else []
        artifact_paths = [
            work / "df_preprocessed.csv",
            work / "df_preprocessed_filtered.csv",
            work / "df_vaso_info.csv",
            *results.rglob("*.csv"),
            *mirrored,
        ]
        frames = _alpha_frames(artifact_paths)
        try:
            seen = set()
            for frame in frames:
                if {"StudyInstanceUID", "FileName"}.issubset(frame.columns):
                    seen |= _assert_manifest_identity(frame)
            if exit_code in (None, 0):
                assert calls, "coronary model started without a manifest"
                assert seen == set(PIXEL_BY_STUDY)
                filtered = work / "df_preprocessed_filtered.csv"
                assert filtered.is_file()
                dataset = _load_video_dataset().VideoDataset(
                    data_filename=str(filtered),
                    split="inference",
                    datapoint_loc_label="FileName",
                    multi_video=True,
                    groupby_column="StudyInstanceUID",
                    num_videos=4,
                    shuffle_videos=False,
                    num_frames=4,
                    normalize=False,
                    debug_mode=False,
                )
                grouped = pd.read_csv(filtered, sep="α", engine="python")
                order = list(grouped.groupby("StudyInstanceUID", sort=True).groups)
                assert len(dataset.fnames) == len(order)
                for study_uid, file_names in zip(order, dataset.fnames, strict=True):
                    assert file_names
                    for file_name in file_names:
                        _assert_brightness(file_name, PIXEL_BY_STUDY[study_uid])
            else:
                assert exit_code not in (None, 0)
                assert not calls
        finally:
            _cleanup_repo_artifacts()
