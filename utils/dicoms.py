import os
import cv2
import hashlib
import pydicom
import tempfile
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Tuple

from pydicom.valuerep import DA, TM

from utils.external_validation_constants import DICOM_TAGS


def _tag_text(ds: pydicom.Dataset, tag: Tuple[int, int]) -> str:
    element = ds.get(tag)
    if element is None or element.value is None:
        return ""
    return str(element.value).strip()


def read_series_identity(ds: pydicom.Dataset) -> Tuple[str, str]:
    """
    Returns (StudyInstanceUID, acquisition datetime as ISO string) of a DICOM series.
    The datetime is SeriesDate + SeriesTime; without SeriesDate it falls back to
    StudyDate and rolls over to the next day when the series starts before StudyTime.
    Raises ValueError when the study UID, a date or the series time is missing.
    """
    study_uid = _tag_text(ds, DICOM_TAGS['study_instance_uid'])
    if not study_uid:
        raise ValueError("missing StudyInstanceUID")

    series_time_text = _tag_text(ds, DICOM_TAGS['series_times'])
    if not series_time_text:
        raise ValueError("missing SeriesTime")
    series_time = TM(series_time_text)

    series_date_text = _tag_text(ds, DICOM_TAGS['series_date'])
    if series_date_text:
        acquired = datetime.combine(DA(series_date_text), series_time)
    else:
        study_date_text = _tag_text(ds, DICOM_TAGS['study_date'])
        if not study_date_text:
            raise ValueError("missing SeriesDate and StudyDate")
        acquired = datetime.combine(DA(study_date_text), series_time)
        study_time_text = _tag_text(ds, DICOM_TAGS['study_time'])
        if study_time_text and series_time < TM(study_time_text):
            acquired += timedelta(days=1)

    return study_uid, acquired.isoformat(timespec='microseconds')


def dicom_source_key(input_path: str) -> str:
    return str(Path(input_path).resolve())


def dicom_output_path(input_path: str, output_path: str) -> str:
    """
    AVI path for a DICOM, unique per source file so that DICOMs sharing a
    basename in different folders never share an output video.
    """
    digest: str = hashlib.sha256(dicom_source_key(input_path).encode("utf-8")).hexdigest()
    return str(Path(output_path) / f"{Path(input_path).stem}_{digest[:32]}.avi")


def invert_monochrome1(video: np.ndarray, ds: pydicom.Dataset) -> np.ndarray:
    """
    MONOCHROME1 stores its minimum as white; map it onto the MONOCHROME2
    polarity the writer assumes, over the full stored range so every frame
    shares one mapping.
    """
    bits_stored: int = int(ds.BitsStored)
    if int(ds.PixelRepresentation) == 1:
        low: int = -(1 << (bits_stored - 1))
        high: int = (1 << (bits_stored - 1)) - 1
    else:
        low, high = 0, (1 << bits_stored) - 1
    return ((low + high) - np.clip(video, low, high)).astype(video.dtype)


def process_dicom_video(
    input_path: str,
    output_path: str
) -> Tuple[Optional[str], Optional[Tuple[str, str]], str]:
    """
    Converts a DICOM video to an AVI in the output_path directory and reads its study identity
    from the same dataset.

    Returns:
        (avi_path, (study_uid, series_datetime), kind) with kind one of "video", "image", "error".
        "image" when the DICOM is single-frame (2D array); "error" on other failure.
    """
    ds: pydicom.Dataset = pydicom.dcmread(input_path)

    try:
        identity = read_series_identity(ds)
    except Exception as e:
        print(f"Warning: Could not extract study identity from {input_path}: {e}")
        return None, None, "error"

    output_path_str: str = dicom_output_path(input_path, output_path)

    video: np.ndarray = ds.pixel_array

    if len(video.shape) != 3:
        print(f"Error: Extracted video's shape is not 3D: {video.shape} -  {input_path}")
        return None, identity, "image"

    frame_height: int = ds[DICOM_TAGS['frame_height']].value
    frame_width: int = ds[DICOM_TAGS['frame_width']].value

    if frame_height != video.shape[1]:
        print(f"Error: Dicom video height {frame_height} does not match extracted video's shape: {video.shape[1]} -  {input_path}")
        return None, identity, "error"

    if frame_width != video.shape[2]:
        print(f"Error: Dicom video width {frame_width} does not match extracted video's shape: {video.shape[2]} -  {input_path}")
        return None, identity, "error"

    fps: float = 30.0
    if DICOM_TAGS['frame_rate'] in ds:
        fps = float(ds[DICOM_TAGS['frame_rate']].value)

    try:
        photometrics: str = ds.PhotometricInterpretation
        if photometrics not in ['MONOCHROME1', 'MONOCHROME2', 'RGB']:
            print(f"Error: Unsupported Photometric Interpretation: {photometrics} - with shape {video.shape}")
            return None, identity, "error"
    except Exception:
        print(f"Error in reading {input_path}")
        return None, identity, "error"

    if photometrics == 'MONOCHROME1':
        video = invert_monochrome1(video, ds)

    # A file already at output_path_str may not come from this source, so it is
    # never reused: write privately, then rename over it.
    fd, partial_path = tempfile.mkstemp(suffix='.avi', prefix='.partial_', dir=output_path)
    os.close(fd)
    try:
        fourcc: int = cv2.VideoWriter_fourcc("M", "J", "P", "G")
        out: cv2.VideoWriter = cv2.VideoWriter(partial_path, fourcc, fps, (frame_width, frame_height))
        if not out.isOpened():
            print(f"Error: Could not open video writer for {input_path}")
            return None, identity, "error"

        conversion_fn: int = cv2.COLOR_GRAY2BGR if photometrics in ('MONOCHROME1', 'MONOCHROME2') else cv2.COLOR_RGB2BGR
        for frame in video:
            frame_bgr: np.ndarray = cv2.cvtColor(frame, conversion_fn)
            out.write(frame_bgr)

        out.release()
        os.replace(partial_path, output_path_str)
    finally:
        if os.path.exists(partial_path):
            os.remove(partial_path)
    return output_path_str, identity, "video"
