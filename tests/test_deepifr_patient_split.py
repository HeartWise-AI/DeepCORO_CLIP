"""Patient-level split for the DeepIFR dataset the ischemia runs train on.

`scripts/prepare_deepifr_dataset.py` documents a patient-level split, then
shuffles `StudyInstanceUID` and writes `deepifr_training_100studies.csv`.
`autoresearch/baseline_ifr.yaml` trains on that CSV. `VideoDataset` keeps a
row when its `Split` matches the loader and groups by study, and validation
AUROC is computed on those rows with no later patient filter.

These tests fail while two catheterizations from one patient can land in
different splits.
"""

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from dataloaders.video_dataset import VideoDataset
from utils.enums import RunMode

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "prepare_deepifr_dataset.py"
PATIENT_COLUMN = "patient_id_anon"
# More than TRAIN_LIMIT studies so both the initial shuffle and the train cap run.
N_PATIENTS = 150


def _load_prepare_script():
    spec = importlib.util.spec_from_file_location("prepare_deepifr_dataset", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_cohort(directory: str) -> tuple[pd.DataFrame, str, str]:
    """Two studies per patient, each with a valid iFR, plus a view table."""
    rows = []
    view_rows = []
    for patient_index in range(N_PATIENTS):
        patient_id = f"patient-{patient_index:04d}"
        for study_index in range(2):
            study_uid = f"1.2.840.synthetic.{patient_index}.{study_index}"
            filename = os.path.join(directory, f"{patient_index}_{study_index}.mp4")
            Path(filename).touch()
            # 0.80 is abnormal at the script's 0.89 cut; 0.95 is normal.
            ifr = 0.80 if study_index == 0 else 0.95
            rows.append(
                {
                    "FileName": filename,
                    PATIENT_COLUMN: patient_id,
                    "StudyInstanceUID": study_uid,
                    "prox_lad_IFRHYPER": ifr,
                }
            )
            view_rows.append({"FileName": filename, "view_class": "LAO"})

    source = pd.DataFrame(rows)
    source_csv = os.path.join(directory, "source.csv")
    view_parquet = os.path.join(directory, "views.parquet")
    source.to_csv(source_csv, sep="α", index=False)
    pd.DataFrame(view_rows).to_parquet(view_parquet, index=False)
    return source, source_csv, view_parquet


def _patients_in_loader(dataset: VideoDataset, filename_to_patient: dict[str, str]) -> set[str]:
    patients = set()
    for group in dataset.fnames:
        for filename in group:
            patients.add(filename_to_patient[filename])
    return patients


class TestDeepIFRPatientSplit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.source, source_csv, view_parquet = _write_cohort(cls.temp_dir.name)
        cls.output_csv = os.path.join(cls.temp_dir.name, "deepifr_training_100studies.csv")
        module = _load_prepare_script()
        module.SOURCE_CSV = source_csv
        module.VIEW_PARQUET = view_parquet
        module.OUTPUT_CSV = cls.output_csv
        module.main()
        cls.prepared = pd.read_csv(cls.output_csv, sep="α", engine="python")
        patient_by_study = cls.source.groupby("StudyInstanceUID")[PATIENT_COLUMN].first()
        cls.prepared = cls.prepared.copy()
        cls.prepared["patient_id_anon"] = cls.prepared["StudyInstanceUID"].map(patient_by_study)

    @classmethod
    def tearDownClass(cls):
        cls.temp_dir.cleanup()

    def test_studies_from_one_patient_stay_in_one_split(self):
        prepared = self.prepared
        self.assertEqual(
            set(prepared["StudyInstanceUID"]),
            set(self.source["StudyInstanceUID"]),
        )
        splits_per_patient = prepared.groupby("patient_id_anon")["Split"].nunique()
        leaked = splits_per_patient[splits_per_patient > 1]
        self.assertTrue(
            leaked.empty,
            f"{len(leaked)} patients have studies in more than one split, "
            f"for example {leaked.head(5).to_dict()}",
        )

    def test_train_and_held_out_loaders_do_not_share_a_patient(self):
        filename_to_patient = dict(
            zip(self.source["FileName"], self.source[PATIENT_COLUMN], strict=True)
        )
        common = {
            "data_filename": self.output_csv,
            "target_label": ["prox_lad_IFRHYPER_binary"],
            "datapoint_loc_label": "FileName",
            "backbone": "default",
            "mean": [0.0, 0.0, 0.0],
            "std": [1.0, 1.0, 1.0],
            "multi_video": True,
            "groupby_column": "StudyInstanceUID",
            "num_videos": 10,
            "shuffle_videos": False,
            "rand_augment": False,
            "random_stride": False,
        }
        train_patients = _patients_in_loader(
            VideoDataset(split=RunMode.TRAIN, **common),
            filename_to_patient,
        )
        val_patients = _patients_in_loader(
            VideoDataset(split=RunMode.VALIDATE, **common),
            filename_to_patient,
        )
        test_patients = _patients_in_loader(
            VideoDataset(split=RunMode.TEST, **common),
            filename_to_patient,
        )
        shared = train_patients & (val_patients | test_patients)
        self.assertTrue(
            not shared,
            f"{len(shared)} patients are in training and in validation or test",
        )
        self.assertTrue(train_patients)
        self.assertTrue(val_patients | test_patients)
