"""Security spec for the coronary anonymization linkage file.

The anonymizer may keep a private map for the operator. A copy of the
reports directory, and any other account on the machine, must not be able
to turn a released token back into a patient, physician, hospital, or DICOM
identifier. These tests fail while that map is stored in plaintext with
ordinary permissions.
"""

import binascii
import builtins
import json
import logging
import os
import stat
import subprocess
import tempfile
import unittest
from base64 import b64decode
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

import pandas as pd

from utils.anonyme_dataset_coro import anonymize_with_tracking, main

# Synthetic stand-ins only. They are long enough that a random token or
# timestamp will not contain them.
_IDENTIFIERS = (
    "MRN-SYNTH-1001",
    "MRN-SYNTH-1002",
    "PID-SYNTH-2002",
    "PID-SYNTH-2003",
    "IDP-SYNTH-3003",
    "IDP-SYNTH-3004",
    "SYNTHETIC_PATIENT_ALPHA",
    "SYNTHETIC_PATIENT_BETA",
    "1981-04-17",
    "1976-11-02",
    "DR_SYNTHETIC_READER",
    "DR_SYNTHETIC_OPERATOR",
    "SYNTHETIC_GENERAL_HOSPITAL",
    "SYNTHETIC_REGIONAL_HOSPITAL",
    "SYNTHETIC_COMMUNITY_HOSPITAL",
    "SYNTHETIC_DAY_HOSPITAL",
    "1 Synthetic Way",
    "SYNTH_STATION_A",
    "SN-10001",
    "SALLE-A",
    "J100001",
    "STUDY42",
    "SYNTHETIC_OPERATOR",
    "synthetic_a.dcm",
    "synthetic_b.dcm",
    "1.2.840.999999.100",
    "1.2.840.999999.200",
    "/synthetic/path/synthetic_a.dcm",
    "/synthetic/path/synthetic_b.dcm",
)

_RELEASE_DIR_NAME = "reports"


def _row(
    file_name: str,
    study_uid: str,
    mrn: str,
    patient_id: str,
    id_patient: str,
    patient_name: str,
    birth_date: str,
    hospital: str,
    site: str,
) -> dict[str, object]:
    return {
        "FileName": file_name,
        "StudyInstanceUID": study_uid,
        "SeriesInstanceUID": f"{study_uid}.1",
        "SOPInstanceUID": f"{study_uid}.1.1",
        "CathReport_MRN": mrn,
        "Patient_ID": patient_id,
        "IDPATIENT": id_patient,
        "PatientName": patient_name,
        "PatientBirthDate": birth_date,
        "PatientBirthTime": "101500",
        "InstitutionName": hospital,
        "InstitutionAddress": "1 Synthetic Way",
        "StationName": "SYNTH_STATION_A",
        "DeviceSerialNumber": "SN-10001",
        "HOSPITAL": site,
        "SALLE": "SALLE-A",
        "NSEJOUR": "J100001",
        "DICOMPath": f"/synthetic/path/{file_name}",
        "StudyID": "STUDY42",
        "NameOfPhysiciansReadingStudy": "DR_SYNTHETIC_READER",
        "PerformingPhysicianName": "DR_SYNTHETIC_OPERATOR",
        "OperatorsName": "SYNTHETIC_OPERATOR",
        "stenosis_percent": 70,
    }


def _cohort() -> pd.DataFrame:
    return pd.DataFrame(
        [
            _row(
                "synthetic_a.dcm",
                "1.2.840.999999.100",
                "MRN-SYNTH-1001",
                "PID-SYNTH-2002",
                "IDP-SYNTH-3003",
                "SYNTHETIC_PATIENT_ALPHA",
                "1981-04-17",
                "SYNTHETIC_GENERAL_HOSPITAL",
                "SYNTHETIC_COMMUNITY_HOSPITAL",
            ),
            _row(
                "synthetic_b.dcm",
                "1.2.840.999999.200",
                "MRN-SYNTH-1002",
                "PID-SYNTH-2003",
                "IDP-SYNTH-3004",
                "SYNTHETIC_PATIENT_BETA",
                "1976-11-02",
                "SYNTHETIC_REGIONAL_HOSPITAL",
                "SYNTHETIC_DAY_HOSPITAL",
            ),
        ]
    )


def _prepare_inputs(root: Path) -> None:
    """Lay down owner-only source files in a directory other accounts can traverse.

    The source mode is 0600 so a later read by another account cannot succeed
    just because the operator's own CSV was left world-readable.
    """
    previous = os.umask(0o077)
    try:
        reports = root / _RELEASE_DIR_NAME
        reports.mkdir(parents=True, exist_ok=True)
        _cohort().to_csv(reports / "processed_dataset.csv", index=False)
        pd.DataFrame(
            {
                "video_name": ["['synthetic_a.dcm']", "['synthetic_b.dcm']"],
                "stenosis_pred": [70, 40],
            }
        ).to_csv(root / "post_pci_inference_2017-2024.csv", index=False)
    finally:
        os.umask(previous)
    os.chmod(root, 0o755)
    os.chmod(root / _RELEASE_DIR_NAME, 0o755)
    for path in root.rglob("*"):
        if path.is_file():
            os.chmod(path, 0o600)


def _existing_files(root: Path) -> set[Path]:
    return {path.resolve() for path in root.rglob("*") if path.is_file()}


def _strings_from_json(blob: bytes) -> list[str]:
    try:
        parsed = json.loads(blob.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return []
    found: list[str] = []

    def walk(value: object) -> None:
        if isinstance(value, str):
            found.append(value)
        elif isinstance(value, dict):
            for key, item in value.items():
                walk(key)
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(parsed)
    return found


def _decoded_base64(text: bytes) -> bytes:
    compact = b"".join(text.split())
    if not compact:
        return b""
    try:
        return b64decode(compact, validate=True)
    except (binascii.Error, ValueError):
        return b""


def _blob_reveals_identifier(blob: bytes, identifier: str) -> bool:
    encoded = identifier.encode("utf-8")
    if encoded in blob or encoded in _decoded_base64(blob):
        return True
    for text in _strings_from_json(blob):
        if identifier in text:
            return True
        if encoded in _decoded_base64(text.encode("utf-8")):
            return True
    return False


def _revealed_identifiers(blob: bytes) -> list[str]:
    return [
        identifier for identifier in _IDENTIFIERS if _blob_reveals_identifier(blob, identifier)
    ]


class _WriteSpy:
    def __init__(self) -> None:
        self.paths: list[Path] = []
        self._original_open = builtins.open
        self._original_os_open = os.open

    def __enter__(self) -> "_WriteSpy":
        original_open = self._original_open
        original_os_open = self._original_os_open
        paths = self.paths

        def wrapped(file, mode="r", *args, **kwargs):
            text_mode = mode.decode() if isinstance(mode, bytes) else mode
            if isinstance(text_mode, str) and any(flag in text_mode for flag in "wax+"):
                paths.append(Path(file).resolve())
            return original_open(file, mode, *args, **kwargs)

        def wrapped_os_open(path, flags, mode=0o777, *, dir_fd=None):
            if flags & (os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT):
                paths.append(Path(path).resolve())
            return original_os_open(path, flags, mode, dir_fd=dir_fd)

        builtins.open = wrapped
        os.open = wrapped_os_open
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        builtins.open = self._original_open
        os.open = self._original_os_open


def _run(root: Path, operation) -> tuple[set[Path], str]:
    """Run one anonymizer entry point with a permissive umask.

    File mode must come from the anonymizer. A caller umask of 0 would
    otherwise leave a new file readable by every account.
    """
    before = _existing_files(root)
    log_buffer = StringIO()
    handler = logging.StreamHandler(log_buffer)
    handler.setLevel(logging.DEBUG)
    logger = logging.getLogger("utils.anonyme_dataset_coro")
    logger.addHandler(handler)
    stdout = StringIO()
    stderr = StringIO()
    previous_cwd = Path.cwd()
    previous_umask = os.umask(0)
    try:
        os.chdir(root)
        with _WriteSpy() as spy, redirect_stdout(stdout), redirect_stderr(stderr):
            operation()
        written = set(spy.paths)
    finally:
        os.umask(previous_umask)
        os.chdir(previous_cwd)
        logger.removeHandler(handler)
        handler.close()
    produced = set(_existing_files(root) - before)
    produced.update(path for path in written if path.exists())
    captured = log_buffer.getvalue() + stdout.getvalue() + stderr.getvalue()
    return produced, captured


def _other_account_reveals(paths: set[Path]) -> list[str]:
    """Return identifiers that the nobody account can read back."""
    existing = [str(path) for path in paths if path.exists()]
    if not existing:
        return []
    probe = (
        "import sys\n"
        "paths = open(sys.argv[1], encoding='utf-8').read().splitlines()\n"
        "secrets = [item.encode() for item in sys.argv[2:]]\n"
        "found = []\n"
        "for path in paths:\n"
        "    try:\n"
        "        data = open(path, 'rb').read()\n"
        "    except OSError:\n"
        "        continue\n"
        "    for secret in secrets:\n"
        "        if secret in data and secret.decode() not in found:\n"
        "            found.append(secret.decode())\n"
        "print('\\n'.join(found))\n"
    )
    descriptor, name = tempfile.mkstemp(prefix="linkage-manifest-")
    os.close(descriptor)
    manifest = Path(name)
    manifest.write_text("\n".join(existing), encoding="utf-8")
    os.chmod(manifest, 0o644)
    try:
        completed = subprocess.run(
            [
                "sudo",
                "-n",
                "-u",
                "nobody",
                "/usr/bin/python3",
                "-c",
                probe,
                str(manifest),
                *_IDENTIFIERS,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        manifest.unlink(missing_ok=True)
    if completed.returncode != 0:
        raise AssertionError(
            f"could not read the anonymizer output as another account\n{completed.stderr}"
        )
    return [line for line in completed.stdout.splitlines() if line]


def _assert_release_directory_has_no_identifiers(root: Path, produced: set[Path]) -> None:
    release = (root / _RELEASE_DIR_NAME).resolve()
    leaked: list[str] = []
    for path in sorted(produced):
        if release != path and release not in path.parents:
            continue
        if not path.is_file():
            continue
        revealed = _revealed_identifiers(path.read_bytes())
        leaked.extend(f"{path.name}: {identifier}" for identifier in revealed)
    if leaked:
        raise AssertionError(
            "reports directory restores source identifiers:\n" + "\n".join(leaked)
        )


def _assert_plaintext_linkage_is_owner_only(produced: set[Path]) -> None:
    exposed: list[str] = []
    for path in sorted(produced):
        if not path.is_file():
            continue
        revealed = _revealed_identifiers(path.read_bytes())
        if not revealed:
            continue
        mode = stat.S_IMODE(path.stat().st_mode)
        if mode & 0o077:
            exposed.append(f"{path} mode {mode:04o} reveals {revealed[0]}")
    if exposed:
        raise AssertionError(
            "plaintext linkage is readable beyond the owner:\n" + "\n".join(exposed)
        )


class LinkageDisclosureTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="linkage-spec-")
        self.root = Path(self._tmp.name)
        _prepare_inputs(self.root)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_main_report_directory_does_not_restore_identifiers(self) -> None:
        produced, _captured = _run(self.root, main)
        _assert_release_directory_has_no_identifiers(self.root, produced)

    def test_main_plaintext_linkage_is_owner_only(self) -> None:
        produced, _captured = _run(self.root, main)
        revealed = _other_account_reveals(produced)
        problems = [f"another account read {identifier}" for identifier in revealed]
        try:
            _assert_plaintext_linkage_is_owner_only(produced)
        except AssertionError as exc:
            problems.append(str(exc))
        self.assertEqual(problems, [])

    def test_main_process_logs_omit_source_identifiers(self) -> None:
        _produced, captured = _run(self.root, main)
        leaked = [identifier for identifier in _IDENTIFIERS if identifier in captured]
        self.assertEqual(leaked, [])

    def test_tracking_report_directory_does_not_restore_identifiers(self) -> None:
        mapping = self.root / _RELEASE_DIR_NAME / "anonymization_mapping_post_pci.json"

        def operation() -> None:
            anonymize_with_tracking(_cohort(), mapping_filepath=str(mapping))

        produced, _captured = _run(self.root, operation)
        _assert_release_directory_has_no_identifiers(self.root, produced)

    def test_tracking_plaintext_linkage_is_owner_only(self) -> None:
        mapping = self.root / _RELEASE_DIR_NAME / "anonymization_mapping_post_pci.json"

        def operation() -> None:
            anonymize_with_tracking(_cohort(), mapping_filepath=str(mapping))

        produced, _captured = _run(self.root, operation)
        revealed = _other_account_reveals(produced)
        problems = [f"another account read {identifier}" for identifier in revealed]
        try:
            _assert_plaintext_linkage_is_owner_only(produced)
        except AssertionError as exc:
            problems.append(str(exc))
        self.assertEqual(problems, [])

    def test_tracking_process_logs_omit_source_identifiers(self) -> None:
        mapping = self.root / _RELEASE_DIR_NAME / "anonymization_mapping_post_pci.json"

        def operation() -> None:
            anonymize_with_tracking(_cohort(), mapping_filepath=str(mapping))

        _produced, captured = _run(self.root, operation)
        leaked = [identifier for identifier in _IDENTIFIERS if identifier in captured]
        self.assertEqual(leaked, [])


if __name__ == "__main__":
    unittest.main()
