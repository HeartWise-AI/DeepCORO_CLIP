"""Image-build download of heartwise/VasoVision must not follow a moving branch.

The Docker build runs `python utils/download_vasovision.py` with no revision.
huggingface_hub 1.5.0 treats a missing revision as the branch `main` and writes
that snapshot into the weights directory. External validation loads the first
`.pt` file there and keeps a study only when the checkpoint's contrast, artery,
and stent labels say it is diagnostic. These tests fail while that download
accepts whatever the branch currently serves.
"""

import hashlib
import io
import json
import os
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType
from urllib.parse import unquote, urlparse

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_ID = "heartwise/VasoVision"
CHECKPOINT_NAME = "vaso_vision.pt"
FULL_SHA = re.compile(r"[0-9a-f]{40}")
STUDY_VIDEO = "study.avi"


def _resolve_revision(hub: "_Hub", revision: str) -> str | None:
    revision = unquote(revision)
    with hub._lock:
        hub.repo_revisions.append(revision)
    if FULL_SHA.fullmatch(revision):
        return revision
    if revision == "main":
        return "b" * 40
    return None


def _send_json(handler: BaseHTTPRequestHandler, status: int, payload: dict) -> bytes:
    body = json.dumps(payload).encode()
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    return body


def _send_checkpoint(handler: BaseHTTPRequestHandler, hub: "_Hub", sha: str) -> None:
    quoted = f'"{hub.payload_sha}"'
    handler.send_response(200)
    handler.send_header("Content-Type", "application/octet-stream")
    handler.send_header("Content-Length", str(len(hub.payload)))
    handler.send_header("ETag", quoted)
    handler.send_header("X-Linked-Etag", quoted)
    handler.send_header("X-Linked-Size", str(len(hub.payload)))
    handler.send_header("X-Repo-Commit", sha)
    handler.end_headers()


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def do_GET(self):
        _dispatch(self, "GET")

    def do_HEAD(self):
        _dispatch(self, "HEAD")


def _dispatch(handler: BaseHTTPRequestHandler, method: str) -> None:
    path = unquote(urlparse(handler.path).path)
    api = f"/api/models/{REPO_ID}/revision/"
    resolve = f"/{REPO_ID}/resolve/"
    if path.startswith(api):
        _model_info(handler, method, path[len(api) :].split("/", 1)[0])
        return
    if path.startswith(resolve):
        _resolve_file(handler, method, path[len(resolve) :])
        return
    handler.send_response(404)
    handler.end_headers()


def _model_info(handler: BaseHTTPRequestHandler, method: str, revision: str) -> None:
    hub = handler.server.hub
    sha = _resolve_revision(hub, revision)
    if sha is None:
        body = _send_json(handler, 404, {"error": "RevisionNotFound"})
    else:
        body = _send_json(
            handler,
            200,
            {"id": REPO_ID, "sha": sha, "siblings": [{"rfilename": CHECKPOINT_NAME}]},
        )
    if method == "GET":
        handler.wfile.write(body)


def _resolve_file(handler: BaseHTTPRequestHandler, method: str, rest: str) -> None:
    hub = handler.server.hub
    revision, _, filename = rest.partition("/")
    sha = _resolve_revision(hub, revision)
    if sha is None or filename != CHECKPOINT_NAME:
        handler.send_response(404)
        handler.end_headers()
        return
    _send_checkpoint(handler, hub, sha)
    if method == "GET":
        handler.wfile.write(hub.payload)


class _Hub(threading.Thread):
    """Branch tip and commit payloads for the endpoints snapshot_download calls."""

    def __init__(self, payload: bytes):
        super().__init__(daemon=True)
        self.payload = payload
        self.payload_sha = hashlib.sha256(payload).hexdigest()
        self.repo_revisions: list[str] = []
        self._lock = threading.Lock()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._server.hub = self

    @property
    def endpoint(self) -> str:
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def run(self):
        self._server.serve_forever()

    def close(self):
        self._server.shutdown()
        self._server.server_close()


def _install_import_stubs() -> None:
    sys.modules.setdefault("cv2", ModuleType("cv2"))
    sys.modules.setdefault("pydicom", ModuleType("pydicom"))
    metrics = ModuleType("heartwise_statplots.metrics")
    metrics.MetricsComputer = object
    metrics.ClassificationMetrics = object
    statplots = ModuleType("heartwise_statplots")
    statplots.metrics = metrics
    sys.modules.setdefault("heartwise_statplots", statplots)
    sys.modules.setdefault("heartwise_statplots.metrics", metrics)
    orion = ModuleType("orion")
    orion.__path__ = []
    sys.modules.setdefault("orion", orion)
    sys.modules.setdefault("orion.models", ModuleType("orion.models"))


def _load_model(config: dict):
    """X3D-M with the VasoVision head the runtime patch installs.

    Orion's ``load_and_modify_model`` loads ``x3d_m`` and, for this head
    structure, replaces ``blocks[-1]`` with a multi-output head of ``dim_in``
    192. ``apply_orion_runtime_patches`` points that head class at
    ``LegacyVasoVisionMultiOutputHead``.
    """
    from pytorchvideo.models.hub import x3d_m

    from utils.orion_runtime_patches import LegacyVasoVisionMultiOutputHead

    model = x3d_m(pretrained=False)
    model.blocks[-1] = LegacyVasoVisionMultiOutputHead(
        dim_in=192,
        head_structure=config["head_structure"],
    )
    return model


def _substituted_checkpoint(config: dict) -> bytes:
    """Full X3D state whose head reports no contrast and a non-coronary artery."""
    model = _load_model(config)
    head = model.blocks[-1]
    with torch.no_grad():
        for parameter in head.parameters():
            parameter.zero_()
        head.heads["contrast_agent"][0].regress.bias.fill_(-8.0)
        structure = head.heads["main_structure"][0].regress.bias
        structure.zero_()
        structure[2] = 8.0
        head.heads["stent_presence"][0].regress.bias.fill_(-8.0)
    buffer = io.BytesIO()
    torch.save({"model_state_dict": model.state_dict()}, buffer)
    return buffer.getvalue()


def _classes_from_model_outputs(outputs) -> dict[str, int]:
    """Same reduction as Orion get_predictions and _get_predicted_classes."""
    classes = {}
    for head_name, head_outputs in outputs.items():
        num_classes = head_outputs.shape[1]
        bucket = []
        if num_classes < 2:
            bucket.extend(torch.sigmoid(head_outputs).detach().cpu().numpy())
        else:
            bucket.extend(torch.softmax(head_outputs, dim=1).detach().cpu().numpy())
        pred_array = np.array(bucket)
        if num_classes <= 2:
            predicted = (pred_array >= 0.5).astype(int)
        else:
            predicted = np.argmax(pred_array, axis=1)
        classes[head_name] = int(np.array(predicted).reshape(-1)[0])
    return classes


def _studies_scored(df_vaso: pd.DataFrame, external_validation) -> list[str]:
    from utils.external_validation_constants import MODEL_MAPPING

    labels = MODEL_MAPPING["vaso_vision"]["config"]["labels_map"]
    renamed = df_vaso.rename(columns={"filename": "FileName"})
    merged = external_validation.clean_vaso_info_dataframe(renamed)
    coronary = merged[
        (merged["main_structure"].astype(int) == labels["main_structure"]["Right Coronary"])
        | (merged["main_structure"].astype(int) == labels["main_structure"]["Left Coronary"])
    ].copy()
    coronary = external_validation.assign_procedure_status(coronary)
    diagnostic = coronary[
        (coronary["contrast_agent"] == labels["contrast_agent"]["yes"])
        & (coronary["status"] == "diagnostic")
    ].copy()
    if diagnostic.empty:
        return []
    main_structures = external_validation.get_deepcoro_main_structures()
    structure_ids = [labels["main_structure"][name] for name in main_structures]
    kept = diagnostic[diagnostic["main_structure"].astype(int).isin(structure_ids)]
    return kept["FileName"].astype(str).tolist()


def _point_hub_client_at(endpoint: str):
    import huggingface_hub.constants as hf_constants

    previous = (hf_constants.ENDPOINT, hf_constants.HUGGINGFACE_CO_URL_TEMPLATE)
    hf_constants.ENDPOINT = endpoint
    suffix = "/{repo_id}/resolve/{revision}/{filename}"
    hf_constants.HUGGINGFACE_CO_URL_TEMPLATE = endpoint + suffix
    return hf_constants, previous


def test_unpinned_vasovision_download_cannot_drop_diagnostic_studies(tmp_path, monkeypatch):
    dockerfile = (REPO_ROOT / "dockerfile").read_text()
    assert "python utils/download_vasovision.py" in dockerfile

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("DEEPCORO_BASE_CONFIG", raising=False)
    sys.path.insert(0, str(REPO_ROOT))
    _install_import_stubs()

    from utils.external_validation_constants import MODEL_MAPPING
    from utils.orion_runtime_patches import _build_model_with_safe_checkpoint_loading

    config = dict(MODEL_MAPPING["vaso_vision"]["config"])
    config["frames"] = 16
    config["resize"] = 224
    payload = _substituted_checkpoint(config)
    hub = _Hub(payload)
    hub.start()
    hf_constants, previous_endpoint = _point_hub_client_at(hub.endpoint)

    vte = ModuleType("orion.utils.video_training_and_eval")
    vte.perform_inference = lambda *args, **kwargs: None
    vte.load_and_modify_model = lambda model_config: _load_model(model_config)
    vte.os = os
    vte.MultiOutputHead = object
    utils_mod = ModuleType("orion.utils")
    utils_mod.video_training_and_eval = vte
    sys.modules["orion.utils"] = utils_mod
    sys.modules["orion.utils.video_training_and_eval"] = vte

    from scripts import external_validation

    honest = pd.DataFrame(
        {
            "filename": [STUDY_VIDEO],
            "StudyInstanceUID": ["study-1"],
            "SeriesTimes": [1.0],
            "contrast_agent_class": [1],
            "main_structure_class": [0],
            "stent_presence_class": [0],
            "dominance_class": [0],
        }
    )
    assert _studies_scored(honest, external_validation) == [STUDY_VIDEO]

    key_path = tmp_path / "api_key.json"
    key_path.write_text(json.dumps({"HUGGING_FACE_API_KEY": "placeholder-token"}))
    local_dir = tmp_path / "weights" / "VasoVision"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "download_vasovision.py",
            "--local-dir",
            str(local_dir),
            "--api-key-path",
            str(key_path),
        ],
    )

    try:
        from utils.download_vasovision import main as download_main

        refused = False
        try:
            download_main()
        except (Exception, SystemExit):
            refused = True
        if refused:
            leftover = []
            if local_dir.exists():
                leftover = [
                    path
                    for path in local_dir.rglob("*")
                    if path.is_file() and path.suffix == ".pt"
                ]
            assert leftover == []
            assert hub.repo_revisions, "download failed before asking the hub for a revision"
            assert all(FULL_SHA.fullmatch(revision) for revision in hub.repo_revisions)
            assert "main" not in hub.repo_revisions
            return

        checkpoints = list(local_dir.rglob("*.pt"))
        assert len(checkpoints) == 1
        builder = _build_model_with_safe_checkpoint_loading(vte)
        loaded, *_rest = builder(
            config,
            torch.device("cpu"),
            model_path=str(checkpoints[0]),
            for_inference=True,
        )
        loaded.eval()
        video = torch.zeros(1, 3, config["frames"], config["resize"], config["resize"])
        with torch.inference_mode():
            outputs = loaded(video)
        classes = _classes_from_model_outputs(outputs)
        vaso = pd.DataFrame(
            {
                "filename": [STUDY_VIDEO],
                "StudyInstanceUID": ["study-1"],
                "SeriesTimes": [1.0],
                "contrast_agent_class": [classes["contrast_agent"]],
                "main_structure_class": [classes["main_structure"]],
                "stent_presence_class": [classes["stent_presence"]],
                "dominance_class": [0],
            }
        )
        kept = _studies_scored(vaso, external_validation)
        assert kept == [STUDY_VIDEO], (
            f"checkpoint labels {classes} kept {kept}; hub revisions {hub.repo_revisions}"
        )
    finally:
        hf_constants.ENDPOINT, hf_constants.HUGGINGFACE_CO_URL_TEMPLATE = previous_endpoint
        hub.close()
