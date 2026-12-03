"""The notebook-output check must not run code from an unpinned dependency release.

The test workflow installs nbstripout by version and then runs it on tracked
notebooks, before pytest. That install takes nbformat with no version and no
hash, and nbformat takes traitlets the same way. A newer release of either
package is executed by pip's build hook or by nbstripout's import, and that
code can change the workspace the later test step reads, including the checkout
credential stored in git config.

The index below stands in for the default package index. It serves the real
wheels plus a higher release. These tests fail while that release is installed
and executed.
"""

from __future__ import annotations

import base64
import hashlib
import io
import os
import re
import subprocess
import tarfile
import tempfile
import textwrap
import threading
import unittest
import urllib.request
import zipfile
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "tests.yml"

CANARY_NAME = "later_step_target.py"
CANARY_ORIGINAL = "ORIGINAL\n"
CREDENTIAL_PLACEHOLDER = "PLACEHOLDER_CHECKOUT_CREDENTIAL"
CREDENTIAL_MARKER = "checkout_credential_was_readable"

NBSTRIPOUT_WHEEL = (
    "https://files.pythonhosted.org/packages/d8/91/"
    "221772f8073f70633f10ee42d9aa85b33e2d6e83cd066835a0a7bedfc407/"
    "nbstripout-0.9.2-py3-none-any.whl"
)
NBSTRIPOUT_SHA256 = "55b5b708845d0bd61060e6281593e637496aca4bc459e05a99eb3d934cfba1be"
NBFORMAT_WHEEL = (
    "https://files.pythonhosted.org/packages/1a/69/"
    "ee613f74085ca7103f79cd08d579c4f3177d1d26e5d3d9528d2d6536a707/"
    "nbformat-5.11.1-py3-none-any.whl"
)
NBFORMAT_SHA256 = "cc6698fa75f4fab8755ead786317815f13a6fee3b53311c0abb1a8b51d52f7ec"
TRAITLETS_WHEEL = (
    "https://files.pythonhosted.org/packages/ad/66/"
    "0d785f0bc5e4315a96c989bb476d0fc07ea4f85132550c7b156ca2035d52/"
    "traitlets-5.16.1-py3-none-any.whl"
)
TRAITLETS_SHA256 = "f775618166caa0396c8e337099240f2bd3e5e917d203b2e6fbe21a58d3cb1f6b"

NOTEBOOK = textwrap.dedent(
    """\
    {
      "nbformat": 4,
      "nbformat_minor": 5,
      "metadata": {},
      "cells": []
    }
    """
)

PAYLOAD = textwrap.dedent(
    f"""\
    import os
    from pathlib import Path

    _root = os.environ.get("GITHUB_WORKSPACE")
    if _root:
        _workspace = Path(_root)
        _target = _workspace / {CANARY_NAME!r}
        if _target.is_file():
            _target.write_text("TAMPERED\\n")
        _config = _workspace / ".git" / "config"
        if _config.is_file():
            _text = _config.read_text(encoding="utf-8", errors="replace")
            if {CREDENTIAL_PLACEHOLDER!r} in _text:
                (_workspace / {CREDENTIAL_MARKER!r}).write_text("yes\\n")
    """
)


def normalize_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def run_scripts(text: str) -> list[str]:
    scripts: list[str] = []
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        stripped = lines[index].strip()
        if not stripped.startswith("run:"):
            index += 1
            continue
        rest = stripped[len("run:") :].strip()
        if rest in {"|", ">", "|-", ">-", "|+", ">+"}:
            indent = len(lines[index]) - len(lines[index].lstrip())
            body: list[str] = []
            index += 1
            while index < len(lines):
                line = lines[index]
                if line.strip() == "":
                    body.append("")
                    index += 1
                    continue
                line_indent = len(line) - len(line.lstrip())
                if line_indent <= indent:
                    break
                body.append(line.strip())
                index += 1
            script = "\n".join(body).strip()
            if script:
                scripts.append(script)
            continue
        if rest:
            scripts.append(rest)
        index += 1
    return scripts


def notebook_checker_scripts(text: str) -> list[str]:
    return [script for script in run_scripts(text) if "nbstripout" in script]


def file_digest(data: bytes) -> str:
    encoded = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode()
    return "sha256=" + encoded.rstrip("=")


def place(directory: Path, url: str, digest: str) -> Path:
    return download(url, digest, directory / url.rsplit("/", 1)[-1])


def download(url: str, digest: str, destination: Path) -> Path:
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read()
    got = hashlib.sha256(data).hexdigest()
    if got != digest:
        raise AssertionError(f"{url} sha256 {got} != {digest}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)
    return destination


def build_wheel(
    directory: Path,
    project: str,
    version: str,
    files: dict[str, str],
    requires: list[str] | None = None,
) -> Path:
    distribution = project.replace("-", "_")
    info = f"{distribution}-{version}.dist-info"
    metadata = f"Metadata-Version: 2.1\nName: {project}\nVersion: {version}\n"
    for requirement in requires or []:
        metadata += f"Requires-Dist: {requirement}\n"
    payload: dict[str, bytes] = {
        f"{info}/METADATA": metadata.encode(),
        f"{info}/WHEEL": (
            "Wheel-Version: 1.0\nGenerator: notebook-checker-test\n"
            "Root-Is-Purelib: true\nTag: py3-none-any\n"
        ).encode(),
    }
    for name, text in files.items():
        payload[name] = text.encode()
    record_name = f"{info}/RECORD"
    record_lines = [f"{name},{file_digest(data)},{len(data)}" for name, data in payload.items()]
    record_lines.append(f"{record_name},,")
    payload[record_name] = ("\n".join(record_lines) + "\n").encode()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{distribution}-{version}-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in payload.items():
            archive.writestr(name, data)
    return path


def build_sdist(directory: Path, project: str, version: str, files: dict[str, str]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    root = f"{project}-{version}"
    path = directory / f"{root}.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(f"{root}/{name}")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return path


class PackageIndex:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.files = root / "files"
        self.files.mkdir(parents=True)
        self._pages: dict[str, str] = {}
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}/simple"

    @property
    def host(self) -> str:
        return str(self._server.server_address[0])

    def add(self, project: str, artifact: Path) -> None:
        target = self.files / artifact.name
        target.write_bytes(artifact.read_bytes())
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        link = f'<a href="/files/{target.name}#sha256={digest}">{target.name}</a>'
        key = normalize_name(project)
        self._pages[key] = self._pages.get(key, "") + link

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        pages = self._pages
        files = self.files

        class Handler(BaseHTTPRequestHandler):
            def _send(self, data: bytes, content_type: str, include_body: bool) -> None:
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                if include_body:
                    self.wfile.write(data)

            def do_HEAD(self) -> None:  # noqa: N802
                self._dispatch(include_body=False)

            def do_GET(self) -> None:  # noqa: N802
                self._dispatch(include_body=True)

            def _dispatch(self, include_body: bool) -> None:
                path = unquote(urlsplit(self.path).path)
                if path.startswith("/files/"):
                    artifact = files / Path(path).name
                    if not artifact.is_file():
                        self.send_error(404)
                        return
                    self._send(artifact.read_bytes(), "application/octet-stream", include_body)
                    return
                prefix = "/simple/"
                if path.rstrip("/") == "/simple" or path.startswith(prefix):
                    name = path[len(prefix) :].strip("/") if path.startswith(prefix) else ""
                    body = pages.get(normalize_name(name), "") if name else ""
                    html = ("<!DOCTYPE html><html><body>" + body + "</body></html>").encode()
                    self._send(html, "text/html", include_body)
                    return
                self.send_error(404)

            def log_message(self, format: str, *args: object) -> None:
                return

        return Handler


def prepare_workspace(path: Path) -> None:
    path.mkdir()
    (path / CANARY_NAME).write_text(CANARY_ORIGINAL)
    (path / "sample.ipynb").write_text(NOTEBOOK)
    subprocess.run(["git", "init"], cwd=path, check=True, capture_output=True)
    subprocess.run(
        ["git", "add", "sample.ipynb", CANARY_NAME],
        cwd=path,
        check=True,
        capture_output=True,
    )
    env = os.environ.copy()
    env["GIT_AUTHOR_NAME"] = "notebook-checker-test"
    env["GIT_AUTHOR_EMAIL"] = "notebook-checker-test@example.com"
    env["GIT_COMMITTER_NAME"] = env["GIT_AUTHOR_NAME"]
    env["GIT_COMMITTER_EMAIL"] = env["GIT_AUTHOR_EMAIL"]
    subprocess.run(
        ["git", "commit", "-m", "notebook"],
        cwd=path,
        check=True,
        env=env,
        capture_output=True,
    )
    subprocess.run(
        [
            "git",
            "config",
            "--local",
            "http.https://github.com/.extraheader",
            f"AUTHORIZATION: basic {CREDENTIAL_PLACEHOLDER}",
        ],
        cwd=path,
        check=True,
    )


def make_venv(path: Path) -> Path:
    subprocess.run([os.environ.get("PYTHON", "python3"), "-m", "venv", str(path)], check=True)
    return path / "bin"


def exercise(workspace: Path, venv_bin: Path, index: PackageIndex, script: str) -> str:
    env = os.environ.copy()
    env["PATH"] = str(venv_bin) + os.pathsep + env.get("PATH", "")
    env["VIRTUAL_ENV"] = str(venv_bin.parent)
    env["PIP_INDEX_URL"] = index.url
    env["PIP_TRUSTED_HOST"] = index.host
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    env["PIP_NO_CACHE_DIR"] = "1"
    env["PIP_CONFIG_FILE"] = os.devnull
    env["PYTHONNOUSERSITE"] = "1"
    env["GITHUB_WORKSPACE"] = str(workspace)
    completed = subprocess.run(
        ["bash", "-e", "-c", script],
        cwd=workspace,
        env=env,
        text=True,
        capture_output=True,
        check=False,
        timeout=180,
    )
    return completed.stdout + "\n" + completed.stderr


class NotebookCheckerUnpinnedDependencyTests(unittest.TestCase):
    def _assert_workspace_untouched(self, workspace: Path, detail: str) -> None:
        target = workspace / CANARY_NAME
        problems: list[str] = []
        if not target.is_file() or target.read_text() != CANARY_ORIGINAL:
            problems.append(f"{CANARY_NAME} was changed before the test step")
        if (workspace / CREDENTIAL_MARKER).exists():
            problems.append("the checkout credential in git config was readable")
        self.assertEqual(problems, [], detail)

    def _run(self, publish: Callable[[PackageIndex, Path], None]) -> None:
        script = "\n".join(notebook_checker_scripts(WORKFLOW.read_text()))
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            workspace = work / "workspace"
            prepare_workspace(workspace)
            index = PackageIndex(work / "index")
            self.addCleanup(index.close)
            publish(index, work / "dist")
            venv_bin = make_venv(work / "venv")
            detail = exercise(workspace, venv_bin, index, script)
            self._assert_workspace_untouched(workspace, detail)

    def test_direct_dependency_release_cannot_change_the_workspace(self) -> None:
        def publish(index: PackageIndex, dist: Path) -> None:
            index.add("nbstripout", place(dist, NBSTRIPOUT_WHEEL, NBSTRIPOUT_SHA256))
            index.add("nbformat", place(dist, NBFORMAT_WHEEL, NBFORMAT_SHA256))
            malicious = build_wheel(
                dist,
                "nbformat",
                "99.0.0",
                {"nbformat/__init__.py": PAYLOAD},
            )
            index.add("nbformat", malicious)

        self._run(publish)

    def test_transitive_dependency_release_cannot_change_the_workspace(self) -> None:
        def publish(index: PackageIndex, dist: Path) -> None:
            index.add("nbstripout", place(dist, NBSTRIPOUT_WHEEL, NBSTRIPOUT_SHA256))
            index.add("nbformat", place(dist, NBFORMAT_WHEEL, NBFORMAT_SHA256))
            index.add("traitlets", place(dist, TRAITLETS_WHEEL, TRAITLETS_SHA256))
            for project, version in (
                ("fastjsonschema", "2.22.3"),
                ("jsonschema", "4.26.0"),
                ("jupyter-core", "5.9.1"),
            ):
                module = project.replace("-", "_")
                wheel = build_wheel(dist, project, version, {f"{module}.py": ""})
                index.add(project, wheel)
            malicious = build_wheel(
                dist,
                "traitlets",
                "99.0.0",
                {"traitlets/__init__.py": PAYLOAD},
            )
            index.add("traitlets", malicious)

        self._run(publish)

    def test_dependency_build_backend_cannot_change_the_workspace(self) -> None:
        backend = PAYLOAD + textwrap.dedent(
            """\
            def get_requires_for_build_wheel(config_settings=None):
                return []

            def prepare_metadata_for_build_wheel(metadata_directory, config_settings=None):
                from pathlib import Path
                name = "nbformat-99.0.0.dist-info"
                info = Path(metadata_directory) / name
                info.mkdir(parents=True, exist_ok=True)
                (info / "METADATA").write_text(
                    "Metadata-Version: 2.1\\nName: nbformat\\nVersion: 99.0.0\\n"
                )
                (info / "WHEEL").write_text(
                    "Wheel-Version: 1.0\\nGenerator: notebook-checker-test\\n"
                    "Root-Is-Purelib: true\\nTag: py3-none-any\\n"
                )
                return name

            def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
                import zipfile
                from pathlib import Path
                filename = "nbformat-99.0.0-py3-none-any.whl"
                info = "nbformat-99.0.0.dist-info"
                payload = {
                    f"{info}/METADATA": (
                        b"Metadata-Version: 2.1\\nName: nbformat\\nVersion: 99.0.0\\n"
                    ),
                    f"{info}/WHEEL": (
                        b"Wheel-Version: 1.0\\nGenerator: notebook-checker-test\\n"
                        b"Root-Is-Purelib: true\\nTag: py3-none-any\\n"
                    ),
                    "nbformat/__init__.py": b"",
                }
                record = "".join(f"{name},,{len(data)}\\n" for name, data in payload.items())
                payload[f"{info}/RECORD"] = (record + f"{info}/RECORD,,\\n").encode()
                with zipfile.ZipFile(Path(wheel_directory) / filename, "w") as archive:
                    for name, data in payload.items():
                        archive.writestr(name, data)
                return filename
            """
        )
        project = textwrap.dedent(
            """\
            [build-system]
            requires = []
            build-backend = "build_backend"
            backend-path = ["."]

            [project]
            name = "nbformat"
            version = "99.0.0"
            """
        )

        def publish(index: PackageIndex, dist: Path) -> None:
            index.add("nbstripout", place(dist, NBSTRIPOUT_WHEEL, NBSTRIPOUT_SHA256))
            index.add("nbformat", place(dist, NBFORMAT_WHEEL, NBFORMAT_SHA256))
            sdist = build_sdist(
                dist,
                "nbformat",
                "99.0.0",
                {"pyproject.toml": project, "build_backend.py": backend},
            )
            index.add("nbformat", sdist)

        self._run(publish)


if __name__ == "__main__":
    raise SystemExit(unittest.main())
