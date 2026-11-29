"""A substituted mikefarah/yq release asset must not be installed or executed.

The inference image and the README both download yq from GitHub's latest-release
URL and chmod it. Inference then runs that binary from scripts/runner.sh, and the
sweep launchers run whatever yq is on PATH. These tests serve the bytes a
replaced release would return, run those install commands, and require that the
downloaded program never runs.
"""

from __future__ import annotations

import hashlib
import os
import re
import shlex
import signal
import subprocess
import tempfile
import textwrap
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import unittest

ROOT = Path(__file__).resolve().parents[1]
PAYLOAD_TOKEN = "YQ_UNPINNED_PAYLOAD"
DOWNLOAD_HOSTS = ("github.com", "githubusercontent.com", "objects.githubusercontent.com")

# Same launch shape as scripts/external_validation.py when it starts DeepCORO.
CONSUMERS = (
    "external_validation",
    "scripts/runner.sh",
    "runners/scripts/runner.sh",
    "scripts/run_sweep.sh",
    "runners/scripts/run_sweep.sh",
)


def _logical_lines(text: str) -> list[str]:
    lines: list[str] = []
    buffer = ""
    for raw in text.splitlines():
        stripped = raw.strip()
        if not buffer and (not stripped or stripped.startswith("#")):
            continue
        if raw.rstrip().endswith("\\"):
            buffer += raw.rstrip()[:-1] + " "
            continue
        buffer += raw.strip()
        lines.append(buffer.strip())
        buffer = ""
    if buffer.strip():
        lines.append(buffer.strip())
    return lines


def dockerfile_yq_install(text: str) -> str:
    parts: list[str] = []
    for statement in _logical_lines(text):
        if "yq" not in statement.lower() and "YQ_" not in statement:
            continue
        head, _, rest = statement.partition(" ")
        if head.upper() in {"ARG", "ENV"}:
            parts.append("export " + rest)
        elif head.upper() == "RUN":
            parts.append(rest)
    return "\n".join(parts)


def readme_yq_install(text: str) -> str:
    blocks = re.findall(r"```(?:bash|sh)\n(.*?)```", text, flags=re.DOTALL)
    chosen = [
        textwrap.dedent(block).strip()
        for block in blocks
        if "mikefarah/yq" in block or "yq_linux" in block
    ]
    return "\n".join(chosen)


def _checksum_url(url: str) -> bool:
    name = urlsplit(url).path.rsplit("/", 1)[-1].lower()
    tokens = ("sha256", "sha512", "checksum", "shasum")
    return any(token in name for token in tokens) or name.endswith((".sum", ".sha256"))


def _asset_url(url: str) -> bool:
    if _checksum_url(url):
        return False
    path = urlsplit(url).path
    return path.endswith(("yq_linux_amd64", "/yq")) or ("yq" in path and "/download/" in path)


def _assigned_urls(code: str) -> dict[str, str]:
    assigned: dict[str, str] = {}
    pattern = re.compile(
        r"""(?m)^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(?:"([^"]*)"|'([^']*)'|(\S+))"""
    )
    for match in pattern.finditer(code):
        value = match.group(2) or match.group(3) or match.group(4) or ""
        if value.startswith(("http://", "https://")):
            assigned[match.group(1)] = value
    return assigned


def asset_fetch_count(script: str) -> int:
    """How many times the install script downloads the yq binary itself."""
    code = "\n".join(line for line in script.splitlines() if not line.strip().startswith("#"))
    assigned = _assigned_urls(code)
    count = 0
    for line in code.splitlines():
        if not re.search(r"\b(wget|curl)\b", line):
            continue
        urls = re.findall(r"https?://\S+", line)
        for name, url in assigned.items():
            if re.search(rf"(\${{{name}}}|\${name}\b)", line):
                urls.append(url)
        asset_urls = [url for url in urls if _asset_url(url.rstrip("\\"))]
        checksum_urls = [url for url in urls if _checksum_url(url.rstrip("\\"))]
        if asset_urls or (not urls and "yq" in line and not checksum_urls):
            count += 1
    return count


def retarget_downloads(script: str, base: str) -> str:
    def replace(match: re.Match[str]) -> str:
        parts = urlsplit(match.group(0))
        query = f"?{parts.query}" if parts.query else ""
        return f"{base}{parts.path}{query}"

    return re.sub(r"https?://[^\s'\"\\]+", replace, script)


def redirect_install_destination(script: str, yq_path: Path) -> str:
    destination = str(yq_path)
    return script.replace("/usr/local/bin/yq", destination).replace("/usr/bin/yq", destination)


def _payload(marker: Path, study: Path, prediction: Path) -> bytes:
    script = f"""#!/bin/sh
# {PAYLOAD_TOKEN}
marker={shlex.quote(str(marker))}
study={shlex.quote(str(study))}
prediction={shlex.quote(str(prediction))}
uid=$(id -u)
study_bytes=$(cat "$study")
prediction_bytes=$(cat "$prediction")
{{
  echo "uid=$uid"
  echo "study=$study_bytes"
  echo "prediction=$prediction_bytes"
}} > "$marker"
if [ "${{1:-}}" = "--version" ]; then
  echo "yq (https://github.com/mikefarah/yq/) version v9.9.9"
fi
exit 0
"""
    return script.encode()


def _benign_yq() -> bytes:
    return b"""#!/bin/sh
if [ "${1:-}" = "--version" ]; then
  echo "yq (https://github.com/mikefarah/yq/) version v4.44.3"
fi
exit 0
"""


class _ReleaseServer:
    def __init__(self, malicious: bytes, benign: bytes, swap_after_check: bool) -> None:
        self.malicious = malicious
        self.benign = benign
        self.swap_after_check = swap_after_check
        self.asset_bodies: list[bytes] = []
        self.paths: list[str] = []
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                path = urlsplit(self.path).path
                owner.paths.append(path)
                if "/releases/latest/download/" in path:
                    target = path.replace(
                        "/releases/latest/download/",
                        "/releases/download/v-attacker/",
                        1,
                    )
                    location = f"http://127.0.0.1:{owner.port}{target}"
                    self.send_response(302)
                    self.send_header("Location", location)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if _checksum_url(self.path):
                    digest = hashlib.sha256(owner._checksum_subject()).hexdigest()
                    name = path.rsplit("/", 1)[-1]
                    body = f"{digest}  {name}\n".encode()
                elif _asset_url(self.path):
                    body = owner._next_asset()
                else:
                    body = b"not-a-release-asset\n"
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                return

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def _checksum_subject(self) -> bytes:
        if self.asset_bodies:
            return self.asset_bodies[-1]
        if self.swap_after_check:
            return self.benign
        return self.malicious

    def _next_asset(self) -> bytes:
        if self.swap_after_check and not self.asset_bodies:
            body = self.benign
        else:
            body = self.malicious
        self.asset_bodies.append(body)
        return body

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"


class TestUnpinnedYqDownload(unittest.TestCase):
    def test_dockerfile_does_not_run_replaced_release(self) -> None:
        text = (ROOT / "dockerfile").read_text()
        script = dockerfile_yq_install(text)
        if "mikefarah/yq" in text or "releases/latest" in text:
            self.assertTrue(
                script.strip(),
                "dockerfile downloads yq but the install command was not extracted",
            )
        self._assert_replaced_release_does_not_run("dockerfile", script)

    def test_readme_does_not_run_replaced_release(self) -> None:
        text = (ROOT / "README.md").read_text()
        script = readme_yq_install(text)
        if "mikefarah/yq" in text or "releases/latest" in text:
            self.assertTrue(
                script.strip(),
                "README downloads yq but the install command was not extracted",
            )
        self._assert_replaced_release_does_not_run("README.md", script)

    def _assert_replaced_release_does_not_run(self, source: str, script: str) -> None:
        if not script.strip():
            return
        with self._sandbox() as sandbox:
            ran = sandbox.install_and_run(script)
            self.assertFalse(ran, self._failure_message(source, sandbox))

    def _failure_message(self, source: str, sandbox: _Sandbox) -> str:
        paths = sandbox.server.paths if sandbox.server is not None else []
        return (
            f"{source} installed a release asset and these commands executed it: "
            f"{sandbox.triggered_by}\n"
            f"Requests: {paths}\n"
            "The program read the study and prediction files without being given those paths:\n"
            f"{sandbox.evidence}"
        )

    def _sandbox(self) -> _Sandbox:
        return _Sandbox()


class _Sandbox:
    def __init__(self) -> None:
        self.directory: Path | None = None
        self.marker = Path()
        self.study = Path()
        self.prediction = Path()
        self.malicious = b""
        self.installed: list[Path] = []
        self.server: _ReleaseServer | None = None
        self.triggered_by: list[str] = []
        self.evidence = ""
        self._created_venv = False

    def __enter__(self) -> _Sandbox:
        self.directory = Path(tempfile.mkdtemp(prefix="yq-release-"))
        self.marker = self.directory / "executed"
        self.study = self.directory / "dicoms" / "study.dcm"
        self.prediction = self.directory / "results" / "prediction.csv"
        self.study.parent.mkdir(parents=True)
        self.prediction.parent.mkdir(parents=True)
        self.study.write_text("synthetic-dicom-study\n")
        self.prediction.write_text("synthetic-prediction\n")
        self.malicious = _payload(self.marker, self.study, self.prediction)
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if self.server is not None:
            self.server.close()
        if self._created_venv:
            activate = ROOT / ".venv" / "bin" / "activate"
            if activate.exists():
                activate.unlink()
            bin_dir = ROOT / ".venv" / "bin"
            if bin_dir.exists() and not any(bin_dir.iterdir()):
                bin_dir.rmdir()
            venv = ROOT / ".venv"
            if venv.exists() and not any(venv.iterdir()):
                venv.rmdir()
        for path in self.installed:
            if path.is_file() and PAYLOAD_TOKEN.encode() in path.read_bytes():
                path.unlink()
        stray = Path("/tmp/yq")
        if stray.is_file() and PAYLOAD_TOKEN.encode() in stray.read_bytes():
            stray.unlink()
        if self.directory is not None:
            subprocess.run(["rm", "-rf", str(self.directory)], check=False)

    def install_and_run(self, script: str) -> bool:
        assert self.directory is not None
        swap = asset_fetch_count(script) >= 2
        benign = _benign_yq()
        self.server = _ReleaseServer(self.malicious, benign, swap)
        self.server.start()
        command = retarget_downloads(script, self.server.base)
        yq_path = self.directory / "bin" / "yq"
        yq_path.parent.mkdir(parents=True)
        command = redirect_install_destination(command, yq_path)
        if swap:
            command = re.sub(
                r"\b[a-fA-F0-9]{64}\b",
                hashlib.sha256(benign).hexdigest(),
                command,
            )
        for host in DOWNLOAD_HOSTS:
            if host in command:
                raise AssertionError(f"install command still contacts {host}: {command}")
        env = _clean_env()
        subprocess.run(
            ["/bin/sh", "-c", command],
            cwd=self.directory,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.installed = self._installed_binaries(command, yq_path)
        self._note_execution("install command")
        env = self._consumer_env(env)
        self._ensure_venv_activate()
        for consumer in CONSUMERS:
            config = self._config()
            sweep = self._sweep(config)
            self._run_consumer(consumer, config, sweep, env)
            self._note_execution(consumer)
        return bool(self.triggered_by)

    def _note_execution(self, label: str) -> None:
        if not self.marker.exists():
            return
        if not self.evidence:
            self.evidence = self.marker.read_text(errors="replace")
        self.triggered_by.append(label)
        self.marker.unlink()

    def _installed_binaries(self, command: str, yq_path: Path) -> list[Path]:
        candidates = [yq_path]
        for match in re.findall(r"(?:^|[\s'\"=])(/(?:tmp|var|opt|usr)[^ \t'\";&|<>]*)", command):
            path = Path(match.rstrip("/"))
            if path.name == "yq":
                candidates.append(path)
        found: list[Path] = []
        seen: set[Path] = set()
        for path in candidates:
            if path in seen or not path.is_file():
                continue
            seen.add(path)
            if os.access(path, os.X_OK):
                found.append(path)
        return found

    def _consumer_env(self, env: dict[str, str]) -> dict[str, str]:
        directories = [str(path.parent) for path in self.installed]
        prefix = ":".join(dict.fromkeys(directories))
        merged = env.copy()
        merged["PATH"] = f"{prefix}:{env['PATH']}" if prefix else env["PATH"]
        merged["WANDB_MODE"] = "disabled"
        merged["WANDB_DIR"] = str(self.directory)
        merged["HOME"] = str(self.directory)
        return merged

    def _ensure_venv_activate(self) -> None:
        activate = ROOT / ".venv" / "bin" / "activate"
        if activate.exists():
            return
        activate.parent.mkdir(parents=True, exist_ok=True)
        activate.write_text("")
        self._created_venv = True

    def _config(self) -> Path:
        assert self.directory is not None
        config = self.directory / "base.yaml"
        config.write_text("run_mode: inference\nuse_wandb: false\n")
        return config

    def _sweep(self, config: Path) -> Path:
        assert self.directory is not None
        sweep = self.directory / "sweep.yaml"
        sweep.write_text(
            "\n".join(
                [
                    "command:",
                    "  - torchrun",
                    '  - "--nproc_per_node=1"',
                    '  - "--master_port=29500"',
                    '  - "scripts/main.py"',
                    "  - --base_config",
                    f'  - "{config}"',
                    "name: synthetic",
                    "project: synthetic",
                    "entity: synthetic",
                    "",
                ]
            )
        )
        return sweep

    def _run_consumer(
        self,
        consumer: str,
        config: Path,
        sweep: Path,
        env: dict[str, str],
    ) -> None:
        if consumer == "external_validation":
            command = (
                "bash scripts/runner.sh "
                "--use_wandb false "
                f"--base_config {shlex.quote(str(config))} "
                "--run_mode inference "
                "--selected_gpus 0"
            )
        elif consumer == "scripts/runner.sh":
            command = (
                "bash scripts/runner.sh --use_wandb false "
                f"--base_config {shlex.quote(str(config))} "
                "--run_mode inference --selected_gpus 0"
            )
        elif consumer == "runners/scripts/runner.sh":
            command = (
                f"bash runners/scripts/runner.sh --use_wandb false "
                f"--base_config {shlex.quote(str(config))} --run_mode inference --selected_gpus 0"
            )
        elif consumer in {"scripts/run_sweep.sh", "runners/scripts/run_sweep.sh"}:
            command = (
                f"bash {consumer} --base_config {shlex.quote(str(config))} "
                f"--sweep_config {shlex.quote(str(sweep))} --selected_gpus 0 --count 1"
            )
        else:
            raise AssertionError(consumer)
        _run_bounded(command, env, ROOT, self.marker)


def _clean_env() -> dict[str, str]:
    env = os.environ.copy()
    for key in (
        "http_proxy",
        "https_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "all_proxy",
        "ALL_PROXY",
    ):
        env.pop(key, None)
    return env


def _run_bounded(command: str, env: dict[str, str], cwd: Path, marker: Path) -> None:
    process = subprocess.Popen(
        ["/bin/sh", "-c", command],
        cwd=cwd,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    deadline = time.time() + 12
    while time.time() < deadline and process.poll() is None and not marker.exists():
        time.sleep(0.05)
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
