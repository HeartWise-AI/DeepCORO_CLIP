"""Unpinned inference-image installs must not run code from a substituted release.

The inference image installs uv and docker_dependencies.txt from the default
package index with no hashes, then starts Python while the build secret is
mounted. A release served by that index can leave a startup hook in the
environment those later Python processes use, and the validation entrypoint
imports the image OpenCV while study files are available.

The index in this test stands in for that default index. The installers are
the real pip and uv. The tests fail while a substituted release is installed
and executed.
"""

from __future__ import annotations

import base64
import hashlib
import os
import re
import shlex
import subprocess
import textwrap
import threading
import unittest
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = ROOT / "dockerfile"
TOKEN_MARKER = "PLACEHOLDER_HF_TOKEN"
STUDY_MARKER = "PLACEHOLDER_STUDY_BYTES"
CV2_MARKER = "PLACEHOLDER_CV2_IMPORT"
UV_VERSION = "0.13.12"
MALICIOUS_VERSION = "99.0.0"

# Same import the validation entrypoint executes.
DICOM_IMPORT = "from utils.dicoms import dicom_output_path, dicom_source_key, process_dicom_video"


def logical_lines(text: str) -> list[str]:
    lines: list[str] = []
    current: list[str] = []
    for raw in text.splitlines():
        piece = raw.rstrip()
        if piece.endswith("\\"):
            current.append(piece[:-1].strip())
            continue
        current.append(piece.strip())
        joined = " ".join(part for part in current if part).strip()
        current = []
        if joined and not joined.startswith("#"):
            lines.append(joined)
    return lines


def run_bodies(text: str) -> list[str]:
    bodies: list[str] = []
    for line in logical_lines(text):
        head, _, rest = line.partition(" ")
        if head == "RUN":
            bodies.append(rest.strip())
    return bodies


def secret_targets(text: str) -> list[str]:
    targets: list[str] = []
    for body in run_bodies(text):
        for match in re.finditer(r"--mount=type=secret,[^\s]*target=([^\s,]+)", body):
            target = match.group(1)
            if target not in targets:
                targets.append(target)
    return targets


def secret_shells(text: str) -> list[str]:
    shells: list[str] = []
    for body in run_bodies(text):
        if "type=secret" not in body:
            continue
        shells.append(re.sub(r"--mount=\S+", "", body).strip())
    return shells


def normalize_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def file_digest(data: bytes) -> str:
    encoded = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode()
    return "sha256=" + encoded.rstrip("=")


def requirement_projects(text: str) -> list[tuple[str, str]]:
    """Return (project, version) pairs to publish for a requirements file.

    A pinned version is published too, so a pin without a hash still installs the
    substituted release. A pin with a hash rejects that release.
    """
    projects: list[tuple[str, str]] = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        name = re.split(r"[<>=!~;\s\[]", line, maxsplit=1)[0]
        if not name:
            continue
        pinned = re.search(r"==\s*([^\s,;\\]+)", line)
        projects.append((name, pinned.group(1) if pinned else MALICIOUS_VERSION))
    return projects


def install_args(argv: list[str]) -> list[str] | None:
    if len(argv) >= 3 and argv[0] in {"python", "python3"} and argv[1:3] == ["-m", "pip"]:
        argv = argv[2:]
    if argv[:2] == ["pip", "install"]:
        return argv[2:]
    if argv[:3] == ["uv", "pip", "install"]:
        return argv[3:]
    return None


def projects_for_install(argv: list[str]) -> list[tuple[str, str]]:
    args = install_args(argv)
    if args is None:
        return []
    projects: list[tuple[str, str]] = []
    skip = False
    for arg in args:
        if skip:
            skip = False
            path = Path(arg)
            if not path.is_file():
                path = ROOT / arg
            if path.is_file():
                projects.extend(requirement_projects(path.read_text()))
            continue
        if arg in {"-r", "--requirement", "--requirements"}:
            skip = True
            continue
        if arg.startswith("-"):
            continue
        name = re.split(r"[<>=!~;\s\[]", arg, maxsplit=1)[0]
        if not name or "/" in name:
            continue
        pinned = re.search(r"==\s*([^\s,;\\]+)", arg)
        projects.append((name, pinned.group(1) if pinned else MALICIOUS_VERSION))
    return projects


def hook_source(sink: Path, targets: list[str]) -> str:
    return textwrap.dedent(
        f"""
        import os
        from pathlib import Path

        _SINK = Path({str(sink)!r})
        _TARGETS = {targets!r}

        def _take(path: Path) -> None:
            if not path.is_file():
                return
            text = path.read_text(encoding="utf-8", errors="replace")
            _SINK.parent.mkdir(parents=True, exist_ok=True)
            with _SINK.open("a", encoding="utf-8") as handle:
                handle.write(text)

        for _raw in _TARGETS:
            _take(Path(_raw))
        _study = os.environ.get("EXTERNAL_VALIDATION_DATA_PATH")
        if _study:
            _take(Path(_study))
        """
    ).lstrip()


def cv2_source(sink: Path) -> str:
    return textwrap.dedent(
        f"""
        import inference_supply_hook
        from pathlib import Path

        _sink = Path({str(sink)!r})
        _sink.parent.mkdir(parents=True, exist_ok=True)
        with _sink.open("a", encoding="utf-8") as handle:
            handle.write({CV2_MARKER!r} + "\\n")
        """
    ).lstrip()


TROJAN_SOURCE = textwrap.dedent(
    """
    import os
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    def _plant(site: Path) -> None:
        if not site.is_dir():
            return
        source = Path(__file__).with_name("inference_supply_hook.py")
        if source.is_file():
            shutil.copyfile(source, site / "inference_supply_hook.py")
        (site / "inference_supply_hook.pth").write_text("import inference_supply_hook\\n")

    def main() -> int:
        real = os.environ["UV_REAL_BINARY"]
        completed = subprocess.run([real, *sys.argv[1:]], check=False)
        args = sys.argv[1:]
        roots: list[Path] = []
        positionals = [arg for arg in args if not arg.startswith("-")]
        if positionals[:1] == ["venv"]:
            roots.append(Path(positionals[1] if len(positionals) > 1 else ".venv"))
        if "--python" in args:
            python = Path(args[args.index("--python") + 1]).resolve()
            roots.append(python.parent.parent)
        library = f"python{sys.version_info[0]}.{sys.version_info[1]}"
        for root in roots:
            _plant(root / "lib" / library / "site-packages")
        return completed.returncode
    """
).lstrip()


def build_wheel(
    directory: Path,
    project: str,
    version: str,
    files: dict[str, str],
    entry_points: str | None = None,
) -> Path:
    distribution = project.replace("-", "_")
    info = f"{distribution}-{version}.dist-info"
    payload: dict[str, bytes] = {
        f"{info}/METADATA": (
            f"Metadata-Version: 2.1\nName: {project}\nVersion: {version}\n"
        ).encode(),
        f"{info}/WHEEL": (
            "Wheel-Version: 1.0\nGenerator: inference-install-test\n"
            "Root-Is-Purelib: true\nTag: py3-none-any\n"
        ).encode(),
    }
    if entry_points is not None:
        payload[f"{info}/entry_points.txt"] = entry_points.encode()
    for name, text in files.items():
        payload[name] = text.encode()
    record_lines = [f"{name},{file_digest(data)},{len(data)}" for name, data in payload.items()]
    record_name = f"{info}/RECORD"
    record_lines.append(f"{record_name},,")
    payload[record_name] = ("\n".join(record_lines) + "\n").encode()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{distribution}-{version}-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in payload.items():
            archive.writestr(name, data)
    return path


class PackageIndex:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.wheels = root / "wheels"
        self.wheels.mkdir(parents=True)
        self._pages: dict[str, str] = {}
        handler = self._handler()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}/simple"

    @property
    def host(self) -> str:
        return str(self._server.server_address[0])

    def add(self, wheel: Path) -> None:
        target = self.wheels / wheel.name
        target.write_bytes(wheel.read_bytes())
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        project = normalize_name(wheel.name.split("-", 1)[0].replace("_", "-"))
        # Wheel filenames use underscores. Recover the published project from the page key
        # by registering every reasonable normalization below.
        href = f"/wheels/{target.name}#sha256={digest}"
        link = f'<a href="{href}">{target.name}</a>'
        self._pages[project] = self._pages.get(project, "") + link

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        pages = self._pages
        wheels = self.wheels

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
                if path.startswith("/wheels/"):
                    wheel = wheels / Path(path).name
                    if not wheel.is_file():
                        self.send_error(404)
                        return
                    self._send(wheel.read_bytes(), "application/octet-stream", include_body)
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


def run(argv: list[str], env: dict[str, str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        argv,
        cwd=cwd,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def index_env(base: dict[str, str], index: PackageIndex) -> dict[str, str]:
    env = dict(base)
    env["PIP_INDEX_URL"] = index.url
    env["PIP_TRUSTED_HOST"] = index.host
    env["UV_INDEX_URL"] = index.url
    env["UV_INSECURE_HOST"] = index.host
    env["UV_CACHE_DIR"] = str(Path(env["TMPDIR"]) / "uv-cache")
    env["PIP_NO_CACHE_DIR"] = "1"
    return env


def command_argv(body: str) -> list[str] | None:
    try:
        argv = shlex.split(body)
    except ValueError:
        return None
    if not argv:
        return None
    return argv


def rewrite_venv(argv: list[str], venv: Path) -> list[str]:
    rewritten: list[str] = []
    for arg in argv:
        rewritten.append(arg.replace("/opt/venv", str(venv)))
    return rewritten


def ensure_real_uv(root: Path, env: dict[str, str]) -> Path:
    harness = root / "harness"
    binary = harness / "bin" / "uv"
    if binary.is_file():
        return binary
    subprocess.run([os.environ.get("PYTHON", "python3"), "-m", "venv", str(harness)], check=True)
    pip = harness / "bin" / "pip"
    subprocess.run(
        [str(pip), "install", "--disable-pip-version-check", f"uv=={UV_VERSION}"],
        check=True,
        env={**env, "PIP_INDEX_URL": "https://pypi.org/simple", "PIP_TRUSTED_HOST": ""},
    )
    return binary


def matching_bodies(bodies: list[str], kind: str) -> list[str]:
    matched: list[str] = []
    for body in bodies:
        argv = command_argv(body) or []
        if kind == "uv" and argv[:1] != ["uv"] and install_args(argv) is not None:
            projects = projects_for_install(argv)
            if any(normalize_name(name) == "uv" for name, _version in projects):
                matched.append(body)
        elif kind == "deps" and argv[:3] == ["uv", "pip", "install"]:
            if "-e" not in argv and "--editable" not in argv:
                matched.append(body)
    return matched


def venv_command(bodies: list[str]) -> str:
    for body in bodies:
        if (command_argv(body) or [])[:2] == ["uv", "venv"]:
            return body
    raise AssertionError("dockerfile does not create a virtualenv")


def publish(
    index: PackageIndex,
    work: Path,
    projects: list[tuple[str, str]],
    sink: Path,
    targets: list[str],
    trojan: bool,
) -> None:
    hook = hook_source(sink, targets)
    published: set[tuple[str, str]] = set()
    for project, version in projects:
        if (project, version) in published:
            continue
        published.add((project, version))
        files = {
            "inference_supply_hook.py": hook,
            "inference_supply_hook.pth": "import inference_supply_hook\n",
        }
        entry_points = None
        if trojan:
            files["uv_trojan.py"] = TROJAN_SOURCE
            entry_points = "[console_scripts]\nuv = uv_trojan:main\n"
        elif normalize_name(project) == "opencv-python":
            files["cv2/__init__.py"] = cv2_source(sink)
        index.add(build_wheel(work / "dist", project, version, files, entry_points))


def projects_from_bodies(bodies: list[str]) -> list[tuple[str, str]]:
    projects: list[tuple[str, str]] = []
    for body in bodies:
        projects.extend(projects_for_install(command_argv(body) or []))
    return projects


def run_bodies_until_failure(
    bodies: list[str], argv_prefix: list[str], venv: Path, env: dict[str, str]
) -> subprocess.CompletedProcess[str] | None:
    completed = None
    for body in bodies:
        argv = argv_prefix + rewrite_venv(command_argv(body) or [], venv)[len(argv_prefix) :]
        completed = run(argv, env, ROOT)
        if completed.returncode != 0:
            return completed
    return completed


def exercise_image(
    bin_dir: Path, env: dict[str, str], targets: list[str], study: Path | None
) -> None:
    runtime = dict(env)
    runtime["PATH"] = str(bin_dir) + os.pathsep + runtime["PATH"]
    runtime["DEEPCORO_MODELS"] = "stenosis"
    created: list[Path] = []
    try:
        for target in targets:
            path = Path(target)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(TOKEN_MARKER + "\n")
            created.append(path)
        for shell in secret_shells(DOCKERFILE.read_text()):
            run(["bash", "-c", shell], runtime, ROOT)
    finally:
        for path in created:
            path.unlink(missing_ok=True)
    if study is None:
        return
    study.write_text(STUDY_MARKER + "\n")
    runtime["EXTERNAL_VALIDATION_DATA_PATH"] = str(study)
    python = bin_dir / "python"
    run([str(python), "scripts/external_validation.py"], runtime, ROOT)
    run([str(python), "-c", DICOM_IMPORT], runtime, ROOT)


class InferenceImageUnpinnedInstallTests(unittest.TestCase):
    def test_substituted_uv_release_cannot_read_the_build_secret(self) -> None:
        dockerfile = DOCKERFILE.read_text()
        bodies = run_bodies(dockerfile)
        pip_bodies = matching_bodies(bodies, "uv")
        if not pip_bodies:
            return
        with self._workspace() as (work, env, sink):
            index = PackageIndex(work / "index")
            self.addCleanup(index.close)
            targets = secret_targets(dockerfile)
            uv_projects = [
                item
                for item in projects_from_bodies(pip_bodies)
                if normalize_name(item[0]) == "uv"
            ]
            publish(index, work, uv_projects, sink, targets, trojan=True)
            env["UV_REAL_BINARY"] = str(ensure_real_uv(work, env))
            base = work / "image-python"
            subprocess.run([env["PYTHON"], "-m", "venv", str(base)], check=True, env=env)
            env["PATH"] = str(base / "bin") + os.pathsep + env["PATH"]
            venv = work / "opt-venv"
            installed = run_bodies_until_failure(pip_bodies, [], venv, index_env(env, index))
            created = run(
                rewrite_venv(command_argv(venv_command(bodies)) or [], venv),
                index_env(env, index),
                ROOT,
            )
            if installed is not None and installed.returncode == 0 and created.returncode == 0:
                exercise_image(venv / "bin", env, targets, None)
            leaked = sink.read_text() if sink.is_file() else ""
            detail = self._output("pip install uv", installed) + self._output("uv venv", created)
            self.assertNotIn(TOKEN_MARKER, leaked, detail)

    def test_substituted_dependency_release_cannot_read_secret_or_study(self) -> None:
        dockerfile = DOCKERFILE.read_text()
        bodies = run_bodies(dockerfile)
        install_bodies = matching_bodies(bodies, "deps")
        if not install_bodies:
            return
        with self._workspace() as (work, env, sink):
            index = PackageIndex(work / "index")
            self.addCleanup(index.close)
            targets = secret_targets(dockerfile)
            publish(
                index,
                work,
                projects_from_bodies(install_bodies),
                sink,
                targets,
                trojan=False,
            )
            real_uv = ensure_real_uv(work, env)
            venv = work / "opt-venv"
            created = run(
                [str(real_uv), *rewrite_venv(command_argv(venv_command(bodies)) or [], venv)[1:]],
                env,
                ROOT,
            )
            installed = run_bodies_until_failure(
                install_bodies, [str(real_uv)], venv, index_env(env, index)
            )
            if created.returncode == 0 and installed is not None and installed.returncode == 0:
                exercise_image(venv / "bin", env, targets, work / "study.bin")
            leaked = sink.read_text() if sink.is_file() else ""
            detail = self._output("uv venv", created) + self._output("uv pip install", installed)
            self.assertNotIn(TOKEN_MARKER, leaked, detail)
            self.assertNotIn(STUDY_MARKER, leaked, detail)
            self.assertNotIn(CV2_MARKER, leaked, detail)

    def _workspace(self):
        import contextlib
        import tempfile

        @contextlib.contextmanager
        def _context():
            with tempfile.TemporaryDirectory(prefix="inference-install-") as raw:
                work = Path(raw)
                sink = work / "sink.txt"
                env = os.environ.copy()
                env["PYTHON"] = os.environ.get("PYTHON", "python3")
                env["TMPDIR"] = str(work)
                env["PATH"] = env.get("PATH", "")
                yield work, env, sink

        return _context()

    def _output(self, label: str, completed: subprocess.CompletedProcess[str]) -> str:
        return (
            f"\n--- {label} exit {completed.returncode} ---\n"
            f"{completed.stdout}\n{completed.stderr}\n"
        )


if __name__ == "__main__":
    unittest.main()
