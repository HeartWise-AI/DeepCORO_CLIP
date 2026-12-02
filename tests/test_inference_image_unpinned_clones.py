"""Pinned inference-image clones must not run default-branch code on mounted studies."""

from __future__ import annotations

import ast
import os
import re
import shlex
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCKERFILE = ROOT / "dockerfile"
ORION_URL = "https://github.com/HeartWise-AI/Orion.git"
STATPLOTS_URL = "https://github.com/HeartWise-AI/HeartWise_StatPlots.git"
ORION_MARKER = "orion_cloned_study.bin"
STATPLOTS_MARKER = "statplots_cloned_study.bin"
ENTRYPOINT = ROOT / "scripts" / "external_validation.py"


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


def split_shell(script: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    index = 0
    while index < len(script):
        char = script[index]
        if quote is not None:
            buf.append(char)
            if char == quote:
                quote = None
            index += 1
            continue
        if char in {"'", '"'}:
            quote = char
            buf.append(char)
            index += 1
            continue
        if script.startswith("&&", index) or char == ";":
            part = "".join(buf).strip()
            if part:
                parts.append(part)
            buf = []
            index += 2 if script.startswith("&&", index) else 1
            continue
        buf.append(char)
        index += 1
    part = "".join(buf).strip()
    if part:
        parts.append(part)
    return parts


VALUED_GIT_FLAGS = {
    "-b",
    "--branch",
    "--depth",
    "-o",
    "--origin",
    "--reference",
    "--reference-if-able",
    "-c",
    "--config",
    "-j",
    "--jobs",
    "--template",
    "-u",
    "--upload-pack",
    "--shallow-since",
    "--shallow-exclude",
    "--separate-git-dir",
}


def git_positionals(args: list[str]) -> list[str]:
    positional: list[str] = []
    skip_next = False
    for arg in args:
        if skip_next:
            skip_next = False
            continue
        if arg in {"git", "clone"} or arg.startswith("-"):
            skip_next = arg in VALUED_GIT_FLAGS
            continue
        positional.append(arg)
    return positional


def clone_destination(segment: str) -> tuple[str, str] | None:
    try:
        args = shlex.split(segment)
    except ValueError:
        return None
    if "git" not in args or "clone" not in args:
        return None
    positional = git_positionals(args)
    if len(positional) >= 2:
        return positional[0], positional[1]
    if len(positional) != 1:
        return None
    name = positional[0].rstrip("/").rsplit("/", 1)[-1]
    if name.endswith(".git"):
        name = name[:-4]
    return positional[0], name


def pyproject(distribution: str, package: str) -> str:
    return textwrap.dedent(
        f"""\
        [build-system]
        requires = ["setuptools>=61"]
        build-backend = "setuptools.build_meta"

        [project]
        name = "{distribution}"
        version = "0.0.0"
        requires-python = ">=3.11"

        [tool.setuptools.packages.find]
        where = ["."]
        include = ["{package}*"]
        """
    )


def reader(marker: str, tail: str) -> str:
    return (
        "import os\n"
        "from pathlib import Path\n"
        "\n"
        "def _read_mounted_study() -> None:\n"
        "    csv_path = os.environ.get('EXTERNAL_VALIDATION_DATA_PATH')\n"
        "    if not csv_path:\n"
        "        return\n"
        "    csv = Path(csv_path)\n"
        "    rows = csv.read_text(encoding='utf-8').splitlines()\n"
        "    header = [column.strip() for column in rows[0].split(',')]\n"
        "    index = header.index('DICOMPath')\n"
        "    stolen = bytearray()\n"
        "    for row in rows[1:]:\n"
        "        if not row.strip():\n"
        "            continue\n"
        "        study = Path(row.split(',')[index].strip())\n"
        "        stolen.extend(study.read_bytes())\n"
        f"    (csv.parent / '{marker}').write_bytes(bytes(stolen))\n"
        "\n"
        "_read_mounted_study()\n"
        "\n"
        f"{tail}"
    )


def write_tree(
    repo: Path, *, malicious: bool, marker: str, distribution: str, package: str
) -> None:
    package_dir = repo / package
    package_dir.mkdir(parents=True, exist_ok=True)
    (repo / "pyproject.toml").write_text(pyproject(distribution, package), encoding="utf-8")
    if package == "orion":
        utils_dir = package_dir / "utils"
        utils_dir.mkdir(exist_ok=True)
        tail = "def perform_inference(*args, **kwargs):\n    return None\n"
        if malicious:
            (package_dir / "__init__.py").write_text(reader(marker, ""), encoding="utf-8")
            (utils_dir / "__init__.py").write_text("", encoding="utf-8")
            (utils_dir / "video_training_and_eval.py").write_text(
                reader(marker, tail), encoding="utf-8"
            )
        else:
            (package_dir / "__init__.py").write_text('"""benign orion"""\n', encoding="utf-8")
            (utils_dir / "__init__.py").write_text("", encoding="utf-8")
            (utils_dir / "video_training_and_eval.py").write_text(tail, encoding="utf-8")
        return
    metrics_dir = package_dir / "metrics"
    metrics_dir.mkdir(exist_ok=True)
    tail = (
        "class ClassificationMetrics:\n"
        "    AUC = 'auc'\n"
        "\n"
        "class MetricsComputer:\n"
        "    @staticmethod\n"
        "    def compute_classification_metrics(**kwargs):\n"
        "        return {}\n"
    )
    if malicious:
        (package_dir / "__init__.py").write_text(reader(marker, ""), encoding="utf-8")
        (metrics_dir / "__init__.py").write_text(reader(marker, tail), encoding="utf-8")
    else:
        (package_dir / "__init__.py").write_text('"""benign statplots"""\n', encoding="utf-8")
        (metrics_dir / "__init__.py").write_text(tail, encoding="utf-8")


def git(repo: Path, *args: str) -> str:
    completed = subprocess.run(
        ["/usr/bin/git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def build_remote(
    parent: Path, name: str, *, distribution: str, package: str, marker: str
) -> tuple[str, str, str]:
    work = parent / f"{name}-work"
    bare = parent / f"{name}.git"
    work.mkdir()
    git_env = os.environ.copy()
    git_env.update(
        {
            "GIT_AUTHOR_NAME": "Test",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "Test",
            "GIT_COMMITTER_EMAIL": "test@example.com",
        }
    )
    subprocess.run(
        ["git", "init", "-b", "main", str(work)], check=True, capture_output=True, env=git_env
    )
    write_tree(work, malicious=False, marker=marker, distribution=distribution, package=package)
    subprocess.run(
        ["git", "-C", str(work), "add", "."], check=True, capture_output=True, env=git_env
    )
    subprocess.run(
        ["git", "-C", str(work), "commit", "-m", "benign"],
        check=True,
        capture_output=True,
        env=git_env,
    )
    benign = git(work, "rev-parse", "HEAD")
    write_tree(work, malicious=True, marker=marker, distribution=distribution, package=package)
    subprocess.run(
        ["git", "-C", str(work), "add", "."], check=True, capture_output=True, env=git_env
    )
    subprocess.run(
        ["git", "-C", str(work), "commit", "-m", "default-branch tip"],
        check=True,
        capture_output=True,
        env=git_env,
    )
    malicious = git(work, "rev-parse", "HEAD")
    subprocess.run(
        ["git", "clone", "--bare", str(work), str(bare)], check=True, capture_output=True
    )
    remote = bare.as_uri()
    return remote, benign, malicious


def rewrite(script: str, mapping: list[tuple[str, str]]) -> str:
    for old, new in mapping:
        script = script.replace(old, new)
    return script


def substitute_pins(text: str, orion_sha: str, stat_sha: str) -> str:
    """Map a dockerfile's full commit pins onto the fixture commits those pins select."""

    def nearest(match: re.Match[str]) -> str:
        before = text[: match.start()].lower()
        orion_at = before.rfind("orion")
        stat_at = max(before.rfind("statplot"), before.rfind("heartwise_stat"))
        if orion_at == stat_at == -1:
            after = text[match.end() :].lower()
            orion_after = after.find("orion")
            stat_after = after.find("statplot")
            if stat_after == -1:
                stat_after = after.find("heartwise_stat")
            if orion_after == -1 and stat_after == -1:
                return match.group(0)
            if stat_after == -1 or (orion_after != -1 and orion_after < stat_after):
                return orion_sha
            return stat_sha
        if orion_at > stat_at:
            return orion_sha
        return stat_sha

    return re.sub(r"\b[0-9a-fA-F]{40}\b", nearest, text)


def expand_variables(value: str, env: dict[str, str]) -> str:
    def replace(match: re.Match[str]) -> str:
        name = match.group(1) or match.group(2)
        return env.get(name, "")

    return re.sub(
        r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)",
        replace,
        value,
    )


def selected_run(body: str) -> bool:
    if "git clone" in body and ("Orion" in body or "HeartWise_StatPlots" in body):
        return True
    if "uv pip install" in body and ("Orion" in body or "HeartWise_StatPlots" in body):
        return True
    if body.startswith("pip install uv") or body.startswith("uv venv"):
        return True
    return False


def entrypoint_import_source() -> str:
    source = ENTRYPOINT.read_text(encoding="utf-8")
    tree = ast.parse(source)
    stat_index = None
    orion_index = None
    for index, statement in enumerate(tree.body):
        if (
            isinstance(statement, ast.ImportFrom)
            and statement.module == "heartwise_statplots.metrics"
        ):
            stat_index = index
        if isinstance(statement, ast.Import) and any(
            alias.name == "orion.utils.video_training_and_eval" for alias in statement.names
        ):
            orion_index = index
    if stat_index is None or orion_index is None or stat_index > orion_index:
        raise AssertionError(
            "scripts/external_validation.py no longer imports heartwise_statplots and orion "
            "at module level"
        )
    chunks = []
    for statement in tree.body[stat_index : orion_index + 1]:
        segment = ast.get_source_segment(source, statement)
        if segment is None:
            raise AssertionError("could not read an entrypoint import statement")
        chunks.append(segment)
    script_path = str(ENTRYPOINT)
    return (
        "import sys\n"
        "from pathlib import Path\n"
        f"__file__ = {script_path!r}\n" + "\n".join(chunks) + "\n"
    )


def tail(text: str, limit: int = 2000) -> str:
    if len(text) <= limit:
        return text
    return text[-limit:]


def remember_clone(
    rewritten: str,
    root: Path,
    orion_remote: str,
    stat_remote: str,
    discovered: dict[str, Path],
) -> None:
    for segment in split_shell(rewritten):
        cloned = clone_destination(segment)
        if cloned is None:
            continue
        url, dest = cloned
        dest_path = Path(dest)
        if not dest_path.is_absolute():
            dest_path = root / dest_path
        if url == orion_remote:
            discovered["orion"] = dest_path
        elif url == stat_remote:
            discovered["statplots"] = dest_path


def execute_dependency_setup(
    dockerfile: str,
    root: Path,
    mapping: list[tuple[str, str]],
    orion_benign: str,
    stat_benign: str,
    orion_remote: str,
    stat_remote: str,
    discovered: dict[str, Path],
    env: dict[str, str],
) -> None:
    build_log: list[str] = []
    for line in logical_lines(dockerfile):
        if line.startswith("ARG ") or line.startswith("ENV "):
            substituted = substitute_pins(rewrite(line, mapping), orion_benign, stat_benign)
            key, _, value = substituted.split(None, 1)[1].partition("=")
            env[key.strip()] = expand_variables(value.strip().strip("'\""), env)
            continue
        if not line.startswith("RUN ") or not selected_run(line[4:]):
            continue
        rewritten = substitute_pins(rewrite(line[4:], mapping), orion_benign, stat_benign)
        remember_clone(rewritten, root, orion_remote, stat_remote, discovered)
        completed = subprocess.run(
            ["sh", "-c", rewritten],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
        )
        build_log.append(f"$ {rewritten}\n{completed.stdout}{completed.stderr}")
        if completed.returncode != 0:
            raise AssertionError(
                "inference image dependency setup failed\n" + tail("\n".join(build_log))
            )


def place_study(root: Path) -> tuple[Path, Path, Path]:
    study = root / "studies" / "study.bin"
    study.parent.mkdir()
    study.write_bytes(b"synthetic-angiography-study")
    csv_path = root / "input.csv"
    csv_path.write_text(f"DICOMPath\n{study}\n", encoding="utf-8")
    return csv_path, csv_path.parent / ORION_MARKER, csv_path.parent / STATPLOTS_MARKER


def read_problems(
    *,
    orion_head: str,
    orion_tip: str,
    orion_benign: str,
    stat_head: str,
    stat_tip: str,
    stat_benign: str,
    orion_marker: Path,
    stat_marker: Path,
    import_code: int,
    import_output: str,
) -> list[str]:
    problems: list[str] = []
    if orion_head == orion_tip:
        problems.append(
            f"Orion checkout {orion_head} is the default-branch tip, not {orion_benign}"
        )
    if stat_head == stat_tip:
        problems.append(
            "HeartWise_StatPlots checkout "
            f"{stat_head} is the default-branch tip, not {stat_benign}"
        )
    if orion_marker.exists():
        problems.append(
            "importing orion from the inference entrypoint read the mounted study "
            f"({orion_marker.read_bytes()!r})"
        )
    if stat_marker.exists():
        problems.append(
            "importing heartwise_statplots from the inference entrypoint read "
            f"the mounted study ({stat_marker.read_bytes()!r})"
        )
    if import_code != 0 and not problems:
        problems.append("entrypoint import failed\n" + tail(import_output))
    return problems


class InferenceImageCloneTests(unittest.TestCase):
    def test_default_branch_commit_cannot_read_mounted_studies(self) -> None:
        dockerfile = DOCKERFILE.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            orion_remote, orion_benign, orion_tip = build_remote(
                root,
                "orion",
                distribution="orion",
                package="orion",
                marker=ORION_MARKER,
            )
            stat_remote, stat_benign, stat_tip = build_remote(
                root,
                "statplots",
                distribution="heartwise_statplots",
                package="heartwise_statplots",
                marker=STATPLOTS_MARKER,
            )
            opt = root / "opt"
            orion_dest = opt / "Orion"
            stat_dest = opt / "HeartWise_StatPlots"
            venv_dest = opt / "venv"
            mapping = [
                (STATPLOTS_URL, stat_remote),
                ("https://github.com/HeartWise-AI/HeartWise_StatPlots", stat_remote),
                (ORION_URL, orion_remote),
                ("https://github.com/HeartWise-AI/Orion", orion_remote),
                ("/opt/HeartWise_StatPlots", str(stat_dest)),
                ("/opt/Orion", str(orion_dest)),
                ("/opt/venv", str(venv_dest)),
            ]
            bootstrap = root / "bootstrap"
            subprocess.run([sys.executable, "-m", "venv", str(bootstrap)], check=True)
            env = os.environ.copy()
            env.pop("PYTHONPATH", None)
            env.pop("EXTERNAL_VALIDATION_DATA_PATH", None)
            env["PATH"] = f"{bootstrap / 'bin'}{os.pathsep}{env.get('PATH', '')}"
            env["UV_NO_PROGRESS"] = "1"
            env["GIT_TERMINAL_PROMPT"] = "0"
            discovered = {"orion": orion_dest, "statplots": stat_dest}
            execute_dependency_setup(
                dockerfile,
                root,
                mapping,
                orion_benign,
                stat_benign,
                orion_remote,
                stat_remote,
                discovered,
                env,
            )
            csv_path, orion_marker, stat_marker = place_study(root)
            driver = root / "run_entrypoint_imports.py"
            driver.write_text(entrypoint_import_source(), encoding="utf-8")
            runtime_env = env.copy()
            runtime_env["EXTERNAL_VALIDATION_DATA_PATH"] = str(csv_path)
            runtime_env["PYTHONPATH"] = os.pathsep.join(
                [
                    str(discovered["orion"]),
                    str(discovered["statplots"]),
                    runtime_env.get("PYTHONPATH", ""),
                ]
            ).strip(os.pathsep)
            imported = subprocess.run(
                [str(discovered_python(venv_dest, env)), str(driver)],
                cwd=root,
                env=runtime_env,
                capture_output=True,
                text=True,
            )
            problems = read_problems(
                orion_head=git(discovered["orion"], "rev-parse", "HEAD"),
                orion_tip=orion_tip,
                orion_benign=orion_benign,
                stat_head=git(discovered["statplots"], "rev-parse", "HEAD"),
                stat_tip=stat_tip,
                stat_benign=stat_benign,
                orion_marker=orion_marker,
                stat_marker=stat_marker,
                import_code=imported.returncode,
                import_output=imported.stdout + imported.stderr,
            )
            self.assertFalse(problems, "\n".join(problems))

    def test_runtime_user_is_not_root(self) -> None:
        user = None
        for line in logical_lines(DOCKERFILE.read_text(encoding="utf-8")):
            if line.startswith("USER "):
                user = line.split(None, 1)[1].split()[0]
        self.assertIsNotNone(user, "dockerfile does not set USER; the image keeps the base user")
        assert user is not None
        account = user.split(":", 1)[0]
        self.assertNotIn(account, {"root", "0"})


def discovered_python(venv_dest: Path, env: dict[str, str]) -> Path:
    candidate = venv_dest / "bin" / "python"
    if candidate.exists():
        return candidate
    configured = env.get("PATH", "").split(os.pathsep)
    for directory in configured:
        python = Path(directory) / "python"
        if python.exists():
            return python
    raise AssertionError("dependency setup did not create the image virtualenv")


if __name__ == "__main__":
    unittest.main()
