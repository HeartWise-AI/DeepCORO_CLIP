#!/usr/bin/env python3
"""Download heartwise/VasoVision (or another gated HF model) using api_key.json."""

import argparse
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

from huggingface_hub import snapshot_download

if __package__:
    from .download_pretrained_weights import verify_checksums
else:
    from download_pretrained_weights import verify_checksums

# Immutable HF commit + checkpoint sha256. External validation keeps or drops studies on
# VasoVision's labels, so the build must not install whatever the repo's branch serves.
PINNED_MODELS = {
    "heartwise/VasoVision": {
        "revision": "e8e5f76f371ea437c7f8232659555969e2884d8c",
        "sha256": {
            "vaso_vision.pt": "8c16997b8848a3a670168403e96f2d286b472aa8addad8e3012df48d4f14c65b"
        },
    },
}

COMMIT_SHA = re.compile(r"[0-9a-f]{40}")


def resolve_pin(repo: str, revision: str | None, sha256: list[str]) -> tuple[str, dict[str, str]]:
    """Return the commit SHA and checkpoint digests to download, from the CLI or PINNED_MODELS."""
    pinned = PINNED_MODELS.get(repo, {})
    revision = revision or pinned.get("revision")
    if not revision or not COMMIT_SHA.fullmatch(revision):
        raise ValueError(f"--revision must be a full 40-character commit SHA for {repo}")
    expected = {}
    for value in sha256:
        name, sep, digest = value.partition("=")
        digest = digest.lower()
        if not sep or not name or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"Expected FILE=SHA256, got {value!r}")
        expected[name] = digest
    expected = expected or pinned.get("sha256", {})
    if not expected:
        raise ValueError(f"--sha256 FILE=SHA256 is required for {repo}")
    return revision, expected


def unpinned_checkpoints(root: Path, expected: dict[str, str]) -> list[str]:
    return [
        str(path)
        for path in root.rglob("*.pt")
        if path.relative_to(root).parts[0] != ".cache"
        and path.relative_to(root).as_posix() not in expected
    ]


def install_verified_snapshot(staging: Path, local_dir: Path, expected: dict[str, str]) -> None:
    """Verify the staged snapshot and only then move its files into local_dir."""
    verify_checksums(staging, expected)
    unverified = unpinned_checkpoints(staging, expected)
    if unverified:
        raise RuntimeError(f"Snapshot has checkpoints without a recorded sha256: {unverified}")
    stale = unpinned_checkpoints(local_dir, expected)
    if stale:
        raise RuntimeError(f"{local_dir} holds checkpoints outside the pinned snapshot: {stale}")
    files = [
        path.relative_to(staging)
        for path in staging.rglob("*")
        if path.is_file() and path.relative_to(staging).parts[0] != ".cache"
    ]
    for rel in files:
        target = local_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(staging / rel), str(target))


def load_key(path: str = "api_key.json") -> str:
    with open(path) as f:
        data = json.load(f)
    key = data.get("HUGGING_FACE_API_KEY")
    if not key:
        raise KeyError(f"HUGGING_FACE_API_KEY not found in {path}")
    return key


def main() -> None:
    parser = argparse.ArgumentParser(description="Download gated HuggingFace model using api_key.json")
    parser.add_argument(
        "--repo",
        default="heartwise/VasoVision",
        help="Repo ID (default: heartwise/VasoVision)",
    )
    parser.add_argument(
        "--revision",
        help="Full commit SHA to download (default: the pinned commit for --repo)",
    )
    parser.add_argument(
        "--sha256",
        action="append",
        default=[],
        metavar="FILE=SHA256",
        help="Expected sha256 of a snapshot checkpoint; repeatable (default: pinned for --repo)",
    )
    parser.add_argument(
        "--local-dir",
        default="weights/VasoVision",
        help="Local directory to save the model (default: weights/VasoVision)",
    )
    parser.add_argument(
        "--api-key-path",
        default="api_key.json",
        help="Path to JSON file with HUGGING_FACE_API_KEY",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if local_dir already exists",
    )
    args = parser.parse_args()

    try:
        revision, expected = resolve_pin(args.repo, args.revision, args.sha256)
    except ValueError as error:
        parser.error(str(error))

    root = Path(__file__).resolve().parent.parent
    api_path = root / args.api_key_path
    local_dir = root / args.local_dir

    if not api_path.exists():
        print(f"Error: {api_path} not found", file=sys.stderr)
        sys.exit(1)

    def can_use(p: Path) -> bool:
        if p.exists():
            test = p / ".write_test"
            try:
                test.write_text("")
                test.unlink()
                return True
            except OSError:
                return False
        try:
            p.mkdir(parents=True, exist_ok=True)
            (p / ".write_test").write_text("")
            (p / ".write_test").unlink()
            return True
        except OSError:
            return False

    if not can_use(local_dir):
        fallback = root / "downloaded_VasoVision"
        if can_use(fallback):
            print(
                f"Cannot write to {local_dir} (e.g. Docker left weights/ owned by root).\n"
                f"Downloading to {fallback} instead.",
                file=sys.stderr,
            )
            local_dir = fallback
        else:
            print(
                f"Error: Cannot write to {local_dir}.\n"
                f"Fix ownership then re-run:\n  sudo chown -R $(whoami) {local_dir.parent}",
                file=sys.stderr,
            )
            sys.exit(1)

    token = load_key(str(api_path))
    used_fallback = local_dir != (root / args.local_dir)
    print(f"Downloading {args.repo}@{revision} to {local_dir}")
    with tempfile.TemporaryDirectory(prefix="vasovision-") as staging:
        snapshot_download(
            repo_id=args.repo,
            local_dir=staging,
            repo_type="model",
            revision=revision,
            token=token,
            force_download=args.force,
        )
        install_verified_snapshot(Path(staging), local_dir, expected)
    print(f"Done. Model saved under {local_dir}")
    if used_fallback:
        print(
            "To use with external_validation, fix ownership then move:\n"
            "  sudo chown -R $(whoami) weights\n"
            "  mkdir -p weights/VasoVision && mv downloaded_VasoVision/* weights/VasoVision/"
        )


if __name__ == "__main__":
    main()
