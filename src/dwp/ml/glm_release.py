"""Read and verify portable Deadlock GLM releases."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from dwp.ml.glm import WinGLM


def model_tag(version: str) -> str:
    number = r"(?:0|[1-9][0-9]*)"
    if re.fullmatch(rf"v{number}\.{number}\.{number}", version) is None:
        raise ValueError(f"expected a version such as v1.0.0, got {version!r}")
    return f"model/glm-win/{version}"


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def verify_bundle(bundle: Path, *, expected_tag: str | None = None) -> dict:
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    tag = manifest["model_version"]
    if (
        manifest["format_version"] != 1
        or manifest["target"] != "archmother_win"
        or tag != model_tag(tag.split("/")[-1])
        or (expected_tag is not None and tag != expected_tag)
    ):
        raise ValueError("unexpected GLM release tag, format or target")
    for filename in ("model.json", "metrics.json"):
        if file_hash(bundle / filename) != manifest["sha256"][filename]:
            raise ValueError(f"checksum mismatch for {filename}")
    return manifest


def load_glm_model(bundle: Path, *, expected_tag: str | None = None) -> WinGLM:
    """Load the checked coefficients for inference without the glum training extra."""
    from dwp.ml.glm import WinGLM

    verify_bundle(bundle, expected_tag=expected_tag)
    return WinGLM(**json.loads((bundle / "model.json").read_text(encoding="utf-8")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    verify_bundle(args.bundle, expected_tag=args.tag)
