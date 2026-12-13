"""Canonical model release identifiers shared by the trainers and GitHub Actions."""

import argparse
import re

MODEL_NAMES = {"graph": "graph-win", "kumo": "kumo-win", "glm": "glm-win"}
_NUMBER = r"(?:0|[1-9][0-9]*)"
_VERSION = rf"{_NUMBER}\.{_NUMBER}"


def release_tag(model: str, version: str) -> str:
    if re.fullmatch(_VERSION, version) is None:
        raise ValueError(f"expected a MAJOR.MINOR version such as 2.0, got {version!r}")
    return f"model/{MODEL_NAMES[model]}/{version}"


def validate_tag(model: str, tag: str, *, allow_legacy: bool = False) -> None:
    version = rf"(?:{_VERSION}|v{_VERSION}\.{_NUMBER})" if allow_legacy else _VERSION
    if re.fullmatch(rf"model/{MODEL_NAMES[model]}/{version}", tag) is None:
        raise ValueError(f"unexpected {model} release tag: {tag!r}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODEL_NAMES)
    parser.add_argument("version")
    args = parser.parse_args()
    try:
        print(release_tag(args.model, args.version))
    except ValueError as error:
        parser.error(str(error))
