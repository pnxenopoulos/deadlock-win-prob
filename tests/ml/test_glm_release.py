"""Check release names and compatibility with the first published GLM."""

from pathlib import Path
from shutil import copytree

import pytest

from dwp import WinProbabilityModel
from dwp.ml.glm_release import load_glm_model
from dwp.ml.releases import MODEL_NAMES, release_tag, validate_tag


def test_historical_bundle_loads_and_checks_assets(tmp_path, graph_snapshot):
    tag = "model/glm-win/v1.0.0"
    bundle = tmp_path / "bundle"
    copytree(Path(__file__).resolve().parents[2] / "models/glm-win/v1.0.0", bundle)
    model = load_glm_model(bundle, expected_tag=tag)
    with pytest.raises(ValueError, match="game-clock"):
        WinProbabilityModel.load(bundle)
    assert model.intercept == 0
    with pytest.raises(ValueError, match="replay-trained"):
        model.predict(graph_snapshot)
    with pytest.raises(ValueError, match="tag"):
        load_glm_model(bundle, expected_tag="model/glm-win/2.0")
    for filename in ("model.json", "metrics.json"):
        path = bundle / filename
        contents = path.read_bytes()
        path.write_bytes(contents + b" ")
        with pytest.raises(ValueError, match="checksum"):
            load_glm_model(bundle)
        path.write_bytes(contents)


@pytest.mark.parametrize("model", MODEL_NAMES)
def test_release_tag(model):
    tag = release_tag(model, "12.10")
    assert tag == f"model/{MODEL_NAMES[model]}/12.10"
    validate_tag(model, tag)
    with pytest.raises(ValueError, match="tag"):
        validate_tag(model, f"model/{MODEL_NAMES[model]}/v1.2.0")
    named = release_tag(model, "1.0", "phantom-plus")
    assert named == f"model/{MODEL_NAMES[model]}-phantom-plus/v1.0"
    validate_tag(model, named)
    validate_tag(model, named, allow_legacy=True)
    with pytest.raises(ValueError, match="tag"):
        validate_tag(model, named.replace("/v", "/"))


@pytest.mark.parametrize(
    "name", ["../test", "my tag", "a/b", "x\ny", "-x", "a--b", "x.", "x$()"]
)
def test_invalid_named_release(name):
    with pytest.raises(ValueError, match="release name"):
        release_tag("glm", "1.0", name)
    with pytest.raises(ValueError, match="tag"):
        validate_tag("glm", f"model/glm-win-{name}/v1.0")


@pytest.mark.parametrize("version", ["1", "v1.0", "1.0.0", "v1.0.0", "1.02", "../1.0"])
def test_invalid_version(version):
    with pytest.raises(ValueError, match="version"):
        release_tag("glm", version)
