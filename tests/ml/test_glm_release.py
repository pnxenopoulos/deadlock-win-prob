"""Exercise the training command and the versioned GLM download contract."""

import json
from pathlib import Path

import polars as pl
import pytest

from dwp.cli.train import main
from dwp.data.glm_states import snapshots
from dwp.ml.glm_release import file_hash, load_glm_model, model_tag


def test_train_and_load_versioned_glm(tmp_path: Path):
    pytest.importorskip("glum")
    rows = []
    for game in range(10):
        for hero in range(1, 13):
            rows.append(
                {
                    "match_id": game,
                    "start_time": game,
                    "duration_s": 400,
                    "hero_id": hero + game,
                    "team": "Team0" if hero <= 6 else "Team1",
                    "winning_team": f"Team{game % 2}",
                    "stats.time_stamp_s": [180, 360],
                    "stats.net_worth": [500, 1000 + hero * game],
                    "stats.level": [1, 2],
                    "death_details.game_time_s": [170],
                    "death_details.death_duration_s": [20],
                    "objectives.destroyed_time_s": [200],
                    "objectives.team": ["Team0"],
                    "objectives.team_objective": ["Tier2Lane1"],
                }
            )
    players = pl.DataFrame(rows)
    dataset = tmp_path / "players.parquet"
    players.write_parquet(dataset)
    output = tmp_path / "bundle"
    args = [
        "--model",
        "glm",
        "--match-players",
        str(dataset),
        "--output",
        str(output),
        "--model-version",
        "v2.1.0",
    ]
    main(args)
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["dataset"]["sha256"] == file_hash(dataset)
    assert manifest["split"]["train_matches"] == 7
    assert json.loads((output / "metrics.json").read_text())["test"]["matches"] == 2
    tag = "model/glm-win/v2.1.0"
    model = load_glm_model(output, expected_tag=tag)
    assert model.intercept == 0 and "21" not in model.hero_weights
    assert model.predict(snapshots(players)).height == 20
    with pytest.raises(ValueError, match="tag"):
        load_glm_model(output, expected_tag="model/glm-win/v2.2.0")
    with pytest.raises(SystemExit):
        main(args)
    for filename in ("model.json", "metrics.json"):
        path = output / filename
        contents = path.read_bytes()
        path.write_bytes(contents + b" ")
        with pytest.raises(ValueError, match="checksum"):
            load_glm_model(output)
        path.write_bytes(contents)


@pytest.mark.parametrize("version", ["1.0.0", "v1", "v1.02.0", "../v1.0.0"])
def test_invalid_glm_version(version):
    with pytest.raises(ValueError, match="version"):
        model_tag(version)
