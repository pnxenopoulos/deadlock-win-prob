"""Exercise the training command and the versioned GLM download contract."""

import json
from pathlib import Path

import polars as pl
import pytest

from dwp.cli.train import main
from dwp.data.glm_states import snapshots
from dwp.ml.glm_release import file_hash, load_glm_model, model_tag


@pytest.fixture
def event_players() -> pl.DataFrame:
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
    return pl.DataFrame(rows)


def test_train_and_load_versioned_glm(tmp_path: Path, event_players: pl.DataFrame):
    pytest.importorskip("glum")
    players = event_players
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


def test_glm_workflow_sampling(tmp_path, monkeypatch, event_players):
    pytest.importorskip("glum")
    records = event_players.with_columns(
        match_mode=pl.lit("Ranked"),
        game_mode=pl.lit("Normal"),
        match_outcome=pl.lit("TeamWin"),
    )
    # Three complete games plus an incomplete roster and a game without any
    # pre-victory states. The older file repeats the first three games.
    newer = tmp_path / "new.parquet"
    older = tmp_path / "old.parquet"
    pl.concat(
        [
            records.filter(pl.col("match_id") < 3),
            records.filter(pl.col("match_id") == 3).head(11),
            records.filter(pl.col("match_id") == 4).with_columns(
                duration_s=pl.lit(100, dtype=pl.Int64)
            ),
        ]
    ).write_parquet(newer)
    records.with_columns(
        match_mode=pl.when(pl.col("match_id") == 8)
        .then(pl.lit("Unranked"))
        .otherwise(pl.col("match_mode")),
        game_mode=pl.when(pl.col("match_id") == 9)
        .then(pl.lit("Sandbox"))
        .otherwise(pl.col("game_mode")),
    ).write_parquet(older)

    def files(days):
        assert days == 7
        return [str(newer), str(older)]

    monkeypatch.setattr("dwp.data.glm_sampling.recent_match_player_files", files)
    args = [
        "--model",
        "glm",
        "--days",
        "7",
        "--matches",
        "7",
        "--max-snapshots",
        "1",
        "--seed",
        "91",
    ]
    selections = []
    for run in ("first", "repeat"):
        bundle = tmp_path / run
        main([*args, "--output", str(bundle)])
        manifest = json.loads((bundle / "manifest.json").read_text())
        sources = manifest["dataset"]["sources"]
        selections.append(sources)
        assert set(sources[0]["match_ids"]) == {0, 1, 2}
        selected = [mid for source in sources for mid in source["match_ids"]]
        assert len(selected) == len(set(selected)) == 7
        assert set(selected) <= set(range(8))
        assert (
            manifest["split"]["train_matches"]
            == manifest["split"]["train_snapshots"]
            == 4
        )
        load_glm_model(bundle, expected_tag="model/glm-win/v1.0.0")
    assert selections[0] == selections[1]
    with pytest.raises(SystemExit):
        main([*args, "--match-modes", "Tutorial", "--output", str(tmp_path / "empty")])


@pytest.mark.parametrize("version", ["1.0.0", "v1", "v1.02.0", "../v1.0.0"])
def test_invalid_glm_version(version):
    with pytest.raises(ValueError, match="version"):
        model_tag(version)
