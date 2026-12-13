"""Verify the single-tick input and the shared replay training entry point."""

import json
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from dwp.cli.train import main
from dwp.data.planning import plan_matches, write_plan
from dwp.data.preparation import ReplayMatch
from dwp.graphs.parquet import save_graph_shard
from dwp.ml.glm import replay_states
from dwp.ml.glm_release import load_glm_model
from dwp.ml.glm_training import train_glm


@pytest.fixture
def snapshot(graph_snapshot):
    players = pl.concat(
        [
            graph_snapshot.players.with_columns(
                hero_id=pl.Series([i, 6 + i]),
                gold_net_worth=pl.Series([1000, 1200]),
                spent_souls=pl.Series([500, 500]),
            )
            for i in range(1, 7)
        ]
    )
    return replace(
        graph_snapshot,
        players=players,
        global_info=graph_snapshot.global_info.with_columns(
            hidden_king_lineup=pl.lit(list(range(1, 7))),
            archmother_lineup=pl.lit(list(range(7, 13))),
        ),
    )


def test_tick_keeps_draft_and_distinguishes_dead_from_unobserved(snapshot):
    death = replace(
        snapshot,
        players=snapshot.players.with_columns(
            is_alive=pl.col("is_alive") & (pl.col("hero_id") != 7)
        ),
    )
    missing = replace(snapshot, players=snapshot.players.filter(pl.col("hero_id") != 7))
    states = replay_states([snapshot, death, missing])
    assert states["archmother_alive"].to_list() == [6, 5, None]
    assert states["archmother_gold_net_worth"].to_list() == [7200, 7200, None]
    assert states["archmother_lineup"].to_list() == [list(range(7, 13))] * 3
    assert states["archmother_health_fraction"].to_list()[:2] == pytest.approx(
        [0.5, 2.5 / 6]
    )
    assert states["archmother_health_fraction"][2] is None
    assert states["hidden_king_walker_standing"].to_list() == [1] * 3
    assert "label" not in states.columns
    old = replace(
        snapshot,
        global_info=snapshot.global_info.drop(
            "archmother_lineup", "hidden_king_lineup"
        ),
    )
    assert replay_states([old])["archmother_lineup"].to_list() == [list(range(7, 13))]


def test_train_glm_on_prepared_replays_and_score_a_single_snapshot(
    snapshot, tmp_path, monkeypatch
):
    pytest.importorskip("glum")
    ids = list(range(101, 111))
    candidates = pl.DataFrame(
        {"match_id": ids, "replay_url": [f"demo-{mid}" for mid in ids]}
    )
    monkeypatch.setattr("dwp.data.planning.select_candidates", lambda **_: candidates)
    plan = plan_matches(matches=len(ids), workers=1, wave_pressure=False)
    matches = [
        ReplayMatch(
            mid,
            mid % 2,
            f"demo-{mid}",
            snapshot.build,
            300,
            [
                replace(
                    snapshot,
                    match_id=mid,
                    tick=t,
                    players=snapshot.players.with_columns(
                        gold_net_worth=pl.col("gold_net_worth")
                        + pl.col("team_num") * t * (mid % 3)
                    ),
                )
                for t in (100, 200)
            ],
        )
        for mid in ids
    ]
    root = tmp_path / "prepared"
    save_graph_shard(matches, root / "shard-0", plan, 0)
    write_plan(plan, tmp_path / "plan.json")
    bundle = tmp_path / "glm"
    main(
        [
            "--model",
            "glm",
            "--prepared-data",
            str(root),
            "--plan",
            str(tmp_path / "plan.json"),
            "--model-version",
            "2.0",
            "--output",
            str(bundle),
        ]
    )
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert manifest["dataset"]["plan_id"] == plan["plan_id"]
    splits = manifest["split"]["match_ids"]
    assert sorted(mid for subset in splits.values() for mid in subset) == ids
    assert manifest["fit"]["training_drafts"] == len(splits["train"])
    model = load_glm_model(bundle, expected_tag="model/glm-win/2.0")
    assert {
        "walker_standing",
        "barracks_standing",
        "shrine_standing",
        "patron_remaining_bars",
        "team_health_fraction",
    } <= model.coefficients.keys()
    assert model.intercept == 0 and min(model.coefficients.values()) >= 0
    prediction = model.predict(snapshot)
    assert prediction.equals(model.predict(replay_states([snapshot])))
    assert prediction.equals(model.predict(replace(snapshot, match_id=99999)))
    assert np.isclose(prediction.sum_horizontal().item(), 1)

    terminal = replace(matches[0], game_over_tick=200)
    with pytest.raises(ValueError, match="pre-victory"):
        train_glm(
            [terminal, *matches[1:]],
            tmp_path / "invalid",
            model_version="model/glm-win/2.0",
        )
