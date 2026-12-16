"""Verify the single-tick input and the shared replay training entry point."""

import json
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from dwp import WinProbabilityModel
from dwp.cli.train import main
from dwp.data.planning import plan_matches, write_plan
from dwp.data.preparation import ReplayMatch
from dwp.graphs.bonuses import BONUS_FIELDS, SIDES
from dwp.graphs.parquet import save_graph_shard
from dwp.ml.glm import WinGLM, advantages, replay_states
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


def test_zipline_control_weights_lanes_equally_and_excludes_fixed_nodes(snapshot):
    # Archmother holds 3/4 of the first lane and 0/2 of the second.
    # Hidden King holds 0/4 and 1/2. Neutral nodes belong to neither team.
    nodes = pl.DataFrame(
        {
            "lane": [1, 1, 1, 1, 4, 4, 4, 4, None],
            "team_num": [3, 3, 3, 0, 2, 0, None, 2, 3],
            "capturable": [True] * 7 + [False, True],
        }
    )
    graph = replace(snapshot, ziplines=nodes)
    states = replay_states([graph])
    assert states["archmother_zipline_control"].item() == pytest.approx(0.375)
    assert states["hidden_king_zipline_control"].item() == pytest.approx(0.25)
    assert advantages(states, varying=False)["zipline_control"].item() == pytest.approx(
        0.125
    )
    model = WinGLM(0, {"zipline_control": 1.0}, {}, False, replay_input=True)
    base = model.predict(graph)["archmother"].item()
    assert base > 0.5
    for team, sign in ((2, -1), (3, 1)):
        captured = nodes.with_columns(
            team_num=pl.when(pl.col("team_num") == 0)
            .then(team)
            .otherwise(pl.col("team_num"))
        )
        after = model.predict(replace(graph, ziplines=captured))["archmother"].item()
        assert sign * (after - base) > 0

    for missing in (
        nodes.clear(),
        nodes.filter(~pl.col("capturable")),
        nodes.filter(pl.col("team_num").is_null()),
    ):
        unknown = replace(graph, ziplines=missing)
        assert replay_states([unknown])["archmother_zipline_control"].item() is None
        assert model.predict(unknown)["archmother"].item() == 0.5


@pytest.mark.parametrize("enriched", [False, True])
def test_train_glm_on_prepared_replays_and_score_a_single_snapshot(
    snapshot, tmp_path, monkeypatch, enriched
):
    pytest.importorskip("glum")
    ids = list(range(101, 111))
    candidates = pl.DataFrame(
        {"match_id": ids, "replay_url": [f"demo-{mid}" for mid in ids]}
    )
    monkeypatch.setattr("dwp.data.planning.select_candidates", lambda **_: candidates)
    plan = plan_matches(
        matches=len(ids), workers=1, wave_pressure=False, glm_features=enriched
    )
    original = snapshot
    if enriched:
        snapshot = replace(
            snapshot,
            global_info=snapshot.global_info.with_columns(
                pl.lit(team - 2).alias(f"{side}_{field}")
                for team, side in SIDES.items()
                for field in BONUS_FIELDS
            ),
        )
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
            *(
                [
                    "--release-name",
                    "test-league",
                    "--time-effects",
                    "constant",
                    "--draft-alpha",
                    "0.01",
                    "--state-alpha",
                    "0.05",
                ]
                if enriched
                else []
            ),
            "--output",
            str(bundle),
        ]
    )
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert manifest["dataset"]["plan_id"] == plan["plan_id"]
    splits = manifest["split"]["match_ids"]
    assert sorted(mid for subset in splits.values() for mid in subset) == ids
    assert manifest["fit"]["training_drafts"] == len(splits["train"])
    tag = "model/glm-win-test-league/v2.0" if enriched else "model/glm-win/2.0"
    model = load_glm_model(bundle, expected_tag=tag)
    common = WinProbabilityModel.load(bundle)
    assert common.family == "glm" and common.version == tag
    assert common.glm_features == enriched
    assert common.predict(snapshot).equals(model.predict(snapshot))
    assert common.predict(iter([snapshot, snapshot]), batch_size=1).height == 2
    assert common.predict([snapshot, snapshot]).equals(
        model.predict(replay_states([snapshot, snapshot]))
    )
    if enriched:
        assert manifest["fit"]["draft_alpha"] == 0.01
        assert manifest["fit"]["state_alpha"] == 0.05
        assert not model.varying
    assert {
        "zipline_control",
        "walker_standing",
        "barracks_standing",
        "shrine_standing",
        "patron_remaining_bars",
        "team_health_fraction",
    } <= model.coefficients.keys()
    assert model.intercept == 0 and min(model.coefficients.values()) >= 0
    assert manifest["fit"]["state_features"] == list(model.coefficients)
    if enriched:
        assert set(BONUS_FIELDS) <= model.coefficients.keys()
        with pytest.raises(ValueError, match="glm_features=True"):
            model.predict(original)
        assert model.contributions(snapshot).select(BONUS_FIELDS).row(
            0
        ) == pytest.approx([model.coefficients[field] for field in BONUS_FIELDS])
    else:
        assert set(BONUS_FIELDS).isdisjoint(model.coefficients)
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
