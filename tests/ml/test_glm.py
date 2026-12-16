"""Gameplay constraints are part of the research GLM's inference contract."""

import numpy as np
import polars as pl
import pytest

from dwp.graphs.bonuses import BONUS_FIELDS
from dwp.ml.glm import WinGLM, advantages, draft_score, fit_draft, fit_win_glm


def balanced():
    side = {
        **dict.fromkeys(BONUS_FIELDS, 1),
        "zipline_control": 0.4,
        "gold_net_worth": 30_000.0,
        "alive": 5,
        "health_fraction": 0.8,
        "mean_level": 16,
        "patron_phase": 0,
        "patron_health_fraction": 1.0,
    }
    for kind in ("walker", "barracks", "shrine"):
        side[kind + "_standing"] = 1
        side[kind + "_health_fraction"] = 0.6
    row = {
        f"{team}_{key}": value
        for team in ("archmother", "hidden_king")
        for key, value in side.items()
    }
    return pl.DataFrame(
        [
            dict(
                row,
                elapsed_seconds=t,
                archmother_lineup=[1, 2, 3, 4, 5, 6],
                hidden_king_lineup=[7, 8, 9, 10, 11, 12],
            )
            for t in (0, 600, 900, 1800, 3600)
        ]
    )


def test_signed_effects_and_living_heroes_do_not_change_the_draft():
    states = balanced()
    terms = advantages(states, varying=True)
    model = WinGLM(0.15, dict.fromkeys(terms.columns, 0.2), {"1": 0.5, "11": 0.2}, True)
    baseline = model.predict(states)["archmother"].to_numpy()
    terms = model.contributions(states)
    np.testing.assert_allclose(terms["draft"], 0.3)
    np.testing.assert_allclose(terms["side_intercept"], 0.15)
    np.testing.assert_allclose(
        terms.sum_horizontal(), np.log(baseline / (1 - baseline))
    )
    for side, sign in (("archmother", 1), ("hidden_king", -1)):
        for field in (
            "alive",
            "gold_net_worth",
            "walker_standing",
            "walker_health_fraction",
            "health_fraction",
            "mean_level",
            "zipline_control",
            *BONUS_FIELDS,
        ):
            col = side + "_" + field
            changed = states.with_columns(pl.col(col) + 0.1)
            assert (
                sign * (model.predict(changed)["archmother"].to_numpy() - baseline) > 0
            ).all()
            np.testing.assert_array_equal(
                draft_score(changed, model.hero_weights),
                draft_score(states, model.hero_weights),
            )
    swapped = states.with_columns(
        archmother_lineup=pl.col("hidden_king_lineup"),
        hidden_king_lineup=pl.col("archmother_lineup"),
    )
    np.testing.assert_allclose(
        draft_score(swapped, model.hero_weights),
        -draft_score(states, model.hero_weights),
    )
    missing = states.with_columns(archmother_lineup=pl.lit([1, 2, 3, 4, 5]))
    np.testing.assert_array_equal(
        draft_score(missing, model.hero_weights), np.zeros(states.height)
    )


def test_time_varying_coefficients_blend_on_the_log_odds_scale():
    states = balanced().with_columns(
        archmother_gold_net_worth=pl.lit(40_000),
        archmother_alive=pl.lit(6),
    )
    model = WinGLM(
        0,
        {
            "net_worth_10k_early": 0.4,
            "net_worth_10k_late": 0.2,
            "living_heroes_early": 0.0,
            "living_heroes_late": 0.6,
        },
        {},
        True,
    )
    # Active minutes 0, 10, 15, 30 and 60. At 15 minutes the late weight is 1/4.
    log_odds = model.contributions(states).sum_horizontal()
    np.testing.assert_allclose(log_odds, [0.4, 0.4, 0.5, 0.8, 0.8])


def test_patron_bar_reset_and_unknown_measurement():
    s = balanced().head(1)
    states = pl.concat(
        [
            s.with_columns(
                archmother_patron_phase=pl.lit(phase),
                archmother_patron_health_fraction=pl.lit(hp),
            )
            for phase, hp in [(0, 0.1), (0, 0.0), (2, 0.0), (1, 1.0), (1, 0.8)]
        ]
    )
    np.testing.assert_allclose(
        advantages(states, varying=False)["patron_remaining_bars"],
        [-0.9, -1, -1, -1, -1.2],
    )
    s = s.with_columns(archmother_alive=pl.lit(None, dtype=pl.Float64))
    assert advantages(s, varying=False)["living_heroes"].item() == 0


@pytest.mark.parametrize("value", [-0.01, np.nan, np.inf])
def test_model_rejects_invalid_state_effects_but_allows_signed_draft(value):
    WinGLM(0, {"guardian_standing": 0.0}, {"1": -0.1}, False)
    with pytest.raises(ValueError, match="finite nonnegative"):
        WinGLM(0, {"guardian_standing": value}, {}, False)


@pytest.mark.parametrize("varying", [False, True])
def test_fit_keeps_constraints_even_when_labels_favor_a_disadvantage(varying):
    pytest.importorskip("glum")
    rows = pl.concat(
        [
            balanced().with_columns(
                archmother_alive=pl.lit(5 + delta),
                archmother_gold_net_worth=pl.lit(30_000 + 5000 * delta),
                archmother_zipline_control=pl.lit(0.4 + 0.2 * delta),
                label=pl.lit(label),
                **{f"archmother_{field}": pl.lit(1 + delta) for field in BONUS_FIELDS},
            )
            for delta, label in [(-1, 1), (1, 0)]
        ]
    )
    model = fit_win_glm(rows, {}, alpha=0.03, varying=varying)
    assert set(BONUS_FIELDS) <= model.coefficients.keys()
    assert min(model.coefficients.values()) >= 0
    predicted = model.predict(rows)
    np.testing.assert_allclose(predicted["archmother"], 0.5)
    np.testing.assert_allclose(predicted["archmother"] + predicted["hidden_king"], 1)


def test_fitted_draft_is_invariant_to_reorienting_matches():
    pytest.importorskip("glum")
    a, h = list(range(1, 7)), list(range(7, 13))
    drafts = pl.DataFrame(
        {
            "match_id": [1, 2, 3, 4],
            "archmother_lineup": [a, a, h, [13, *a[1:]]],
            "hidden_king_lineup": [h, h, a, h],
            "label": [1, 1, 0, 1],
        }
    )
    # Reporting one game from the other team's perspective is the same evidence.
    other_view = drafts.tail(1).with_columns(
        archmother_lineup=pl.col("hidden_king_lineup"),
        hidden_king_lineup=pl.col("archmother_lineup"),
        label=1 - pl.col("label"),
    )
    weights = fit_draft(drafts, alpha=0.1)
    reoriented = fit_draft(pl.concat([drafts.head(3), other_view]), alpha=0.1)
    np.testing.assert_allclose(
        draft_score(drafts, weights), draft_score(drafts, reoriented)
    )


def test_fitted_state_gives_even_baseline_and_complement_under_team_swap():
    pytest.importorskip("glum")
    tied = balanced()
    weights = {"1": 0.3, "7": -0.1}
    ahead = tied.with_columns(archmother_alive=pl.col("archmother_alive") + 1)
    rows = pl.concat(
        [
            ahead.with_columns(label=pl.lit(1)),
            tied.with_columns(label=pl.lit(1)),
            tied.with_columns(label=pl.lit(0)),
        ]
    )
    model = fit_win_glm(rows, weights, alpha=0.03, varying=True)
    assert model.intercept == 0
    even_draft = tied.with_columns(
        archmother_lineup=pl.lit([13, 2, 3, 4, 5, 6]),
        hidden_king_lineup=pl.lit([14, 8, 9, 10, 11, 12]),
    )
    np.testing.assert_array_equal(model.predict(even_draft)["archmother"], 0.5)
    swapped = ahead.with_columns(
        archmother_lineup=pl.col("hidden_king_lineup"),
        hidden_king_lineup=pl.col("archmother_lineup"),
        archmother_alive=pl.col("hidden_king_alive"),
        hidden_king_alive=pl.col("archmother_alive"),
    )
    np.testing.assert_allclose(
        model.predict(ahead)["archmother"], model.predict(swapped)["hidden_king"]
    )
