"""In-play GLM for P(Archmother wins) from a snapshot and the fixed draft."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import InitVar, dataclass
from math import isfinite

import numpy as np
import polars as pl

from dwp.graphs.bonuses import BONUS_FIELDS, SIDES
from dwp.graphs.snapshots import GameState
from dwp.ml.tabular import FEATURE_COLUMNS, snapshot_row

OPTIONAL_REPLAY_FIELDS = ("zipline_control", *BONUS_FIELDS)


def _zipline_control(nodes: pl.DataFrame) -> dict[str, float | None]:
    """Mean share of capturable nodes owned per observed lane at this tick."""
    if nodes.is_empty():
        return {f"{side}_zipline_control": None for side in SIDES.values()}
    # Lanes differ in node density. Neutral nodes count in the denominator,
    # while unknown ownership supplies no evidence for either side.
    return (
        nodes.filter(
            pl.col("capturable"),
            pl.col("lane").is_not_null(),
            pl.col("team_num").is_in([0, *SIDES]),
        )
        .group_by("lane")
        .agg(
            (pl.col("team_num") == team).mean().alias(f"{side}_zipline_control")
            for team, side in SIDES.items()
        )
        .drop("lane")
        .mean()
        .row(0, named=True)
    )


def replay_states(graphs: Iterable[GameState]) -> pl.DataFrame:
    """Project each tick independently. Missing pawns cannot reduce a team's totals."""
    rows = []
    for graph in graphs:
        row = snapshot_row(graph)
        row.update(_zipline_control(graph.ziplines))
        setup = graph.global_info.row(0, named=True)
        for team, side in SIDES.items():
            for field in BONUS_FIELDS:
                key = f"{side}_{field}"
                row[key] = setup.get(key)  # Absent in older prepared shards.
            players = graph.players.filter(pl.col("team_num") == team)
            ids = players["hero_id"].to_list()
            # Older shards have no setup roster. Only this tick may supply its picks.
            picks = setup.get(f"{side}_lineup", sorted(h for h in ids if h is not None))
            row[f"{side}_lineup"] = picks
            complete = (
                len(ids) == 6
                and len(set(ids)) == 6
                and all(h is not None and h > 0 for h in ids)
                and picks is not None
                and set(ids) == set(picks)
            )
            for stat, source in (
                ("gold_net_worth", "gold_net_worth"),
                ("souls", "souls"),
                ("spent_souls", "spent_souls"),
                ("alive", "is_alive"),
                ("mean_level", "level"),
            ):
                if not complete or players[source].null_count():
                    row[f"{side}_{stat}"] = None
            living = players.filter(pl.col("is_alive"))
            if (
                not complete
                or players["is_alive"].null_count()
                or living["health"].null_count()
                or living["max_health"].null_count()
                or (living["max_health"] <= 0).any()
            ):
                row[f"{side}_health_fraction"] = None
        rows.append(row)
    return pl.DataFrame(
        rows,
        schema={
            "match_id": pl.UInt64,
            "tick": pl.Int64,
            **{
                name: pl.Float64
                for name in FEATURE_COLUMNS
                if name != "gold_net_worth_diff"
            },
            **{f"{side}_lineup": pl.List(pl.Int64) for side in SIDES.values()},
            **{
                f"{side}_{field}": pl.Float64
                for side in SIDES.values()
                for field in OPTIONAL_REPLAY_FIELDS
            },
        },
    )


def _difference(field: str) -> pl.Expr:
    return pl.col(f"archmother_{field}").cast(pl.Float64) - pl.col(
        f"hidden_king_{field}"
    ).cast(pl.Float64)


def _patron_bars(side: str) -> pl.Expr:
    # Boon phase IDs: normal=0, final=1, transforming=2. During the
    # transformation the first bar is gone and the final bar is still full.
    phase = pl.col(f"{side}_patron_phase")
    hp = pl.col(f"{side}_patron_health_fraction").clip(0, 1)
    return (
        pl.when(phase == 0)
        .then(1 + hp)
        .when(phase == 2)
        .then(1.0)
        .when(phase == 1)
        .then(hp)
    )


def advantages(
    states: pl.DataFrame, *, varying: bool, fields: Sequence[str] | None = None
) -> pl.DataFrame:
    """Signed team advantages. A missing team comparison contributes zero."""
    terms = {}
    clock = (
        ((pl.col("elapsed_seconds") - 600) / 1200)
        .clip(0, 1)
        .fill_nan(0.5)
        .fill_null(0.5)
    )
    for name, value in {
        "net_worth_10k": _difference("gold_net_worth") / 10_000,
        "living_heroes": _difference("alive"),
    }.items():
        if varying:
            terms[f"{name}_early"] = value * (1 - clock)
            terms[f"{name}_late"] = value * clock
        else:
            terms[name] = value
    terms["team_health_fraction"] = _difference("health_fraction")
    terms["mean_level"] = _difference("mean_level")
    for kind in ("walker", "barracks", "shrine"):
        for field in ("standing", "health_fraction"):
            terms[f"{kind}_{field}"] = _difference(f"{kind}_{field}")
    terms["patron_remaining_bars"] = _patron_bars("archmother") - _patron_bars(
        "hidden_king"
    )
    for field in OPTIONAL_REPLAY_FIELDS:
        if all(f"{side}_{field}" in states.columns for side in SIDES.values()):
            terms[field] = _difference(field)
        elif fields is not None and field in fields:
            raise ValueError(f"missing team columns for {field}")
    return states.select(
        [
            terms[name].fill_nan(0).fill_null(0).alias(name)
            for name in (fields if fields is not None else terms)
        ]
    )


def _complete_draft(a: Sequence[int], h: Sequence[int]) -> bool:
    return (
        len(a) == len(h) == 6
        and len(set(a) | set(h)) == 12
        and all(x is not None and x > 0 for x in (*a, *h))
    )


def draft_score(states: pl.DataFrame, hero_weights: Mapping[str, float]) -> np.ndarray:
    """Compute the pregame log-odds advantage from fixed six-hero rosters.

    Missing drafts contribute zero; an unseen hero on a complete roster has
    zero individual weight. Deaths must not remove a pick from these lists.
    """
    if not hero_weights:
        return np.zeros(states.height)
    scores = []
    for a, h in states.select("archmother_lineup", "hidden_king_lineup").iter_rows():
        if a is None or h is None or not _complete_draft(a, h):
            scores.append(0.0)
        else:
            scores.append(
                sum(hero_weights.get(str(i), 0.0) for i in a)
                - sum(hero_weights.get(str(i), 0.0) for i in h)
            )
    return np.asarray(scores)


def fit_draft(matches: pl.DataFrame, *, alpha: float) -> dict[str, float]:
    """Fit shared ridge-logistic hero effects with zero map intercept, one row per match."""
    from glum import GeneralizedLinearRegressor

    if matches["match_id"].n_unique() != matches.height or set(matches["label"]) != {
        0,
        1,
    }:
        raise ValueError("draft fitting needs distinct matches and both winning sides")
    rosters = matches.select("archmother_lineup", "hidden_king_lineup").rows()
    if any(a is None or h is None or not _complete_draft(a, h) for a, h in rosters):
        raise ValueError(
            "draft fitting needs twelve distinct positive hero IDs in each match"
        )
    ids = sorted({hero for a, h in rosters for hero in (*a, *h)})
    index = {hero: i for i, hero in enumerate(ids)}
    x = np.zeros((len(rosters), len(ids)))
    for row, (a, h) in enumerate(rosters):
        x[row, [index[i] for i in a]] = 1
        x[row, [index[i] for i in h]] = -1
    fitted = GeneralizedLinearRegressor(
        family="binomial", alpha=alpha, l1_ratio=0, fit_intercept=False
    ).fit(x, matches["label"].to_numpy())
    # Equal roster sizes make a common shift to all hero weights unidentifiable.
    centered = fitted.coef_ - fitted.coef_.mean()
    return dict(zip(map(str, ids), map(float, centered), strict=True))


@dataclass
class WinGLM:
    intercept: float
    coefficients: dict[str, float]
    hero_weights: dict[str, float]
    varying: bool
    replay_input: InitVar[bool] = False

    def __post_init__(self, replay_input: bool) -> None:
        # Enforce the same contract for loaded bundles as for the bounded fit.
        # Draft weights are signed and are not game-state advantages.
        for name, value in self.coefficients.items():
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must have a finite nonnegative coefficient")
        self._replay_input = replay_input

    def contributions(
        self, states: pl.DataFrame | GameState | Sequence[GameState]
    ) -> pl.DataFrame:
        """Return additive contributions to Archmother log-odds for each snapshot."""
        if not isinstance(states, pl.DataFrame):
            if not self._replay_input:
                raise ValueError(
                    "Scoring a replay snapshot requires a replay-trained GLM bundle"
                )
            batch = (states,) if isinstance(states, GameState) else states
            required = self.coefficients.keys() & set(BONUS_FIELDS)
            if any(
                f"{side}_{field}" not in state.global_info.columns
                for state in batch
                for field in required
                for side in SIDES.values()
            ):
                raise ValueError(
                    "This GLM requires iter_graphs(..., glm_features=True)"
                )
            states = replay_states(batch)
        terms = advantages(states, varying=self.varying, fields=list(self.coefficients))
        return terms.select(
            pl.col(k) * v for k, v in self.coefficients.items()
        ).with_columns(
            side_intercept=pl.lit(self.intercept),
            draft=pl.Series(draft_score(states, self.hero_weights)),
        )

    def predict(
        self, states: pl.DataFrame | GameState | Sequence[GameState]
    ) -> pl.DataFrame:
        """Score replay/scenario rows with fixed rosters. No fitting library is required."""
        logit = self.contributions(states).sum_horizontal().to_numpy()
        archmother = np.exp(-np.logaddexp(0, -logit))
        return pl.DataFrame({SIDES[2]: 1 - archmother, SIDES[3]: archmother})


def fit_win_glm(
    states: pl.DataFrame,
    hero_weights: Mapping[str, float],
    *,
    alpha: float,
    varying: bool,
    sample_weight: np.ndarray | None = None,
    fields: Sequence[str] | None = None,
) -> WinGLM:
    """Fit nonnegative state slopes with a fixed draft offset and zero map intercept."""
    from glum import GeneralizedLinearRegressor

    if set(states["label"]) != {0, 1}:
        raise ValueError("state fitting needs both winning sides")
    x = advantages(states, varying=varying, fields=fields)
    # Every column is an advantage for Archmother. Early/late clock weights
    # are also nonnegative, so the bound holds throughout the interpolation.
    fitted = GeneralizedLinearRegressor(
        family="binomial",
        fit_intercept=False,
        alpha=alpha,
        l1_ratio=0,
        lower_bounds=np.zeros(x.width),
        solver="irls-cd",
        gradient_tol=1e-7,
        max_iter=200,
    ).fit(
        x.to_numpy(),
        states["label"].to_numpy(),
        sample_weight=sample_weight,
        offset=draft_score(states, hero_weights),
    )
    return WinGLM(
        float(fitted.intercept_),
        dict(zip(x.columns, map(float, fitted.coef_), strict=True)),
        dict(hero_weights),
        varying,
    )
