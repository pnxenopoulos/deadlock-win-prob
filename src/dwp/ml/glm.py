"""Research GLM for P(Archmother wins). Drafts use picks from both teams, including dead heroes."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl

from dwp.ml.tabular import SIDES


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

    def contributions(self, states: pl.DataFrame) -> pl.DataFrame:
        """Return additive contributions to Archmother log-odds for each snapshot."""
        terms = advantages(states, varying=self.varying, fields=list(self.coefficients))
        return terms.select(
            pl.col(k) * v for k, v in self.coefficients.items()
        ).with_columns(
            side_intercept=pl.lit(self.intercept),
            draft=pl.Series(draft_score(states, self.hero_weights)),
        )

    def predict(self, states: pl.DataFrame) -> pl.DataFrame:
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
