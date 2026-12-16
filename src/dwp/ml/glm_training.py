"""Fit an in-play GLM on pre-victory replay snapshots."""

from collections.abc import Sequence
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from dwp.data.datasets import split_matches
from dwp.data.preparation import ReplayMatch
from dwp.ml.glm import (
    OPTIONAL_REPLAY_FIELDS,
    WinGLM,
    fit_draft,
    fit_win_glm,
    replay_states,
)
from dwp.ml.glm_release import file_hash, write_json
from dwp.ml.metrics import probability_metrics
from dwp.ml.releases import validate_tag


def score(
    rows: pl.DataFrame, prediction: pl.Series, *, bins: int = 10
) -> dict[str, float | int]:
    weights = rows.select(1 / pl.len().over("match_id")).to_series().to_list()
    result = probability_metrics(
        rows["label"].to_list(), prediction.to_list(), sample_weight=weights, bins=bins
    )
    return {
        "matches": rows["match_id"].n_unique(),
        "snapshots": len(rows),
        "log_loss": result.log_loss,
        "brier": result.brier_score,
        "ece": result.ece,
    }


def chronological_split(
    data: pl.DataFrame,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Keep whole matches together and use the event study's floor cutoffs."""
    if not (0 < train_fraction < train_fraction + validation_fraction < 1):
        raise ValueError(
            "train and validation fractions must be positive and leave a test split"
        )
    games = data.select("match_id", "start").unique().sort("start", "match_id")
    if games["start"].null_count() or games["match_id"].n_unique() != len(games):
        raise ValueError("each match needs a single known start time")
    cut = int(len(games) * train_fraction)
    end = int(len(games) * (train_fraction + validation_fraction))
    if not 0 < cut < end < len(games):
        raise ValueError(
            "not enough complete matches for chronological training, validation and test splits"
        )
    ids = games["match_id"].to_list()
    return (
        data.filter(pl.col("match_id").is_in(ids[:cut])),
        data.filter(pl.col("match_id").is_in(ids[cut:end])),
        data.filter(pl.col("match_id").is_in(ids[end:])),
    )


def training_drafts(train: pl.DataFrame) -> pl.DataFrame:
    order = ["start", "match_id"] if "start" in train.columns else ["match_id"]
    a, h = pl.col("archmother_lineup"), pl.col("hidden_king_lineup")
    heroes = pl.concat_list(a, h)
    return (
        train.select(*order, "label", a, h)
        .unique()
        .filter(
            a.list.len() == 6,
            h.list.len() == 6,
            heroes.list.n_unique() == 12,
            heroes.list.drop_nulls().list.len() == 12,
            heroes.list.min() > 0,
        )
        .sort(order)
    )


def fit_candidates(
    train: pl.DataFrame,
    validation: pl.DataFrame,
    heroes: dict[str, float],
    *,
    include_manpower: bool = True,
    replay: bool = False,
    state_alpha: float | None = None,
    time_effects: str = "auto",
) -> list[tuple[float, float, WinGLM]]:
    if time_effects not in ("auto", "constant", "varying"):
        raise ValueError(f"unknown GLM time effects: {time_effects}")
    varying_options = (
        (False, True) if time_effects == "auto" else (time_effects == "varying",)
    )
    penalties = (0.003, 0.03) if state_alpha is None else (state_alpha,)
    weights = train.select(1 / pl.len().over("match_id")).to_series().to_numpy()
    # Old shards still have zipline nodes but lack pickup histories. Only fit
    # comparisons observed on both sides in the training split.
    observed = [
        field
        for field in OPTIONAL_REPLAY_FIELDS
        if replay
        and train.select(
            (
                pl.col(f"archmother_{field}").is_not_null()
                & pl.col(f"hidden_king_{field}").is_not_null()
            ).any()
        ).item()
    ]
    grid = []
    for varying in varying_options:
        fields = ["mean_level", "walker_standing", "shrine_standing"]
        if replay:
            fields.extend(
                [
                    "team_health_fraction",
                    "walker_health_fraction",
                    "barracks_standing",
                    "barracks_health_fraction",
                    "shrine_health_fraction",
                    "patron_remaining_bars",
                    *observed,
                ]
            )
        timed = ["net_worth_10k"]
        if include_manpower:
            timed.append("living_heroes")
        for name in timed:
            fields.extend([name + "_early", name + "_late"] if varying else [name])
        for alpha in penalties:
            model = fit_win_glm(
                train,
                heroes,
                alpha=alpha,
                varying=varying,
                sample_weight=weights,
                fields=fields,
            )
            loss = score(validation, model.predict(validation)["archmother"])[
                "log_loss"
            ]
            grid.append((float(loss), alpha, model))
    return grid


def _labeled_replay_states(replays: Sequence[ReplayMatch]) -> pl.DataFrame:
    """Project each tick before attaching the match result as its training target."""
    if len({m.match_id for m in replays}) != len(replays) or len(replays) < 4:
        raise ValueError("GLM training needs at least four distinct usable replays")
    frames = []
    for match in replays:
        states = replay_states(match.graphs)
        if (
            match.label not in (0, 1)
            or states.is_empty()
            or states["match_id"].null_count()
            or not (states["match_id"] == match.match_id).all()
            or states["tick"].n_unique() != len(states)
            or not states["tick"]
            .is_between(0, match.game_over_tick, closed="left")
            .all()
        ):
            raise ValueError(
                f"expected labeled, distinct pre-victory snapshots for replay {match.match_id}"
            )
        frames.append(states.with_columns(label=pl.lit(match.label, dtype=pl.UInt8)))
    return pl.concat(frames)


def train_glm(
    replays: Sequence[ReplayMatch],
    output: Path,
    *,
    model_version: str,
    seed: int = 42,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    bins: int = 10,
    sampling: dict | None = None,
    draft_alpha: float = 0.003,
    state_alpha: float | None = None,
    time_effects: str = "auto",
) -> dict:
    """Fit, evaluate and atomically write the versioned three-file GLM bundle."""
    validate_tag("glm", model_version)
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    partitions = split_matches(
        _labeled_replay_states(replays), train_fraction, validation_fraction, seed=seed
    )
    train, validation, test = (
        partitions.train,
        partitions.validation,
        partitions.test,
    )
    split_info = {
        "seed": seed,
        "match_ids": {
            name: rows["match_id"].unique().sort().to_list()
            for name, rows in (
                ("train", train),
                ("validation", validation),
                ("test", test),
            )
        },
    }
    drafts = training_drafts(train)
    heroes = fit_draft(drafts, alpha=draft_alpha)
    grid = fit_candidates(
        train,
        validation,
        heroes,
        replay=True,
        state_alpha=state_alpha,
        time_effects=time_effects,
    )
    _, alpha, model = min(grid, key=lambda row: row[0])
    metrics = {
        split: score(rows, model.predict(rows)["archmother"], bins=bins)
        for split, rows in (("validation", validation), ("test", test))
    }
    manifest = {
        "format_version": 1,
        "model_version": model_version,
        "target": "archmother_win",
        "match_clock": "active recording seconds",
        "dataset": {
            **(sampling or {}),
            "source": "replay_snapshots",
            "builds": sorted({m.build for m in replays}),
        },
        "split": {
            **split_info,
            "train_fraction": train_fraction,
            "validation_fraction": validation_fraction,
            "train_matches": train["match_id"].n_unique(),
            "train_snapshots": train.height,
        },
        "fit": {
            "training_drafts": len(drafts),
            "glum": version("glum"),
            "draft_alpha": draft_alpha,
            "time_effects": time_effects,
            "state_alpha": alpha,
            "time_varying": model.varying,
            "state_features": list(model.coefficients),
            "state_coefficient_lower_bound": 0.0,
            "selection": "match-weighted validation log loss",
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        stage = Path(directory) / "bundle"
        stage.mkdir()
        write_json(stage / "model.json", asdict(model))
        write_json(stage / "metrics.json", metrics)
        manifest["sha256"] = {
            f: file_hash(stage / f) for f in ("model.json", "metrics.json")
        }
        write_json(stage / "manifest.json", manifest)
        stage.rename(output)
    return metrics
