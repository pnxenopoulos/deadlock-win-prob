"""Train and select the event-based Deadlock win GLM using chronological match splits."""

from collections.abc import Sequence
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from dwp.data.deadlock_api import GameMode, MatchMode
from dwp.data.glm_sampling import sample_glm_states
from dwp.data.glm_states import snapshots
from dwp.ml.glm import WinGLM, fit_draft, fit_win_glm
from dwp.ml.glm_release import file_hash, model_tag, write_json
from dwp.ml.metrics import probability_metrics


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
    return (
        train.select(
            "match_id", "start", "label", "archmother_lineup", "hidden_king_lineup"
        )
        .unique()
        .sort("start", "match_id")
    )


def fit_candidates(
    train: pl.DataFrame,
    validation: pl.DataFrame,
    heroes: dict[str, float],
    *,
    include_manpower: bool = True,
) -> list[tuple[float, float, WinGLM]]:
    weights = train.select(1 / pl.len().over("match_id")).to_series().to_numpy()
    grid = []
    for varying in (False, True):
        fields = ["mean_level", "walker_standing", "shrine_standing"]
        timed = ["net_worth_10k"]
        if include_manpower:
            timed.append("living_heroes")
        for name in timed:
            fields.extend([name + "_early", name + "_late"] if varying else [name])
        for alpha in (0.003, 0.03):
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


def train_glm(
    players: Path | None,
    output: Path,
    *,
    model_version: str,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    bins: int = 10,
    days: int = 1,
    matches: int = 20,
    seed: int = 42,
    max_snapshots: int = 16,
    match_modes: Sequence[MatchMode] = ("Ranked",),
    game_modes: Sequence[GameMode] = ("Normal",),
    candidate_limit: int | None = None,
) -> dict:
    """Fit, evaluate and atomically write the versioned three-file GLM bundle."""
    tag = model_tag(model_version)
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    if players is None:
        data, dataset = sample_glm_states(
            days=days,
            matches=matches,
            seed=seed,
            max_snapshots=max_snapshots,
            match_modes=match_modes,
            game_modes=game_modes,
            candidate_limit=candidate_limit,
        )
    else:
        data_hash = file_hash(players)
        data = snapshots(pl.read_parquet(players))
        if file_hash(players) != data_hash:
            raise ValueError("the match-player dataset changed while reading it")
        dataset = {"file": players.name, "sha256": data_hash}
    train, validation, test = chronological_split(
        data, train_fraction, validation_fraction
    )
    heroes = fit_draft(training_drafts(train), alpha=0.003)
    grid = fit_candidates(train, validation, heroes)
    _, alpha, model = min(grid, key=lambda row: row[0])
    metrics = {
        split: score(rows, model.predict(rows)["archmother"], bins=bins)
        for split, rows in (("validation", validation), ("test", test))
    }
    manifest = {
        "format_version": 1,
        "model_version": tag,
        "target": "archmother_win",
        "match_clock": "elapsed game seconds",
        "dataset": dataset,
        "split": {
            "order_by": ["start", "match_id"],
            "train_fraction": train_fraction,
            "validation_fraction": validation_fraction,
            "train_matches": train["match_id"].n_unique(),
            "train_snapshots": train.height,
        },
        "fit": {
            "glum": version("glum"),
            "draft_alpha": 0.003,
            "state_alpha": alpha,
            "time_varying": model.varying,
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
