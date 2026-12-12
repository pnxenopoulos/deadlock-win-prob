"""Fit and audit a Deadlock GLM with full drafts and event-derived alive counts.

Run from the repo with python experiments/investigate_manpower.py runs/glm-investigation.
Input: observed-players.parquet from the pinned public match_player files in observed-sources.json.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl

from dwp.data.glm_states import snapshots
from dwp.ml.glm import fit_draft
from dwp.ml.glm_training import (
    chronological_split,
    fit_candidates,
    score,
    training_drafts,
)


def main(root):
    players = pl.read_parquet(root / "observed-players.parquet")
    data = snapshots(players)
    train, val, test = chronological_split(data)
    heroes = fit_draft(training_drafts(train), alpha=0.003)
    modes = ["state_and_draft", "no_draft", "no_manpower"]
    results = {}
    selected = {}
    matched = {}
    held = test.select("match_id", "elapsed_seconds", "label")
    for mode in modes:
        grid = fit_candidates(
            train,
            val,
            heroes if mode != "no_draft" else {},
            include_manpower=mode != "no_manpower",
        )
        loss, alpha, model = min(grid, key=lambda x: x[0])
        selected[mode] = {
            "validation_log_loss": loss,
            "alpha": alpha,
            "time_varying": model.varying,
        }
        held = held.with_columns(model.predict(test)["archmother"].alias(mode))
        if mode != "state_and_draft":
            main_settings = selected["state_and_draft"]
            same_recipe = next(
                candidate
                for _, a, candidate in grid
                if a == main_settings["alpha"]
                and candidate.varying == main_settings["time_varying"]
            )
            matched[mode] = score(test, same_recipe.predict(test)["archmother"])
        results[mode] = {}
        for period, df in (
            ("all", held),
            ("early", held.filter(pl.col("elapsed_seconds") < 600)),
            ("late", held.filter(pl.col("elapsed_seconds") >= 1800)),
        ):
            results[mode][period] = score(df, df[mode])
        if mode == "state_and_draft":
            (root / "event-glm-model.json").write_text(
                json.dumps(asdict(model), indent=2) + "\n"
            )
    rng = np.random.default_rng(42)
    losses = (
        held.select(
            "match_id",
            *[
                (
                    -(
                        pl.col("label") * pl.col(k).log()
                        + (1 - pl.col("label")) * (1 - pl.col(k)).log()
                    )
                ).alias(k)
                for k in modes
            ],
        )
        .group_by("match_id")
        .mean()
        .sort("match_id")
    )
    ix = rng.integers(len(losses), size=(2000, len(losses)))
    intervals = {
        k: np.quantile(
            (losses[modes[0]] - losses[k]).to_numpy()[ix].mean(axis=1), [0.025, 0.975]
        ).tolist()
        for k in modes[1:]
    }
    result = {
        "matches": {
            "train": train["match_id"].n_unique(),
            "validation": val["match_id"].n_unique(),
            "test": test["match_id"].n_unique(),
        },
        "snapshots": {"train": len(train), "validation": len(val), "test": len(test)},
        "chosen": selected,
        "test": results,
        "matched_ablation": matched,
        "paired_log_loss_95pct": intervals,
    }
    (root / "event-results.json").write_text(json.dumps(result, indent=2) + "\n")
    held.write_parquet(root / "event-heldout-predictions.parquet")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
