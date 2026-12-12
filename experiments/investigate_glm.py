"""Fit and compare Deadlock research GLMs on a prepared pilot directory.

Run with: python experiments/investigate_glm.py runs/glm-investigation
Inputs are the released Kumo context and manifest, draft-history.parquet,
candidate-urls.parquet, holdout-rosters.parquet, and causal snapshot tables in holdout/.
The first 32 candidates are test matches; the following 24 are validation.
"""

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import polars as pl

from dwp.data.glm_states import rosters
from dwp.ml.glm import draft_score, fit_draft, fit_win_glm
from dwp.ml.glm_training import score
from dwp.ml.tabular import predict_probabilities
from dwp.ml.tabular_training import load_tabular_model


def fit_models(root, source):
    history = rosters(pl.read_parquet(root / "draft-history.parquet"))
    cut = int(len(history) * 0.8)
    first, last = history[:cut], history[cut:]
    draft_grid = {}
    for alpha in (0.003, 0.03, 0.3):
        heroes = fit_draft(first, alpha=alpha)
        logits = draft_score(last, heroes)
        draft_grid[alpha] = float(
            np.mean(np.logaddexp(0, logits) - last["label"].to_numpy() * logits)
        )
    chosen = min(draft_grid, key=draft_grid.get)
    heroes = fit_draft(history, alpha=chosen)
    path = root / "kumo-source/context.parquet"
    if sha256(path.read_bytes()).hexdigest() != source["sha256"]["context.parquet"]:
        raise ValueError("context checksum mismatch")
    ctx = pl.read_parquet(path)
    for side in ("archmother", "hidden_king"):
        picks = [
            pl.when(pl.col(f"{side}_hero_{h}") == 1).then(pl.lit(h))
            for h in source["hero_ids"]
        ]
        ctx = ctx.with_columns(
            pl.concat_list(picks).list.drop_nulls().alias(f"{side}_lineup")
        )
    ctx = ctx.with_columns(label=(pl.col("winner") == "archmother").cast(pl.UInt8))
    grid = []
    for fraction in (0, 0.5, 1):
        offset = {k: fraction * v for k, v in heroes.items()} if fraction else {}
        for varying in (False, True):
            for alpha in (0.003, 0.03):
                model = fit_win_glm(ctx, offset, varying=varying, alpha=alpha)
                grid.append(
                    (
                        {
                            "draft_fraction": fraction,
                            "varying": varying,
                            "alpha": alpha,
                        },
                        model,
                    )
                )
    meta = {
        "drafts": len(history),
        "draft_validation": len(last),
        "draft_alpha": chosen,
        "draft_validation_log_loss": draft_grid,
        "draft_null_log_loss": float(np.log(2)),
        "state_training": len(ctx),
        "complete_context_drafts": ctx.filter(
            pl.col("archmother_lineup").list.len() == 6,
            pl.col("hidden_king_lineup").list.len() == 6,
        ).height,
    }
    return grid, meta


def scenario_sweep(model, example):
    """Compare feasible changes to a tied 5-alive vs 5-alive state at three times."""
    # Keep the real draft from the example and exactly equalise both teams' state.
    values = {
        "alive": 5,
        "gold_net_worth": 75_000,
        "health_fraction": 5 / 6,
        "mean_level": 18,
        "patron_phase": 0,
        "patron_health_fraction": 1.0,
    }
    for kind, standing in (("walker", 2), ("barracks", 6), ("shrine", 2)):
        values[f"{kind}_standing"] = standing
        values[f"{kind}_health_fraction"] = 0.8
    tied = example.with_columns(
        pl.lit(value).alias(f"{side}_{field}")
        for field, value in values.items()
        for side in ("archmother", "hidden_king")
    )
    rows = []
    for minute in (8, 20, 35):
        state = tied.with_columns(elapsed_seconds=pl.lit(minute * 60))
        for label, edits in (
            ("baseline", {}),
            ("one_more_living_hero", {"archmother_alive": 6}),
            (
                "one_full_health_respawn",
                {"archmother_alive": 6, "archmother_health_fraction": 1.0},
            ),
            ("5000_more_souls_net_worth", {"archmother_gold_net_worth": 80_000}),
            ("one_hero_gains_one_level", {"archmother_mean_level": 18 + 1 / 6}),
            (
                "repair_walkers_10pct_mean_hp",
                {"archmother_walker_health_fraction": 0.9},
            ),
        ):
            prob = model.predict(
                state.with_columns(pl.lit(v).alias(k) for k, v in edits.items())
            )["archmother"].item()
            rows.append(
                {"minute": minute, "edit": label, "archmother_win_probability": prob}
            )
    return rows


def main(root):
    manifest = json.loads((root / "kumo-source/manifest.json").read_text())
    models, meta = fit_models(root, manifest)
    fixed = rosters(pl.read_parquet(root / "holdout-rosters.parquet")).rename(
        {"label": "roster_label"}
    )
    raw = pl.read_parquet(root / "holdout/*.parquet")
    data = raw.join(fixed, on="match_id", how="left", validate="m:1").sort(
        "match_id", "tick"
    )
    if (
        data["roster_label"].null_count()
        or not (data["roster_label"] == data["label"]).all()
    ):
        raise ValueError("missing roster or disagreeing winners")
    for side in ("archmother", "hidden_king"):
        wrong_team = pl.any_horizontal(
            (pl.col(f"{side}_hero_{hero}") == 1)
            & ~pl.col(f"{side}_lineup").list.contains(hero)
            for hero in manifest["hero_ids"]
        )
        if data.select(wrong_team.any()).item():
            raise ValueError("observed hero disagrees with draft side")
    ids = pl.read_parquet(root / "candidate-urls.parquet")["match_id"].to_list()
    test_ids, validation_ids = ids[:32], ids[32:56]
    if set(data["match_id"]) != set(test_ids + validation_ids) or set(test_ids) & set(
        validation_ids
    ):
        raise ValueError("incomplete or overlapping evaluation cohorts")
    validation = data.filter(pl.col("match_id").is_in(validation_ids))
    test = data.filter(pl.col("match_id").is_in(test_ids))
    candidates = []
    for params, model in models:
        loss = score(validation, model.predict(validation)["archmother"])["log_loss"]
        candidates.append((loss, params, model))
    candidates.sort(key=lambda row: row[0])
    predictions = test.select("match_id", "tick", "label", "elapsed_seconds")
    chosen = {}
    for name, with_heroes in (("state_only", False), ("with_heroes", True)):
        loss, params, model = next(
            row for row in candidates if bool(row[1]["draft_fraction"]) == with_heroes
        )
        if with_heroes:
            (root / "glm-model.json").write_text(
                json.dumps(asdict(model), indent=2) + "\n"
            )
            meta["scenario_sweep"] = scenario_sweep(model, test.head(1))
            matched = next(
                candidate
                for _, setting, candidate in candidates
                if setting == {**params, "draft_fraction": 0}
            )
            predictions = predictions.with_columns(
                matched.predict(test)["archmother"].alias("matched_no_heroes")
            )
        chosen[name] = {"validation_log_loss": loss, **params}
        predictions = predictions.with_columns(
            model.predict(test)["archmother"].alias(name)
        )
    kumo = load_tabular_model(root / "kumo-source")
    kumo_p = predict_probabilities(kumo, test, columns=tuple(manifest["features"]))[
        "archmother"
    ]
    # Compare the released inference path and the same model given the fixed drafts.
    roster_test = test.with_columns(
        pl.col(f"{side}_lineup")
        .list.contains(hero)
        .cast(pl.Float64)
        .alias(f"{side}_hero_{hero}")
        for side in ("archmother", "hidden_king")
        for hero in manifest["hero_ids"]
    )
    roster_p = predict_probabilities(
        kumo, roster_test, columns=tuple(manifest["features"])
    )["archmother"]
    predictions = predictions.with_columns(
        kumo_p.alias("kumo"), roster_p.alias("kumo_rosters")
    )
    meta["observed_item_coverage"] = {
        side: 1
        - test[
            next(k for k in test.columns if k.startswith(f"{side}_item_"))
        ].null_count()
        / len(test)
        for side in ("archmother", "hidden_king")
    }
    metrics = {}
    for name in (
        "state_only",
        "matched_no_heroes",
        "with_heroes",
        "kumo",
        "kumo_rosters",
    ):
        metrics[name] = {}
        for period, rows in (
            ("all", predictions),
            ("early", predictions.filter(pl.col("elapsed_seconds") < 600)),
            ("late", predictions.filter(pl.col("elapsed_seconds") >= 1800)),
        ):
            if len(rows):
                metrics[name][period] = score(rows, rows[name])
    losses = (
        predictions.select(
            "match_id",
            *[
                (
                    -(
                        pl.col("label") * pl.col(k).log()
                        + (1 - pl.col("label")) * (1 - pl.col(k)).log()
                    )
                ).alias(k)
                for k in (
                    "state_only",
                    "matched_no_heroes",
                    "with_heroes",
                    "kumo",
                    "kumo_rosters",
                )
            ],
        )
        .group_by("match_id")
        .mean()
        .sort("match_id")
    )
    rng = np.random.default_rng(42)
    ix = rng.integers(len(losses), size=(5000, len(losses)))
    intervals = {}
    for baseline in ("state_only", "matched_no_heroes", "kumo", "kumo_rosters"):
        difference = (losses["with_heroes"] - losses[baseline]).to_numpy()
        intervals[baseline] = np.quantile(
            difference[ix].mean(axis=1), [0.025, 0.975]
        ).tolist()
    predictions.write_parquet(root / "heldout-predictions.parquet")
    outcome = {
        "meta": meta,
        "chosen": chosen,
        "test": metrics,
        "paired_log_loss_95pct": intervals,
        "validation_grid": [
            dict(log_loss=loss, **params) for loss, params, _ in candidates
        ],
    }
    (root / "results.json").write_text(json.dumps(outcome, indent=2) + "\n")
    print(
        json.dumps(
            {k: v for k, v in outcome.items() if k != "validation_grid"}, indent=2
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
