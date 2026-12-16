"""Run the complete recent-replay training pipeline: python -m dwp.cli.train."""

import argparse
import json
import logging
import math
import os
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import get_args

import torch

from dwp.cli.ranks import add_rank_options
from dwp.data.deadlock_api import GameMode, MatchMode, validate_ranks
from dwp.data.planning import read_plan
from dwp.data.preparation import prepare_matches
from dwp.graphs.parquet import load_graph_shards
from dwp.ml.releases import MODEL_NAMES, release_tag
from dwp.ml.tabular_features import DEFAULT_FEATURE_SET
from dwp.ml.tabular_training import (
    DEFAULT_CONTEXT_ROWS,
    DEFAULT_NUM_ESTIMATORS,
)
from dwp.ml.training import TrainingConfig, train_model


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--days",
        type=int,
        default=1,
        help="Parquet file build-age window (not match age)",
    )
    parser.add_argument(
        "--matches",
        type=int,
        default=20,
        help="Maximum usable matches to sample (at least 3)",
    )
    parser.add_argument(
        "--candidate-limit",
        type=int,
        help="Candidate query/attempt bound (default max(100, 20 * matches))",
    )
    parser.add_argument(
        "--every", type=int, default=4096, help="Ticks between graph snapshots"
    )
    parser.add_argument(
        "--max-snapshots",
        type=int,
        default=16,
        help="Maximum retained snapshots per match",
    )
    parser.add_argument(
        "--match-modes",
        nargs="+",
        choices=get_args(MatchMode.__value__),
        default=["Ranked"],
    )
    parser.add_argument(
        "--game-modes",
        nargs="+",
        choices=get_args(GameMode.__value__),
        default=["Normal"],
    )
    parser.add_argument(
        "--data-version", help="Optional matching boon-data catalog version"
    )
    parser.add_argument(
        "--prepared-data",
        type=Path,
        help="Read Parquet graph shards instead of downloading replays",
    )
    parser.add_argument(
        "--plan",
        type=Path,
        help="Expected preparation plan (required with --prepared-data)",
    )
    parser.add_argument("--model", choices=tuple(MODEL_NAMES), default="graph")
    add_rank_options(parser)
    parser.add_argument(
        "--release-name", default="", help="Optional release series, e.g. phantom-plus"
    )
    parser.add_argument(
        "--draft-alpha", type=float, help="GLM draft ridge penalty (default 0.003)"
    )
    parser.add_argument(
        "--state-alpha",
        type=float,
        help="GLM state ridge penalty (default searches 0.003 and 0.03)",
    )
    parser.add_argument(
        "--time-effects",
        choices=("auto", "constant", "varying"),
        help="GLM time effects (default auto)",
    )
    parser.add_argument(
        "--wave-pressure",
        action=argparse.BooleanOptionalAction,
        help="Use team and lane trooper features (enabled for graph models by default)",
    )
    parser.add_argument(
        "--model-version", default="1.0", help="Model version (MAJOR.MINOR)"
    )
    parser.add_argument(
        "--features",
        choices=("baseline", "heroes", "heroes-items"),
        help=f"Kumo feature set (default: {DEFAULT_FEATURE_SET}). heroes-items requires --data-version.",
    )
    parser.add_argument(
        "--context-rows",
        type=int,
        default=DEFAULT_CONTEXT_ROWS,
        help="Maximum Kumo context rows",
    )
    parser.add_argument(
        "--num-estimators",
        type=int,
        default=DEFAULT_NUM_ESTIMATORS,
        help="Number of Kumo ensemble estimators",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Graphs per tensor batch for training, validation, and test evaluation",
    )
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument(
        "--train-fraction",
        type=float,
        help="Defaults to 0.70 for GLM and 0.80 for graph and Kumo",
    )
    parser.add_argument(
        "--validation-fraction",
        type=float,
        help="Defaults to 0.15 for GLM and 0.10 for graph and Kumo",
    )
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runs") / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"),
    )
    args = parser.parse_args(argv)
    if args.train_fraction is None:
        args.train_fraction = 0.70 if args.model == "glm" else 0.80
    if args.validation_fraction is None:
        args.validation_fraction = 0.15 if args.model == "glm" else 0.10
    features = args.features or DEFAULT_FEATURE_SET
    wave_pressure = args.model == "graph" and args.wave_pressure is not False
    try:
        tag = release_tag(args.model, args.model_version, args.release_name)
        validate_ranks(args.min_rank, args.max_rank)
        if args.prepared_data is not None and (
            args.min_rank is not None or args.max_rank is not None
        ):
            raise ValueError(
                "set rank filters on dwp-prepare plan when using prepared data"
            )
        if args.model != "glm" and any(
            value is not None
            for value in (args.draft_alpha, args.state_alpha, args.time_effects)
        ):
            raise ValueError(
                "--draft-alpha, --state-alpha and --time-effects apply only to GLM"
            )
        for alpha in (args.draft_alpha, args.state_alpha):
            if alpha is not None and (not math.isfinite(alpha) or alpha <= 0):
                raise ValueError("GLM penalties must be finite and positive")
        graph_config = None
        if args.model == "graph":
            graph_config = TrainingConfig(
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                seed=args.seed,
                bins=args.bins,
                train_fraction=args.train_fraction,
                validation_fraction=args.validation_fraction,
                device=args.device,
                wave_pressure=wave_pressure,
                model={
                    "hidden_dim": args.hidden_dim,
                    "num_heads": args.num_heads,
                    "num_layers": args.num_layers,
                    "dropout": args.dropout,
                },
            )
        elif not (
            0 < args.train_fraction < args.train_fraction + args.validation_fraction < 1
        ):
            raise ValueError(
                "split fractions must be positive and sum to less than one"
            )
        if args.bins < 1:
            raise ValueError("--bins must be positive")
        if (
            min(args.days, args.every, args.max_snapshots, args.threads) < 1
            or args.matches < 3
        ):
            raise ValueError(
                "days/every/max-snapshots/threads must be positive and matches >= 3"
            )
        if args.model == "glm" and (
            args.features or args.wave_pressure or args.device == "cuda"
        ):
            raise ValueError("GLM fitting uses CPU and its own signed state features")
        if (
            args.model in ("glm", "kumo")
            and args.prepared_data is None
            and args.matches < 4
        ):
            raise ValueError(f"{args.model} requires at least four matches")
        if args.model == "kumo":
            if args.wave_pressure:
                raise ValueError("--wave-pressure applies only to the graph model")
            if args.context_rows < 2 or args.num_estimators < 1:
                raise ValueError(
                    "Kumo requires --context-rows >= 2 and --num-estimators >= 1"
                )
        if (
            args.model == "kumo"
            and features == "heroes-items"
            and not args.data_version
        ):
            raise ValueError("heroes-items requires --data-version")
        if args.model == "graph" and args.features not in (None, "baseline"):
            raise ValueError("--features applies only to Kumo")
        if args.candidate_limit is not None and args.candidate_limit < args.matches:
            raise ValueError("candidate-limit must be at least matches")
        if (args.prepared_data is None) != (args.plan is None):
            raise ValueError("--prepared-data and --plan must be supplied together")
        if args.output.exists():
            raise ValueError(
                f"output already exists: {args.output}; choose a new directory"
            )
    except ValueError as error:
        parser.error(str(error))
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    torch.set_num_threads(args.threads)
    os.environ.setdefault("BOON_TICK_SEGMENTS", "1")
    data_config = {**vars(args), "model_tag": tag}
    sampling = {
        "every": args.every,
        "max_snapshots": args.max_snapshots,
        "requested_matches": args.matches,
        "sampling_seed": args.seed,
        "days": args.days,
        "match_modes": args.match_modes,
        "game_modes": args.game_modes,
        "min_rank": args.min_rank,
        "max_rank": args.max_rank,
    }
    if args.prepared_data is not None:
        plan = read_plan(args.plan)
        if args.model == "glm" and not plan.get("glm_features", False):
            logging.getLogger(__name__).warning(
                "Plan lacks GLM objective and buff data. To include these features, "
                "prepare fresh shards with dwp-prepare plan --glm-features."
            )
        if wave_pressure and not plan.get("wave_pressure", False):
            parser.error(
                "this plan has no wave data; prepare a new plan or use --no-wave-pressure"
            )
        matches = load_graph_shards(args.prepared_data, plan)
        sampling = {
            **plan["source"],
            "every": plan["every"],
            "max_snapshots": plan["max_snapshots"],
            "sampling_seed": plan["seed"],
            "requested_matches": plan["requested_matches"],
            "plan_id": plan["plan_id"],
        }
        data_config = {
            "model_tag": tag,
            "prepared_data": str(args.prepared_data),
            "preparation_plan": plan,
        }
    else:
        matches = prepare_matches(
            days=args.days,
            matches=args.matches,
            every=args.every,
            max_snapshots=args.max_snapshots,
            seed=args.seed,
            candidate_limit=args.candidate_limit,
            match_modes=args.match_modes,
            game_modes=args.game_modes,
            min_rank=args.min_rank,
            max_rank=args.max_rank,
            data_version=args.data_version if args.model == "graph" else None,
            wave_pressure=wave_pressure,
            glm_features=args.model == "glm",
        )
    if args.model == "glm":
        from threadpoolctl import threadpool_limits

        from dwp.ml.glm_training import train_glm

        with threadpool_limits(limits=args.threads):
            metrics = train_glm(
                matches,
                args.output,
                model_version=tag,
                seed=args.seed,
                train_fraction=args.train_fraction,
                validation_fraction=args.validation_fraction,
                bins=args.bins,
                sampling=sampling,
                draft_alpha=args.draft_alpha if args.draft_alpha is not None else 0.003,
                state_alpha=args.state_alpha,
                time_effects=args.time_effects or "auto",
            )
        print(
            json.dumps(
                {
                    "output": str(args.output),
                    "test_log_loss": metrics["test"]["log_loss"],
                    "test_ece": metrics["test"]["ece"],
                }
            )
        )
        return
    if args.model == "kumo":
        from dwp.ml.tabular_training import train_tabular

        result = train_tabular(
            matches,
            args.output,
            model_version=tag,
            device=None if args.device == "auto" else args.device,
            seed=args.seed,
            bins=args.bins,
            train_fraction=args.train_fraction,
            validation_fraction=args.validation_fraction,
            context_rows=args.context_rows,
            num_estimators=args.num_estimators,
            features=features,
            data_version=args.data_version,
            sampling=sampling,
        )
    else:
        assert graph_config is not None
        result = train_model(
            matches, args.output, graph_config, data_config=data_config
        )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "test_log_loss": result["test"].log_loss,
                "test_ece": result["test"].ece,
            }
        )
    )


if __name__ == "__main__":
    main()
