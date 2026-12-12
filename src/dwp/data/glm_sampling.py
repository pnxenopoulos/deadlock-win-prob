"""Sample complete event-based GLM states from recent match-player files."""

from collections.abc import Sequence
from itertools import batched
from random import Random

import polars as pl

from dwp.data.deadlock_api import (
    GameMode,
    MatchMode,
    eligible_match_players,
    recent_match_player_files,
)
from dwp.data.glm_states import snapshots

_PLAYER_COLUMNS = (
    "match_id",
    "start_time",
    "duration_s",
    "team",
    "hero_id",
    "winning_team",
    "stats.time_stamp_s",
    "stats.level",
    "stats.net_worth",
    "death_details.game_time_s",
    "death_details.death_duration_s",
    "objectives.destroyed_time_s",
    "objectives.team",
    "objectives.team_objective",
)


def sample_glm_states(
    *,
    days: int,
    matches: int,
    seed: int,
    max_snapshots: int,
    match_modes: Sequence[MatchMode],
    game_modes: Sequence[GameMode],
    candidate_limit: int | None = None,
) -> tuple[pl.DataFrame, dict]:
    """Visit newer files first and keep a seeded sample of usable whole matches."""
    if matches < 4 or max_snapshots < 1:
        raise ValueError(
            "GLM sampling requires at least 4 matches and positive max-snapshots"
        )
    limit = candidate_limit if candidate_limit is not None else max(100, 20 * matches)
    if limit < matches:
        raise ValueError("candidate-limit must be at least matches")
    rng = Random(seed)
    selected: set[int] = set()
    attempts = 0
    frames = []
    sources = []
    for url in recent_match_player_files(days):
        records = eligible_match_players([url], match_modes, game_modes).filter(
            pl.col("match_id").is_not_null(),
            pl.col("start_time").is_not_null(),
            pl.col("hero_id") > 0,
        )
        # Fetch event histories only for bounded batches of candidate rosters.
        ids = (
            records.group_by("match_id")
            .len()
            .filter(pl.col("len") == 12)
            .collect()["match_id"]
            .to_list()
        )
        pool = sorted(set(ids) - selected)
        candidates = rng.sample(pool, min(limit - attempts, len(pool)))
        used = []
        for batch in batched(candidates, min(256, matches)):
            players = (
                records.filter(pl.col("match_id").is_in(batch))
                .select(_PLAYER_COLUMNS)
                .collect()
            )
            states = snapshots(players).sort("match_id", "elapsed_seconds")
            groups = states.partition_by("match_id", as_dict=True)
            attempts += len(batch)
            for match_id in batch:
                rows = groups.get((match_id,))
                if rows is None:
                    continue
                if len(rows) > max_snapshots:
                    indices = Random(seed + match_id).sample(
                        range(len(rows)), max_snapshots
                    )
                    rows = rows[sorted(indices)]
                frames.append(rows)
                selected.add(match_id)
                used.append(match_id)
                if len(selected) == matches:
                    break
            if len(selected) == matches:
                break
        if used:
            sources.append({"file": url, "match_ids": used})
        if len(selected) == matches or attempts == limit:
            break
    if len(selected) < 4:
        raise ValueError(
            f"Found {len(selected)} usable GLM matches; need at least 4. Widen the file-age window or change the mode filters."
        )
    return pl.concat(frames), {
        "table": "match_player",
        "days": days,
        "requested_matches": matches,
        "match_modes": list(match_modes),
        "game_modes": list(game_modes),
        "seed": seed,
        "max_snapshots": max_snapshots,
        "candidate_limit": limit,
        "sources": sources,
    }
