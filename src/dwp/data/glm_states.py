"""Construct GLM rosters and pre-victory states from match-player event records."""

import polars as pl


def rosters(rows: pl.DataFrame) -> pl.DataFrame:
    return (
        rows.group_by("match_id")
        .agg(
            start=pl.col("start_time").first(),
            label=(pl.col("winning_team").first() == "Team1").cast(pl.UInt8),
            winners=pl.col("winning_team").n_unique(),
            valid_winner=pl.col("winning_team")
            .is_in(["Team0", "Team1"])
            .fill_null(False)
            .all(),
            heroes=pl.col("hero_id").n_unique(),
            archmother_lineup=pl.col("hero_id")
            .filter(pl.col("team") == "Team1")
            .sort(),
            hidden_king_lineup=pl.col("hero_id")
            .filter(pl.col("team") == "Team0")
            .sort(),
        )
        .filter(
            pl.col("winners") == 1,
            pl.col("valid_winner"),
            pl.col("heroes") == 12,
            pl.col("archmother_lineup").list.len() == 6,
            pl.col("hidden_king_lineup").list.len() == 6,
        )
        .sort("start", "match_id")
    )


def snapshots(players: pl.DataFrame) -> pl.DataFrame:
    """At each pre-victory stat timestamp, get 12 measured players and prior events."""
    keys = ["match_id", "hero_id"]
    stats = players.select(
        *keys,
        "team",
        "duration_s",
        t=pl.col("stats.time_stamp_s"),
        worth=pl.col("stats.net_worth"),
        level=pl.col("stats.level"),
    ).explode("t", "worth", "level")
    stats = stats.filter(
        pl.col("t") < pl.col("duration_s"),
        pl.col("t").is_in([180, 360, 540, 720, 900])
        | ((pl.col("t") >= 1200) & (pl.col("t") % 300 == 0)),
    )
    deaths = (
        players.select(
            *keys,
            died=pl.col("death_details.game_time_s"),
            duration=pl.col("death_details.death_duration_s"),
        )
        .explode("died", "duration")
        .drop_nulls()
    )
    states = stats.sort("t").join_asof(
        deaths.sort("died"),
        left_on="t",
        right_on="died",
        by=keys,
        check_sortedness=False,
    )
    states = states.with_columns(
        alive=(
            pl.col("died").is_null()
            | (pl.col("t") >= pl.col("died") + pl.col("duration"))
        )
    )
    aggs = {}
    for side, source in (("archmother", "Team1"), ("hidden_king", "Team0")):
        mask = pl.col("team") == source
        aggs[f"{side}_alive"] = pl.col("alive").filter(mask).cast(pl.Int64).sum()
        aggs[f"{side}_gold_net_worth"] = (
            pl.col("worth").filter(mask).cast(pl.Float64).sum()
        )
        aggs[f"{side}_mean_level"] = pl.col("level").filter(mask).mean()
    states = (
        states.group_by("match_id", "t")
        .agg(rows=pl.len(), heroes=pl.col("hero_id").n_unique(), **aggs)
        .filter(pl.col("rows") == 12, pl.col("heroes") == 12)
        .sort("t")
    )
    events = (
        players.unique("match_id")
        .select(
            "match_id",
            ts=pl.col("objectives.destroyed_time_s"),
            owner=pl.col("objectives.team"),
            kind=pl.col("objectives.team_objective"),
        )
        .explode("ts", "owner", "kind")
        .filter(pl.col("ts") > 0)
    )
    for kind, prefix, count in (
        ("walker", "Tier2Lane", 3),
        ("shrine", "TitanShieldGenerator", 2),
    ):
        counts = {}
        for side, team in (("archmother", "Team1"), ("hidden_king", "Team0")):
            counts[f"{side}_{kind}_standing"] = (
                (pl.col("owner") == team).cast(pl.Int64).sum()
            )
        ev = (
            events.filter(pl.col("kind").str.starts_with(prefix))
            .group_by("match_id", "ts")
            .agg(**counts)
            .sort("ts")
        )
        ev = ev.with_columns(
            (count - pl.col(col).cum_sum().over("match_id")).alias(col)
            for col in counts
        )
        states = (
            states.join_asof(
                ev, left_on="t", right_on="ts", by="match_id", check_sortedness=False
            )
            .drop("ts")
            .with_columns(pl.col(col).fill_null(count) for col in counts)
        )
    return (
        states.rename({"t": "elapsed_seconds"})
        .drop("rows", "heroes")
        .join(rosters(players), on="match_id", validate="m:1")
    )
