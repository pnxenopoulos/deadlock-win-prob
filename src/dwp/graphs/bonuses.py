"""Team objectives and pickup advantages observed through each replay tick."""

from bisect import bisect_right
from collections import defaultdict

import polars as pl
from boon import Demo, modifier_names

SIDES = {2: "hidden_king", 3: "archmother"}
BONUS_FIELDS = (
    "guardian_standing",
    "mid_boss_captures",
    "rejuvenators",
    "bridge_buffs",
    "urn_returns",
    "permanent_buff_gains",
)

# Match only the actual buffs, excluding proximity auras and pickup helpers.
_BRIDGE = {
    name
    for kind in ("gun", "movement", "casting", "survival")
    for name in (
        f"{kind}_powerup_pickup",
        f"{kind}_powerup_pickup/{kind}_powerup_pickup",
    )
}
_REJUV = {
    "modifier_citadel_rebirth_credit",
    "citadel_item_pickup_rejuv/modifier_citadel_rebirth_credit",
}


def _permanent_gains(events: pl.DataFrame) -> pl.DataFrame:
    """Count increases to a hero's best observed total for each permanent stat.

    Boon combines urn and breakable rewards. Deltas use incompatible units,
    and a penalty followed by its reversal must not register as a new pickup.
    """
    keys = ["hero_id", "stat_type"]
    previous_best = (
        pl.col("total").cum_max().shift(fill_value=0).over(keys).clip(lower_bound=0)
    )
    return (
        events.sort("tick", maintain_order=True)
        .with_columns(total=pl.col("amount").cast(pl.Float64).cum_sum().over(keys))
        # Ignore floating-point noise when a recorded penalty is reversed.
        .filter(pl.col("total") - previous_best > 1e-5)
    )


def _modifier_counts(
    ticks: pl.Series, modifiers: pl.DataFrame, kills: list[int], rejuv: set[int]
) -> dict[str, list[int]]:
    """Sweep one team's bridge and Rejuvenator events in recording order."""
    grants = set()
    active = {}
    counts = defaultdict(list)
    events = modifiers.select(
        "tick", "event", "serial", "modifier_id", "hero_id"
    ).iter_rows()
    event = next(events, None)
    for tick in ticks:
        while event is not None and event[0] <= tick:
            when, action, serial, modifier, hero = event
            if action == "removed":
                active.pop(serial, None)
            else:
                active[serial] = (modifier, hero)
                if modifier in rejuv and action == "applied":
                    # Kill rows identify the neutral boss. Use the grant to
                    # identify its recipient team, once per boss across heroes.
                    grants.add(bisect_right(kills, when))
            event = next(events, None)
        counts["mid_boss_captures"].append(len(grants))
        counts["rejuvenators"].append(
            len({h for m, h in active.values() if m in rejuv})
        )
        counts["bridge_buffs"].append(sum(m not in rejuv for m, _ in active.values()))
    return counts


def bonus_features(
    demo: Demo, ticks: pl.DataFrame, troopers: pl.DataFrame, data_version: str | None
) -> pl.DataFrame:
    """Summarize sampled Guardians and sparse events, including between samples."""
    heroes = demo.players.select("hero_id", "team_num").filter(
        pl.col("hero_id") > 0,
        pl.col("hero_id").is_unique(),
        pl.col("team_num").is_in(list(SIDES)),
    )
    names = modifier_names(data_version)
    bridge = {i for i, name in names.items() if name in _BRIDGE}
    rejuv = {i for i, name in names.items() if name in _REJUV}
    if not bridge or not rejuv:
        raise ValueError("boon-data is missing bridge or Rejuvenator modifiers")

    guardians = troopers.filter(
        pl.col("trooper_type") == "trooper_boss", pl.col("health") > 0
    )
    modifiers = (
        demo.active_modifiers.filter(pl.col("modifier_id").is_in(list(bridge | rejuv)))
        .join(heroes, on="hero_id", how="inner", maintain_order="left")
        .sort("tick", maintain_order=True)
    )
    returns = demo.urn.filter(pl.col("event") == "returned").select("tick", "hero_id")
    gains = _permanent_gains(demo.stat_modifier_events)
    kills = demo.mid_boss.filter(pl.col("event") == "killed")["tick"].sort().to_list()
    result = ticks
    for team, side in SIDES.items():
        owned = pl.col("team_num") == team
        towers = (
            guardians.filter(owned)
            .group_by("tick")
            .agg(pl.col("entity_id").n_unique().alias(f"{side}_guardian_standing"))
        )
        result = result.join(
            towers, on="tick", how="left", maintain_order="left"
        ).with_columns(pl.col(f"{side}_guardian_standing").fill_null(0))
        roster = heroes.filter(owned).select("hero_id")
        for name, events in (("urn_returns", returns), ("permanent_buff_gains", gains)):
            times = (
                events.join(roster, on="hero_id", how="semi")["tick"].sort().to_list()
            )
            result = result.with_columns(
                pl.Series(
                    f"{side}_{name}", [bisect_right(times, t) for t in ticks["tick"]]
                )
            )

        counts = _modifier_counts(ticks["tick"], modifiers.filter(owned), kills, rejuv)
        result = result.with_columns(
            pl.Series(f"{side}_{name}", values) for name, values in counts.items()
        )
    return result
