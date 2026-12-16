"""Load match data from deadlock-api (https://data.deadlock-api.com)."""

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Literal
from urllib.parse import urljoin

import polars as pl
import requests

from dwp.data._http import USER_AGENT

MANIFEST_URL = "https://data.deadlock-api.com/v1/manifest.json"

# Ranked badges use tier * 10 + subrank (I through VI). Obscurus has no subranks.
RANKS = (
    "Initiate",
    "Seeker",
    "Acolyte",
    "Sentinel",
    "Mystic",
    "Ritualist",
    "Emissary",
    "Oracle",
    "Phantom",
    "Ascendant",
    "Eternus",
)
_RANKED_BADGES = tuple(
    tier * 10 + sub for tier in range(1, len(RANKS) + 1) for sub in range(1, 7)
)
_BADGES = (0,) + _RANKED_BADGES


def rank_bound(value: str, *, upper: bool = False) -> int:
    """Resolve a CLI tier name to its inclusive edge, or accept a badge ID."""
    if value.casefold() in ("obscurus", "unranked"):
        return 0
    for tier, name in enumerate(RANKS, 1):
        if value.casefold() == name.casefold():
            return tier * 10 + (6 if upper else 1)
    if value.isdecimal() and int(value) in _BADGES:
        return int(value)
    raise ValueError(
        f"invalid rank {value!r}, expected a tier name, 0 (Obscurus), "
        "or a ranked badge ID (11–116, subrank 1–6)"
    )


def validate_ranks(min_rank: int | None, max_rank: int | None) -> None:
    for rank in (min_rank, max_rank):
        if rank is not None and rank not in _BADGES:
            raise ValueError(
                f"invalid rank badge {rank}, expected 0 (Obscurus) or "
                "tier 1–11 and subrank 1–6"
            )
    if min_rank is not None and max_rank is not None and min_rank > max_rank:
        raise ValueError("min_rank cannot exceed max_rank")


type MatchMode = Literal[
    "Invalid",
    "Unranked",
    "PrivateLobby",
    "CoopBot",
    "Ranked",
    "ServerTest",
    "Tutorial",
    "HeroLabs",
    "NewPlayerPlacement",
]
type GameMode = Literal[
    "Invalid",
    "Normal",
    "OneVsOneTest",
    "Sandbox",
    "StreetBrawl",
    "ExploreNYC",
    "Internal",
]


def load_latest_match_salts() -> pl.DataFrame:
    """Fetch the manifest and read its match_salts Parquet files."""
    response = requests.get(
        MANIFEST_URL, headers={"User-Agent": USER_AGENT}, timeout=30
    )
    response.raise_for_status()
    manifest = response.json()
    return pl.read_parquet(
        [
            urljoin(f"{manifest['public_url']}/", file["key"])
            for file in manifest["tables"]["match_salts"]["files"]
        ]
    )


def recent_match_player_files(days: int) -> list[str]:
    """Resolve the UTC file build-age window once, newest files first."""
    if days <= 0:
        raise ValueError("days must be positive")
    cutoff = datetime.now(UTC) - timedelta(days=days)
    response = requests.get(
        MANIFEST_URL, headers={"User-Agent": USER_AGENT}, timeout=30
    )
    response.raise_for_status()
    manifest = response.json()
    return [
        urljoin(f"{manifest['public_url']}/", file["key"])
        for file in sorted(
            manifest["tables"]["match_player"]["files"],
            key=lambda f: f["built_at"],
            reverse=True,
        )
        if datetime.fromisoformat(file["built_at"]) >= cutoff
    ]


def eligible_match_players(
    urls: list[str], match_modes: Sequence[MatchMode], game_modes: Sequence[GameMode]
) -> pl.LazyFrame:
    """Select player records for team victories in the requested modes."""
    matches = pl.scan_parquet(urls).filter(
        pl.col("match_mode").is_in(match_modes),
        pl.col("match_outcome") == "TeamWin",
    )
    if game_modes is not None:
        matches = matches.filter(pl.col("game_mode").is_in(game_modes))
    return matches


def load_recent_matches(
    days: int = 7,
    match_modes: Sequence[MatchMode] = ("Ranked",),
    game_modes: Sequence[GameMode] = ("Normal",),
    *,
    limit: int | None = None,
    min_rank: int | None = None,
    max_rank: int | None = None,
) -> pl.DataFrame:
    """Return unique match_id/winning_team pairs from files built in the last days.

    Modes use their enum names and default to Ranked and Normal;
    only TeamWin outcomes are included. File age uses UTC build timestamps,
    so matches in those files may have older start times. Optional limit bounds
    the number of distinct matches collected, visiting newer files first.
    Rank bounds are inclusive Deadlock API average_badge IDs for the lobby.
    A bounded query includes Obscurus only when a bound explicitly selects 0.
    """
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    validate_ranks(min_rank, max_rank)
    urls = recent_match_player_files(days)
    if not urls:
        return pl.DataFrame(schema={"match_id": pl.UInt64, "winning_team": pl.String})
    matches = eligible_match_players(urls, match_modes, game_modes)
    if min_rank is not None or max_rank is not None:
        # Filter the match-level badge before deduplication and candidate limits.
        badges = _BADGES if 0 in (min_rank, max_rank) else _RANKED_BADGES
        allowed = [
            b
            for b in badges
            if (min_rank is None or min_rank <= b)
            and (max_rank is None or b <= max_rank)
        ]
        matches = matches.filter(pl.col("average_badge").is_in(allowed))
    selected = matches.select("match_id", "winning_team").unique(maintain_order=True)
    if limit is not None:
        selected = selected.head(limit)
    return selected.collect(engine="streaming")
