"""Tests for loading match data from deadlock-api."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock, patch

import polars as pl
import pytest
import requests
from polars.testing import assert_frame_equal

from dwp.data._http import USER_AGENT
from dwp.data.deadlock_api import (
    load_latest_match_salts,
    load_recent_matches,
    rank_bound,
)


def test_load_latest_match_salts(tmp_path: Path) -> None:
    frames = [pl.DataFrame({"match_id": [1]}), pl.DataFrame({"match_id": [2]})]
    for index, frame in enumerate(frames):
        frame.write_parquet(tmp_path / f"{index}.parquet")
    response = Mock()
    response.json.return_value = {
        "public_url": tmp_path.as_uri(),
        "tables": {
            "match_salts": {"files": [{"key": "0.parquet"}, {"key": "1.parquet"}]}
        },
    }

    with patch("dwp.data.deadlock_api.requests.get", return_value=response) as get:
        result = load_latest_match_salts()

    get.assert_called_once_with(
        "https://data.deadlock-api.com/v1/manifest.json",
        headers={"User-Agent": USER_AGENT},
        timeout=30,
    )
    response.raise_for_status.assert_called_once_with()
    assert_frame_equal(result, pl.concat(frames))


def test_load_latest_match_salts_http_error() -> None:
    response = Mock()
    response.raise_for_status.side_effect = requests.HTTPError("503 Unavailable")

    with (
        patch("dwp.data.deadlock_api.requests.get", return_value=response),
        pytest.raises(requests.HTTPError, match="503"),
    ):
        load_latest_match_salts()

    response.json.assert_not_called()


@pytest.fixture
def match_player_response(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Mock:
    now = datetime(2026, 10, 22, tzinfo=UTC)
    clock = Mock(wraps=datetime)
    clock.now.return_value = now
    monkeypatch.setattr("dwp.data.deadlock_api.datetime", clock)
    frame = pl.DataFrame(
        {
            "match_id": [1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "match_mode": [
                "Ranked",
                "Ranked",
                "Unranked",
                "Ranked",
                "Ranked",
                "Ranked",
                "Ranked",
                None,
                "Ranked",
                "Ranked",
                "Ranked",
            ],
            "game_mode": [
                "Normal",
                "Normal",
                "Normal",
                "StreetBrawl",
                "Normal",
                "Normal",
                "Normal",
                "Normal",
                None,
                "Normal",
                "Normal",
            ],
            "match_outcome": [
                "TeamWin",
                "TeamWin",
                "TeamWin",
                "TeamWin",
                "Error",
                "Draw",
                None,
                "TeamWin",
                "TeamWin",
                "TeamWin",
                "TeamWin",
            ],
            "winning_team": [
                "Team0",
                "Team0",
                "Team1",
                "Team1",
                "Team0",
                "Team1",
                "Team0",
                "Team1",
                "Team0",
                "Team1",
                "Team1",
            ],
            "start_time": [datetime(2024, 1, 1, tzinfo=UTC)] * 11,
        },
        schema_overrides={"match_id": pl.UInt64},
    )
    frame.head(9).write_parquet(tmp_path / "recent.parquet")
    pl.concat([frame.head(1), frame.slice(9, 1)]).write_parquet(
        tmp_path / "boundary.parquet"
    )
    frame.tail(1).write_parquet(tmp_path / "three_days.parquet")
    response = Mock()
    response.json.return_value = {
        "public_url": tmp_path.as_uri(),
        "tables": {
            "match_player": {
                "files": [
                    {
                        "key": "recent.parquet",
                        "built_at": (now - timedelta(days=1)).isoformat(),
                    },
                    {
                        "key": "boundary.parquet",
                        "built_at": (now - timedelta(days=7)).isoformat(),
                    },
                    {
                        "key": "three_days.parquet",
                        "built_at": (now - timedelta(days=3)).isoformat(),
                    },
                    {
                        "key": "old_file_must_not_be_read.parquet",
                        "built_at": (
                            now - timedelta(days=7, microseconds=1)
                        ).isoformat(),
                    },
                ]
            }
        },
    }
    monkeypatch.setattr(
        "dwp.data.deadlock_api.requests.get", Mock(return_value=response)
    )
    return response


@pytest.mark.parametrize(
    ("days", "expected_ids", "expected_teams"),
    [
        (7, [1, 9, 10], ["Team0", "Team1", "Team1"]),
        (2, [1], ["Team0"]),
    ],
)
def test_load_recent_matches_defaults(
    match_player_response: Mock,
    days: int,
    expected_ids: list[int],
    expected_teams: list[str],
) -> None:
    with patch(
        "dwp.data.deadlock_api.requests.get", return_value=match_player_response
    ) as get:
        result = load_recent_matches(days)

    get.assert_called_once_with(
        "https://data.deadlock-api.com/v1/manifest.json",
        headers={"User-Agent": USER_AGENT},
        timeout=30,
    )
    expected = pl.DataFrame(
        {"match_id": expected_ids, "winning_team": expected_teams},
        schema={"match_id": pl.UInt64, "winning_team": pl.String},
    )
    assert_frame_equal(result, expected, check_row_order=False)
    match_player_response.raise_for_status.assert_called_once_with()


def test_load_recent_matches_mode_filters(match_player_response: Mock) -> None:
    result = load_recent_matches(
        7, match_modes=["Ranked", "Unranked"], game_modes=["Normal", "StreetBrawl"]
    )

    assert result["match_id"].sort().to_list() == [1, 2, 3, 9, 10]


def test_load_recent_matches_game_mode_filter(match_player_response: Mock) -> None:
    result = load_recent_matches(7, game_modes=["Normal"])

    assert result["match_id"].sort().to_list() == [1, 9, 10]


def test_load_recent_matches_empty_filters(match_player_response: Mock) -> None:
    assert load_recent_matches(7, match_modes=[]).is_empty()
    assert load_recent_matches(7, game_modes=[]).is_empty()
    assert load_recent_matches(7, match_modes=["Tutorial"]).is_empty()


def test_load_recent_matches_no_recent_files(match_player_response: Mock) -> None:
    match_player_response.json.return_value["tables"]["match_player"]["files"] = []

    result = load_recent_matches(7)

    assert result.is_empty()
    assert result.schema == {"match_id": pl.UInt64, "winning_team": pl.String}


@pytest.mark.parametrize("days", [0, -1])
def test_load_recent_matches_invalid_days(
    match_player_response: Mock, days: int
) -> None:
    with pytest.raises(ValueError, match="days must be positive"):
        load_recent_matches(days)

    match_player_response.raise_for_status.assert_not_called()


def test_load_recent_matches_http_error(match_player_response: Mock) -> None:
    match_player_response.raise_for_status.side_effect = requests.HTTPError(
        "503 Unavailable"
    )

    with pytest.raises(requests.HTTPError, match="503"):
        load_recent_matches(7)

    match_player_response.json.assert_not_called()


def test_limit_keeps_unique_matches_and_newer_files_first(
    match_player_response: Mock,
) -> None:
    result = load_recent_matches(7, limit=2)
    assert result["match_id"].to_list() == [1, 10]
    with pytest.raises(ValueError, match="limit"):
        load_recent_matches(7, limit=0)


def test_match_rank_filter_is_inclusive_and_precedes_limit(
    match_player_response, tmp_path
):
    path = tmp_path / "recent.parquet"
    rows = pl.read_parquet(path).head(1)
    badges = [0, None, 86, 91, 91, 96, 101, 106, 111]
    pl.concat([rows] * len(badges)).with_columns(
        match_id=pl.Series([1, 2, 3, 4, 4, 5, 6, 7, 8]),
        average_badge=pl.Series(badges, dtype=pl.UInt32),
        player_rank_initial_display_rank=pl.lit(116),
        average_badge_team0=pl.lit(0),
    ).write_parquet(path)
    assert load_recent_matches(2)["match_id"].to_list() == list(range(1, 9))
    assert load_recent_matches(2, min_rank=91, max_rank=106)["match_id"].to_list() == [
        4,
        5,
        6,
        7,
    ]
    assert load_recent_matches(2, min_rank=91, limit=2)["match_id"].to_list() == [4, 5]
    assert load_recent_matches(2, max_rank=91)["match_id"].to_list() == [3, 4]
    assert load_recent_matches(2, min_rank=96, max_rank=96)["match_id"].to_list() == [5]
    assert rank_bound("phantom") == 91
    assert rank_bound("Ascendant", upper=True) == 106
    assert rank_bound("114", upper=True) == 114


def test_zero_rank_selects_obscurus_but_not_unknown_badges(
    match_player_response, tmp_path
):
    path = tmp_path / "recent.parquet"
    row = pl.read_parquet(path).head(1)
    badges = [0, None, 10, 11, 97, 116]
    pl.concat([row] * len(badges)).with_columns(
        match_id=pl.Series(range(1, len(badges) + 1)),
        average_badge=pl.Series(badges, dtype=pl.UInt32),
    ).write_parquet(path)

    assert load_recent_matches(2, min_rank=0, max_rank=116)["match_id"].to_list() == [
        1,
        4,
        6,
    ]
    assert load_recent_matches(2, min_rank=0, max_rank=0)["match_id"].to_list() == [1]
    assert load_recent_matches(2, max_rank=0)["match_id"].to_list() == [1]
    assert load_recent_matches(2, max_rank=116)["match_id"].to_list() == [4, 6]
    assert rank_bound("unranked", upper=True) == 0


@pytest.mark.parametrize(
    "low,high", [(-1, None), (10, None), (97, None), (None, 117), (101, 91), (11, 0)]
)
def test_invalid_rank_never_fetches(low, high, match_player_response):
    with pytest.raises(ValueError, match="rank"):
        load_recent_matches(2, min_rank=low, max_rank=high)
    match_player_response.raise_for_status.assert_not_called()
