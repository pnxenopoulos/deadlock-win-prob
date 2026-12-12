"""Verify causal boundaries in the historical snapshot reconstruction."""

import polars as pl

from dwp.data.glm_states import snapshots


def test_death_respawn_objective_and_final_stat_boundaries():
    players = []
    for hero in range(1, 13):
        players.append(
            {
                "match_id": 1,
                "hero_id": hero,
                "team": "Team1" if hero <= 6 else "Team0",
                "duration_s": 720,
                "winning_team": "Team0",
                "start_time": 1000,
                "stats.time_stamp_s": [180, 360, 540, 720],
                "stats.net_worth": [100, 200, 350, 450],
                "stats.level": [1, 2, 3, 4],
                "death_details.game_time_s": [180, 541] if hero == 1 else [],
                "death_details.death_duration_s": [180, 45] if hero == 1 else [],
                "objectives.destroyed_time_s": [360, 500],
                "objectives.team": ["Team1", "Team0"],
                "objectives.team_objective": ["Tier2Lane1", "TitanShieldGenerator2"],
            }
        )
    result = snapshots(pl.DataFrame(players)).sort("elapsed_seconds")
    assert result["elapsed_seconds"].to_list() == [180, 360, 540]
    assert result["archmother_alive"].to_list() == [5, 6, 6]
    assert result["hidden_king_alive"].to_list() == [6, 6, 6]
    assert result["archmother_walker_standing"].to_list() == [3, 2, 2]
    assert result["hidden_king_shrine_standing"].to_list() == [2, 2, 1]
    assert result["archmother_lineup"].to_list() == [list(range(1, 7))] * 3
