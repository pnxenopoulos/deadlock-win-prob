"""Deadlock replay graphs and win-probability modeling."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from dwp.graphs.snapshots import GameState
    from dwp.inference import WinProbabilityModel

__all__ = ["GameState", "WinProbabilityModel"]


def __getattr__(name: str):
    # Release tag and checksum commands also run on dependency-free runners.
    if name == "GameState":
        from dwp.graphs.snapshots import GameState

        return GameState
    if name == "WinProbabilityModel":
        from dwp.inference import WinProbabilityModel

        return WinProbabilityModel
    raise AttributeError(name)
