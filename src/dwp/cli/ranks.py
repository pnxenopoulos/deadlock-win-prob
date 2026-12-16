"""Rank options shared by replay discovery commands."""

import argparse

from dwp.data.deadlock_api import rank_bound


def add_rank_options(parser: argparse.ArgumentParser) -> None:
    def parse(value: str, *, upper: bool = False) -> int:
        try:
            return rank_bound(value, upper=upper)
        except ValueError as error:
            raise argparse.ArgumentTypeError(str(error)) from error

    parser.add_argument(
        "--min-rank",
        type=parse,
        help="Lowest lobby tier or badge, e.g. Phantom or 91 (0 includes Obscurus)",
    )
    parser.add_argument(
        "--max-rank",
        type=lambda value: parse(value, upper=True),
        help="Highest lobby tier or badge, e.g. Ascendant or 106 (0 for Obscurus only)",
    )
