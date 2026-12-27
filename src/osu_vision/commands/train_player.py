"""Train the player, which decides what the hands do. Offline.

It plays simulated games and a teacher that knows the charts corrects it, in
rounds. Progress is saved every minute. After Ctrl+C, a crash or a shutdown,
run the same command again to continue.
"""

import argparse
from pathlib import Path

from osu_vision.paths import DETECTOR, RINGS
from osu_vision.training.player import Settings, train


def main(arguments: list[str]) -> None:
    default = Settings()
    parser = argparse.ArgumentParser(
        prog="osu_lab.py train-player", description=__doc__
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--detector", type=Path, default=DETECTOR, help="It sees through this"
    )
    parser.add_argument("--rings", type=Path, default=RINGS)
    parser.add_argument("--rounds", type=int, default=default.rounds)
    parser.add_argument("--workers", type=int, default=default.workers)
    parser.add_argument(
        "--from",
        dest="start_from",
        type=Path,
        help="Improve this player instead of starting from nothing",
    )
    args = parser.parse_args(arguments)
    if args.output.exists():
        parser.error("Output exists; name a new model")
    if args.start_from and not args.start_from.is_file():
        parser.error("There is no such player to start from")
    settings = Settings(
        rounds=args.rounds,
        workers=args.workers,
        start_from=str(args.start_from or ""),
    )
    train(args.output, args.detector, args.rings, settings)
