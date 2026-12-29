"""Score the policy offline. The results are predictions, not gameplay.

`recordings` replays real captured frames. `exam` plays simulated maps of
every kind in a closed loop, where missed notes stay and hit notes vanish.
"""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from osu_vision.evaluation import benchmark
from osu_vision.evaluation.answers import Answers, fingerprint
from osu_vision.evaluation.exam import (
    CASES,
    Rig,
    ladder_cases,
    library_cases,
    mod_cases,
    pile_cases,
    sit,
    slider_cases,
    stream_cases,
    value_cases,
    world_cup_cases,
)
from osu_vision.evaluation.recordings import score_recordings
from osu_vision.paths import DETECTOR, PLAYER, RINGS
from osu_vision.simulation.session import BUSY, Delays

PAPERS = {
    "benchmark": benchmark.benchmark_cases,
    "practice": lambda: CASES,
    "library": library_cases,
    "world-cup": world_cup_cases,
    "ladder": ladder_cases,
    "mods": mod_cases,
    "values": value_cases,
    "piles": pile_cases,
    "streams": stream_cases,
    "sliders": slider_cases,
}


def _names(args) -> dict:
    """The models without the folders of this computer."""
    names = {}
    for what in ("checkpoint", "rings", "player"):
        path = getattr(args, what)
        names[what] = path.name if path else None
    return names


def _recordings(args) -> dict:
    results = []
    for result in score_recordings(
        args.checkpoint, args.rings, args.player, args.device, args.workers
    ):
        results.append(result)
        hidden = " no cursor" if result["cursor_hidden"] else ""
        print(
            f"{result['recording'] + hidden:32s}"
            f" {result['matched']:3d}/{result['objects']:<3d}"
            f"  extra {result['extra_clicks']:2d}"
            f"  great {100 * result['within_great']:5.1f}%"
            f"  error p50/p95 {result['timing_abs_p50_p95_ms']} ms",
            flush=True,
        )
    return {**_names(args), "results": results}


def _health(result: dict) -> str:
    if result["failed_ms"] is not None:
        return "FAILED"
    return f"health >= {100 * result['lowest_health']:.0f}%"


def _print_groups(groups: list[dict]) -> None:
    for group in groups:
        print(
            f"{group['group']:18s} {100 * group['mean_accuracy']:5.1f}%"
            f"  full combos {group['full_combos']:2d}/{group['games']:<2d}"
            f"  survived {group['survived']:2d}/{group['games']:<2d}"
            f"  missed {group['missed_per_1000']:6.1f} of 1000 notes"
            f"  dots and turns lost {group['checks_missed']}/{group['checks']}"
        )


def _unfinished(output: Path) -> Path:
    return output.with_name(output.name + ".unfinished")


def _answers(args, settings: dict) -> Answers | None:
    """Where finished games are kept, if the report is kept at all."""
    if not args.output:
        return None
    models = [
        fingerprint(path)
        for path in (args.checkpoint, args.rings, args.player)
    ]
    exam = {**settings, "models": models}
    return Answers(_unfinished(args.output), exam)


def _exam(args) -> dict:
    rig = Rig(
        args.checkpoint,
        args.rings,
        args.player,
        seed=args.seed,
        seconds=args.seconds,
        device=args.device,
        delays=BUSY if args.busy else Delays(fps=args.fps),
        rhythm=args.rhythm,
        overall_difficulty=args.od,
        drain_rate=args.hp,
    )
    settings = {**asdict(rig), **_names(args), "paper": args.paper}
    answers = _answers(args, settings)
    cases = PAPERS[args.paper]()

    def play(cases):
        return sit(cases, rig, args.workers)

    results = []
    for result in answers.complete(cases, play) if answers else play(cases):
        results.append(result)
        print(
            f"{result['case']:32s} {100 * result['accuracy']:5.1f}%"
            f"  miss {result['miss']:3d}/{result['notes']:<3d}"
            f"  dots {result['checks_missed']:3d}/{result['checks']:<3d}"
            f"  error {result['error_median_ms']:+5.1f}"
            f" ± {result['error_spread_ms']:4.1f} ms"
            f"  {_health(result)}",
            flush=True,
        )
    mean = float(np.mean([r["accuracy"] for r in results]))
    survived = sum(r["failed_ms"] is None for r in results)
    lost, checks = (
        sum(r[what] for r in results) for what in ("checks_missed", "checks")
    )
    print(
        f"{'mean':32s} {100 * mean:5.1f}%  survived {survived}/{len(results)}"
        f"  dots and turns lost {lost}/{checks}"
    )
    report = {"rig": settings, "mean_accuracy": mean, "results": results}
    if args.paper == "benchmark":
        report["groups"] = benchmark.summary(results)
        _print_groups(report["groups"])
    return report


def main(arguments: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="osu_lab.py evaluate", description=__doc__
    )
    parser.add_argument("source", choices=("recordings", "exam"))
    parser.add_argument("--checkpoint", type=Path, default=DETECTOR)
    parser.add_argument("--rings", type=Path, default=RINGS)
    parser.add_argument(
        "--no-rings",
        dest="rings",
        action="store_const",
        const=None,
        help="Read approach rings with the detector alone",
    )
    parser.add_argument("--player", type=Path, default=PLAYER)
    parser.add_argument(
        "--rules",
        dest="player",
        action="store_const",
        const=None,
        help="Let the written rules play instead of the learned player",
    )
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() or 1,
        help="Games at the same time; without it, one for each processor",
    )
    parser.add_argument(
        "--paper",
        choices=tuple(PAPERS),
        default="practice",
        help="Whole hard songs in groups, to compare two players; generated "
        "charts at OD 10 and HP 10; real ones as they are; the "
        "pools of the newest osu! World Cup; or its charts from 9 to 15 "
        "stars, with every combination of mods, or at other AR and CS",
    )
    parser.add_argument("--seconds", type=float, default=Rig.seconds)
    parser.add_argument(
        "--seed", type=int, default=0, help="Another seed is another exam"
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=Delays.fps,
        help="Pictures per second, as a slower or faster computer has them",
    )
    parser.add_argument(
        "--busy",
        action="store_true",
        help="Pictures as few, late and unsteady as in the real plays of a "
        "hard map; takes the place of --fps",
    )
    parser.add_argument(
        "--rhythm",
        choices=("off", "notes", "sound"),
        default=Rig.rhythm,
        help="Help the written rules with a beat; needs --rules",
    )
    parser.add_argument(
        "--od",
        type=float,
        default=Rig.overall_difficulty,
        help="Judge the exam this strictly, before mods",
    )
    parser.add_argument("--hp", type=float, default=Rig.drain_rate)
    parser.add_argument(
        "--output",
        type=Path,
        help="Write the report here; an exam that was stopped goes on where "
        "it was when it is started again in the same way",
    )
    args = parser.parse_args(arguments)
    if args.rhythm != "off" and args.player:
        parser.error("Only the written rules can use a rhythm: add --rules")
    report = _recordings(args) if args.source == "recordings" else _exam(args)
    if args.output:
        text = json.dumps({"gameplay": False, **report}, indent=2)
        args.output.write_text(text)
        _unfinished(args.output).unlink(missing_ok=True)
