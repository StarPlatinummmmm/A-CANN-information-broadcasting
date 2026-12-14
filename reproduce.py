"""Runs use independent directories. The six-run comparison reads only full cohorts."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from protocols import ABLATIONS, SCHEDULES, protocol


def invoke(*args):
    subprocess.run([sys.executable, *map(str, args)], check=True)


def controls(args):
    from verify import read_run
    from plots import control_panels

    choices = ABLATIONS if args.task == "ablation" else SCHEDULES
    conditions = [args.condition] if args.condition else choices
    folder = args.runs or Path("runs") / (args.task + ("-smoke" if args.smoke else ""))
    series = {}
    for name in conditions:
        spec = protocol(name)
        steps = 500 if args.smoke else spec.duration
        path = folder / f"{name}_seed{args.seed}"
        if not path.exists():
            invoke(
                "run.py",
                "--condition",
                name,
                "--seed",
                args.seed,
                "--steps",
                steps,
                "--output",
                path,
                *(["--smoke"] if args.smoke else []),
            )
        series[name] = read_run(
            path, args.seed, None, steps, args.smoke, condition=name
        )
        print(path, series[name][-1], flush=True)
    if not args.smoke and not args.condition:
        control_panels(args.task, series, args.seed)


def main():
    os.chdir(Path(__file__).resolve().parent)
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="task", required=True)
    for task in ("check", "reference", "sweeps", "validate"):
        commands.add_parser(task)
    for task in ("smoke", "train", "figures"):
        sub = commands.add_parser(task)
        sub.add_argument(
            "--runs",
            type=Path,
            default=Path("runs/smoke" if task == "smoke" else "runs/full"),
        )
        if task == "smoke":
            sub.add_argument("--steps", type=int, default=500)
        if task == "train":
            sub.add_argument("--seed", type=int, choices=(42, 43, 44))
            sub.add_argument("--theta", type=int, choices=(0, 1))
    for task, conditions in (("ablation", ABLATIONS), ("anneal", SCHEDULES)):
        sub = commands.add_parser(task)
        sub.add_argument("--condition", choices=conditions)
        sub.add_argument("--seed", type=int, choices=(42, 43, 44), default=42)
        sub.add_argument("--runs", type=Path)
        sub.add_argument(
            "--smoke",
            action="store_true",
            help="500 steps with eight stationary queries",
        )
    args = p.parse_args()
    if args.task in ("ablation", "anneal"):
        controls(args)
        return
    if args.task == "check":
        invoke("-m", "pytest", "-q", "test_reproduction.py")
    elif args.task == "reference":
        from plots import reference_panels
        from verify import verify_metrics

        verify_metrics()
        reference_panels()
    elif args.task == "sweeps":
        invoke("traces.py")
        from plots import sweep_panels

        sweep_panels()
    elif args.task == "figures":
        from plots import learning

        learning(args.runs)
    elif args.task == "validate":
        from verify import validate

        # A fresh checkout has no checkpoints or decoded traces.
        if any(
            not Path(f"runs/smoke/theta{theta}_seed42").exists() for theta in (0, 1)
        ):
            invoke("reproduce.py", "smoke")
        if not Path("outputs/traces.npz").exists():
            invoke("reproduce.py", "sweeps")
        validate()
    else:
        from verify import read_run

        smoke = args.task == "smoke"
        seeds = (
            [42] if smoke else ([args.seed] if args.seed is not None else [42, 43, 44])
        )
        conditions = [0, 1] if smoke or args.theta is None else [args.theta]
        steps = args.steps if smoke else 400000
        for seed in seeds:
            for theta in conditions:
                path = args.runs / f"theta{theta}_seed{seed}"
                if not path.exists():
                    invoke(
                        "run.py",
                        "--theta",
                        theta,
                        "--seed",
                        seed,
                        "--steps",
                        steps,
                        "--output",
                        path,
                        *(["--smoke"] if smoke else []),
                    )
                records = read_run(path, seed, theta, steps, smoke)
                print(path, records[-1], flush=True)


if __name__ == "__main__":
    main()
