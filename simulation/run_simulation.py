"""Fit the clinical simulation methods on matched cohorts."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "simulation/clinical/scripts"


def commands(args):
    """Construct one set of matched seeds for all methods."""
    common = ["--n", str(args.subjects), "--nsim", str(args.runs)]
    seed = ["--seed-start", str(args.first_seed)]
    workers = ["--n-workers", str(args.workers)]
    rates = [str(p / 100) for p in args.missing_percentages]
    out = args.output.resolve()
    result = []
    for method in args.methods:
        if method in {"brits", "mice"}:
            for p, rate in zip(args.missing_percentages, rates):
                dest = str(out / f"{method}_missing{p}")
                if method == "brits":
                    result.append(
                        [
                            sys.executable,
                            str(ROOT / "simulation/clinical/run_direct.py"),
                            "--n",
                            str(args.subjects),
                            "--runs",
                            str(args.runs),
                            *seed,
                            "--missing-rate",
                            rate,
                            "--output",
                            dest,
                        ]
                    )
                else:
                    # The baseline scenario adds 100000 to its seed.
                    result.append(
                        [
                            sys.executable,
                            str(ARCHIVE / "fit_mice.py"),
                            *common,
                            *workers,
                            "--seed-start",
                            str(args.first_seed - 100000),
                            "--scenarios",
                            "baseline_harder",
                            "--methods",
                            "mice",
                            "--m-values",
                            "50",
                            "--target-missing",
                            rate,
                            "--outdir",
                            dest,
                        ]
                    )
        else:
            name = "fit_missforest.py" if method == "missforest" else "fit_baselines.py"
            result.append(
                [
                    sys.executable,
                    str(ARCHIVE / name),
                    *common,
                    *seed,
                    *workers,
                    "--missing-rates",
                    *rates,
                    "--outdir",
                    str(out / method),
                ]
            )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=["clinical"], default="clinical")
    parser.add_argument("--subjects", type=int, default=500)
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument(
        "--missing-percentages", type=int, nargs="+", default=[20, 40, 60]
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=["brits", "mice", "missforest", "baselines"],
        default=["brits", "mice", "missforest", "baselines"],
    )
    parser.add_argument("--first-seed", type=int, default=1200000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--execute", action="store_true", help="Default: print commands only"
    )
    args = parser.parse_args()
    if min(args.subjects, args.runs, args.workers) < 1 or args.first_seed < 100000:
        parser.error(
            "Positive sample size, runs, workers and first-seed >=100000 required"
        )
    if any(p <= 0 or p >= 100 for p in args.missing_percentages):
        parser.error("Missing percentages must be between 0 and 100")
    if args.experiment == "clinical":
        if args.subjects not in {500, 2000} or any(
            p not in {20, 40, 60} for p in args.missing_percentages
        ):
            parser.error(
                "Locked clinical settings: subjects 500/2000 and missing 20/40/60"
            )
    jobs = commands(args)
    for job in jobs:
        print(shlex.join(job), flush=True)
    if not args.execute:
        print("Dry run only. Add --execute to launch these commands.")
        return
    args.output.mkdir(parents=True, exist_ok=True)
    for index, job in enumerate(jobs, 1):
        subprocess.run(job, cwd=ROOT, check=True)
        (args.output / "launcher_progress.json").write_text(
            json.dumps(
                {
                    "completed_jobs": index,
                    "total_jobs": len(jobs),
                    "requested_replicates": args.runs,
                    "commands": jobs,
                },
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
