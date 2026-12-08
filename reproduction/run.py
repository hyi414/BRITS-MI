"""Build Figures 2-4 and the numerical contents of Tables 2 and 3."""

import argparse
import sys
from pathlib import Path

import figures
from clinical import rebuild

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from simulation.clinical.render_primary import render as clinical_table  # noqa: E402
from validation.table import build_table  # noqa: E402


def reproduce(output, clinical_fits=None):
    output.mkdir(parents=True, exist_ok=True)
    figures.FIG = output
    terms, overall = rebuild(figures.DATA, clinical_fits)
    figures.trends(
        data=overall.rename(
            columns={"missing_percentage": "pct", "lower": "low", "upper": "high"}
        )
    )
    figures.fusion()
    figures.trends(te=True)
    clinical_table(terms, overall, output)
    build_table(figures.DATA / "te_terms.csv", figures.DATA / "te.csv").to_csv(
        output / "table3.csv", index=False
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build/manuscript")
    parser.add_argument(
        "--clinical-fits", type=Path, help="Use the full clinical refit directory."
    )
    args = parser.parse_args()
    reproduce(args.output, args.clinical_fits)
    print(args.output.resolve())
