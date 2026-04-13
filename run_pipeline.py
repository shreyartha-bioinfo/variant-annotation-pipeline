#!/usr/bin/env python3
"""
run_pipeline.py
===============
Master runner for the variant annotation and filtering pipeline.

Steps
-----
  1. 01_generate_variants.py  — Simulate WES variant calls (tumor/normal)
  2. 02_annotate_variants.py  — Consequence, gnomAD, CADD, ClinVar, COSMIC
  3. 03_filter_variants.py    — QC + germline + population + functional filters
  4. 04_visualize.py          — 9 diagnostic figures
  5. 05_report.py             — Clinical variant report + text summary

Usage
-----
  python run_pipeline.py            # full pipeline
  python run_pipeline.py --step 3   # from step 3 onward
  python run_pipeline.py --only 4   # only step 4
"""

import argparse
import importlib.util
import time
from pathlib import Path

SCRIPTS = [
    ("Step 1 — Variant data generation",      "scripts/01_generate_variants.py"),
    ("Step 2 — Variant annotation",           "scripts/02_annotate_variants.py"),
    ("Step 3 — Filtering & tier classification","scripts/03_filter_variants.py"),
    ("Step 4 — Visualization",                 "scripts/04_visualize.py"),
    ("Step 5 — Clinical report",               "scripts/05_report.py"),
]


def run_script(label: str, path: str):
    script_path = Path(__file__).parent / path
    print(f"\n{'#' * 66}")
    print(f"#  {label}")
    print(f"{'#' * 66}\n")
    spec   = importlib.util.spec_from_file_location("module", script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main()


def main():
    parser = argparse.ArgumentParser(description="Variant annotation pipeline")
    group  = parser.add_mutually_exclusive_group()
    group.add_argument("--step", type=int, metavar="N", help="Start from step N")
    group.add_argument("--only", type=int, metavar="N", help="Run only step N")
    args = parser.parse_args()

    if args.only:
        run_script(*SCRIPTS[args.only - 1])
        return

    start_idx = (args.step - 1) if args.step else 0
    steps = SCRIPTS[start_idx:]

    t0 = time.time()
    print("\n" + "=" * 66)
    print("  Variant Annotation & Filtering Pipeline")
    print("  Lung Adenocarcinoma — Paired Tumor/Normal WES")
    print(f"  Running {len(steps)} / {len(SCRIPTS)} steps")
    print("=" * 66)

    for label, path in steps:
        t_step = time.time()
        run_script(label, path)
        print(f"   +  {label}  [{time.time() - t_step:.1f}s]")

    total = time.time() - t0
    print(f"\n{'=' * 66}")
    print(f"  Pipeline complete in {total:.1f}s")
    print(f"  Figures → results/figures/  (9 plots)")
    print(f"  Tables  → results/tables/   (6 TSVs)")
    print(f"  Reports → results/reports/  (clinical report + text summary)")
    print(f"{'=' * 66}\n")


if __name__ == "__main__":
    main()
