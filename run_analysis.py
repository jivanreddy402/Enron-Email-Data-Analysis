"""
Master execution script for the Enron Email Dataset Data Mining & EDA Assignment.
Runs:
  1. Email parsing (src/email_parser.py)
  2. Module A: Data cleaning & deduplication (src/data_cleaning.py)
  3. Modules B-F: EDA, temporal, network, behavior, NLP, folders (src/analysis.py)
  4. Module G: Machine learning models (src/machine_learning.py)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC_DIR))

from email_parser import parse_dataset
from data_cleaning import run_module_a
from analysis import run_modules_b_to_f
from machine_learning import run_module_g


def main() -> None:
    t0 = time.time()
    base = Path(__file__).resolve().parent
    raw_csv = base / "data" / "emails.csv"
    clean_csv = base / "data" / "cleaned_emails.csv"

    if not clean_csv.exists():
        print("Step 1: Parsing raw emails.csv...")
        parse_dataset(raw_csv, clean_csv)
    else:
        print(f"Step 1: Using existing {clean_csv}")

    print("\nStep 2: Running Module A (Data Cleaning & Quality)...")
    run_module_a(base)

    print("\nStep 3: Running Modules B-F (EDA, Temporal, Network, Behavior, NLP, Folders)...")
    run_modules_b_to_f(base)

    print("\nStep 4: Running Module G (Machine Learning)...")
    run_module_g(base)

    print(f"\nAll pipeline modules completed in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
