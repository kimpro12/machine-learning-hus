"""CLI entry point.

    python -m phishing_ml.cli run                   # everything -> outputs/
    python -m phishing_ml.cli experiments           # only the LogReg preprocessing ablation + LOSO
    python -m phishing_ml.cli analysis              # only the data analysis (description, selection, PCA, LDA, clustering)
    python -m phishing_ml.cli models                # only Logistic Regression vs Gaussian Naive Bayes
"""
from __future__ import annotations

import argparse
import sys

from phishing_ml.pipeline import run_data_analysis, run_model_comparison, run_pipeline, run_supplementary


def main() -> None:
    ap = argparse.ArgumentParser(prog="phishing_ml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run", help="audit -> data analysis -> models -> supplementary experiments")
    sub.add_parser("analysis", help="only the data analysis: description, feature selection, PCA, LDA, clustering")
    sub.add_parser("models", help="only Logistic Regression vs Gaussian Naive Bayes (num, num+TLD, PCA, LDA)")
    sub.add_parser("experiments", help="only the LogReg preprocessing ablation + leave-one-source-out")
    args = ap.parse_args()
    if args.cmd == "analysis":
        sys.exit(run_data_analysis())
    if args.cmd == "models":
        sys.exit(run_model_comparison())
    if args.cmd == "experiments":
        sys.exit(run_supplementary())
    sys.exit(run_pipeline())


if __name__ == "__main__":
    main()
