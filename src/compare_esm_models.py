"""Compare two ESM-2 models on the same Benchmark 2024 test predictions (Exp. 5b).

    python src/compare_esm_models.py --a t30_150M --b t12_35M

Reads results/exp5b_bench2024_predictions_<tag>.csv.gz (written by
`run_experiments.py --exp esm-stats`) and writes results/exp5b_<a>_vs_<b>.json.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from stats_tests import delong_test, mcnemar_test  # noqa: E402

RES = Path(__file__).resolve().parents[1] / "results"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="t30_150M")
    ap.add_argument("--b", default="t12_35M")
    args = ap.parse_args()
    a = pd.read_csv(RES / f"exp5b_bench2024_predictions_{args.a}.csv.gz")
    b = pd.read_csv(RES / f"exp5b_bench2024_predictions_{args.b}.csv.gz")
    assert (a["id"] == b["id"]).all() and (a["label"] == b["label"]).all()
    out = {}
    for f in ("ESM-2", "ESM-2+AAC+PHYS"):
        out[f"{f}: {args.a} vs {args.b}"] = {
            "mcnemar": mcnemar_test(a["label"].values, a[f"pred_{f}"].values, b[f"pred_{f}"].values),
            "delong": delong_test(a["label"].values, a[f"score_{f}"].values, b[f"score_{f}"].values),
        }
        print(f, out[f"{f}: {args.a} vs {args.b}"])
    name = {"t33_650M": "650M", "t30_150M": "150M", "t12_35M": "35M"}
    path = RES / f"exp5b_{name.get(args.a, args.a)}_vs_{name.get(args.b, args.b)}.json"
    path.write_text(json.dumps(out, indent=2))
