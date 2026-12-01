#!/usr/bin/env bash
# Redundancy check with CD-HIT-2D at 40% identity (word size 2), the standard tool.
# Writes the test sequences that have NO training sequence >= 40% identical.
#   needs: cd-hit (apt install cd-hit / conda install -c bioconda cd-hit)
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/cdhit; mkdir -p "$OUT"
python - <<'PY'
import sys; sys.path.insert(0, "src")
from data_loader import load_dataset
for name, p in [("pdb1075", "data/raw/PDB1075.fasta"), ("pdb186", "data/raw/PDB186.fasta"),
                ("bench_train", "data/raw/benchmark2024/Train.fasta"), ("bench_test", "data/raw/benchmark2024/Test.fasta")]:
    df = load_dataset(p)
    with open(f"results/cdhit/{name}.fa", "w") as f:
        for i, s in zip(df["id"], df["sequence"]):
            f.write(f">{i}\n{s}\n")
PY
cd-hit-2d -i $OUT/pdb1075.fa -i2 $OUT/pdb186.fa -o $OUT/pdb186_nr40.fa -c 0.4 -n 2 -T 4 -M 8000 -d 0 > $OUT/pdb186.log
cd-hit-2d -i $OUT/bench_train.fa -i2 $OUT/bench_test.fa -o $OUT/bench_test_nr40.fa -c 0.4 -n 2 -T 4 -M 12000 -d 0 > $OUT/bench.log
echo "PDB186 kept: $(grep -c '>' $OUT/pdb186_nr40.fa) / $(grep -c '>' $OUT/pdb186.fa)"
echo "Benchmark test kept: $(grep -c '>' $OUT/bench_test_nr40.fa) / $(grep -c '>' $OUT/bench_test.fa)"
