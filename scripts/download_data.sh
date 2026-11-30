#!/usr/bin/env bash
# Download the public datasets used in this project into data/raw/.
# The data is NOT redistributed in this repository because the source
# repositories do not declare a license. Please cite the original papers.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw/benchmark2024

PSSM="https://raw.githubusercontent.com/784221489/DBP-PSSM/master/original%20data"
BENCH="https://raw.githubusercontent.com/Rafeed-bot/DNA_BP_Benchmarking/master/Dataset"

curl -fL -o data/raw/PDB1075.fasta "$PSSM/PDB1075.fasta"
curl -fL -o data/raw/PDB186.fasta  "$PSSM/pdb186.fasta"
curl -fL -o data/raw/benchmark2024/Train.fasta "$BENCH/Train.fasta"
curl -fL -o data/raw/benchmark2024/Test.fasta  "$BENCH/Test.fasta"

# Verify that the files match the versions used for the reported results
if command -v sha256sum >/dev/null; then
  sha256sum -c data/checksums.sha256 || echo "WARNING: checksum mismatch, upstream data may have changed."
fi
