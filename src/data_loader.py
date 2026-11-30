"""Membaca dan membersihkan dataset DBP (FASTA) menjadi DataFrame.

Format header yang didukung:
  - PDB1075 / PDB186   : >1AKHA|1   (1 = DBP, 2 = non-DBP)
  - Benchmark 2024     : >seq_0_label_1   (1 = DBP, 0 = non-DBP)
Label output selalu: 1 = DBP, 0 = non-DBP.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")


def read_fasta(path: str | Path) -> list[tuple[str, str]]:
    records, header, seq = [], None, []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    records.append((header, "".join(seq)))
                header, seq = line[1:], []
            else:
                seq.append(line.upper())
    if header is not None:
        records.append((header, "".join(seq)))
    return records


def parse_label(header: str) -> tuple[str, int]:
    if "|" in header:                       # PDB1075 / PDB186
        pid, lab = header.rsplit("|", 1)
        return pid, 1 if lab.strip() == "1" else 0
    m = re.search(r"label_(\d)", header)    # benchmark 2024
    if m:
        return header, int(m.group(1))
    raise ValueError(f"Format header tidak dikenali: {header}")


def load_dataset(path: str | Path, min_len: int = 30) -> pd.DataFrame:
    """Muat FASTA -> DataFrame(id, sequence, label, length) yang sudah dibersihkan.

    Pembersihan:
      1. buang residu non-standar (X, U, B, Z, O, *) dari sekuens
      2. buang sekuens yang ternyata DNA (hanya huruf A/C/G/T)  -> ada 7 di PDB1075
      3. buang sekuens yang lebih pendek dari `min_len`
      4. buang duplikat persis (sekuens sama)
    """
    rows = []
    for header, seq in read_fasta(path):
        pid, label = parse_label(header)
        rows.append({"id": pid, "raw_sequence": seq, "label": label})
    df = pd.DataFrame(rows)
    n0 = len(df)

    df["is_dna"] = df["raw_sequence"].apply(lambda s: len(s) > 0 and set(s) <= set("ACGTU"))
    df["sequence"] = df["raw_sequence"].apply(lambda s: "".join(c for c in s if c in STANDARD_AA))
    df["length"] = df["sequence"].str.len()

    log = {
        "awal": n0,
        "sekuens_DNA": int(df["is_dna"].sum()),
        f"pendek(<{min_len})": int(((~df["is_dna"]) & (df["length"] < min_len)).sum()),
    }
    df = df[(~df["is_dna"]) & (df["length"] >= min_len)]
    before = len(df)
    df = df.drop_duplicates("sequence")
    log["duplikat"] = before - len(df)
    log["akhir"] = len(df)
    log["DBP"] = int(df["label"].sum())
    log["non-DBP"] = int((df["label"] == 0).sum())
    print(f"[{Path(path).name}] " + ", ".join(f"{k}={v}" for k, v in log.items()))
    return df[["id", "sequence", "label", "length"]].reset_index(drop=True)
