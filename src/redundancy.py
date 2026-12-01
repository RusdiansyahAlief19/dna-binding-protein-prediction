"""Cek & buang redundansi antara data uji dan data latih (pengganti ringan CD-HIT-2D).

Untuk tiap sekuens uji:
  1. pra-filter: ambil `top_k` sekuens latih dengan kemiripan 3-mer (Jaccard) tertinggi
  2. sejajarkan (global alignment, BLOSUM62) dengan tiap kandidat
  3. identitas = jumlah posisi identik / panjang sekuens yang lebih pendek
Sekuens uji dengan identitas maks >= `threshold` terhadap data latih dianggap bocor (leakage).

Untuk hasil yang dilaporkan, CD-HIT tetap direkomendasikan (http://weizhong-lab.ucsd.edu/cdhit-web-server):
  cd-hit-2d -i train.fasta -i2 test.fasta -o test_nr.fasta -c 0.4 -n 2
Modul ini dipakai kalau CD-HIT tidak tersedia.
"""
from __future__ import annotations

import numpy as np
from Bio import Align
from Bio.Align import substitution_matrices


def _kmers(s: str, k: int = 3) -> set[str]:
    return {s[i:i + k] for i in range(len(s) - k + 1)}


def _aligner() -> Align.PairwiseAligner:
    al = Align.PairwiseAligner()
    al.mode = "global"
    al.substitution_matrix = substitution_matrices.load("BLOSUM62")
    al.open_gap_score = -10
    al.extend_gap_score = -0.5
    al.end_gap_score = 0           # gap di ujung tidak dihukum
    return al


def identity(a: str, b: str, aligner=None) -> float:
    aligner = aligner or _aligner()
    aln = aligner.align(a, b)[0]
    same = sum(
        1 for (s1, e1), (s2, e2) in zip(*aln.aligned)
        for i, j in zip(range(s1, e1), range(s2, e2)) if a[i] == b[j]
    )
    return same / min(len(a), len(b))


def max_identity_to_train(test_seqs, train_seqs, top_k: int = 5) -> np.ndarray:
    aligner = _aligner()
    train_k = [_kmers(s) for s in train_seqs]
    out = []
    for t in test_seqs:
        tk = _kmers(t)
        jac = np.array([len(tk & k) / (len(tk | k) or 1) for k in train_k])
        cand = np.argsort(-jac)[:top_k]
        out.append(max(identity(t, train_seqs[c], aligner) for c in cand))
    return np.array(out)
