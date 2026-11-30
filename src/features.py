"""Ekstraksi fitur dari sekuens protein.

Grup fitur (dimensi):
  AAC   : komposisi 20 asam amino                         -> 20
  DPC   : komposisi dipeptida (20 x 20)                   -> 400
  TPC   : komposisi tripeptida (20^3), opsional, berat    -> 8000
  PHYS  : parameter fisikokimia (Biopython ProtParam)     -> 14
  CTD-C : komposisi 3 kelas untuk 7 sifat (Dubchak 1995)  -> 21
"""
from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd
from Bio.SeqUtils.ProtParam import ProteinAnalysis

AA = "ACDEFGHIKLMNPQRSTVWY"
DIPEPTIDES = ["".join(p) for p in product(AA, repeat=2)]
TRIPEPTIDES = ["".join(p) for p in product(AA, repeat=3)]
_DI_IDX = {d: i for i, d in enumerate(DIPEPTIDES)}
_TRI_IDX = {t: i for i, t in enumerate(TRIPEPTIDES)}


# ---------------------------------------------------------------- komposisi
def aac(seq: str) -> np.ndarray:
    """f(a) = jumlah(a) / L"""
    L = len(seq)
    return np.array([seq.count(a) / L for a in AA])


def dpc(seq: str) -> np.ndarray:
    """f(ab) = jumlah(ab) / (L - 1)"""
    v = np.zeros(400)
    for i in range(len(seq) - 1):
        v[_DI_IDX[seq[i:i + 2]]] += 1
    return v / max(len(seq) - 1, 1)


def tpc(seq: str) -> np.ndarray:
    """f(abc) = jumlah(abc) / (L - 2). 8000 dimensi, sangat sparse."""
    v = np.zeros(8000, dtype=np.float32)
    for i in range(len(seq) - 2):
        v[_TRI_IDX[seq[i:i + 3]]] += 1
    return v / max(len(seq) - 2, 1)


# ---------------------------------------------------------------- fisikokimia
PHYS_NAMES = [
    "length", "log_length", "mol_weight", "pI", "gravy", "aromaticity",
    "instability_index", "charge_pH7", "frac_helix", "frac_turn", "frac_sheet",
    "frac_pos_KRH", "frac_neg_DE", "net_charge_ratio",
]


def physchem(seq: str) -> np.ndarray:
    pa = ProteinAnalysis(seq)
    L = len(seq)
    helix, turn, sheet = pa.secondary_structure_fraction()
    pos = sum(seq.count(a) for a in "KRH") / L
    neg = sum(seq.count(a) for a in "DE") / L
    return np.array([
        L, np.log(L), pa.molecular_weight(), pa.isoelectric_point(), pa.gravy(),
        pa.aromaticity(), pa.instability_index(), pa.charge_at_pH(7.0),
        helix, turn, sheet, pos, neg, pos - neg,
    ])


# CTD-Composition: 7 sifat, tiap sifat membagi 20 AA ke 3 kelas
CTD_GROUPS = {
    "hydrophobicity": ("RKEDQN", "GASTPHY", "CLVIMFW"),
    "vdw_volume":     ("GASTPDC", "NVEQIL", "MHKFRYW"),
    "polarity":       ("LIFWCMVY", "PGASTH", "EDNQKR"),   # sesuai urutan umum literatur
    "polarizability": ("GASDT", "CPNVEQIL", "KMHFRYW"),
    "charge":         ("KR", "ANCQGHILMFPSTWYV", "DE"),
    "sec_structure":  ("EALMQKRH", "VIYCWFT", "GNPSD"),
    "solvent_access": ("ALFCGIVW", "RKQEND", "MPSTHY"),
}
CTD_NAMES = [f"ctd_{p}_g{k}" for p in CTD_GROUPS for k in (1, 2, 3)]


def ctd_composition(seq: str) -> np.ndarray:
    L = len(seq)
    out = []
    for groups in CTD_GROUPS.values():
        for g in groups:
            out.append(sum(seq.count(a) for a in g) / L)
    return np.array(out)


# ---------------------------------------------------------------- builder
FEATURE_FUNCS = {
    "AAC": (aac, [f"AAC_{a}" for a in AA]),
    "DPC": (dpc, [f"DPC_{d}" for d in DIPEPTIDES]),
    "TPC": (tpc, [f"TPC_{t}" for t in TRIPEPTIDES]),
    "PHYS": (physchem, PHYS_NAMES),
    "CTD": (ctd_composition, CTD_NAMES),
}


def extract(sequences, groups=("AAC", "DPC", "PHYS")) -> pd.DataFrame:
    """Ekstrak fitur gabungan. `groups` = subset dari FEATURE_FUNCS."""
    blocks = []
    for g in groups:
        fn, names = FEATURE_FUNCS[g]
        mat = np.vstack([fn(s) for s in sequences])
        blocks.append(pd.DataFrame(mat, columns=names))
    return pd.concat(blocks, axis=1)
