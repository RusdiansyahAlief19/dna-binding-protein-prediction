"""Extract mean-pooled ESM-2 protein language model embeddings.

One vector per (cleaned) sequence, in the same order as `data_loader.load_dataset`,
so rows line up with the handcrafted features and labels.

Usage (GPU recommended, e.g. Google Colab; see notebooks/esm2_embeddings_colab.ipynb):
    python src/esm_embeddings.py --model facebook/esm2_t12_35M_UR50D
    python src/esm_embeddings.py --model facebook/esm2_t30_150M_UR50D --datasets pdb1075 pdb186

Output: data/processed/esm2_<tag>_<dataset>.npz with arrays `X` (float16), `id`, `label`.

Sequences longer than the model limit (1022 residues) are split into overlapping
windows; the per-residue embeddings of all windows are averaged.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from data_loader import load_dataset  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC = ROOT / "data/raw", ROOT / "data/processed"
DATASETS = {
    "pdb1075": RAW / "PDB1075.fasta",
    "pdb186": RAW / "PDB186.fasta",
    "bench2024_train": RAW / "benchmark2024/Train.fasta",
    "bench2024_test": RAW / "benchmark2024/Test.fasta",
}
MAX_RES = 1022   # ESM-2 positional limit (1024 tokens incl. BOS/EOS)
STRIDE = 512


def model_tag(name: str) -> str:
    """facebook/esm2_t12_35M_UR50D -> t12_35M"""
    parts = name.split("/")[-1].split("_")
    return f"{parts[1]}_{parts[2]}"


def windows(seq: str):
    if len(seq) <= MAX_RES:
        return [seq]
    starts = list(range(0, len(seq) - MAX_RES, STRIDE)) + [len(seq) - MAX_RES]
    return [seq[s:s + MAX_RES] for s in starts]


@torch.inference_mode()
def embed(seqs, tok, model, device, max_tokens: int = 12000):
    """Mean-pool the last hidden layer over residues (BOS/EOS/padding excluded)."""
    # flatten long sequences into windows, remember which sequence each window belongs to
    pieces, owner = [], []
    for i, s in enumerate(seqs):
        for w in windows(s):
            pieces.append(w)
            owner.append(i)
    order = np.argsort([-len(p) for p in pieces])  # length-sorted batches = less padding
    dim = model.config.hidden_size
    sums = np.zeros((len(seqs), dim), dtype=np.float64)
    counts = np.zeros(len(seqs))
    i = 0
    while i < len(order):
        L = len(pieces[order[i]]) + 2
        bs = max(1, max_tokens // L)
        idx = order[i:i + bs]
        batch = tok([pieces[j] for j in idx], return_tensors="pt", padding=True).to(device)
        h = model(**batch).last_hidden_state.float()
        lengths = batch["attention_mask"].sum(1) - 2          # residues only
        pos = torch.arange(h.shape[1], device=h.device)[None, :]
        mask = ((pos >= 1) & (pos <= lengths[:, None])).float()  # drop BOS, EOS, padding
        summed = (h * mask.unsqueeze(-1)).sum(1).cpu().numpy()
        for r, j in enumerate(idx):
            sums[owner[j]] += summed[r]
            counts[owner[j]] += lengths[r].item()
        i += bs
    return (sums / counts[:, None]).astype(np.float32)


def main():
    from transformers import AutoTokenizer, EsmModel
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="facebook/esm2_t12_35M_UR50D")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--max-tokens", type=int, default=12000, help="tokens per batch")
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    model = EsmModel.from_pretrained(a.model, add_pooling_layer=False).eval().to(device)
    if device == "cuda":
        model = model.half()
    PROC.mkdir(parents=True, exist_ok=True)
    tag = model_tag(a.model)
    print(f"model={a.model} device={device} dim={model.config.hidden_size}")
    for name in a.datasets:
        df = load_dataset(DATASETS[name])
        t = time.time()
        X = embed(df["sequence"].tolist(), tok, model, device, a.max_tokens)
        out = PROC / f"esm2_{tag}_{name}.npz"
        np.savez_compressed(out, X=X.astype(np.float16), id=np.array(df["id"].tolist(), dtype=str), label=df["label"].values)
        print(f"  {name}: {X.shape} -> {out.name} ({time.time() - t:.0f} s)")


if __name__ == "__main__":
    main()
