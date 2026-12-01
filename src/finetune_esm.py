"""Experiment 6b: partial fine-tuning of ESM-2 on the Benchmark 2024 training set.

The last K transformer layers (plus the final layer norm) are unfrozen and trained
together with a small classification head on mean-pooled residue embeddings.
Everything else stays frozen, so the run fits on a free Colab T4 GPU.

Protocol (same as the frozen experiments):
  * 10% of the training set is held out for early stopping and for picking the
    MCC-optimal decision threshold;
  * the test set is scored once at the end and never used for any choice.

Usage (GPU):
    python src/finetune_esm.py --model facebook/esm2_t12_35M_UR50D --unfreeze 2 --epochs 2
    python src/finetune_esm.py --smoke     # tiny random model on 64 sequences, CPU, for testing

Outputs:
    results/exp6_finetune_<tag>.json
    results/exp6_finetune_bench2024_predictions_<tag>.csv.gz
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
from data_loader import load_dataset  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW, RES = ROOT / "data/raw", ROOT / "results"
SEED = 42


def model_tag(name: str) -> str:
    parts = name.split("/")[-1].split("_")
    return f"{parts[1]}_{parts[2]}"


def crop(seq: str, max_res: int) -> str:
    """Keep the central max_res residues of long sequences (DNA-binding domains are not
    biased to either terminus, and the centre keeps most context on both sides)."""
    if len(seq) <= max_res:
        return seq
    start = (len(seq) - max_res) // 2
    return seq[start:start + max_res]


class Classifier(nn.Module):
    def __init__(self, encoder, unfreeze: int, dropout: float = 0.1):
        super().__init__()
        self.encoder = encoder
        for p in self.encoder.parameters():
            p.requires_grad = False
        layers = self.encoder.encoder.layer
        for layer in layers[len(layers) - unfreeze:] if unfreeze > 0 else []:
            for p in layer.parameters():
                p.requires_grad = True
        if unfreeze > 0 and getattr(self.encoder.encoder, "emb_layer_norm_after", None) is not None:
            for p in self.encoder.encoder.emb_layer_norm_after.parameters():
                p.requires_grad = True
        dim = encoder.config.hidden_size
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, 256), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(256, 1))

    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        lengths = attention_mask.sum(1) - 2
        pos = torch.arange(h.shape[1], device=h.device)[None, :]
        mask = ((pos >= 1) & (pos <= lengths[:, None])).to(h.dtype)
        pooled = (h * mask.unsqueeze(-1)).sum(1) / lengths.clamp(min=1)[:, None].to(h.dtype)
        return self.head(pooled.float()).squeeze(-1)


def batches(seqs, labels, tok, max_tokens, shuffle, rng, device):
    """Length-bucketed batches with a token budget (less padding, stable memory)."""
    order = np.argsort([len(s) for s in seqs])
    chunks, cur, cur_max = [], [], 0
    for i in order:
        L = len(seqs[i]) + 2
        if cur and max(cur_max, L) * (len(cur) + 1) > max_tokens:
            chunks.append(cur)
            cur, cur_max = [], 0
        cur.append(i)
        cur_max = max(cur_max, L)
    if cur:
        chunks.append(cur)
    if shuffle:
        rng.shuffle(chunks)
    for idx in chunks:
        enc = tok([seqs[i] for i in idx], return_tensors="pt", padding=True)
        y = torch.tensor([labels[i] for i in idx], dtype=torch.float32)
        yield idx, enc["input_ids"].to(device), enc["attention_mask"].to(device), y.to(device)


@torch.no_grad()
def predict(model, seqs, tok, max_tokens, device, amp):
    model.eval()
    out = np.zeros(len(seqs), dtype=np.float32)
    for idx, ids, am, _ in batches(seqs, [0] * len(seqs), tok, max_tokens, False, None, device):
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
            logits = model(ids, am)
        out[idx] = logits.float().cpu().numpy()
    return out


def best_threshold(y, score):
    from sklearn.metrics import matthews_corrcoef
    cands = np.unique(np.quantile(score, np.linspace(0.01, 0.99, 197)))
    mccs = [matthews_corrcoef(y, (score >= t).astype(int)) for t in cands]
    return float(cands[int(np.argmax(mccs))])


def metrics(y, score, thr):
    from sklearn.metrics import accuracy_score, matthews_corrcoef, roc_auc_score
    pred = (score >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    return {"MCC": float(matthews_corrcoef(y, pred)), "AUC-ROC": float(roc_auc_score(y, score)),
            "Accuracy": float(accuracy_score(y, pred)), "Sn": tp / max(tp + fn, 1),
            "Sp": tn / max(tn + fp, 1), "TP": tp, "TN": tn, "FP": fp, "FN": fn}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="facebook/esm2_t12_35M_UR50D")
    ap.add_argument("--unfreeze", type=int, default=2, help="number of last transformer layers to train")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr-encoder", type=float, default=2e-5)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--max-res", type=int, default=1000)
    ap.add_argument("--max-tokens", type=int, default=16000, help="tokens per training batch")
    ap.add_argument("--smoke", action="store_true", help="tiny random model, 64 sequences, CPU")
    a = ap.parse_args()

    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = "cuda" if torch.cuda.is_available() and not a.smoke else "cpu"
    amp = device == "cuda"
    from transformers import AutoTokenizer, EsmConfig, EsmModel

    tr = load_dataset(RAW / "benchmark2024/Train.fasta")
    te = load_dataset(RAW / "benchmark2024/Test.fasta")
    if a.smoke:
        tr = pd.concat([tr[tr.label == c].sample(32, random_state=SEED) for c in (0, 1)], ignore_index=True)
        te = pd.concat([te[te.label == c].sample(16, random_state=SEED) for c in (0, 1)], ignore_index=True)
        a.max_res, a.epochs = 120, 1
        vocab = ["<cls>", "<pad>", "<eos>", "<unk>"] + list("LAGVSERTIDPKQNFYMHWCXBUZO") + [".", "-", "<null_1>", "<mask>"]
        vf = Path("/tmp/esm_smoke_vocab.txt"); vf.write_text("\n".join(vocab))
        from transformers import EsmTokenizer
        tok = EsmTokenizer(vocab_file=str(vf))
        cfg = EsmConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=3, num_attention_heads=2,
                        intermediate_size=64, max_position_embeddings=1026, pad_token_id=1, mask_token_id=32,
                        position_embedding_type="rotary", emb_layer_norm_before=False, token_dropout=True)
        encoder = EsmModel(cfg, add_pooling_layer=False)
        tag = "smoke"
    else:
        tok = AutoTokenizer.from_pretrained(a.model)
        encoder = EsmModel.from_pretrained(a.model, add_pooling_layer=False)
        tag = model_tag(a.model)

    model = Classifier(encoder, a.unfreeze).to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"model={a.model if not a.smoke else 'smoke'} device={device} trainable={n_train:,}")

    seqs = [crop(s, a.max_res) for s in tr["sequence"]]
    y = tr["label"].values.astype(int)
    from sklearn.model_selection import train_test_split
    i_fit, i_val = train_test_split(np.arange(len(y)), test_size=0.1, stratify=y, random_state=SEED)
    fit_s, fit_y = [seqs[i] for i in i_fit], y[i_fit]
    val_s, val_y = [seqs[i] for i in i_val], y[i_val]
    pos_weight = torch.tensor((fit_y == 0).sum() / max((fit_y == 1).sum(), 1), device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    enc_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("encoder")]
    head_params = list(model.head.parameters())
    groups = [{"params": head_params, "lr": a.lr_head}]
    if enc_params:
        groups.append({"params": enc_params, "lr": a.lr_encoder})
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    steps_per_epoch = sum(1 for _ in batches(fit_s, list(fit_y), tok, a.max_tokens, False, None, "cpu"))
    total = steps_per_epoch * a.epochs
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    best = {"auc": -1, "state": None, "epoch": 0}
    t0 = time.time()
    from sklearn.metrics import roc_auc_score
    for ep in range(1, a.epochs + 1):
        model.train()
        run, n = 0.0, 0
        for step, (_, ids, am, yb) in enumerate(batches(fit_s, list(fit_y), tok, a.max_tokens, True, rng, device), 1):
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
                logits = model(ids, am)
            loss = loss_fn(logits.float(), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += loss.item(); n += 1
            if step % 200 == 0:
                print(f"  epoch {ep} step {step}/{steps_per_epoch} loss {run / n:.4f} ({time.time() - t0:.0f} s)", flush=True)
        val_score = predict(model, val_s, tok, a.max_tokens, device, amp)
        val_auc = roc_auc_score(val_y, val_score)
        print(f"epoch {ep}: train loss {run / max(n, 1):.4f}, val AUC {val_auc:.4f} ({time.time() - t0:.0f} s)", flush=True)
        if val_auc > best["auc"]:
            best = {"auc": val_auc, "epoch": ep,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}

    model.load_state_dict(best["state"])
    val_score = predict(model, val_s, tok, a.max_tokens, device, amp)
    thr = best_threshold(val_y, val_score)
    te_s = [crop(s, a.max_res) for s in te["sequence"]]
    te_y = te["label"].values.astype(int)
    te_score = predict(model, te_s, tok, a.max_tokens, device, amp)
    m = metrics(te_y, te_score, thr)
    print("TEST", {k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()})

    RES.mkdir(exist_ok=True)
    out = {"model": a.model if not a.smoke else "smoke", "tag": tag, "unfreeze": a.unfreeze,
           "epochs": a.epochs, "best_epoch": best["epoch"], "val_auc": best["auc"], "threshold": thr,
           "max_res": a.max_res, "trainable_params": n_train, "minutes": (time.time() - t0) / 60,
           "test": m}
    (RES / f"exp6_finetune_{tag}.json").write_text(json.dumps(out, indent=2))
    pd.DataFrame({"id": te["id"].values, "label": te_y, "score": te_score,
                  "pred": (te_score >= thr).astype(int)}).to_csv(
        RES / f"exp6_finetune_bench2024_predictions_{tag}.csv.gz", index=False)
    print("wrote", RES / f"exp6_finetune_{tag}.json")


if __name__ == "__main__":
    main()
