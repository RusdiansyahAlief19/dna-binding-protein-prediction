# DNA-Binding Protein Prediction from Sequence

> Can a protein's amino-acid sequence alone tell us whether it binds DNA?
> This project builds a reproducible pipeline that answers that with interpretable,
> handcrafted sequence features and classical machine learning, evaluates it honestly
> on a leakage-free 2024 benchmark, and compares it with ESM-2 protein language model
> embeddings (MCC 0.42 → 0.58).

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](requirements.txt)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24719170-blue)](https://doi.org/10.5281/zenodo.24719170)
[![Open demo in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RusdiansyahAlief19/dna-binding-protein-prediction/blob/main/notebooks/predict_demo_colab.ipynb)

**Preprint:** Alief, R. (2026). *Protein language model embeddings outperform hand-crafted features for DNA-binding protein prediction on a redundancy-controlled benchmark.* Zenodo. https://doi.org/10.5281/zenodo.24719170 ([manuscript source](paper/manuscript.md))

*Independent research project on sequence-based protein function prediction. Indonesian notes: [docs/README_id.md](docs/README_id.md).*

## At a glance

| | Hand-crafted features (AAC+PHYS) | ESM-2 150M embeddings |
|---|---|---|
| PDB1075, 10-fold CV (MCC / AUC) | 0.515 / 0.833 | **0.698 / 0.912** |
| Benchmark 2024 test, n = 13,452 (MCC / AUC) | 0.419 / 0.790 | **0.583 / 0.879** |
| Best published tool on the same test split (MCC) | Local-DPP 0.449 | |

<p align="center">
  <img src="results/figures_paper/fig4_roc_pr_benchmark.png" width="49%" alt="ROC and precision-recall curves on Benchmark 2024">
  <img src="results/figures_paper/fig6_tools_comparison.png" width="49%" alt="MCC compared with published tools">
</p>

Three findings:

1. **PDB186 leaks.** 78 of its 186 proteins are identical to PDB1075 training proteins. Remove
   everything above 40 % identity and the best MCC falls from 0.607 to 0.218.
2. **Hand-crafted features hit a ceiling.** On a redundancy-controlled 2024 benchmark they stop at
   AUC ≈ 0.79, and class weighting or threshold tuning cannot move it.
3. **Frozen protein language model embeddings break it.** ESM-2 150M with a kernel SVM reaches MCC 0.583
   (95 % CI 0.569 to 0.598), significantly better under Wilcoxon, McNemar and DeLong tests, and above
   every tool evaluated on the same split by the benchmark authors.

## Try it

- **Predict your own sequences:** [`notebooks/predict_demo_colab.ipynb`](notebooks/predict_demo_colab.ipynb)
  (free Colab GPU, about 10 minutes). Paste FASTA, get a DNA-binding probability per protein.
- **Reproduce the paper:** see [Reproduce](#reproduce) below.
- **Read the paper:** [preprint on Zenodo](https://doi.org/10.5281/zenodo.24719170) or [source](paper/manuscript.md).

## Why it matters

DNA-binding proteins (DBPs) such as transcription factors, polymerases and repair
enzymes control how genes are read, copied and fixed. Confirming DNA binding in
the lab is slow and expensive, while sequencing produces millions of uncharacterised
proteins. A fast sequence-only classifier helps prioritise which proteins to study.

## Pipeline

![Pipeline](results/figures_paper/fig1_pipeline.png)

| Feature group | Dim | What it captures |
|---|---|---|
| **AAC** amino-acid composition | 20 | share of each amino acid (DBPs are rich in Lys/Arg) |
| **DPC** dipeptide composition | 400 | frequency of adjacent amino-acid pairs |
| **PHYS** physicochemical (ProtParam) | 14 | pI, charge, GRAVY, aromaticity, instability, ... |
| **CTD-C** composition (Dubchak 1995) | 21 | 7 properties × 3 classes (e.g. polar/neutral/hydrophobic) |

Every model is a `StandardScaler → classifier` pipeline so scaling is fit only on
training folds (no leakage).

## Datasets

| Dataset | Role | Size (DBP / non-DBP) | Source |
|---|---|---|---|
| PDB1075 | training, 10-fold CV | 1,065 after cleaning (515 / 550) | Liu et al. 2014 (iDNA-Prot\|dis) |
| PDB186 | classic independent test | 186 (93 / 93) | Lou et al. 2014 |
| Benchmark 2024 | redundancy-free train / test | 53,285 / 13,452 | Briefings in Bioinformatics 26(1):bbae634 |

The raw data is **not redistributed** here because the source repositories do not
declare a license. `scripts/download_data.sh` fetches it from the original repos
and verifies SHA-256 checksums against the exact versions used.

## Results

### Experiment 1: 10-fold CV on PDB1075

![Experiment 1: CV heatmap](results/figures_paper/fig3_cv_heatmap.png)

| Features | Model | Accuracy | MCC | AUC |
|---|---|---|---|---|
| **AAC+PHYS** | **SVM** | **0.757** | **0.515** | **0.833** |
| AAC+PHYS+CTD | SVM | 0.756 | 0.513 | 0.835 |
| AAC+PHYS+CTD | Random Forest | 0.756 | 0.513 | 0.818 |
| AAC+PHYS | Random Forest | 0.755 | 0.511 | 0.823 |
| AAC | SVM | 0.749 | 0.499 | 0.823 |

On the best feature set, models differ significantly (Friedman p = 0.0036), but
SVM vs Random Forest does not (Wilcoxon p = 0.85). Large sparse features (DPC, 400 dims)
hurt every model on this small dataset. Full table: [`results/exp1_cv_pdb1075.csv`](results/exp1_cv_pdb1075.csv).

### Experiment 2: PDB1075 → PDB186 (and why it is misleading)

| Model (grid-searched) | Acc (PDB186) | MCC (PDB186) | MCC (non-redundant subset, n = 90) |
|---|---|---|---|
| Random Forest | 0.785 | 0.607 | 0.218 |
| SVM | 0.710 | 0.423 | 0.023 |
| Logistic Regression | 0.683 | 0.366 | 0.130 |
| Naive Bayes | 0.629 | 0.260 | 0.159 |

![PDB186 identity to PDB1075](results/figures_paper/fig2_pdb186_leakage.png)

**Data leakage finding:** 78 of the 186 PDB186 proteins are ≥ 99.9 % identical to a
PDB1075 training sequence. Removing every test protein with ≥ 40 % identity to
training leaves only 90 proteins, of which just **5 are DBPs**, and performance
collapses. PDB186 numbers in the literature should therefore be read with caution
(see also Zaitzeff et al. 2021).

### Experiment 3: Benchmark 2024 (redundancy-free)

![Experiment 3](results/fig_exp3_benchmark.png)

| Model | Train size | Accuracy | MCC | AUC | Sensitivity | Specificity |
|---|---|---|---|---|---|---|
| **SVM** | 15,000 (stratified subsample) | **0.748** | **0.398** | 0.774 | 0.470 | 0.887 |
| Random Forest | 53,285 | 0.741 | 0.374 | **0.775** | 0.421 | 0.900 |
| Logistic Regression | 53,285 | 0.736 | 0.369 | 0.764 | 0.462 | 0.872 |
| Naive Bayes | 53,285 | 0.621 | 0.306 | 0.708 | 0.779 | 0.543 |

On a realistic, leakage-free benchmark, handcrafted features plateau around
MCC ≈ 0.40 / AUC ≈ 0.77, and most models miss more than half of the true DBPs
(sensitivity < 0.5).

### Experiment 4: handling class imbalance (Benchmark 2024)

Benchmark 2024 has one DBP for every two non-DBPs, so the Exp. 3 models favour
"non-DBP" and miss most real DBPs. Exp. 4 tests two fixes, keeping the test set
untouched:

- **Class weighting** (`class_weight="balanced"`, equal priors for Naive Bayes).
- **Threshold tuning**: 20 % of the *training* set is held out, the decision
  threshold that maximises MCC on it is chosen, the model is refit on the full
  training set and evaluated once on the test set.

It also trains the SVM on **all 53,285** training sequences with a Nystroem RBF
kernel approximation (2,000 components + linear SVM), instead of the 15,000-sample
subset needed by the exact RBF SVM. Hyper-parameters are the same as in Exp. 3.

![Experiment 4](results/fig_exp4_imbalance.png)

| Features | Model | Setting | Accuracy | MCC | AUC | Sensitivity | Specificity |
|---|---|---|---|---|---|---|---|
| ALL (455) | SVM-RBF, 15k (= Exp. 3) | default | 0.748 | 0.398 | 0.774 | 0.470 | 0.887 |
| ALL (455) | SVM-Nystroem, full data | default | 0.752 | 0.409 | 0.788 | 0.490 | 0.882 |
| AAC+PHYS (34) | SVM-Nystroem, full data | default | 0.750 | 0.406 | 0.790 | 0.486 | 0.882 |
| **AAC+PHYS (34)** | **SVM-Nystroem, full data** | **balanced + tuned** | 0.741 | **0.419** | **0.790** | **0.618** | 0.802 |
| AAC+PHYS (34) | Random Forest | balanced + tuned | 0.738 | 0.414 | 0.787 | 0.621 | 0.795 |
| AAC+PHYS (34) | SVM-Nystroem, full data | balanced, default threshold | 0.715 | 0.411 | 0.790 | 0.718 | 0.714 |

What this shows:

- Sensitivity rises from **0.47 to 0.62** (or 0.72 if a lower specificity is
  acceptable) while MCC slightly *improves* (0.398 → 0.419).
- Training the SVM on the full data with a kernel approximation helps (AUC 0.774 → 0.788)
  and is faster than the exact RBF SVM.
- The 34-dim AAC+PHYS set matches or beats all 455 features here too.
- **AUC barely moves (≈ 0.79).** Imbalance handling only shifts the trade-off between
  sensitivity and specificity; it does not make the features more informative. The
  remaining gap is a representation problem, which motivates learned embeddings.

Full results: [`results/exp4_imbalance_AAC_PHYS.csv`](results/exp4_imbalance_AAC_PHYS.csv),
[`results/exp4_imbalance_ALL.csv`](results/exp4_imbalance_ALL.csv).

### Experiment 5: ESM-2 protein language model embeddings

Exp. 4 showed that handcrafted features hit a ceiling (AUC ≈ 0.79). Exp. 5 replaces
them with mean-pooled embeddings from the pretrained protein language model
**ESM-2 (35M parameters, 480-dim)** and repeats the earlier protocols with the same
classifiers: 10-fold CV on PDB1075 (Exp. 1 protocol), PDB1075 → PDB186 (Exp. 2,
default hyper-parameters) and Benchmark 2024 with class weighting + tuned threshold
(Exp. 4 protocol). Embeddings were extracted on a free Colab T4 GPU with
[`notebooks/esm2_embeddings_colab.ipynb`](notebooks/esm2_embeddings_colab.ipynb).

![Experiment 5](results/fig_exp5_esm2.png)

**Benchmark 2024 independent test (n = 13,452), balanced + tuned threshold**

| Features | Dim | Model | Accuracy | MCC | AUC | Sensitivity | Specificity |
|---|---|---|---|---|---|---|---|
| AAC+PHYS (best of Exp. 4) | 34 | SVM-Nystroem | 0.741 | 0.419 | 0.790 | 0.618 | 0.802 |
| ESM-2 | 480 | SVM-Nystroem | 0.786 | 0.548 | 0.868 | **0.780** | 0.790 |
| ESM-2 | 480 | Random Forest | 0.795 | 0.541 | 0.858 | 0.702 | 0.842 |
| **ESM-2 + AAC+PHYS** | 514 | **SVM-Nystroem** | **0.808** | **0.568** | **0.869** | 0.714 | **0.854** |

**10-fold CV on PDB1075 (SVM)**: MCC 0.515 → **0.671** (ESM-2) / 0.673 (ESM-2 + AAC+PHYS),
AUC 0.833 → 0.901.

**PDB186**: ESM-2 + AAC+PHYS with Logistic Regression reaches MCC 0.693 on the full set,
and on the 90-protein non-redundant subset the best MCC rises from ≈ 0.20 to 0.31 (SVM).
With only 5 DBPs in that subset, these numbers are indicative only.

**CD-HIT-2D check (40% identity, `scripts/cdhit_check.sh`).** On PDB186, CD-HIT-2D keeps
97 proteins (still only 5 DBPs), a superset of our 90, so the lightweight filter agrees.
On Benchmark 2024 it removes only 450 of 13,452 test proteins (13,002 kept, 4,279 DBPs).
On that subset ESM-2 150M reaches MCC 0.603 / AUC 0.889 vs 0.432 / 0.799 for AAC+PHYS,
so the conclusions hold.

What this shows:

- A frozen, mid-sized language model with an off-the-shelf classifier lifts MCC on
  the leakage-free benchmark from **0.42 to 0.57 (+36 %)** and AUC from 0.79 to 0.87,
  breaking the ceiling seen in Exp. 4.
- Handcrafted features still add a little on top of ESM-2 (MCC 0.548 → 0.568), so they
  carry complementary information.
- The gain holds across all three classifiers, so it comes from the representation,
  not from the model choice.

Full results: [`results/exp5_esm2_t12_35M.csv`](results/exp5_esm2_t12_35M.csv).

### Experiment 5b: is the ESM-2 gain significant, and does a bigger model help?

Exp. 5b repeats the comparison with statistical tests and adds the larger
**ESM-2 150M (640-dim)** model ([`notebooks/exp5_followup_colab.ipynb`](notebooks/exp5_followup_colab.ipynb)).
Benchmark 2024 uses SVM-Nystroem with class weighting + tuned threshold; brackets are
bootstrap 95 % confidence intervals (1,000 resamples).

| Features | PDB1075 CV MCC | PDB1075 CV AUC | Benchmark 2024 MCC [95 % CI] | Benchmark 2024 AUC [95 % CI] |
|---|---|---|---|---|
| AAC+PHYS | 0.515 | 0.833 | 0.419 [0.402, 0.434] | 0.790 [0.781, 0.798] |
| ESM-2 35M | 0.671 | 0.901 | 0.548 [0.533, 0.562] | 0.868 [0.862, 0.875] |
| ESM-2 35M + AAC+PHYS | 0.673 | 0.901 | 0.568 [0.553, 0.583] | 0.869 [0.863, 0.875] |
| ESM-2 150M | **0.698** | 0.912 | 0.583 [0.569, 0.598] | 0.879 [0.873, 0.886] |
| ESM-2 150M + AAC+PHYS | 0.693 | 0.912 | 0.584 [0.569, 0.597] | 0.880 [0.874, 0.886] |
| **ESM-2 650M** (Exp. 6) | 0.684 | **0.922** | **0.600** [0.586, 0.615] | **0.889** [0.883, 0.894] |
| ESM-2 650M + AAC+PHYS (Exp. 6) | 0.684 | **0.922** | 0.599 [0.585, 0.613] | **0.889** [0.884, 0.895] |

Significance tests (two-sided):

| Comparison | PDB1075 (Wilcoxon, 10 folds) | Benchmark 2024 McNemar | Benchmark 2024 DeLong (AUC) |
|---|---|---|---|
| ESM-2 35M vs AAC+PHYS | p = 0.002 | p = 8 × 10⁻³³ | p = 5 × 10⁻¹²⁶ |
| ESM-2 150M vs AAC+PHYS | p = 0.002 | p = 1 × 10⁻⁹³ | p = 6 × 10⁻¹⁵⁹ |
| ESM-2 150M vs ESM-2 35M | n/a | p = 3 × 10⁻²⁵ | p = 2 × 10⁻¹⁰ |
| 35M: + AAC+PHYS vs ESM-2 alone | p = 0.94 | p = 1 × 10⁻²¹ | p = 0.06 |
| 150M: + AAC+PHYS vs ESM-2 alone | p = 0.74 | p = 0.07 | p = 0.60 |
| ESM-2 650M vs AAC+PHYS | p = 0.002 | p = 2 × 10⁻⁹⁰ | p = 4 × 10⁻¹⁸⁰ |
| ESM-2 650M vs ESM-2 150M | n/a | p = 0.67 | p = 4 × 10⁻⁹ |
| 650M: + AAC+PHYS vs ESM-2 alone | p = 1.0 | p = 0.016 | p = 0.07 |

What this shows:

- The ESM-2 gain over handcrafted features is significant under every test, on both datasets.
- The larger 150M model is significantly better than 35M (MCC 0.548 → 0.583, AUC 0.868 → 0.879).
- Handcrafted features add a little to the small 35M model (a better threshold decision,
  same AUC) but nothing to the 150M model: the bigger model already captures what
  composition and physicochemical features describe.

![Confusion matrices on Benchmark 2024](results/figures_paper/fig5_confusion_benchmark.png)

On the 13,452-protein test set, ESM-2 150M finds 317 more DNA-binding proteins than AAC+PHYS
and raises 720 fewer false alarms.

Full results: [`results/exp5b_stats_t12_35M.json`](results/exp5b_stats_t12_35M.json),
[`results/exp5b_stats_t30_150M.json`](results/exp5b_stats_t30_150M.json),
[`results/exp5b_150M_vs_35M.json`](results/exp5b_150M_vs_35M.json), and the per-protein test
predictions in `results/exp5b_bench2024_predictions_*.csv.gz`.

### Experiment 6: a larger model and partial fine-tuning

[`notebooks/exp6_650m_finetune_colab.ipynb`](notebooks/exp6_650m_finetune_colab.ipynb) repeats the
Exp. 5b protocol with frozen **ESM-2 650M (1,280-dim)** embeddings, and fine-tunes the last two layers
of ESM-2 35M plus a small head ([`src/finetune_esm.py`](src/finetune_esm.py); 5.7 M trainable
parameters, 2 epochs, 18 min on a T4). Benchmark 2024 test set:

| Model | MCC | AUC |
|---|---|---|
| ESM-2 35M, frozen + SVM-Nystroem | 0.548 | 0.868 |
| ESM-2 35M, last 2 layers fine-tuned | 0.549 | 0.865 |
| ESM-2 150M, frozen + SVM-Nystroem | 0.583 | 0.879 |
| **ESM-2 650M, frozen + SVM-Nystroem** | **0.600** | **0.889** |

What this shows:

- 650M is better than 150M in AUC (DeLong p = 4 × 10⁻⁹) but not at the tuned threshold
  (McNemar p = 0.67): gains from model size are real but already small.
- Light fine-tuning gives no gain over frozen embeddings with an SVM. The best validation AUC
  was at the last epoch, so longer training might still help.

Full results: [`results/exp5b_stats_t33_650M.json`](results/exp5b_stats_t33_650M.json),
[`results/exp5b_650M_vs_150M.json`](results/exp5b_650M_vs_150M.json),
[`results/exp6_finetune_t12_35M.json`](results/exp6_finetune_t12_35M.json).

### Comparison with published tools (Benchmark 2024 test set)

Our train/test split is exactly the 80/20 split of the benchmark paper (17,857/35,428 train,
4,475/8,977 test), so results are directly comparable with the tools it evaluated.

| Method | MCC | Source |
|---|---|---|
| ScanProsite | 0.372 | Luo et al. 2025, Table 6 |
| BLAST | 0.402 | Luo et al. 2025, Table 6 |
| HMMER | 0.415 | Luo et al. 2025, Table 6 |
| AAC+PHYS + SVM-Nystroem | 0.419 | this work |
| LSTM-CNN_Fusion | 0.426 | Luo et al. 2025, Table 6 |
| Local-DPP (best tool, PSSM-based) | 0.449 | Luo et al. 2025, Table 6 |
| ESM-2 150M + SVM-Nystroem | 0.583 | this work |
| **ESM-2 650M + SVM-Nystroem** | **0.600** | this work |

![Comparison with published tools](results/figures_paper/fig6_tools_comparison.png)

A frozen ESM-2 150M embedding with a kernel SVM beats every tool evaluated on this split, without
homology search or PSSM construction. Two caveats: the tool numbers are taken from the published
benchmark (Briefings in Bioinformatics 26(1):bbae634, Table 6), not re-run here, and those tools were
used as distributed rather than retrained on this training set.

## Key takeaways

1. Simple composition + physicochemical features (34 dims) beat 400+ dim feature sets.
2. SVM and Random Forest are statistically tied; both beat LR and NB.
3. Benchmark choice matters more than model choice: PDB186 inflates results through
   sequence redundancy with PDB1075.
4. On a clean 2024 benchmark, classical features plateau at AUC ≈ 0.79. Class weighting
   and threshold tuning raise sensitivity from 0.47 to 0.62 without hurting MCC, but
   cannot raise that ceiling.
5. Pretrained ESM-2 embeddings break that ceiling, significantly: MCC 0.42 → 0.58 and
   AUC 0.79 → 0.88 on Benchmark 2024 with ESM-2 150M. A bigger model helps; with it,
   handcrafted features no longer add anything.
6. ESM-2 150M (MCC 0.583) outperforms the best published tool on the same test set
   (Local-DPP, MCC 0.449). ESM-2 650M adds a little more (MCC 0.600, AUC 0.889), while light
   fine-tuning of the 35M model adds nothing over frozen embeddings.

## Reproduce

```bash
git clone https://github.com/RusdiansyahAlief19/dna-binding-protein-prediction.git
cd dna-binding-protein-prediction
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
bash scripts/download_data.sh

python src/run_experiments.py --exp cv           # Exp. 1  (~5 min)
python src/run_experiments.py --exp independent  # Exp. 2  (~5 min)
python src/run_experiments.py --exp bench2024    # Exp. 3  (~15 min)
python src/run_experiments.py --exp imbalance --features ALL       # Exp. 4 (~20 min)
python src/run_experiments.py --exp imbalance --features AAC+PHYS  # Exp. 4 (~10 min)
# Exp. 5 needs ESM-2 embeddings: download the precomputed ones (see below) or run
# notebooks/esm2_embeddings_colab.ipynb on a GPU; put the esm2_*.npz files in data/processed/, then:
python src/run_experiments.py --exp esm
python src/run_experiments.py --exp esm-stats --esm-tag t12_35M   # Exp. 5b (also t30_150M)
python src/compare_esm_models.py --a t30_150M --b t12_35M         # 150M vs 35M tests
python src/make_figures.py                       # experiment figures
python src/paper_figures.py                      # paper / README figures
```

## Repository layout

```
src/
  data_loader.py          FASTA parsing and cleaning
  features.py             AAC, DPC, TPC, PHYS, CTD feature extraction
  redundancy.py           test-vs-train identity check (lightweight CD-HIT-2D substitute)
  models.py               4 models + hyper-parameter grids
  evaluation.py           Acc, Precision, Sn, Sp, F1, MCC, AUC
  stats_tests.py          Wilcoxon, McNemar, DeLong, bootstrap CI
  run_experiments.py      Experiments 1-5b
  esm_embeddings.py       ESM-2 protein language model embeddings (GPU recommended)
  compare_esm_models.py   paired tests between two ESM-2 model sizes
  finetune_esm.py         Experiment 6: partial fine-tuning of ESM-2
  make_figures.py         experiment figures
  paper_figures.py        paper and README figures (results/figures_paper/)
  paper_figures_jiki.py   single-column figures for the journal version
notebooks/
  predict_demo_colab.ipynb          predict DNA binding for your own sequences
  esm2_embeddings_colab.ipynb       ESM-2 35M / 150M extraction on Colab
  exp5_followup_colab.ipynb         Exp. 5b on Colab
  exp6_650m_finetune_colab.ipynb    Exp. 6: ESM-2 650M and fine-tuning on Colab
paper/                    manuscript source (Markdown), PDF and journal build script
scripts/download_data.sh  data download with SHA-256 checks
scripts/cdhit_check.sh    CD-HIT-2D redundancy check
data/checksums.sha256
results/                  CSVs, JSON statistics, predictions, figures, run log
docs/README_id.md         Indonesian notes
```

## Roadmap

- [x] Class weighting and threshold tuning to raise sensitivity on Benchmark 2024
- [x] Train SVM on the full Benchmark 2024 training set (Nystroem kernel approximation)
- [x] Protein language model embeddings (ESM-2 35M) as a modern baseline
- [x] Significance tests (Wilcoxon, McNemar, DeLong, bootstrap CI) and ESM-2 150M
- [x] ESM-2 650M and partial fine-tuning (Exp. 6)
- [ ] Longer fine-tuning and a PSSM baseline trained under the same protocol
- [x] CD-HIT-2D redundancy check to confirm the lightweight identity filter

## References

- Liu B. et al. (2014). iDNA-Prot|dis: identifying DNA-binding proteins by incorporating amino acid distance-pairs and reduced alphabet profile into the general pseudo amino acid composition. *PLoS ONE*.
- Lou W. et al. (2014). Sequence based prediction of DNA-binding proteins based on hybrid feature selection using random forest and Gaussian naïve Bayes. *PLoS ONE*.
- Zaitzeff A. et al. (2021). Improved data sets and evaluation methods for the automatic prediction of DNA-binding proteins. [bioRxiv](https://www.biorxiv.org/content/10.1101/2021.04.09.439184)
- Luo X., Chi A.S.Y., Lin A.H., Ong T.J., Wong L., Rahman C.R. (2025). Benchmarking recent computational tools for DNA-binding protein identification. *Briefings in Bioinformatics* 26(1):bbae634. [PMC11630855](https://pmc.ncbi.nlm.nih.gov/articles/PMC11630855)
- Dubchak I. et al. (1995). Prediction of protein folding class using global description of amino acid sequence. *PNAS*.
- Lin Z. et al. (2023). Evolutionary-scale prediction of atomic-level protein structure with a language model. *Science* 379, 1123-1130. (ESM-2)

Data sources: [784221489/DBP-PSSM](https://github.com/784221489/DBP-PSSM) (PDB1075, PDB186) and
[Rafeed-bot/DNA_BP_Benchmarking](https://github.com/Rafeed-bot/DNA_BP_Benchmarking) (Benchmark 2024).

## Author

**Rusdiansyah Alief** · [GitHub @RusdiansyahAlief19](https://github.com/RusdiansyahAlief19)

Licensed under the [MIT License](LICENSE) (code only; datasets belong to their original authors).
