# DNA-Binding Protein Prediction from Sequence

> Can a protein's amino-acid sequence alone tell us whether it binds DNA?
> This project builds a reproducible pipeline that answers that with interpretable,
> handcrafted sequence features and classical machine learning, and evaluates it
> honestly on a leakage-free 2024 benchmark.

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](requirements.txt)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

*Undergraduate thesis project (skripsi). Indonesian notes: [docs/README_id.md](docs/README_id.md).*

## Why it matters

DNA-binding proteins (DBPs) such as transcription factors, polymerases and repair
enzymes control how genes are read, copied and fixed. Confirming DNA binding in
the lab is slow and expensive, while sequencing produces millions of uncharacterised
proteins. A fast sequence-only classifier helps prioritise which proteins to study.

## Pipeline

```
FASTA ──► cleaning ──► feature extraction ──► 4 classifiers ──► evaluation
          (non-standard AA,  AAC (20)            SVM (RBF)         10-fold CV
           DNA-like seqs,    DPC (400)           Random Forest     independent test
           duplicates)       PHYS (14)           Logistic Reg.     redundancy check
                             CTD (21)            Naive Bayes       Friedman/Wilcoxon
```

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

![Experiment 1](results/fig_exp1_mcc.png)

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

## Key takeaways

1. Simple composition + physicochemical features (34 dims) beat 400+ dim feature sets.
2. SVM and Random Forest are statistically tied; both beat LR and NB.
3. Benchmark choice matters more than model choice: PDB186 inflates results through
   sequence redundancy with PDB1075.
4. On a clean 2024 benchmark, classical features plateau at AUC ≈ 0.79. Class weighting
   and threshold tuning raise sensitivity from 0.47 to 0.62 without hurting MCC, but
   cannot raise that ceiling, which motivates learned representations (protein language models).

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
python src/make_figures.py                       # figures for this README
```

All randomness is seeded (`SEED = 42`). A full re-run from a fresh environment
reproduced every number exactly, except Logistic Regression on Benchmark 2024
(9 of 13,452 predictions differ, MCC 0.3695 vs 0.3691) due to floating-point
differences in the solver.

## Repository layout

```
src/
  data_loader.py      FASTA parsing and cleaning
  features.py         AAC, DPC, TPC, PHYS, CTD feature extraction
  redundancy.py       test-vs-train identity check (lightweight CD-HIT-2D substitute)
  models.py           4 models + hyper-parameter grids
  evaluation.py       Acc, Precision, Sn, Sp, F1, MCC, AUC
  run_experiments.py  Experiments 1-5
  esm_embeddings.py   ESM-2 protein language model embeddings (GPU recommended)
  make_figures.py     README figures
notebooks/esm2_embeddings_colab.ipynb   one-click ESM-2 extraction on Google Colab
scripts/download_data.sh
data/checksums.sha256
results/              CSVs, figures, statistical tests, run log
docs/README_id.md     original Indonesian notes
```

## Roadmap

- [x] Class weighting and threshold tuning to raise sensitivity on Benchmark 2024
- [x] Train SVM on the full Benchmark 2024 training set (Nystroem kernel approximation)
- [ ] Protein language model embeddings (ESM-2) as a modern baseline
- [ ] CD-HIT-2D redundancy check to confirm the lightweight identity filter

## References

- Liu B. et al. (2014). iDNA-Prot|dis: identifying DNA-binding proteins by incorporating amino acid distance-pairs and reduced alphabet profile into the general pseudo amino acid composition. *PLoS ONE*.
- Lou W. et al. (2014). Sequence based prediction of DNA-binding proteins based on hybrid feature selection using random forest and Gaussian naïve Bayes. *PLoS ONE*.
- Zaitzeff A. et al. (2021). Improved data sets and evaluation methods for the automatic prediction of DNA-binding proteins. [bioRxiv](https://www.biorxiv.org/content/10.1101/2021.04.09.439184)
- Benchmarking recent computational tools for DNA-binding protein identification (2024). *Briefings in Bioinformatics* 26(1):bbae634. [PMC11630855](https://pmc.ncbi.nlm.nih.gov/articles/PMC11630855)
- Dubchak I. et al. (1995). Prediction of protein folding class using global description of amino acid sequence. *PNAS*.

Data sources: [784221489/DBP-PSSM](https://github.com/784221489/DBP-PSSM) (PDB1075, PDB186) and
[Rafeed-bot/DNA_BP_Benchmarking](https://github.com/Rafeed-bot/DNA_BP_Benchmarking) (Benchmark 2024).

## Author

**Rusdiansyah Alief** · [GitHub @RusdiansyahAlief19](https://github.com/RusdiansyahAlief19)

Licensed under the [MIT License](LICENSE) (code only; datasets belong to their original authors).
