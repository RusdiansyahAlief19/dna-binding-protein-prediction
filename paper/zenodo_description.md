# Zenodo v2 (New version) — fields to change

Title:
Protein language model embeddings outperform hand-crafted features for DNA-binding protein prediction on a redundancy-controlled benchmark

Language: English
Version: 2

Description (paste as-is):

Identifying DNA-binding proteins (DBPs) from sequence alone is a long-standing task in bioinformatics, and most published predictors are still trained and tested on the PDB1075 and PDB186 datasets. This preprint revisits the task with a controlled comparison between hand-crafted sequence descriptors (amino acid, dipeptide and CTD composition, physicochemical properties) and frozen embeddings from the ESM-2 protein language model (35M and 150M parameters), evaluated with the same classifiers on PDB1075, PDB186 and the redundancy-reduced benchmark of Luo et al. (2025, Briefings in Bioinformatics).

Main findings:
1. 78 of the 186 proteins in PDB186 are identical to proteins in PDB1075, almost all of them DBPs. Removing test proteins with more than 40% identity to training data drops the best MCC from 0.607 to 0.218.
2. On the redundancy-reduced benchmark, the best hand-crafted set (AAC+PHYS, 34 features) plateaus at MCC 0.419 and AUC 0.790. Class weighting and threshold tuning raise sensitivity but not AUC.
3. Frozen ESM-2 150M embeddings with a kernel SVM reach MCC 0.583 (95% CI 0.569–0.598) and AUC 0.879, significant under Wilcoxon, McNemar and DeLong tests and higher than every tool evaluated on the same test split in the original benchmark study (best MCC 0.449). With the 150M model, hand-crafted features no longer add information.

All code, per-protein predictions, figures and statistical outputs are available at https://github.com/RusdiansyahAlief19/dna-binding-protein-prediction (MIT licence).

Keywords to add: data leakage; benchmark; DNA-binding protein prediction

Files: remove the v1 PDF, upload manuscript.pdf (v2).
