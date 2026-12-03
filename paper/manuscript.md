---
title: "Protein language model embeddings outperform hand-crafted features for DNA-binding protein prediction on a redundancy-controlled benchmark"
author: "Rusdiansyah Alief"
date: "Preprint, version 2 (December 2026)"
---

<p class="affil">Independent researcher, Indonesia<br>
Code and results: <a href="https://github.com/RusdiansyahAlief19/dna-binding-protein-prediction">github.com/RusdiansyahAlief19/dna-binding-protein-prediction</a></p>

<div class="abstract">

**Abstract.** Identifying DNA-binding proteins (DBPs) from sequence alone is a long-standing task in bioinformatics, and most published predictors are still trained and tested on the PDB1075 and PDB186 datasets. We revisit this task with a controlled comparison between hand-crafted sequence descriptors (amino acid, dipeptide and CTD composition, physicochemical properties) and frozen embeddings from the ESM-2 protein language model, evaluated with the same classifiers on PDB1075, PDB186 and a recent redundancy-reduced benchmark of 66,737 proteins. Three findings stand out. First, 78 of the 186 proteins in PDB186 are identical to proteins in PDB1075, and almost all of them are DBPs; after removing test proteins with more than 40% identity to the training set, the best MCC drops from 0.607 to 0.218. Second, on the redundancy-reduced benchmark the best hand-crafted set (AAC+PHYS, 34 features) plateaus at MCC 0.419 and AUC 0.790; class weighting and threshold tuning trade specificity for sensitivity but leave the AUC unchanged. Third, mean-pooled ESM-2 150M embeddings with a kernel SVM reach MCC 0.583 (95% CI 0.569 to 0.598) and AUC 0.879, a significant improvement under Wilcoxon, McNemar and DeLong tests, and higher than every tool evaluated on the same test split in the original benchmark study (best MCC 0.449). A larger 650M model raises MCC slightly to 0.600 (AUC 0.889), whereas light fine-tuning of the 35M model gives no gain over frozen embeddings. With the 150M and 650M models, adding hand-crafted features no longer improves the AUC. All code, predictions and embeddings are openly available.

**Keywords:** DNA-binding protein; protein language model; ESM-2; data leakage; benchmark; machine learning

</div>

# 1. Introduction

DNA-binding proteins regulate transcription, replication, recombination and repair. Transcription factors, polymerases, histones and repair enzymes all fall into this group, which makes the question "does this protein bind DNA?" a useful first filter when annotating newly sequenced genomes. Experimental assays such as ChIP-seq, electrophoretic mobility shift assays or crystallography answer that question reliably but slowly, while sequencing produces millions of uncharacterised proteins every year. Sequence-based predictors are therefore used to prioritise candidates for laboratory validation.

For roughly a decade, the field has relied on two datasets. PDB1075 was assembled by Liu et al. (2014) for iDNA-Prot|dis, and PDB186 was introduced by Lou et al. (2014) as an independent test set. Methods built on these datasets typically combine hand-crafted descriptors, such as pseudo amino acid composition or position-specific scoring matrices (PSSM), with classical learners or ensembles; StackDPP (Ahmed et al., 2024) is a recent example. Reported accuracies on PDB186 have steadily increased, but several authors have questioned how much of that increase reflects generalisation. Zaitzeff et al. (2021) pointed out redundancy and evaluation problems in commonly used DBP datasets, and Luo et al. (2025) built a new benchmark in which test proteins share little sequence identity with training proteins. On that benchmark, the best published tool reached an MCC of only 0.449.

Protein language models offer a different kind of representation. ESM-2 (Lin et al., 2023) is trained to recover masked residues across millions of UniRef sequences, and its embeddings capture evolutionary and structural information without requiring an alignment or a homology search. Several groups have since applied language-model embeddings to DNA-binding protein prediction. Chen et al. (2022) compared ESM-1b embeddings with PSSM profiles under a range of classifiers and found the embeddings superior on PDB186 (MCC 0.61 for an SVM, against 0.51 for the best PSSM model). Zeng et al. (2024) continued the pretraining of ESM-2 650M on DNA-binding proteins (ESM-DBP) and reported gains on several DNA-binding tasks. Pokharel et al. (2025) combined sequence-based and structure-aware language models for plant DBPs, and Wu et al. (2025) used ESM-2 650M embeddings to separate DNA-, RNA- and non-nucleic-acid-binding proteins. These studies use different datasets and splits, however, and most report results on PDB186 or on their own test sets, so their numbers cannot be compared with each other or with the benchmark of Luo et al. (2025). What remains less clear is how large the gain from language-model embeddings is when hand-crafted features and embeddings are compared under the same classifiers, the same redundancy-controlled split and the same statistical tests, how it changes with model size, and whether hand-crafted features still add anything once a language model is used.

This study addresses those questions. We quantify the overlap between PDB1075 and PDB186, test whether poor performance on a redundancy-reduced benchmark is caused by class imbalance or by the representation, and compare three sizes of ESM-2 (35M, 150M and 650M parameters) and a partially fine-tuned model against the best hand-crafted feature set with paired significance tests. Figure 1 summarises the workflow.

![**Figure 1.** Study workflow. Sequences from three datasets are cleaned, encoded either with hand-crafted descriptors or with frozen ESM-2 embeddings, and classified with four learners. Redundancy between training and test sets is checked separately.](../results/figures_paper/fig1_pipeline.png)

# 2. Materials and methods

## 2.1 Datasets and preprocessing

Three public datasets were used (Table 1). PDB1075 served for model selection with stratified 10-fold cross-validation. PDB186 was used as the classic independent test set. The benchmark of Luo et al. (2025), referred to here as Benchmark 2024, provides a fixed training set and a test set with low sequence identity to it; our cleaned split matches the 80/20 split reported in that study exactly.

Every sequence passed through the same cleaning steps. Non-standard residues (X, U, B, Z, O) were removed, entries that were actually nucleotide sequences were discarded (seven in PDB1075), sequences shorter than 30 residues were dropped, and exact duplicates were removed (three in PDB1075).

<p class="tcap"><b>Table 1.</b> Datasets after preprocessing.</p>

| Dataset | Role | Proteins (DBP / non-DBP) |
|---|---|---|
| PDB1075 | Training, 10-fold CV | 1,065 (515 / 550) |
| PDB186 | Independent test | 186 (93 / 93) |
| Benchmark 2024, train | Training | 53,285 (17,857 / 35,428) |
| Benchmark 2024, test | Independent test | 13,452 (4,475 / 8,977) |

## 2.2 Redundancy analysis

To measure leakage between PDB1075 and PDB186, we computed, for every PDB186 protein, its maximum sequence identity to any PDB1075 protein. Candidate pairs were pre-selected by 3-mer Jaccard similarity and then aligned globally with BLOSUM62 (gap open −10, gap extension −0.5); identity was defined as identical positions divided by the length of the shorter sequence. Test proteins below 40% identity formed a non-redundant subset. The same question was then checked with CD-HIT-2D (Fu et al., 2012) at a 40% threshold (`-c 0.4 -n 2`), both for PDB186 against PDB1075 and for the Benchmark 2024 test set against its training set.

## 2.3 Sequence representations

Four hand-crafted descriptor groups were computed: amino acid composition (AAC, 20 features), dipeptide composition (DPC, 400), fourteen physicochemical properties derived with Biopython's ProtParam (PHYS; Cock et al., 2009), including length, molecular weight, isoelectric point, GRAVY, aromaticity, instability index, net charge at pH 7, secondary-structure fractions and the fractions of positively and negatively charged residues, and the composition part of CTD (21; Dubchak et al., 1995). Eight combinations of these groups were evaluated.

Protein language model embeddings were extracted from ESM-2 with 35M parameters (480 dimensions), 150M parameters (640 dimensions) and 650M parameters (1,280 dimensions) (Lin et al., 2023). Per-residue representations from the final layer were averaged over residues, excluding the special and padding tokens. Sequences longer than 1,022 residues (about 7% of Benchmark 2024) were split into 1,022-residue windows with a stride of 512, and all residue vectors were averaged. The language models were used frozen, except for one partial fine-tuning experiment with the 35M model (Section 3.6).

## 2.4 Classifiers and protocols

All models were wrapped in a pipeline with a standard scaler, so that scaling parameters were learned on training folds only. We used an RBF-kernel SVM (C = 1, γ = scale), a random forest with 500 trees, L2-regularised logistic regression (C = 1) and Gaussian naive Bayes (Pedregosa et al., 2011). An exact RBF SVM does not scale to 53,285 training sequences, so for Benchmark 2024 we also used a Nyström approximation of the RBF kernel with 2,000 components followed by a linear SVM (Williams and Seeger, 2001), which allowed training on the full set.

Class imbalance in Benchmark 2024 (roughly one DBP for every two non-DBPs) was handled in two ways: balanced class weights, and a decision threshold chosen to maximise MCC on a 20% validation split of the training data. After the threshold was chosen, the model was refitted on the full training set and evaluated once on the test set. The test set was never used for selecting thresholds or hyperparameters.

## 2.5 Evaluation and statistics

We report accuracy, sensitivity (Sn), specificity (Sp), the Matthews correlation coefficient (MCC; Matthews, 1975) and the area under the ROC curve (AUC). MCC is the primary metric because it remains informative under class imbalance (Chicco and Jurman, 2020). Cross-validated comparisons used the Friedman test and paired Wilcoxon signed-rank tests on fold-level MCC. On the independent benchmark, paired predictions were compared with McNemar's test (McNemar, 1947) and AUCs with DeLong's test (DeLong et al., 1988). Confidence intervals were obtained from 1,000 bootstrap resamples of the test set. The significance level was 0.05.

# 3. Results

## 3.1 Compact composition features work best on PDB1075

Figure 2 shows cross-validated MCC for all feature sets and learners. The 34-dimensional AAC+PHYS set gave the best result, reaching MCC 0.515 and AUC 0.833 with the SVM. Adding CTD changed almost nothing, and adding the 400 dipeptide features made results worse, most severely for logistic regression, where MCC fell to about 0.22. With only about a thousand training proteins, the sparse dipeptide vector adds more noise than signal, whereas residue composition and charge already capture the main signature of DBPs, which are rich in lysine and arginine that interact with the phosphate backbone.

The four learners differed significantly on AAC+PHYS (Friedman χ² = 13.56, p = 0.0036). The SVM outperformed logistic regression (Wilcoxon p = 0.014) and naive Bayes (p = 0.010), but it was statistically tied with the random forest (p = 0.85).

![**Figure 2.** Mean MCC over 10-fold cross-validation on PDB1075 for eight hand-crafted feature sets and four classifiers. Rows are ordered by the mean across classifiers; the best cell is shown in bold.](../results/figures_paper/fig3_cv_heatmap.png)

## 3.2 PDB186 overestimates generalisation

A random forest tuned on PDB1075 reached 78.5% accuracy and MCC 0.607 on PDB186, a figure in line with many published results. The redundancy analysis explains much of it. As Figure 3 shows, 78 of the 186 test proteins (42%) are identical (≥ 99.9% identity) to a training protein, and nearly all of these are DBPs. When test proteins with 40% or more identity to PDB1075 were removed, only 90 proteins remained, and only five of them were DBPs. On that subset the best MCC fell to 0.218 (Table 2). CD-HIT-2D gave the same picture: it retained 97 proteins, again with only five DBPs, and the retained set contained all 90 proteins from our filter.

![**Figure 3.** Maximum sequence identity of each PDB186 protein to the PDB1075 training set. The tall bar at 100% consists almost entirely of DNA-binding proteins.](../results/figures_paper/fig2_pdb186_leakage.png)

<p class="tcap"><b>Table 2.</b> Performance on PDB186 and on its non-redundant subset (AAC+PHYS, hyperparameters tuned on PDB1075).</p>

| Classifier | Accuracy, full set | MCC, full set | MCC, < 40% identity (n = 90) |
|---|---|---|---|
| Random forest | 0.785 | 0.607 | 0.218 |
| SVM | 0.710 | 0.423 | 0.023 |
| Logistic regression | 0.683 | 0.366 | 0.130 |
| Naive Bayes | 0.629 | 0.260 | 0.159 |

Because the non-redundant subset contains only five DBPs, its MCC values are unstable and should not be over-interpreted. The point is rather that PDB186 cannot distinguish memorisation from generalisation. We therefore use Benchmark 2024 as the main independent test in the rest of this study. For that benchmark, CD-HIT-2D removed only 450 of the 13,452 test proteins at 40% identity, which confirms that its split is largely free of this problem.

## 3.3 Hand-crafted features plateau on a redundancy-reduced benchmark

On Benchmark 2024 the best hand-crafted model, an SVM on all 455 features, reached MCC 0.398 and AUC 0.774. Its sensitivity was only 0.47, meaning that more than half of the true DBPs were missed, while specificity was 0.89. The natural suspicion is class imbalance. Training the SVM on the full set through the Nyström approximation raised AUC slightly to 0.788, and the 34 AAC+PHYS features performed as well as all 455. Adding balanced class weights and a tuned threshold then raised sensitivity from 0.47 to 0.62 and MCC to 0.419, at the cost of lower specificity (0.80). The AUC, however, stayed at about 0.79 in every configuration we tried. Imbalance handling moves the operating point along the same ROC curve; it does not make the model better at separating the two classes. The limitation lies in the representation.

## 3.4 ESM-2 embeddings break the plateau

Replacing hand-crafted descriptors with ESM-2 embeddings produced the largest change in the study (Table 3, Figure 4). With the 150M model and the same Nyström SVM, balanced weights and tuned threshold, MCC rose from 0.419 to 0.583 and AUC from 0.790 to 0.879 on Benchmark 2024. The bootstrap confidence intervals do not overlap. The same pattern held in cross-validation on PDB1075, where MCC rose from 0.515 to 0.698 and AUC from 0.833 to 0.912. The larger 650M model raised these values further, to MCC 0.600 and AUC 0.889 on Benchmark 2024 and AUC 0.922 in cross-validation, although the gain over 150M is small (Table 3, Section 3.6). The improvement is not specific to the SVM: with the 35M model, the random forest and logistic regression also reached MCC values of about 0.54 on the benchmark.

<p class="tcap"><b>Table 3.</b> Hand-crafted features versus ESM-2 embeddings. Benchmark 2024 values use the Nyström SVM with balanced weights and a tuned threshold; brackets give 95% bootstrap confidence intervals.</p>

| Representation | MCC, PDB1075 CV | AUC, PDB1075 CV | MCC, Benchmark 2024 | AUC, Benchmark 2024 |
|---|---|---|---|---|
| AAC+PHYS | 0.515 | 0.833 | 0.419 [0.402, 0.434] | 0.790 [0.781, 0.798] |
| ESM-2 35M | 0.671 | 0.901 | 0.548 [0.533, 0.562] | 0.868 [0.862, 0.875] |
| ESM-2 35M + AAC+PHYS | 0.673 | 0.901 | 0.568 [0.553, 0.583] | 0.869 [0.863, 0.875] |
| ESM-2 150M | **0.698** | 0.912 | 0.583 [0.569, 0.598] | 0.879 [0.873, 0.886] |
| ESM-2 150M + AAC+PHYS | 0.693 | 0.912 | 0.584 [0.569, 0.597] | 0.880 [0.874, 0.886] |
| ESM-2 650M | 0.684 | **0.922** | **0.600** [0.586, 0.615] | **0.889** [0.883, 0.894] |
| ESM-2 650M + AAC+PHYS | 0.684 | **0.922** | 0.599 [0.585, 0.613] | **0.889** [0.884, 0.895] |

![**Figure 4.** ROC (left) and precision–recall (right) curves on the Benchmark 2024 test set (n = 13,452). Dashed lines mark random performance.](../results/figures_paper/fig4_roc_pr_benchmark.png)

The confusion matrices in Figure 5 show where the gain comes from. Compared with AAC+PHYS at its tuned threshold, ESM-2 150M recovers 317 more DBPs and produces 720 fewer false positives, so it improves sensitivity and specificity at the same time rather than trading one for the other.

![**Figure 5.** Confusion matrices on the Benchmark 2024 test set for AAC+PHYS and ESM-2 150M (Nyström SVM, balanced weights, tuned threshold). Percentages are row-normalised.](../results/figures_paper/fig5_confusion_benchmark.png)

## 3.5 Statistical significance and the role of hand-crafted features

All comparisons between ESM-2 and AAC+PHYS were significant (Table 4). On PDB1075, ESM-2 won in every one of the ten folds (Wilcoxon p = 0.002, the smallest value attainable with ten pairs). On Benchmark 2024, the 150M model was correct on 1,791 proteins that AAC+PHYS misclassified and wrong on 754 that AAC+PHYS got right (McNemar p ≈ 10⁻⁹³). The 150M model was also significantly better than the 35M model. The 650M model had a significantly higher AUC than the 150M model (DeLong p = 4 × 10⁻⁹) but did not change which proteins were classified correctly at the tuned threshold (McNemar p = 0.67), so the benefit of a larger model is real but already small at this size.

<p class="tcap"><b>Table 4.</b> Paired significance tests (two-sided p-values).</p>

| Comparison | PDB1075, Wilcoxon | Benchmark 2024, McNemar | Benchmark 2024, DeLong |
|---|---|---|---|
| ESM-2 35M vs AAC+PHYS | 0.002 | 8 × 10⁻³³ | 5 × 10⁻¹²⁶ |
| ESM-2 150M vs AAC+PHYS | 0.002 | 1 × 10⁻⁹³ | 6 × 10⁻¹⁵⁹ |
| ESM-2 650M vs AAC+PHYS | 0.002 | 2 × 10⁻⁹⁰ | 4 × 10⁻¹⁸⁰ |
| ESM-2 150M vs ESM-2 35M | not tested | 3 × 10⁻²⁵ | 2 × 10⁻¹⁰ |
| ESM-2 650M vs ESM-2 150M | not tested | 0.67 | 4 × 10⁻⁹ |
| 35M: adding AAC+PHYS | 0.94 | 1 × 10⁻²¹ | 0.06 |
| 150M: adding AAC+PHYS | 0.74 | 0.07 | 0.60 |
| 650M: adding AAC+PHYS | 1.0 | 0.016 | 0.07 |

The last two rows address whether hand-crafted features still contribute. With the 35M model, appending AAC+PHYS changed which proteins were predicted correctly (McNemar p ≈ 10⁻²¹) but did not change the AUC (DeLong p = 0.06). The extra features helped the classifier place its decision threshold rather than adding discriminative information. With the 150M and 650M models, appending AAC+PHYS made no significant difference to the AUC (DeLong p = 0.60 and 0.07) or in cross-validation, and the McNemar test was borderline (p = 0.07 and 0.016), which suggests that the larger model already encodes the compositional and physicochemical information that these descriptors provide.

## 3.6 Larger models and partial fine-tuning

Two further experiments tested whether the frozen-embedding results were limited by model size or by the absence of fine-tuning. First, we repeated the whole protocol with ESM-2 650M (Table 3). On Benchmark 2024 it reached MCC 0.600 (95% CI 0.586 to 0.615) and AUC 0.889, compared with 0.583 and 0.879 for the 150M model. The AUC difference is significant, while the difference in classification at the tuned threshold is not (Table 4), so returns diminish from 150M to 650M. In cross-validation on the much smaller PDB1075, the 650M model had a higher AUC (0.922 versus 0.912) but a slightly lower MCC (0.684 versus 0.698).

Second, we fine-tuned the last two transformer layers of the 35M model together with a small classification head (5.7 million trainable parameters, two epochs, learning rate 2 × 10⁻⁵ for the encoder, early stopping and the decision threshold chosen on 10% of the training set). On Benchmark 2024 it reached MCC 0.549 and AUC 0.865 (sensitivity 0.736, specificity 0.824), essentially the same as the frozen 35M model with an SVM (0.548 and 0.868). The best validation score came at the last epoch, so longer training might help, but with this setting fine-tuning gave no advantage over frozen embeddings.

## 3.7 Comparison with published tools

Because our Benchmark 2024 split is identical to the one used by Luo et al. (2025), our results can be placed next to the tools they evaluated (Figure 6). The best tool in their comparison, Local-DPP, which relies on PSSM profiles, reached MCC 0.449; HMMER, BLAST and ScanProsite reached between 0.372 and 0.415. Our hand-crafted baseline sits in the same range at 0.419. ESM-2 150M reaches 0.583, and the 650M model 0.600, without any alignment, homology search or PSSM construction. Two caveats apply: the tool values are taken from the benchmark paper rather than re-run by us, and the benchmark authors used each tool as distributed, not retrained on this training set.

![**Figure 6.** MCC on the Benchmark 2024 test set. Grey bars are tools evaluated by Luo et al. (2025, Table 6); coloured bars are models from this study.](../results/figures_paper/fig6_tools_comparison.png)

# 4. Discussion

The most practical lesson of this study concerns evaluation rather than modelling. The difference between PDB186 and Benchmark 2024 results for the same features (MCC 0.607 versus about 0.40) is larger than the difference between any two classifiers. A substantial fraction of PDB186 is a copy of PDB1075, and the copied proteins are concentrated in the positive class, so a model can score well on PDB186 by recognising sequences it has seen. Results on PDB186 should be reported alongside a redundancy-controlled test, or replaced by one.

The second lesson is that representation, not class balance, limits classical predictors. Weighting and threshold tuning are useful when a particular sensitivity is needed, but they cannot raise the ceiling of about 0.79 AUC that compositional descriptors reach on this benchmark. Frozen ESM-2 embeddings raise it to 0.88 with the same classifiers. A plausible reason is that a masked language model trained on UniRef learns residue context, conservation and structural tendencies, whereas composition features describe only global frequencies and discard order. This agrees with Chen et al. (2022), who found ESM-1b embeddings superior to PSSM profiles on PDB186; our results show that the advantage persists, and is measured more reliably, on a much larger test set with controlled train–test redundancy. The small gain from 150M to 650M and the absence of a gain from light fine-tuning suggest that further progress is more likely to come from task-specific adaptation, such as the domain-adaptive pretraining of Zeng et al. (2024), or from structure-aware models (Pokharel et al., 2025), than from model size alone.

The study has limitations. Three ESM-2 sizes were compared, and fine-tuning was tried only in a light form (two layers of the 35M model for two epochs); a longer or larger fine-tuning run, and models beyond 650M, were not tested. The redundancy analysis on PDB186 relied on our own alignment-based filter, although CD-HIT-2D produced consistent results. The comparison with published tools uses reported numbers rather than our own re-runs. Finally, we did not include PSSM features, so we cannot say how much of the gap between ESM-2 and Local-DPP would remain against a PSSM-based model trained under our protocol.

# 5. Conclusions

On a redundancy-controlled benchmark, frozen ESM-2 embeddings combined with a kernel SVM predict DNA-binding proteins substantially better than hand-crafted sequence descriptors (MCC 0.583 versus 0.419 and AUC 0.879 versus 0.790 with the 150M model; MCC 0.600 and AUC 0.889 with the 650M model), and better than the tools previously evaluated on the same split. The widely used PDB186 test set shares 42% of its proteins with PDB1075 and should not be used on its own to claim generalisation. Class-imbalance handling increases sensitivity but not discrimination, and once a sufficiently large language model is used, hand-crafted features no longer add information. A 650M model improved the AUC only slightly over the 150M model, and light fine-tuning of the 35M model did not help. Future work should test more extensive fine-tuning and compare language models against PSSM-based models trained under the same protocol.

# Data and code availability

All code, per-protein predictions, figures and statistical outputs are available at <https://github.com/RusdiansyahAlief19/dna-binding-protein-prediction> under the MIT licence. ESM-2 embeddings are linked from the repository README. The Colab notebooks used to extract embeddings are included in the repository.

# References

<div class="refs">

Ahmed, S. H., Bose, D. B., Khandoker, R., and Rahman, M. S. (2024). StackDPP: a stacking ensemble based DNA-binding protein prediction model. *BMC Bioinformatics*, 25, 111. https://doi.org/10.1186/s12859-024-05714-9

Chen, D., Zhang, H., Chen, Z., Xie, B., and Wang, Y. (2022). Comparative analysis on alignment-based and pretrained feature representations for the identification of DNA-binding proteins. *Computational and Mathematical Methods in Medicine*, 2022, 5847242. https://doi.org/10.1155/2022/5847242

Chicco, D., and Jurman, G. (2020). The advantages of the Matthews correlation coefficient (MCC) over F1 score and accuracy in binary classification evaluation. *BMC Genomics*, 21, 6.

Cock, P. J. A., et al. (2009). Biopython: freely available Python tools for computational molecular biology and bioinformatics. *Bioinformatics*, 25(11), 1422–1423.

DeLong, E. R., DeLong, D. M., and Clarke-Pearson, D. L. (1988). Comparing the areas under two or more correlated receiver operating characteristic curves: a nonparametric approach. *Biometrics*, 44(3), 837–845.

Dubchak, I., Muchnik, I., Holbrook, S. R., and Kim, S.-H. (1995). Prediction of protein folding class using global description of amino acid sequence. *Proceedings of the National Academy of Sciences*, 92(19), 8700–8704.

Fu, L., Niu, B., Zhu, Z., Wu, S., and Li, W. (2012). CD-HIT: accelerated for clustering the next-generation sequencing data. *Bioinformatics*, 28(23), 3150–3152.

Lin, Z., et al. (2023). Evolutionary-scale prediction of atomic-level protein structure with a language model. *Science*, 379(6637), 1123–1130.

Liu, B., et al. (2014). iDNA-Prot|dis: identifying DNA-binding proteins by incorporating amino acid distance-pairs and reduced alphabet profile into the general pseudo amino acid composition. *PLoS ONE*, 9(9), e106691.

Lou, W., et al. (2014). Sequence based prediction of DNA-binding proteins based on hybrid feature selection using random forest and Gaussian naïve Bayes. *PLoS ONE*, 9(1), e86703.

Luo, X., Chi, A. S. Y., Lin, A. H., Ong, T. J., Wong, L., and Rahman, C. R. (2025). Benchmarking recent computational tools for DNA-binding protein identification. *Briefings in Bioinformatics*, 26(1), bbae634. https://doi.org/10.1093/bib/bbae634

Matthews, B. W. (1975). Comparison of the predicted and observed secondary structure of T4 phage lysozyme. *Biochimica et Biophysica Acta*, 405(2), 442–451.

McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, 12(2), 153–157.

Pedregosa, F., et al. (2011). Scikit-learn: machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.

Williams, C. K. I., and Seeger, M. (2001). Using the Nyström method to speed up kernel machines. *Advances in Neural Information Processing Systems*, 13, 682–688.

Pokharel, S., Barasa, K., Pratyush, P., and KC, D. B. (2025). PLM-DBPs: enhancing plant DNA-binding protein prediction by integrating sequence-based and structure-aware protein language models. *Briefings in Bioinformatics*, 26(3), bbaf245. https://doi.org/10.1093/bib/bbaf245

Wu, S., Xu, J., and Guo, J.-T. (2025). Accurate prediction of nucleic acid binding proteins using protein language model. *Bioinformatics Advances*, 5(1), vbaf008. https://doi.org/10.1093/bioadv/vbaf008

Zaitzeff, A., et al. (2021). Improved data sets and evaluation methods for the automatic prediction of DNA-binding proteins. *bioRxiv*. https://doi.org/10.1101/2021.04.09.439184

Zeng, W., Dou, Y., Pan, L., Xu, L., and Peng, S. (2024). Improving prediction performance of general protein language model by domain-adaptive pretraining on DNA-binding protein. *Nature Communications*, 15. https://doi.org/10.1038/s41467-024-52293-7

</div>
