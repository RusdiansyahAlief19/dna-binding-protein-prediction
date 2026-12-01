"""Build the JIKI-format manuscript (docx) from the official author template.

Usage: python paper/build_jiki.py TEMPLATE.docx OUT.docx [--camera]
Anonymous by default (no author, no repository link, no DOI).
"""
import copy
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures_jiki"
tpl, out = sys.argv[1], sys.argv[2]

d = Document(tpl)
body = d.element.body
els = list(body)


def text_of(el):
    return "".join(t.text or "" for t in el.iter(qn("w:t")))


def find(prefix, start=0):
    for i in range(start, len(els)):
        if els[i].tag == qn("w:p") and text_of(els[i]).strip().startswith(prefix):
            return i
    raise KeyError(prefix)


# ---- prototypes (deep copies, taken before anything is deleted) ----
i_intro = find("Introduction")
P_HEAD = copy.deepcopy(els[i_intro])
P_BODY = copy.deepcopy(els[find("These instructions give you")])
i_cap = find("Table 1")
P_TCAP = copy.deepcopy(els[i_cap])
i_fig_cap = find("Fig. 1")
P_FCAP = copy.deepcopy(els[i_fig_cap])
P_FIG = copy.deepcopy(els[i_fig_cap - 1])
i_ref_head = find("References", i_intro + 5)
P_REFHEAD = copy.deepcopy(els[i_ref_head])
i_ref1 = find("J.   D.   Lafferty")
P_REF = copy.deepcopy(els[i_ref1])

# ---- locate the end of the two-column body: first paragraph carrying a sectPr after the intro ----
i_end = next(i for i in range(i_intro, len(els)) if els[i].tag == qn("w:p") and els[i].find(".//" + qn("w:sectPr")) is not None)
for el in els[i_intro:i_end]:
    body.remove(el)
END = els[i_end]


def clear_runs(p):
    for ch in list(p):
        if ch.tag != qn("w:pPr"):
            p.remove(ch)


def mkrun(proto_p, text, bold=None, italic=None, sup=False, plain=False):
    pr_src = proto_p.find(".//" + qn("w:r") + "/" + qn("w:rPr"))
    r = OxmlElement("w:r")
    rpr = copy.deepcopy(pr_src) if pr_src is not None else OxmlElement("w:rPr")
    for tag in ("w:b", "w:bCs", "w:i", "w:iCs", "w:lastRenderedPageBreak"):
        for e in rpr.findall(qn(tag)):
            rpr.remove(e)
    if plain and not bold:
        e0 = OxmlElement("w:b")
        e0.set(qn("w:val"), "0")
        rpr.insert(0, e0)
    if bold:
        rpr.insert(0, OxmlElement("w:b"))
    if italic:
        e = OxmlElement("w:i")
        rpr.insert(1 if bold else 0, e)
    if sup:
        v = OxmlElement("w:vertAlign")
        v.set(qn("w:val"), "superscript")
        rpr.append(v)
    r.append(rpr)
    t = OxmlElement("w:t")
    t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    t.text = text
    r.append(t)
    return r


def fill(proto, text, default_bold=False, justify=True, keep_numbering=True, plain=False, before=0):
    p = copy.deepcopy(proto)
    # keep the proto's first run formatting
    first_run = proto.find(qn("w:r"))
    clear_runs(p)
    holder = copy.deepcopy(proto)
    # build runs from mini markup: **bold**, *italic*
    tokens = re.split(r"(\*\*.+?\*\*|\*.+?\*)", text)
    for tk in tokens:
        if not tk:
            continue
        if tk.startswith("**"):
            p.append(mkrun(holder, tk[2:-2], bold=True))
        elif tk.startswith("*"):
            p.append(mkrun(holder, tk[1:-1], italic=True, bold=default_bold, plain=plain))
        else:
            p.append(mkrun(holder, tk, bold=default_bold, plain=plain))
    ppr = p.find(qn("w:pPr"))
    if before and ppr is not None:
        sp = ppr.find(qn("w:spacing"))
        if sp is None:
            sp = OxmlElement("w:spacing")
            ind = ppr.find(qn("w:ind"))
            (ind.addnext(sp) if ind is not None else ppr.insert(len(ppr) - 1, sp))
        sp.set(qn("w:before"), str(before))
    if justify and ppr is not None and ppr.find(qn("w:jc")) is None:
        jc = OxmlElement("w:jc")
        jc.set(qn("w:val"), "both")
        # jc must precede rPr in pPr
        rpr = ppr.find(qn("w:rPr"))
        if rpr is not None:
            rpr.addprevious(jc)
        else:
            ppr.append(jc)
    return p


# ---- citation machinery (IEEE, numbered by first appearance) ----
REFS = {
    "liu": 'B. Liu, J. Xu, X. Lan, R. Xu, J. Zhou, X. Wang, and K.-C. Chou, "iDNA-Prot|dis: Identifying DNA-binding proteins by incorporating amino acid distance-pairs and reduced alphabet profile into the general pseudo amino acid composition," *PLoS ONE*, vol. 9, no. 9, p. e106691, 2014.',
    "lou": 'W. Lou, X. Wang, F. Chen, Y. Chen, B. Jiang, and H. Zhang, "Sequence based prediction of DNA-binding proteins based on hybrid feature selection using random forest and Gaussian naive Bayes," *PLoS ONE*, vol. 9, no. 1, p. e86703, 2014.',
    "ahmed": 'S. H. Ahmed, D. B. Bose, R. Khandoker, and M. S. Rahman, "StackDPP: A stacking ensemble based DNA-binding protein prediction model," *BMC Bioinformatics*, vol. 25, p. 111, 2024, doi: 10.1186/s12859-024-05714-9.',
    "zaitzeff": 'A. Zaitzeff, N. Leiby, F. Motta, S. Haase, and J. Singer, "Improved data sets and evaluation methods for the automatic prediction of DNA-binding proteins," *bioRxiv*, 2021, doi: 10.1101/2021.04.09.439184.',
    "luo": 'X. Luo, A. S. Y. Chi, A. H. Lin, T. J. Ong, L. Wong, and C. R. Rahman, "Benchmarking recent computational tools for DNA-binding protein identification," *Brief. Bioinform.*, vol. 26, no. 1, p. bbae634, 2025, doi: 10.1093/bib/bbae634.',
    "lin": 'Z. Lin *et al.*, "Evolutionary-scale prediction of atomic-level protein structure with a language model," *Science*, vol. 379, no. 6637, pp. 1123-1130, 2023.',
    "wu": 'S. Wu, J. Xu, and J.-T. Guo, "Accurate prediction of nucleic acid binding proteins using protein language model," *Bioinform. Adv.*, vol. 5, no. 1, p. vbaf008, 2025, doi: 10.1093/bioadv/vbaf008.',
    "fu": 'L. Fu, B. Niu, Z. Zhu, S. Wu, and W. Li, "CD-HIT: Accelerated for clustering the next-generation sequencing data," *Bioinformatics*, vol. 28, no. 23, pp. 3150-3152, 2012.',
    "dubchak": 'I. Dubchak, I. Muchnik, S. R. Holbrook, and S.-H. Kim, "Prediction of protein folding class using global description of amino acid sequence," *Proc. Natl. Acad. Sci. USA*, vol. 92, no. 19, pp. 8700-8704, 1995.',
    "cock": 'P. J. A. Cock *et al.*, "Biopython: Freely available Python tools for computational molecular biology and bioinformatics," *Bioinformatics*, vol. 25, no. 11, pp. 1422-1423, 2009.',
    "pedregosa": 'F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *J. Mach. Learn. Res.*, vol. 12, pp. 2825-2830, 2011.',
    "williams": 'C. K. I. Williams and M. Seeger, "Using the Nystrom method to speed up kernel machines," in *Advances in Neural Information Processing Systems 13*, 2001, pp. 682-688.',
    "chicco": 'D. Chicco and G. Jurman, "The advantages of the Matthews correlation coefficient (MCC) over F1 score and accuracy in binary classification evaluation," *BMC Genomics*, vol. 21, p. 6, 2020.',
    "matthews": 'B. W. Matthews, "Comparison of the predicted and observed secondary structure of T4 phage lysozyme," *Biochim. Biophys. Acta*, vol. 405, no. 2, pp. 442-451, 1975.',
    "mcnemar": 'Q. McNemar, "Note on the sampling error of the difference between correlated proportions or percentages," *Psychometrika*, vol. 12, no. 2, pp. 153-157, 1947.',
    "delong": 'E. R. DeLong, D. M. DeLong, and D. L. Clarke-Pearson, "Comparing the areas under two or more correlated receiver operating characteristic curves: A nonparametric approach," *Biometrics*, vol. 44, no. 3, pp. 837-845, 1988.',
}
ORDER = []


def C(*keys):
    nums = []
    for k in keys:
        if k not in ORDER:
            ORDER.append(k)
        nums.append(ORDER.index(k) + 1)
    return "[" + ", ".join(str(n) for n in nums) + "]"


def cite_sub(text):
    return re.sub(r"\{([a-z, ]+)\}", lambda m: C(*[k.strip() for k in m.group(1).split(",")]), text)


# ---- element factories ----
new = []


def H(t):
    new.append(fill(P_HEAD, t, default_bold=True, justify=False, before=120))


def P(t):
    new.append(fill(P_BODY, cite_sub(t)))


def table(caption_no, caption, header, rows, widths=None):
    new.append(fill(P_TCAP, f"**Table {caption_no}.** {caption}", justify=True, plain=True))
    t = d.add_table(rows=1 + len(rows), cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl = t._tbl
    tblPr = tbl.tblPr
    for e in list(tblPr):
        if e.tag in (qn("w:tblStyle"), qn("w:tblBorders")):
            tblPr.remove(e)
    b = OxmlElement("w:tblBorders")
    for edge, sz in (("top", 8), ("bottom", 8), ("insideH", 0)):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single" if sz else "nil")
        if sz:
            el.set(qn("w:sz"), str(sz)), el.set(qn("w:space"), "0"), el.set(qn("w:color"), "000000")
        b.append(el)
    for edge in ("left", "right", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "nil")
        b.append(el)
    tblPr.append(b)
    for ri, row in enumerate([header] + rows):
        for ci, val in enumerate(row):
            cell = t.cell(ri, ci)
            cell.text = ""
            para = cell.paragraphs[0]
            para.paragraph_format.space_after = Pt(0)
            para.paragraph_format.space_before = Pt(0)
            para.alignment = 0 if ci == 0 else 1
            for tok in re.split(r"(\*\*.+?\*\*)", val):
                if not tok:
                    continue
                bold = tok.startswith("**")
                run = para.add_run(tok[2:-2] if bold else tok)
                run.font.size = Pt(8)
                run.font.name = "Times New Roman"
                run.bold = bold or ri == 0
            if ri == 0:
                tcPr = cell._tc.get_or_add_tcPr()
                bd = OxmlElement("w:tcBorders")
                bt = OxmlElement("w:bottom")
                bt.set(qn("w:val"), "single"), bt.set(qn("w:sz"), "4"), bt.set(qn("w:color"), "000000")
                bd.append(bt)
                tcPr.append(bd)
    if widths:
        tot = sum(widths)
        scale = 70.0 / tot
        widths = [w * scale for w in widths]
        tblW = tblPr.find(qn("w:tblW"))
        if tblW is None:
            tblW = OxmlElement("w:tblW")
            tblPr.append(tblW)
        tblW.set(qn("w:type"), "dxa"), tblW.set(qn("w:w"), str(int(70 * 56.7)))
        mar = OxmlElement("w:tblCellMar")
        for side in ("left", "right"):
            m = OxmlElement(f"w:{side}")
            m.set(qn("w:w"), "30"), m.set(qn("w:type"), "dxa")
            mar.append(m)
        tblPr.append(mar)
        lay = OxmlElement("w:tblLayout")
        lay.set(qn("w:type"), "fixed")
        tblPr.append(lay)
        grid = tbl.find(qn("w:tblGrid"))
        for gc, w in zip(grid.findall(qn("w:gridCol")), widths):
            gc.set(qn("w:w"), str(int(w * 56.7)))
        for row in t.rows:
            for ci, w in enumerate(widths):
                row.cells[ci].width = Mm(w)
    body.remove(tbl)
    new.append(tbl)
    sp = fill(P_BODY, "", justify=False)
    new.append(sp)


def FIGURE(fname, no, caption, w=71):
    p = copy.deepcopy(P_FIG)
    clear_runs(p)
    wrap = d.add_paragraph()
    wrap.alignment = 1
    wrap.add_run().add_picture(str(FIG / fname), width=Mm(w))
    pe = wrap._p
    body.remove(pe)
    new.append(pe)
    cap = fill(P_FCAP, f"**Fig. {no}.** {caption}", justify=True, plain=True)
    new.append(cap)


def REFS_OUT():
    new.append(fill(P_REFHEAD, "References", default_bold=True, justify=False))
    for i, k in enumerate(ORDER, 1):
        p = fill(P_REF, f"[{i}] " + REFS[k], justify=False)
        ppr = p.find(qn("w:pPr"))
        for npr in ppr.findall(qn("w:numPr")):
            ppr.remove(npr)
        ind = ppr.find(qn("w:ind"))
        if ind is None:
            ind = OxmlElement("w:ind")
            ppr.insert(0, ind)
        ind.set(qn("w:left"), "397"), ind.set(qn("w:hanging"), "397")
        for r in p.findall(qn("w:r")):
            rpr = r.find(qn("w:rPr"))
            for e in rpr.findall(qn("w:sz")):
                e.set(qn("w:val"), "16")
        new.append(p)


# =========================== CONTENT ===========================
TITLE = "Protein Language Model Embeddings Outperform Hand-Crafted Features for DNA-Binding Protein Prediction on a Redundancy-Controlled Benchmark"
ABSTRACT = ("Identifying DNA-binding proteins (DBPs) from sequence is a long-standing bioinformatics task, and most predictors are still trained and tested on the PDB1075 and PDB186 datasets. "
            "This study compares hand-crafted sequence descriptors (amino acid, dipeptide and CTD composition, and physicochemical properties) with frozen embeddings of the ESM-2 protein language model, "
            "using the same classifiers on PDB1075, PDB186 and a recent redundancy-reduced benchmark of 66,737 proteins. "
            "Three findings emerge. First, 78 of the 186 proteins in PDB186 are identical to proteins in PDB1075, almost all of them DBPs; once test proteins with more than 40% identity to the training set are removed, the best MCC drops from 0.607 to 0.218. "
            "Second, on the redundancy-reduced benchmark the best hand-crafted set (AAC+PHYS, 34 features) plateaus at MCC 0.419 and AUC 0.790, and class weighting with threshold tuning raises sensitivity but not AUC. "
            "Third, mean-pooled ESM-2 150M embeddings with a kernel SVM reach MCC 0.583 (95% CI 0.569 to 0.598) and AUC 0.879, a significant improvement under Wilcoxon, McNemar and DeLong tests, "
            "and higher than every tool evaluated on the same split in the original benchmark study (best MCC 0.449). With the 150M model, adding hand-crafted features no longer helps.")
KEYWORDS = "DNA-binding protein, protein language model, ESM-2, data leakage, benchmark"

H("Introduction")
P("DNA-binding proteins regulate transcription, replication, recombination and repair. Transcription factors, polymerases, histones and repair enzymes all belong to this group, so asking whether a protein binds DNA is a useful first filter when annotating newly sequenced genomes. Experimental assays such as ChIP-seq, electrophoretic mobility shift assays or crystallography answer that question reliably but slowly, while sequencing produces millions of uncharacterized proteins every year. Sequence-based predictors are therefore used to prioritize candidates for laboratory validation.")
P("For roughly a decade the field has relied on two datasets: PDB1075, assembled for iDNA-Prot|dis {liu}, and PDB186, introduced as an independent test set {lou}. Reported accuracies on PDB186 have steadily increased, but it is unclear how much of that increase reflects real generalization. Recent work has questioned the quality of these benchmarks {zaitzeff}, and a new benchmark whose test proteins share little sequence identity with the training proteins showed that the best published tool reaches an MCC of only 0.449 {luo}.")
P("Protein language models offer a different kind of representation. ESM-2 {lin} is trained to recover masked residues across millions of UniRef sequences, and its embeddings capture evolutionary and structural information without an alignment or a homology search. What remains less clear is how large the gain is when hand-crafted features and embeddings are compared under the same classifiers, the same splits and the same statistical tests, and whether hand-crafted features still add anything once a language model is used.")
P("This study makes three contributions. It quantifies the overlap between PDB1075 and PDB186 and shows how much it inflates reported performance. It tests whether poor performance on a redundancy-reduced benchmark is caused by class imbalance or by the representation. It compares two sizes of ESM-2 against the best hand-crafted feature set with paired significance tests. Figure 1 summarizes the workflow.")
FIGURE("fig1_pipeline.png", 1, "Study workflow. Sequences from three datasets are cleaned, encoded with hand-crafted descriptors or frozen ESM-2 embeddings, and classified with four learners.")

H("Related Work")
P("Early predictors represented a sequence with features designed by hand and classified it with classical learners. iDNA-Prot|dis combined amino acid distance pairs and a reduced alphabet in a pseudo amino acid composition {liu}, and a hybrid feature selection with random forest and Gaussian naive Bayes was proposed together with PDB186 {lou}. Later methods added evolutionary information such as position-specific scoring matrices (PSSM) and ensemble models; StackDPP is a recent example {ahmed}.")
P("The quality of the evaluation data has been questioned. Redundancy and evaluation problems in commonly used DBP datasets were pointed out, together with improved datasets and evaluation protocols {zaitzeff}. A benchmarking study then built training and test sets without sequence redundancy and re-evaluated recent tools, including Local-DPP, HMMER, BLAST and ScanProsite; we use its split as our main independent test {luo}.")
P("On the representation side, ESM-2 embeddings have been shown to work for predicting nucleic acid binding proteins {wu}. The present study differs in that it compares embeddings with hand-crafted features under identical classifiers and splits, tests significance with paired tests, and examines the role of data leakage and class imbalance.")

H("Methodology")
P("*Datasets.* Three public datasets were used (Table 1). PDB1075 served for model selection with stratified 10-fold cross-validation, and PDB186 as the classic independent test. The benchmark of Luo et al. {luo}, called Benchmark 2024 here, provides a fixed training set and a test set with low identity to it; our cleaned split matches its 80/20 partition exactly. All sequences were cleaned in the same way: non-standard residues were removed, nucleotide entries (seven in PDB1075) and sequences shorter than 30 residues were discarded, and exact duplicates (three in PDB1075) were dropped.")
table(1, "Datasets after preprocessing.", ["Dataset", "Role", "DBP / non-DBP"], [
    ["PDB1075", "Training, 10-fold CV", "515 / 550"],
    ["PDB186", "Independent test", "93 / 93"],
    ["Benchmark 2024 train", "Training", "17,857 / 35,428"],
    ["Benchmark 2024 test", "Independent test", "4,475 / 8,977"]], widths=[28, 24, 19])
P("*Redundancy analysis.* For every PDB186 protein, the maximum identity to any PDB1075 protein was computed. Candidate pairs were pre-selected by 3-mer Jaccard similarity and globally aligned with BLOSUM62 (gap open -10, gap extension -0.5); identity is the number of identical positions divided by the shorter length. Proteins below 40% identity form the non-redundant subset. The result was cross-checked with CD-HIT-2D {fu} at 40% (-c 0.4 -n 2), for PDB186 against PDB1075 and for the Benchmark 2024 test set against its training set.")
P("*Representations.* Four hand-crafted groups were computed: amino acid composition (AAC, 20 features), dipeptide composition (DPC, 400), 14 physicochemical properties from Biopython ProtParam {cock} (PHYS; length, molecular weight, isoelectric point, GRAVY, aromaticity, instability index, net charge at pH 7, secondary-structure fractions and charged-residue fractions), and the composition part of CTD {dubchak} (21). Eight combinations were evaluated. Embeddings were extracted from ESM-2 {lin} with 35M (480 dimensions) and 150M parameters (640 dimensions): final-layer residue vectors were averaged, excluding special and padding tokens, and sequences longer than 1,022 residues (about 7% of Benchmark 2024) were split into windows with a stride of 512. The language models were frozen and not fine-tuned.")
P("*Classifiers and protocols.* Every model was a pipeline with a standard scaler fitted on the training folds only. We used an RBF SVM (C = 1), a random forest with 500 trees, L2 logistic regression and Gaussian naive Bayes {pedregosa}. Because an exact RBF SVM does not scale to 53,285 sequences, a Nystrom approximation {williams} with 2,000 components followed by a linear SVM was used on Benchmark 2024. Class imbalance (about one DBP per two non-DBPs) was handled with balanced class weights and with a decision threshold that maximizes MCC on a 20% validation split of the training data; the model was then refitted on the full training set and evaluated once on the test set. The test set was never used to choose thresholds or hyperparameters.")
P("*Evaluation.* We report accuracy, sensitivity (Sn), specificity (Sp), the Matthews correlation coefficient (MCC) {matthews} and the area under the ROC curve (AUC). MCC is the primary metric because it stays informative under class imbalance {chicco}. Cross-validated comparisons used the Friedman test and paired Wilcoxon tests on fold MCC. On the benchmark, paired predictions were compared with McNemar's test {mcnemar} and AUCs with DeLong's test {delong}; confidence intervals come from 1,000 bootstrap resamples of the test set. The significance level was 0.05.")

H("Results and Discussion")
P("*Compact composition features work best on PDB1075.* Figure 2 shows cross-validated MCC for all feature sets and learners. The 34-dimensional AAC+PHYS set was the best, reaching MCC 0.515 and AUC 0.833 with the SVM. Adding CTD changed almost nothing, and adding the 400 dipeptide features made results worse, most severely for logistic regression (MCC about 0.22). With about a thousand training proteins, the sparse dipeptide vector adds more noise than signal, whereas composition and charge already capture the main signature of DBPs, which are rich in lysine and arginine. The four learners differed significantly (Friedman chi-square 13.56, p = 0.0036); the SVM beat logistic regression (Wilcoxon p = 0.014) and naive Bayes (p = 0.010) but was tied with the random forest (p = 0.85).")
FIGURE("fig3_heatmap.png", 2, "Mean MCC over 10-fold cross-validation on PDB1075 for eight feature sets and four classifiers (SVM, random forest, logistic regression, naive Bayes). The best cell is in bold.")
P("*PDB186 overestimates generalization.* A random forest tuned on PDB1075 reached 78.5% accuracy and MCC 0.607 on PDB186, in line with many published results. The redundancy analysis explains much of it. As Figure 3 shows, 78 of the 186 test proteins (42%) are identical (at least 99.9% identity) to a training protein, and nearly all of them are DBPs. After removing test proteins with 40% or more identity, only 90 proteins remained and only five were DBPs; the best MCC fell to 0.218 (Table 2). CD-HIT-2D agreed: it kept 97 proteins, again with five DBPs, including all 90 of ours.")
FIGURE("fig2_leakage.png", 3, "Maximum sequence identity of each PDB186 protein to the PDB1075 training set. The bar at 100% consists almost entirely of DBPs.")
table(2, "Performance on PDB186 and on its non-redundant subset (AAC+PHYS).", ["Classifier", "Acc.", "MCC", "MCC <40%"], [
    ["Random forest", "0.785", "0.607", "0.218"],
    ["SVM", "0.710", "0.423", "0.023"],
    ["Logistic regression", "0.683", "0.366", "0.130"],
    ["Naive Bayes", "0.629", "0.260", "0.159"]], widths=[28, 13, 13, 17])
P("Because the non-redundant subset has only five DBPs, its MCC values are unstable and should not be over-interpreted. The point is that PDB186 cannot separate memorization from generalization, so Benchmark 2024 is used as the main independent test. For that benchmark, CD-HIT-2D removed only 450 of the 13,452 test proteins at 40% identity, confirming that its split is largely free of this problem.")
P("*Hand-crafted features plateau on the redundancy-reduced benchmark.* On Benchmark 2024 the best hand-crafted model, an SVM on all 455 features, reached MCC 0.398 and AUC 0.774, with sensitivity of only 0.47 and specificity of 0.89. Class imbalance is the natural suspect. Training on the full set through the Nystrom approximation raised AUC slightly to 0.788, and the 34 AAC+PHYS features performed as well as all 455. Balanced weights and a tuned threshold then raised sensitivity from 0.47 to 0.62 and MCC to 0.419, at the cost of specificity (0.80), but AUC stayed at about 0.79 in every configuration. Imbalance handling moves the operating point along the same ROC curve and does not improve class separation; the limit lies in the representation.")
P("*ESM-2 embeddings break the plateau.* Replacing hand-crafted descriptors with ESM-2 embeddings produced the largest change in the study (Table 3, Figure 4). With the 150M model and the same Nystrom SVM, MCC rose from 0.419 to 0.583 and AUC from 0.790 to 0.879 on Benchmark 2024, and the bootstrap intervals do not overlap. The same pattern held in cross-validation on PDB1075 (MCC 0.515 to 0.698, AUC 0.833 to 0.912), and with the 35M model the random forest and logistic regression also reached MCC of about 0.54, so the gain is not specific to the SVM.")
table(3, "Hand-crafted features versus ESM-2 embeddings. Benchmark values use the Nystrom SVM with balanced weights and tuned threshold. 95% bootstrap intervals: AAC+PHYS MCC 0.402-0.434, ESM-2 150M MCC 0.569-0.598, AUC 0.873-0.886.", ["Representation", "CV MCC", "CV AUC", "Bench. MCC", "Bench. AUC"], [
    ["AAC+PHYS", "0.515", "0.833", "0.419", "0.790"],
    ["ESM-2 35M", "0.671", "0.901", "0.548", "0.868"],
    ["35M + AAC+PHYS", "0.673", "0.901", "0.568", "0.869"],
    ["ESM-2 150M", "0.698", "0.912", "**0.583**", "**0.879**"],
    ["150M + AAC+PHYS", "0.693", "0.912", "0.584", "0.880"]], widths=[24, 10, 10, 13, 13])
FIGURE("fig4_roc_pr.png", 4, "ROC (a) and precision-recall (b) curves on the Benchmark 2024 test set (n = 13,452). Dashed lines show random performance.", w=66)
P("The confusion matrices in Figure 5 show where the gain comes from. Compared with AAC+PHYS at its tuned threshold, ESM-2 150M recovers 317 more DBPs and produces 720 fewer false positives, so it improves sensitivity and specificity at once instead of trading one for the other.")
FIGURE("fig5_confusion.png", 5, "Confusion matrices on the Benchmark 2024 test set for AAC+PHYS and ESM-2 150M (rows normalized; DBP = DNA-binding protein).")
P("*Significance and the role of hand-crafted features.* All comparisons between ESM-2 and AAC+PHYS were significant (Table 4). On PDB1075 ESM-2 won in all ten folds (Wilcoxon p = 0.002, the smallest value possible with ten pairs). On Benchmark 2024 the 150M model was right on 1,791 proteins that AAC+PHYS missed and wrong on 754 that AAC+PHYS got right (McNemar p of about 1e-93), and it was also significantly better than the 35M model. With the 35M model, appending AAC+PHYS changed which proteins were predicted correctly (McNemar p of about 1e-21) but not the AUC (DeLong p = 0.06): the extra features helped place the threshold rather than adding discriminative information. With the 150M model, appending AAC+PHYS made no significant difference under any test, which suggests that the larger model already encodes the composition and physicochemical information.")
table(4, "Paired significance tests (two-sided p-values).", ["Comparison", "Wilcoxon (CV)", "McNemar", "DeLong"], [
    ["35M vs AAC+PHYS", "0.002", "8e-33", "5e-126"],
    ["150M vs AAC+PHYS", "0.002", "1e-93", "6e-159"],
    ["150M vs 35M", "-", "3e-25", "2e-10"],
    ["35M, add AAC+PHYS", "0.94", "1e-21", "0.06"],
    ["150M, add AAC+PHYS", "0.74", "0.07", "0.60"]], widths=[27, 15, 14, 14])
P("*Comparison with published tools.* Because our split is identical to that of Luo et al. {luo}, results can be placed next to the tools they evaluated (Figure 6). The best tool, Local-DPP, which relies on PSSM profiles, reached MCC 0.449; BLAST, HMMER, ScanProsite and LSTM-CNN_Fusion reached between 0.372 and 0.426. Our hand-crafted baseline (0.419) lies in the same range, whereas ESM-2 150M reaches 0.583 with no alignment, homology search or PSSM construction. Two caveats apply: the tool values are taken from that study rather than re-run by us, and those tools were used as distributed, not retrained on this training set.")
FIGURE("fig6_tools.png", 6, "MCC on the Benchmark 2024 test set. Grey bars are tools reported in Table 6 of the benchmark study; colored bars are models from this study.")
P("*Discussion.* The most practical lesson concerns evaluation. The difference between PDB186 and Benchmark 2024 results for the same features (MCC 0.607 versus about 0.40) is larger than the difference between any two classifiers, because a model can score well on PDB186 by recognizing sequences it has already seen. Results on PDB186 should be reported next to a redundancy-controlled test or replaced by one. The second lesson is that the representation, not class balance, limits classical predictors: weighting and threshold tuning cannot raise the ceiling of about 0.79 AUC, while frozen ESM-2 embeddings raise it to 0.88 with the same classifiers. A plausible reason is that a masked language model learns residue context, conservation and structural tendencies, whereas composition features describe only global frequencies. The study has limitations. Only two small to medium ESM-2 models were used, both frozen. The PDB186 redundancy analysis used our own alignment filter, although CD-HIT-2D gave consistent results. The comparison with published tools uses reported numbers. PSSM features were not included, so the share of the gap to Local-DPP that would remain against a PSSM model trained under our protocol is unknown.")

H("Conclusion and Future Works")
P("On a redundancy-controlled benchmark, frozen ESM-2 150M embeddings with a kernel SVM predict DNA-binding proteins substantially better than hand-crafted descriptors (MCC 0.583 versus 0.419, AUC 0.879 versus 0.790) and better than the tools previously evaluated on the same split. PDB186 shares 42% of its proteins with PDB1075 and should not be used alone to claim generalization. Class-imbalance handling increases sensitivity but not discrimination, and with a sufficiently large language model, hand-crafted features no longer add information. Future work should test larger and fine-tuned language models, compare them with PSSM-based models trained under the same protocol, and evaluate residue-level interpretation of the predictions.")
P("*Availability.* Code, per-protein predictions, figures and statistical outputs, together with the embeddings, will be made openly available upon acceptance.")
REFS_OUT()

# =========================== ASSEMBLE ===========================
for el in new:
    END.addprevious(el)

# title block
els2 = list(body)


def set_only_text(p_el, text, keep_run=0):
    runs = p_el.findall(qn("w:r"))
    for i, r in enumerate(runs):
        ts = r.findall(qn("w:t"))
        if i == keep_run:
            for t in ts[1:]:
                r.remove(t)
            if ts:
                ts[0].text = text
                ts[0].set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        else:
            p_el.remove(r)


def idx(prefix):
    for el in els2:
        if el.tag == qn("w:p") and text_of(el).strip().startswith(prefix):
            return el
    raise KeyError(prefix)


set_only_text(idx("Article Title"), TITLE)
for pref in ("First Author, Second", "1Department", "2Research Group", "(left it blank", "E-mail:"):
    el = idx(pref)
    for r in el.findall(qn("w:r")):
        el.remove(r)
set_only_text(idx("Abstract should"), ABSTRACT)
kw = idx("Keywords:")
runs = kw.findall(qn("w:r"))
runs[1].find(qn("w:t")).text = KEYWORDS
for r in runs[2:]:
    kw.remove(r)

# headers: remove author placeholders
RUN_TITLE = "Protein Language Model Embeddings for DNA-Binding Protein Prediction"
for sec in d.sections:
    for hdr in (sec.header, sec.first_page_header, sec.even_page_header):
        for t in hdr._element.iter(qn("w:t")):
            tx = t.text or ""
            if tx.startswith("Author et.al."):
                t.text = ""
            elif "left it blank for first submission" in tx and "Author" not in tx:
                t.text = ""
            elif "One Line Short Article Title" in tx:
                t.text = RUN_TITLE + "  "
            elif tx.startswith("First Author, Second Author"):
                t.text = ""

cp = d.core_properties
cp.author = ""
cp.last_modified_by = ""
cp.title = "Protein Language Model Embeddings Outperform Hand-Crafted Features for DNA-Binding Protein Prediction"
cp.comments = ""
d.save(out)
print("saved", out, "refs:", len(ORDER))
