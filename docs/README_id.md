# Prediksi DNA-Binding Protein (DBP) dari Sekuens: Fitur Buatan Tangan vs Model Bahasa Protein

Catatan riset dalam Bahasa Indonesia. Hasil lengkap Eksperimen 1-5b ada di [README utama](../README.md).

Pipeline riset: FASTA -> preprocessing -> fitur (AAC, DPC, TPC, fisikokimia, CTD, embedding ESM-2)
-> SVM / Random Forest / Naive Bayes / Logistic Regression -> evaluasi + uji statistik.

Embedding ESM-2 (35M dan 150M) yang sudah dihitung tersedia di
[Google Drive](https://drive.google.com/drive/folders/1VBa1Ig7nYsD0TEMyL9dMDULbHbNV8ygZ).

## Struktur
```
data/raw/PDB1075.fasta              latih (525 DBP, 550 non-DBP), header >ID|1 (DBP) atau |2
data/raw/PDB186.fasta               uji independen (93 / 93)
data/raw/benchmark2024/Train.fasta  53.285 sekuens (17.857 DBP), header >seq_N_label_1/0
data/raw/benchmark2024/Test.fasta   13.452 sekuens (4.475 DBP)
data/processed/                     cache fitur (.pkl) dibuat otomatis
src/data_loader.py   parsing + pembersihan
src/features.py      AAC, DPC, TPC, PHYS (Biopython), CTD
src/redundancy.py    identitas uji vs latih (pengganti CD-HIT-2D)
src/models.py        4 model + grid hyperparameter
src/evaluation.py    Acc, Prec, Sn, Sp, F1, MCC, AUC
src/run_experiments.py  Eksperimen 1-4
results/             CSV hasil, ROC, uji statistik
```

## Menjalankan
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/run_experiments.py --exp cv           # Eksp.1 ~2-3 menit
python src/run_experiments.py --exp independent  # Eksp.2 ~3-5 menit
python src/run_experiments.py --exp bench2024    # Eksp.3 ~10-20 menit
```

## Sumber data
- PDB1075 / PDB186: https://github.com/784221489/DBP-PSSM (folder "original data")
  Paper asli: Liu dkk. 2014 (iDNA-Prot|dis, PDB1075); Lou dkk. 2014 (PDB186).
- Benchmark 2024: https://github.com/Rafeed-bot/DNA_BP_Benchmarking (Dataset/)
  Paper: Briefings in Bioinformatics 2024, 26(1):bbae634.
- Opsional: https://github.com/AZaitzeff/tools_for_dna_binding_proteins (Zaitzeff dkk. 2021)

## Catatan penting
78 dari 186 sekuens PDB186 identik (>=99,9%) dengan sekuens di PDB1075, sehingga akurasi
di PDB186 terlalu optimistis. Laporkan juga hasil di Benchmark 2024.
CD-HIT (lebih baku daripada src/redundancy.py): `cd-hit-2d -i train.fasta -i2 test.fasta -o test_nr.fasta -c 0.4 -n 2`
