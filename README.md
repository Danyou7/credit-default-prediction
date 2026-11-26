# Credit Default Prediction & Explainability

Proyek ini memprediksi **probabilitas gagal bayar (PD)** pemohon pinjaman dari data publik **[Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk)** (Kaggle, 307 ribu aplikasi, 7 tabel relasional). Tujuannya bukan hanya skor yang tinggi. Model harus **dibandingkan secara adil**, **dikalibrasi** supaya probabilitasnya bisa dipercaya, **dipakai dengan threshold berbasis biaya bisnis**, **dijelaskan** ke nasabah, dan **diaudit fairness-nya**.

> **Hasil akhir pada hold-out (61 ribu pemohon yang tidak pernah disentuh selama pengembangan)**
> XGBoost + kalibrasi Platt: **Gini 0.582** (95% CI 0.569–0.595), AUC 0.791, KS 0.443, Brier 0.065.
> Dengan threshold berbasis biaya, model **menyetujui 87.1%** pemohon, **menurunkan default rate portofolio dari 8.1% ke 5.1%**, dan **memangkas biaya per pemohon 21.7%** dibanding menyetujui semua pemohon.
> **99.8% penolakan** disertai **3 alasan dalam bahasa nasabah**.

**Laporan lengkap:** [02 · perbandingan model, kalibrasi & threshold](notebooks/02_model_comparison_report.ipynb) · [03 · explainability, fairness & hold-out](notebooks/03_explainability_fairness.ipynb) · [01 · EDA](notebooks/01_eda.ipynb)

**Stack:** Python 3.11 · DuckDB (SQL) · scikit-learn · XGBoost / LightGBM / CatBoost · Optuna · MLflow · SHAP · FastAPI · pytest

---

## Jawaban untuk 5 pertanyaan bisnis

| # | Pertanyaan | Jawaban singkat |
|---|---|---|
| 1 | Faktor apa yang paling membedakan nasabah gagal bayar? | **Skor kredit eksternal** (EXT_SOURCE 1–3) adalah faktor terkuat, sekitar 2× faktor berikutnya. Setelah itu menyusul **struktur pinjaman** (rasio cicilan/kredit, kredit/harga barang), **masa kerja**, **pinjaman berjalan**, dan **riwayat keterlambatan**. 8 dari 15 fitur teratas adalah fitur hasil agregasi SQL atau rasio buatan sendiri. |
| 2 | Model mana yang memberi trade-off terbaik? | **XGBoost + Platt.** Gini-nya setara dengan LightGBM (selisih 0.002, di bawah std antar fold), tapi scoring **5× lebih cepat**. Setelah kalibrasi, Brier ketiga model boosting setara. |
| 3 | Di threshold berapa biaya paling kecil? | **Tolak jika PD ≥ 0.169**, sesuai teori (1/6) untuk asumsi FN = 5× FP. Approval rate 87.1%, default rate di antara yang disetujui 5.1%, biaya −21.7%. |
| 4 | Bisakah setiap penolakan dijelaskan? | **Ya.** SHAP dijumlahkan ke dalam 8 *reason codes* berbahasa nasabah. **99.8%** penolakan punya 3 alasan, dan faktor yang tidak layak dijadikan alasan hanya menyumbang 3.8% dari dorongan risiko. |
| 5 | Apakah penolakannya adil? | **Gender lolos** aturan four-fifths (rasio approval 0.94). **Usia 20–29 tidak lolos** (0.78). Penyebab utamanya default rate yang memang lebih tinggi, tapi model juga melebih-lebihkan PD kelompok ini sekitar 1 poin. Detail dan keputusannya ada di [Fairness](#6-fairness). |

---

## 1. Data & feature engineering (SQL)

- **7 tabel relasional**: aplikasi, biro kredit dan riwayat bulanannya, aplikasi sebelumnya, cicilan, POS/cash, dan kartu kredit. Total hingga 27 juta baris dengan relasi one-to-many.
- Setiap tabel diagregasi ke level nasabah dengan **satu file SQL per tabel sumber** ([sql/](sql/)) yang dijalankan lewat **DuckDB**. Hasilnya 78 fitur baru, digabung menjadi feature table dengan 1 baris per pemohon.
- **Pencegahan leakage:** hanya informasi yang tersedia saat aplikasi diajukan. Contohnya, baris biro kredit dengan tanggal update setelah aplikasi dibuang.
- **Data yang hilang diperlakukan sebagai informasi.** Nasabah tanpa data permintaan ke biro kredit (13.5%) default 10.3% vs 7.7%, jadi kolomnya tidak dibuang. Nilai anomali `DAYS_EMPLOYED = 365243` (kode pensiunan) diubah menjadi NaN dan diberi flag tersendiri.
- Kamus semua fitur: [data/README.md](data/README.md). Setiap file SQL punya tes dengan tabel sintetis.

Insight EDA lengkap ada di [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb), bagian 7. Contohnya: pendapatan ternyata pembeda yang lemah (AUC univariat 0.52), sedangkan rasio kredit/pendapatan berhubungan non-linear dengan risiko.

## 2. Protokol perbandingan model

| Aturan | Alasan |
|---|---|
| **Hold-out 20%** (stratified, seed 42) disisihkan di awal dan **dipakai sekali** di akhir. Skripnya menolak dijalankan dua kali. | Angka akhir harus jujur dan tidak ikut dioptimasi. |
| **Stratified 5-fold CV yang sama untuk semua model**, dengan indeks fold disimpan ke file. | Perbandingan berpasangan per fold yang adil. |
| Semua preprocessing ada **di dalam `sklearn.Pipeline`**. | Imputasi dan scaling di-fit per fold, jadi tidak ada leakage. |
| Imbalance ditangani dengan `class_weight="balanced"` / `scale_pos_weight`. | Konsisten untuk semua model. |
| Dilaporkan sebagai **mean ± std antar fold**. Selisih di bawah std dianggap setara. | Supaya tidak memilih model karena kebetulan. |
| **Tidak memakai accuracy.** | Model yang menyetujui semua orang sudah mendapat accuracy 91.9%. |
| Setiap run dicatat di **MLflow**: parameter, metrik per fold, dan plot. | Reproducible. |

**Tahap 1, screening dengan parameter default (Gini, 5-fold):**

| LightGBM | CatBoost | Logistic Regression | XGBoost | Random Forest | Decision Tree |
|---|---|---|---|---|---|
| 0.563 ± 0.006 | 0.551 ± 0.003 | 0.542 ± 0.006 | 0.524 ± 0.005 | 0.478 ± 0.009 | 0.082 ± 0.007 |

**Tahap 2, tuning Optuna untuk 4 model teratas.** Budget sama: 50 trial × 5 fold yang sama, dengan MedianPruner yang memotong 62 dari 200 trial.

| Model | Gini | KS | Kenaikan vs default | Scoring per 1k baris |
|---|---|---|---|---|
| LightGBM | **0.576 ± 0.005** | 0.436 | +0.014 (5/5 fold) | 96 ms |
| **XGBoost** ✔ | **0.574 ± 0.005** | 0.435 | **+0.050** (5/5 fold) | **19 ms** |
| CatBoost | 0.571 ± 0.004 | 0.432 | +0.020 (5/5 fold) | 36 ms |
| Logistic Regression | 0.543 ± 0.006 | 0.411 | +0.001 | 32 ms |

- XGBoost naik dari peringkat 4 ke peringkat 2 setelah tuning. **Ranking dengan parameter default bisa menyesatkan.**
- **LightGBM dan XGBoost setara** (selisih 0.002 < std 0.005), dan XGBoost dipilih sebagai tie-breaker karena paling cepat untuk scoring. CatBoost sedikit di bawah LightGBM (0.005, tepat di batas std).

## 3. Kalibrasi

`class_weight` membuat model memeringkat dengan baik, tetapi **probabilitasnya membengkak**: PD rata-rata 0.37 vs default rate 0.08. **Kalibrasi Platt dengan cross-fitting** (calibrator untuk fold *k* di-fit hanya dari fold lain) menurunkan **Brier dari 0.169 ke 0.066** tanpa mengubah Gini. Isotonic memberi Brier yang sama tetapi sedikit menurunkan Gini, jadi Platt yang dipakai.

![Calibration](reports/figures/calibration/xgboost.png)

## 4. Threshold berbasis biaya

> **Asumsi biaya:** menyetujui nasabah yang kemudian gagal bayar (FN) **5× lebih mahal** daripada menolak nasabah yang sebenarnya lancar (FP). Angka ini asumsi, bukan data bank, sehingga diuji juga pada rasio 3:1 dan 10:1. Nilainya diatur di [configs/config.yaml](configs/config.yaml).

Karena PD sudah terkalibrasi, threshold optimal = FP / (FP + FN). Threshold dari data (**0.169**) hampir sama dengan teori (0.167), dan ini mengonfirmasi bahwa kalibrasinya berhasil.

| Rasio FN:FP | Threshold | Approval rate | Default rate di antara yang disetujui | Penghematan biaya |
|---|---|---|---|---|
| 3:1 | 0.261 | 94.6% | 6.5% | −10% |
| **5:1** | **0.169** | **87.5%** | **5.3%** | **−20%** |
| 10:1 | 0.088 | 70.7% | 3.6% | −39% |

*(dev set, out-of-fold)*

![Cost curves](reports/figures/threshold/cost_curves.png)

## 5. Explainability

**SHAP global.** Nilai SHAP diskalakan dengan koefisien Platt sehingga **jumlahnya persis sama dengan log-odds PD terkalibrasi**. Ini dicek otomatis dengan assert di kode.

![SHAP beeswarm](reports/figures/shap/global_beeswarm.png)

**Reason codes berbahasa nasabah.** 196 fitur dikelompokkan menjadi 8 alasan ([configs/reason_codes.yaml](configs/reason_codes.yaml)), dan SHAP dijumlahkan per kelompok. Fitur yang saling berkorelasi jadi satu alasan, dan hanya alasan yang *menaikkan* risiko yang ditampilkan. Faktor seperti pendidikan atau gagal bayar di lingkaran sosial tetap dihitung, tapi tidak pernah dijadikan alasan penolakan. Contoh untuk satu pemohon yang ditolak (PD 0.245):

1. *Masa kerja di pekerjaan Anda saat ini masih singkat atau sumber penghasilan kurang stabil.*
2. *Anda cukup sering mengajukan kredit belakangan ini, atau sebagian pengajuan sebelumnya ditolak.*
3. *Ada riwayat keterlambatan atau tunggakan pembayaran pada pinjaman sebelumnya.*

**Validasi silang dengan Logistic Regression (model mirip scorecard).** Kontribusi LR dihitung dengan rumus SHAP untuk model linear, lalu dibandingkan dengan SHAP XGBoost:
- Kedua model sepakat soal **dua alasan teratas**: skor eksternal dan beban utang.
- Kedua model sepakat **100% soal arah pengaruh** 24 fitur penting.
- Keunggulan Gini XGBoost (+0.032) datang dari **efek non-linear struktur pinjaman**. Contohnya rasio cicilan/kredit, di peringkat #4 untuk XGBoost tapi #114 untuk LR.

## 6. Fairness

**Keputusan fitur sensitif:** `CODE_GENDER` dan usia (`DAYS_BIRTH`) **tidak pernah dipakai sebagai input model**, tetapi disimpan untuk audit. Audit memakai prediksi out-of-fold pada threshold final, dan dikonfirmasi ulang di hold-out.

| Kelompok | Default aktual | PD rata-rata | Approval rate | Rasio approval | Nasabah lancar yang ditolak |
|---|---|---|---|---|---|
| Perempuan | 7.0% | 7.4% | 89.4% | 1.00 | 8.4% |
| Laki-laki | 10.1% | 9.3% | 83.9% | **0.94 ✅** | 12.7% |
| Usia 20–29 | 11.5% | **12.5%** | 74.7% | **0.78 ❌** | **21.0%** |
| Usia 40–49 | 7.7% | 7.4% | 89.8% | 0.93 ✅ | 7.8% |
| Usia 60–69 | 4.9% | 4.8% | 96.3% | 1.00 | 2.9% |

*(dev set, OOF; tabel lengkap di [reports/fairness_results.csv](reports/fairness_results.csv) dan [reports/holdout_fairness.csv](reports/holdout_fairness.csv))*

- **Gender:** lolos. Model justru sedikit *meremehkan* risiko laki-laki.
- **Usia 20–29:** tidak lolos four-fifths. Sebagian besar celahnya mencerminkan risiko nyata (default 11.5% vs 4.9% pada usia 60+), tetapi model juga **melebih-lebihkan PD kelompok ini sekitar 1 poin**, sehingga nasabah muda yang lancar ~7× lebih sering ditolak.
- **Fitur proxy:** model pembanding tanpa 4 fitur yang paling berkorelasi dengan usia dan gender kehilangan **Gini 0.010** (turun di 5/5 fold) dan biayanya naik 0.9%. Namun rasio approval usia 20–29 hanya bergeser **0.776 → 0.780**. Sinyal usia tersebar di banyak fitur, jadi *fairness through unawareness* tidak efektif di sini. **Keputusan:** proxy tetap dipakai, dan keterbatasan ini dilaporkan secara terbuka.
- Ada trade-off yang tidak bisa dihindari: jika default rate antar kelompok memang berbeda, kalibrasi per kelompok, approval rate yang setara, dan FPR yang setara **tidak bisa dicapai bersamaan**. Memilih prioritasnya adalah keputusan bisnis dan regulasi.

## 7. Evaluasi hold-out (sekali, di akhir)

| Metrik | CV (dev) | **Hold-out** | 95% CI hold-out |
|---|---|---|---|
| Gini | 0.574 | **0.582** | 0.569 – 0.595 |
| KS | 0.433 | **0.443** | 0.431 – 0.457 |
| PR-AUC | 0.279 | **0.293** | 0.280 – 0.306 |
| Brier | 0.0660 | **0.0654** | 0.0639 – 0.0670 |
| PD rata-rata / default aktual | 8.07% / 8.07% | **8.19% / 8.07%** | |
| Approval rate | 87.5% | **87.1%** | |
| Default rate di antara yang disetujui | 5.28% | **5.13%** | |
| Biaya per pemohon vs menyetujui semua | −20.4% | **−21.7%** | |

Angka CV berada di dalam interval kepercayaan hold-out, jadi **tidak ada tanda overfitting** dari 200 trial tuning. Kalibrasi dan threshold juga tetap valid di data baru.

## Bonus: API scoring (FastAPI)

`POST /score` menerima vektor fitur satu pemohon dan mengembalikan **PD terkalibrasi, keputusan, dan 3 alasan berbahasa nasabah** (~70 ms per permintaan). API sudah dites dan berjalan secara lokal. [Dockerfile](Dockerfile) sudah ditulis, tetapi **image-nya belum diuji di container**.

```json
{"probability_of_default": 0.2817, "decision": "reject", "threshold": 0.1687,
 "reasons": [
   {"code": "EXTERNAL_SCORE", "text": "Skor kredit Anda dari lembaga informasi kredit eksternal masih rendah.", "log_odds": 1.165},
   {"code": "DEBT_BURDEN", "text": "Total cicilan dan utang aktif Anda tergolong tinggi dibanding pendapatan.", "log_odds": 0.714},
   ...]}
```

- Model, SHAP explainer, dan reason codes dimuat sekali saat startup. Kode scoring ada di modul ringan [src/credit/scoring.py](src/credit/scoring.py), jadi image tidak membawa MLflow, LightGBM, CatBoost, atau DuckDB.
- **Validasi input:** nama fitur yang tidak dikenal (termasuk `CODE_GENDER`, karena bukan input model) dan tipe nilai yang salah ditolak dengan HTTP 422. Fitur yang tidak dikirim diperlakukan sebagai missing, sama seperti saat training.
- Tes memastikan **PD dari API sama persis dengan pipeline offline**. Versi scikit-learn dan XGBoost di [api/requirements.txt](api/requirements.txt) dikunci ke versi saat model dilatih.
- Batasan: input API adalah vektor fitur hasil pipeline SQL. Di sistem produksi dibutuhkan layanan yang menghitung fitur dari 7 tabel saat pengajuan masuk.

```bash
python -m credit.explain     # membuat data/interim/final_model.joblib
make api                     # lokal: http://127.0.0.1:8000/docs
make docker                  # docker build + run di port 8000 (belum diuji)
```

## Keterbatasan

- Asumsi biaya FN = 5× FP adalah asumsi. Sensitivitasnya ditunjukkan, tetapi angka sebenarnya bergantung pada margin dan *loss given default* bank.
- Kelompok usia 20–29 tidak lolos aturan four-fifths. Mitigasi yang memakai usia secara eksplisit (kalibrasi atau threshold per kelompok) belum diterapkan karena sensitif secara regulasi.
- Teks reason codes bersifat searah dan menyederhanakan kontribusi kelompok fitur.
- Data berasal dari satu lender pada satu periode, jadi tidak ada validasi out-of-time.

## Cara menjalankan

Butuh **Python 3.11+**. Clone repo ini, lalu dari folder utamanya:

```bash
pip install -r requirements.txt && pip install -e .
# unduh data Kaggle ke data/raw/ (lihat data/README.md); data tidak disertakan di repo
make data       # split hold-out + 5 fold
make features   # SQL (DuckDB) -> data/processed/features.parquet
make train      # screening 6 model, MLflow
make tune       # Optuna 50 trial x 4 model (~14 jam di laptop, bisa dilanjutkan)
make evaluate   # kalibrasi + threshold berbasis biaya
python -m credit.explain        # model final, SHAP, reason codes
python -m credit.compare_lr     # SHAP vs logistic regression
python -m credit.fairness       # audit fairness (--proxy: model tanpa proxy)
python -m credit.holdout        # evaluasi hold-out, hanya sekali
pytest                          # 43 tes
mlflow ui --backend-store-uri mlruns
```

## Struktur repo

```
configs/          config.yaml (path, seed, biaya, keputusan), reason_codes.yaml
sql/              1 file SQL per tabel sumber
src/credit/       data, features, models, tuning, calibrate, threshold, scoring, explain,
                  compare_lr, fairness, holdout
api/              FastAPI scoring service (+ Dockerfile di root)
tests/            pytest untuk fitur SQL, split, metrik, kalibrasi, threshold, reason codes
notebooks/        01_eda, 02_model_comparison_report, 03_explainability_fairness (laporan)
reports/          tabel hasil (csv) + figures/
```

## Tentang penulis

**Danu Tirta** · Mahasiswa Sistem Informasi, Universitas Gunadarma. Proyek portofolio untuk posisi magang Data Scientist di perbankan dan fintech.

- LinkedIn: [linkedin.com/in/danu-tirta](https://www.linkedin.com/in/danu-tirta/)
- Email: [danutirta410@gmail.com](mailto:danutirta410@gmail.com)

Dataset: *Home Credit Default Risk* (Home Credit Group, via Kaggle), dipakai sesuai aturan kompetisi dan tidak didistribusikan ulang di repo ini.
