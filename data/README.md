# Data

## Sumber & cara mengunduh

Dataset: **Home Credit Default Risk** (kompetisi Kaggle 2018), bukan *Credit Risk Model Stability* (2024).

1. Login ke Kaggle, buka halaman kompetisi `home-credit-default-risk`, tab **Rules** → *I Understand and Accept*.
2. Tab **Data** → *Download All*, atau lewat CLI:
   ```
   kaggle competitions download -c home-credit-default-risk -p data/raw
   ```
3. Ekstrak semua CSV **langsung** ke `data/raw/` (tanpa subfolder).

`data/raw/` bersifat read-only dan tidak di-commit. `application_test.csv` tidak dipakai karena tidak berlabel.

## Struktur folder

| Folder | Isi | Dibuat oleh |
|---|---|---|
| `raw/` | CSV asli dari Kaggle | unduh manual |
| `interim/` | indeks split hold-out & fold CV | `make data` |
| `processed/features.parquet` | feature table final, 1 baris per pemohon | `make features` |

## Relasi antartabel

```
application_train (SK_ID_CURR)  ← TARGET, 1 baris per pemohon
├── bureau (SK_ID_BUREAU)              kredit di lembaga lain
│   └── bureau_balance                 riwayat bulanan kredit biro
└── previous_application (SK_ID_PREV)  aplikasi lama di Home Credit
    ├── POS_CASH_balance               riwayat bulanan pinjaman POS/cash
    ├── installments_payments          pembayaran per angsuran
    └── credit_card_balance            riwayat bulanan kartu kredit
```

Semua tabel anak bersifat one-to-many, jadi diagregasi ke `SK_ID_CURR` dulu (satu file SQL per tabel sumber di `sql/`), lalu di-`LEFT JOIN` ke aplikasi oleh `src/credit/features.py`. Tiga tabel bulanan diagregasi langsung lewat `SK_ID_CURR`, karena 3–28% `SK_ID_PREV`-nya tidak ada di `previous_application`.

## Aturan pembersihan & leakage

| Aturan | Di mana |
|---|---|
| `DAYS_EMPLOYED = 365243` → NULL + flag `DAYS_EMPLOYED_ANOM` (99,96% pensiunan) | `application_features.sql` |
| `CODE_GENDER = 'XNA'` → NULL | `application_features.sql` |
| Kode 365243 di 5 kolom `DAYS_*` → NULL | `previous_app_features.sql` |
| Kredit biro dengan `DAYS_CREDIT_UPDATE > 0` dibuang (diperbarui setelah aplikasi = leakage) | `bureau_features.sql`, `bureau_balance_features.sql` |
| Aplikasi duplikat `FLAG_LAST_APPL_PER_CONTRACT = 'N'` dibuang | `previous_app_features.sql` |
| Nilai negatif yang mustahil di-clip ke 0 dengan `CASE`, **bukan** `GREATEST` (di DuckDB `GREATEST` mengubah NULL menjadi 0) | beberapa file |
| Semua kolom waktu di tabel anak sudah dicek ≤ 0 (sebelum tanggal aplikasi) | dicek saat menulis tiap file |

## Arti NULL

- Pemohon yang **tidak punya baris** di suatu tabel sumber mendapat NULL untuk semua fitur dari tabel itu, kecuali kolom yang namanya mengandung `_COUNT` (menjadi 0).
  Porsi tanpa riwayat: `BUREAU_` 14,3% · `BB_` 70,0% · `PREV_` 5,4% · `INST_` 5,2% · `POS_` 5,9% · `CC_` 71,7%.
- NULL di dalam fitur yang punya riwayat artinya "tidak berlaku", misalnya `INST_DAYS_LATE_MEAN_WHEN_LATE` NULL = tidak pernah telat.

## Fitur sensitif

`CODE_GENDER` dan `DAYS_BIRTH` **ada di feature table tetapi tidak menjadi input model**. Keduanya hanya dipakai untuk analisis fairness. Proxy terkuatnya (`proxy_cols` di `configs/config.yaml`) tetap dipakai di model utama dan baru dibuang di model pembanding Minggu 5.

## Kamus fitur

Kolom asli `application_train` (±120 kolom) tidak dijelaskan ulang di sini. Definisinya ada di `raw/HomeCredit_columns_description.csv`. Semua `DAYS_*` adalah jumlah hari relatif terhadap tanggal aplikasi (negatif = di masa lalu). "Rasio dari jumlah" = `SUM(a) / SUM(b)`.

### Aplikasi — `application_features.sql` (sumber: `application_train`)

| Fitur | Definisi |
|---|---|
| `DAYS_EMPLOYED_ANOM` | 1 jika `DAYS_EMPLOYED` aslinya 365243 (kode "tidak bekerja") |
| `CREDIT_INCOME_RATIO` | `AMT_CREDIT / AMT_INCOME_TOTAL` |
| `ANNUITY_INCOME_RATIO` | `AMT_ANNUITY / AMT_INCOME_TOTAL` (beban cicilan tahunan) |
| `ANNUITY_CREDIT_RATIO` | `AMT_ANNUITY / AMT_CREDIT` (≈ 1 / tenor dalam tahun) |
| `CREDIT_GOODS_RATIO` | `AMT_CREDIT / AMT_GOODS_PRICE` (> 1 = meminjam di atas harga barang) |
| `INCOME_PER_FAMILY_MEMBER` | `AMT_INCOME_TOTAL / CNT_FAM_MEMBERS` |
| `BUREAU_ACTIVE_DEBT_TO_INCOME` | `BUREAU_ACTIVE_DEBT_SUM / AMT_INCOME_TOTAL` (dibuat saat merge) |

### Biro kredit — `bureau_features.sql` (sumber: `bureau`)

| Fitur | Definisi |
|---|---|
| `BUREAU_LOAN_COUNT` | jumlah kredit di biro |
| `BUREAU_ACTIVE_COUNT` | jumlah kredit berstatus `Active` |
| `BUREAU_ACTIVE_SHARE` | porsi kredit yang aktif |
| `BUREAU_BAD_STATUS_COUNT` | jumlah kredit berstatus `Sold` atau `Bad debt` |
| `BUREAU_CREDIT_TYPE_NUNIQUE` | jumlah jenis kredit yang berbeda |
| `BUREAU_DAYS_CREDIT_MIN` | hari sejak kredit tertua diajukan (panjang riwayat kredit) |
| `BUREAU_DAYS_CREDIT_MAX` | hari sejak kredit terbaru diajukan |
| `BUREAU_ACTIVE_ENDDATE_MAX` | tanggal rencana lunas terjauh di antara kredit aktif |
| `BUREAU_CREDIT_SUM` | total plafon semua kredit |
| `BUREAU_ACTIVE_DEBT_SUM` | total sisa utang kredit aktif |
| `BUREAU_ACTIVE_DEBT_RATIO` | sisa utang / plafon kredit aktif (rasio dari jumlah) |
| `BUREAU_OVERDUE_DAYS_MAX` | hari tunggakan terbesar saat ini |
| `BUREAU_OVERDUE_COUNT` | jumlah kredit yang sedang menunggak |
| `BUREAU_OVERDUE_AMT_SUM` | total nominal yang sedang menunggak |
| `BUREAU_MAX_OVERDUE_EVER` | nominal tunggakan terbesar yang pernah terjadi |
| `BUREAU_PROLONG_SUM` | total berapa kali kredit diperpanjang |

### Riwayat bulanan biro — `bureau_balance_features.sql` (sumber: `bureau_balance`, `bureau` untuk memetakan ke nasabah)

"Bulan pembayaran" = bulan dengan `STATUS` `0`–`5` (bukan `C` = lunas, `X` = tidak diketahui). DPD = *days past due*.

| Fitur | Definisi |
|---|---|
| `BB_LOAN_COUNT` | jumlah kredit biro yang punya riwayat bulanan |
| `BB_PAYMENT_MONTHS_SUM` | total bulan pembayaran |
| `BB_DPD_MONTHS_SUM` | total bulan dengan tunggakan (`STATUS` `1`–`5`) |
| `BB_DPD_SHARE` | bulan menunggak / bulan pembayaran |
| `BB_DPD_MONTHS_12M_SUM` | bulan menunggak dalam 12 bulan terakhir |
| `BB_MAX_DPD_LEVEL` | tingkat tunggakan terburuk (0 = tidak pernah, 5 = 120+ hari) |
| `BB_LOANS_EVER_DPD` | jumlah kredit yang pernah menunggak |

### Aplikasi sebelumnya — `previous_app_features.sql` (sumber: `previous_application`)

| Fitur | Definisi |
|---|---|
| `PREV_APP_COUNT` | jumlah aplikasi sebelumnya |
| `PREV_APPROVED_COUNT` | jumlah yang disetujui |
| `PREV_REFUSED_COUNT` | jumlah yang ditolak |
| `PREV_REFUSED_SHARE` | porsi aplikasi yang ditolak |
| `PREV_APP_COUNT_1Y` | jumlah aplikasi dalam 365 hari terakhir (*credit hunger*) |
| `PREV_DAYS_DECISION_MAX` | hari sejak keputusan aplikasi terakhir |
| `PREV_REFUSED_DAYS_MAX` | hari sejak penolakan terakhir |
| `PREV_LAST_DUE_PLANNED_MAX` | tanggal rencana lunas terjauh pinjaman yang disetujui (> 0 = masih berjalan) |
| `PREV_APPROVED_CREDIT_MEAN` | rata-rata nominal kredit yang disetujui |
| `PREV_APPROVED_ANNUITY_MEAN` | rata-rata cicilan pinjaman yang disetujui |
| `PREV_APPROVED_TERM_MEAN` | rata-rata tenor (jumlah angsuran) pinjaman yang disetujui |
| `PREV_APPROVED_CREDIT_TO_ASKED` | kredit diberikan / kredit diminta (rasio dari jumlah, yang disetujui saja) |
| `PREV_DOWN_PAYMENT_RATE_MEAN` | rata-rata porsi uang muka |
| `PREV_INSURED_SHARE` | porsi pinjaman disetujui yang diasuransikan |
| `PREV_HIGH_YIELD_SHARE` | porsi pinjaman disetujui dengan kelompok bunga `high` |

### Pembayaran angsuran — `installments_features.sql` (sumber: `installments_payments`)

Pembayaran sebagian dijumlahkan dulu per angsuran (`SK_ID_PREV`, `NUM_INSTALMENT_VERSION`, `NUM_INSTALMENT_NUMBER`). Hari telat = hari pelunasan terakhir − hari jatuh tempo.

| Fitur | Definisi |
|---|---|
| `INST_COUNT` | jumlah angsuran |
| `INST_LATE_SHARE` | porsi angsuran yang dilunasi setelah jatuh tempo |
| `INST_LATE_30D_COUNT` | jumlah angsuran telat > 30 hari |
| `INST_DAYS_LATE_MAX` | keterlambatan terbesar (hari; negatif = selalu bayar lebih awal) |
| `INST_DAYS_LATE_MEAN_WHEN_LATE` | rata-rata hari telat, hanya angsuran yang telat |
| `INST_LATE_SHARE_1Y` | porsi telat untuk angsuran yang jatuh tempo dalam 365 hari terakhir |
| `INST_UNDERPAID_SHARE` | porsi angsuran yang dibayar kurang dari tagihan (termasuk tidak dibayar) |
| `INST_UNPAID_COUNT` | jumlah angsuran yang sama sekali tidak dibayar |
| `INST_PAID_TO_DUE_RATIO` | total dibayar / total tagihan (rasio dari jumlah) |
| `INST_LAST_DUE_DAY` | hari jatuh tempo angsuran terakhir |

### Pinjaman POS/cash — `pos_cash_features.sql` (sumber: `POS_CASH_balance`)

`SK_DPD_DEF` = hari tunggakan dengan toleransi untuk utang yang sangat kecil.

| Fitur | Definisi |
|---|---|
| `POS_LOAN_COUNT` | jumlah pinjaman POS/cash |
| `POS_MONTHS_SUM` | total bulan riwayat |
| `POS_DPD_DEF_MONTHS_SHARE` | porsi bulan dengan `SK_DPD_DEF > 0` |
| `POS_DPD_DEF_MONTHS_12M_SUM` | bulan dengan `SK_DPD_DEF > 0` dalam 12 bulan terakhir |
| `POS_DPD_MAX` | `SK_DPD` terbesar |
| `POS_DPD_DEF_MAX` | `SK_DPD_DEF` terbesar |
| `POS_LOANS_EVER_DPD_DEF` | jumlah pinjaman yang pernah `SK_DPD_DEF > 0` |
| `POS_ACTIVE_LOAN_COUNT` | jumlah pinjaman berstatus `Active` di bulan terakhirnya |
| `POS_COMPLETED_SHARE` | porsi pinjaman berstatus `Completed` di bulan terakhirnya |
| `POS_ACTIVE_REMAINING_INST_SUM` | total sisa angsuran pinjaman yang masih aktif |

### Kartu kredit — `credit_card_features.sql` (sumber: `credit_card_balance`)

Utilisasi = saldo / limit per bulan (NULL jika limit 0, saldo negatif → 0).

| Fitur | Definisi |
|---|---|
| `CC_CARD_COUNT` | jumlah kartu |
| `CC_MONTHS_COUNT` | jumlah bulan riwayat |
| `CC_UTIL_MEAN` | rata-rata utilisasi bulanan |
| `CC_UTIL_MAX` | utilisasi tertinggi (> 1 = melewati limit) |
| `CC_UTIL_MEAN_6M` | rata-rata utilisasi 6 bulan terakhir |
| `CC_BALANCE_MEAN` | rata-rata saldo bulanan |
| `CC_LIMIT_MAX` | limit tertinggi |
| `CC_BELOW_MIN_PAY_SHARE` | porsi bulan dengan pembayaran di bawah minimum (hanya bulan yang ada tagihan minimum) |
| `CC_ATM_DRAWING_SHARE` | tarik tunai ATM / total pemakaian (rasio dari jumlah) |
| `CC_DRAWINGS_CNT_MEAN` | rata-rata jumlah transaksi per bulan |
| `CC_DPD_DEF_MONTHS_SHARE` | porsi bulan dengan `SK_DPD_DEF > 0` |
| `CC_DPD_DEF_MONTHS_12M` | bulan dengan `SK_DPD_DEF > 0` dalam 12 bulan terakhir |
| `CC_DPD_DEF_MAX` | `SK_DPD_DEF` terbesar |
