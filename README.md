# Sistem Monitoring Tanda Vital Terintegrasi

Source code penelitian skripsi Muhammad Farkhan Fadillah, Program Studi Teknik Komputer, Fakultas Ilmu Komputer, Universitas Brawijaya (2026).

Sistem pemantauan Heart Rate (HR), Respiratory Rate (RR), dan Blood Pressure (BP) dari sinyal ECG menggunakan Python, multiprocessing, sinkronisasi timestamp terpusat, MongoDB, dan dashboard web lokal.

## 1. Pengambilan source code

Repositori: https://github.com/ApricotSch/SISTEM-MONITORING-TANDA-VITAL

Disarankan menggunakan GitHub agar struktur direktori tetap utuh. Pilih salah satu cara berikut.

**GitHub CLI** (memerlukan instalasi `gh` dan autentikasi apabila diperlukan):

```bash
gh repo clone ApricotSch/SISTEM-MONITORING-TANDA-VITAL
```

**Git biasa** (memerlukan instalasi Git):

```bash
git clone https://github.com/ApricotSch/SISTEM-MONITORING-TANDA-VITAL.git
```

Masuk ke direktori hasil clone:

```bash
cd SISTEM-MONITORING-TANDA-VITAL
```

Alternatifnya, unduh seluruh folder source code dari Google Drive atau gunakan Download ZIP pada GitHub, kemudian ekstrak. Jangan menggabungkan seluruh file ke satu folder. Jalankan perintah dari direktori kerja yang berisi `dashboard_v9.py` dan `sinkronisasi_v8.py`. Jika repositori bersifat privat, mintalah akses kepada pemiliknya.

## 2. Struktur direktori

Berikut struktur minimum yang diharapkan berdasarkan jalur impor dan pemuatan file pada program. Pertahankan struktur lengkap repositori, termasuk file lain yang tidak tercantum di bawah ini.

```text
SISTEM-MONITORING-TANDA-VITAL/
├── dashboard_v9.py
├── sinkronisasi_v8.py
├── core/
│   ├── hr_pipeline.py
│   ├── rr_pipeline.py
│   ├── bp_pipeline.py
│   ├── sumber_shimmer_v2.py
│   ├── sumber_dataset.py
│   ├── sumber_dummy.py
│   └── part_1.mat             # dataset REPLAY, jika tersedia
├── algo/
│   └── pan_tompkins_plus_plus_v2.py
├── model/
│   ├── gpr_sbp_revisi2.pkl
│   ├── gpr_dbp_revisi2.pkl
│   └── features_order2.json
├── assets/
│   └── style.css
├── requirements.txt
└── README.md
```

File model dan urutan fitur harus tersedia agar estimasi BP dapat dijalankan. Jangan mengganti model atau urutan fitur tanpa memeriksa kompatibilitasnya.

## 3. Persiapan lingkungan

- Windows 10/11 (panduan perintah berikut menggunakan Windows).
- Python 3.11 disarankan sebagai titik awal; gunakan versi Python lingkungan penelitian asli apabila diketahui.
- MongoDB Community Server yang mendukung time-series collections (MongoDB 5.0 atau lebih baru; gunakan rilis yang masih didukung).
- Browser web.
- Shimmer3 ECG dan koneksi Bluetooth untuk akuisisi langsung. Perangkat tidak diperlukan untuk pengujian DUMMY atau REPLAY.

Unduhan: [Python](https://www.python.org/downloads/), [Git](https://git-scm.com/downloads), [GitHub CLI](https://cli.github.com/), [MongoDB Community Server](https://www.mongodb.com/try/download/community).

### Instalasi dependensi Python

Buka terminal pada direktori kerja. Buat virtual environment:

```powershell
python -m venv .venv
```

Aktifkan melalui PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Atau melalui Command Prompt:

```bat
.venv\Scripts\activate.bat
```

Instal dependensi:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

Jika aktivasi PowerShell diblokir, gunakan Command Prompt atau jalankan interpreter virtual environment secara langsung (`.venv\Scripts\python.exe`).

Catatan: `requirements.txt` memuat dependensi berdasarkan kode yang tersedia, bukan hasil ekspor versi lingkungan asli. Model GPR yang disimpan menggunakan joblib dapat memerlukan versi scikit-learn, NumPy, SciPy, dan joblib yang sama dengan lingkungan pembuat model. Jika muncul peringatan atau kegagalan pemuatan model, gunakan versi asli tersebut. Periksa juga dependensi tambahan modul `algo` apabila diperlukan.

## 4. Konfigurasi MongoDB

Instal MongoDB Community Server, lalu pastikan layanan MongoDB berjalan. Pada Windows, layanan dapat diperiksa melalui aplikasi Services (`services.msc`). Jika dipasang sebagai layanan bernama MongoDB, jalankan layanan tersebut melalui Services atau terminal administrator:

```bat
net start MongoDB
```

MongoDB Compass bersifat opsional dan tidak menggantikan MongoDB Server.

Konfigurasi bawaan program:

| Parameter | Nilai |
|---|---|
| Host | localhost |
| Port | 27017 |
| Database | monitoring_tanda_vital |
| Koleksi tanda vital | tanda_vital_ts |
| Koleksi ECG mentah | ecg_raw_ts |
| Koleksi metrik sesi | session_metrics |

Program menyiapkan koleksi yang diperlukan saat penyimpanan berjalan. Jika konfigurasi diubah, sesuaikan `DB_CONFIG` pada dashboard dan pipeline secara konsisten. Pertahankan database pada komputer lokal; jangan membuka akses publik tanpa konfigurasi keamanan yang sesuai.

Periksa koneksi:

```bash
python -c "from pymongo import MongoClient; print(MongoClient('localhost',27017,serverSelectionTimeoutMS=3000).admin.command('ping'))"
```

Jika berhasil, hasil memuat `ok: 1.0`.

## 5. Menjalankan sistem

Dari direktori kerja dengan virtual environment aktif:

```bash
python dashboard_v9.py
```

Buka http://127.0.0.1:8050 pada browser. Dashboard akan menjalankan `sinkronisasi_v8.py` secara otomatis saat Start ditekan. Tidak perlu menjalankan pipeline secara terpisah untuk sesi yang dikendalikan dashboard.

1. Pilih sumber data pada pilihan port.
2. Masukkan nama atau kode subjek uji.
3. Masukkan durasi perekaman dalam detik, misalnya 120. Jika tidak diisi atau bernilai nol, sesi berjalan hingga dihentikan atau sumber data berakhir.
4. Tekan Start dan amati grafik ECG serta hasil estimasi HR, RR, dan BP pada mode LIVE. Hasil tiap modul muncul sesuai interval dan kebutuhan data masing-masing; tidak semuanya langsung tersedia.
5. Tekan Stop untuk mengakhiri sesi apabila belum berhenti otomatis.
6. Gunakan mode REVIEW untuk meninjau data yang telah tersimpan. Gunakan fitur ekspor CSV jika diperlukan.

### Pilihan sumber data

| Sumber | Penggunaan |
|---|---|
| DUMMY ECG 128 Hz (uji RM2) | Pengujian awal tanpa sensor dengan sinyal sintetis. |
| REPLAY dataset (no Shimmer) | Memutar dataset ECG dari `core/part_1.mat` apabila tersedia. |
| COM port Shimmer3 | Akuisisi ECG langsung dari perangkat yang terhubung melalui Bluetooth. |

Untuk Shimmer3, pasangkan perangkat melalui Bluetooth, pastikan kanal ECG dan konfigurasi sampling sesuai penelitian, lalu pilih COM port yang benar. Gunakan tombol refresh port jika diperlukan.

Untuk REPLAY, kode `sumber_dataset.py` yang diperiksa menggunakan FS = 125 Hz dan menyediakan sinyal cadangan jika dataset tidak ditemukan. Pipeline menggunakan referensi nominal 128 Hz. Periksa kesesuaian frekuensi sumber sebelum menggunakan mode ini untuk evaluasi waktu atau penelitian kuantitatif. Mode DUMMY 128 Hz lebih sesuai untuk uji fungsi awal tanpa perangkat.

### Alternatif menjalankan pipeline melalui terminal

Gunakan ini jika ingin melakukan pengujian tanpa kontrol Start/Stop dashboard. Jangan menjalankan sesi lain secara bersamaan pada perangkat yang sama.

```bash
python sinkronisasi_v8.py --port DUMMY --pasien Uji_Dummy --durasi 120
```

Untuk Shimmer3 (ganti COM5 dengan port perangkat):

```bash
python sinkronisasi_v8.py --port COM5 --pasien Uji_Shimmer --durasi 120
```

Untuk dataset:

```bash
python sinkronisasi_v8.py --replay --pasien Uji_Replay --durasi 120
```

Daftar argumen dapat diperiksa menggunakan `python sinkronisasi_v8.py --help`.

## 6. Pemecahan masalah

| Kendala | Pemeriksaan |
|---|---|
| ModuleNotFoundError | Pastikan interpreter virtual environment benar, dependensi terpasang, dan struktur core/algo utuh. |
| MongoDB tidak aktif | Periksa layanan MongoDB dan konfigurasi localhost:27017. |
| Model BP gagal dimuat | Periksa file model, features_order2.json, direktori kerja, dan kompatibilitas versi pustaka pembuat model. |
| COM port tidak muncul | Periksa pairing Bluetooth, driver, refresh port, dan aplikasi lain yang menggunakan port. |
| Dashboard tidak terbuka | Periksa terminal dan apakah port 8050 sudah digunakan. |
| Pipeline berhenti atau tidak menghasilkan data | Periksa file pipeline_*.log pada direktori kerja, sumber ECG, koneksi database, dan file model. |
| ZoneInfoNotFoundError | Pastikan tzdata terinstal. |

## 7. Pengembangan lanjutan

Pertahankan salinan source code asli sebagai baseline penelitian. Program pembanding naive dan skrip analisis RM1/RM2/RM3, jika disertakan dalam repositori, merupakan perangkat pengujian dan bukan pengganti pipeline utama. Gunakan opsi `--help` pada masing-masing skrip untuk mengetahui parameter pengujian.

Sistem merupakan prototipe penelitian, bukan perangkat medis yang telah tervalidasi secara klinis. Jangan menggunakan hasil estimasi sebagai dasar keputusan medis. Jangan menyertakan data pribadi subjek, kredensial, atau database penelitian yang tidak diizinkan dalam repositori publik.

Dokumentasi ini disusun berdasarkan source code yang tersedia. Struktur repositori aktual dan keberhasilan instalasi bersih perlu dikonfirmasi sebelum serah terima akhir.
