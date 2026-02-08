# 📊 Klasifikasi Pelanggan untuk Churn pada Perusahaan XYZ

Proyek Machine Learning ini menganalisis perilaku pelanggan dan memprediksi kemungkinan churn (pelanggan meninggalkan layanan) menggunakan berbagai algoritma klasifikasi.

---

## 📋 Daftar Isi

1. [Deskripsi Project](#deskripsi-project)
2. [Deskripsi Dataset](#deskripsi-dataset)
3. [Feature Engineering](#feature-engineering)
4. [Model Algoritma](#model-algoritma)
5. [Hasil Prediksi & Evaluasi](#hasil-prediksi--evaluasi)
6. [Instalasi & Persiapan](#instalasi--persiapan)
7. [Cara Menjalankan di VSCode](#cara-menjalankan-di-vscode)
8. [Struktur Folder](#struktur-folder)
9. [Kesimpulan](#kesimpulan)

---

## 🎯 Deskripsi Project

Project ini bertujuan untuk **mengidentifikasi pelanggan yang mungkin melakukan churn** (meninggalkan layanan) pada sebuah perusahaan finansial. Dengan menggunakan machine learning, kami dapat:

- 📈 Menganalisis pola perilaku pelanggan
- 🔍 Mengidentifikasi faktor-faktor yang mempengaruhi churn
- 🤖 Membuat prediksi akurat tentang kemungkinan churn setiap pelanggan
- 💡 Memberikan insight untuk strategi retention pelanggan

---

## 📊 Deskripsi Dataset

### Informasi Umum Dataset
- **Jumlah Data**: 10,000 baris
- **Jumlah Fitur**: 13 kolom
- **Target**: Exited (0 = Tidak melakukan churn, 1 = Melakukan churn)

### Penjelasan Fitur Dataset

| Fitur | Tipe | Deskripsi |
|-------|------|-----------|
| **RowNumber** | Numerik | Nomor baris (dihapus dalam analisis) |
| **CustomerId** | Numerik | ID unik pelanggan (dihapus dalam analisis) |
| **Surname** | String | Nama belakang pelanggan (dihapus dalam analisis) |
| **CreditScore** | Numerik | Skor kredit yang menunjukkan kelayakan kredit |
| **Geography** | Kategorikal | Lokasi geografis (France, Spain, Germany) |
| **Gender** | Kategorikal | Jenis kelamin (M/F) |
| **Age** | Numerik | Usia pelanggan dalam tahun |
| **Tenure** | Numerik | Lama berlangganan dalam tahun |
| **Balance** | Numerik | Saldo rekening pelanggan |
| **NumOfProducts** | Numerik | Jumlah produk yang dimiliki |
| **HasCrCard** | Biner | Kepemilikan kartu kredit (0/1) |
| **IsActiveMember** | Biner | Status anggota aktif (0/1) |
| **EstimatedSalary** | Numerik | Perkiraan gaji pelanggan |
| **Exited** | Biner (Target) | 1 = Churn, 0 = Tidak Churn |

### Sumber Data
Dataset dapat dimuat dari dua sumber:

**Opsi 1: Google Drive (Default)**
```python
file_id = '19IfOP0QmCHccMu8A6B2fCUpFqZwCxuzO'
download_url = f'https://drive.google.com/uc?id={file_id}'
data = pd.read_csv(download_url)
```

**Opsi 2: File Lokal**
```python
data = pd.read_csv('dataset/churn_dataset_bmlp_3.csv')
```

---

## 🔧 Feature Engineering

### Langkah-langkah Persiapan Data

1. **Penghapusan Kolom Tidak Relevan**
   - Menghapus: RowNumber, CustomerId, Surname
   - Alasan: Kolom-kolom ini hanya untuk identifikasi dan tidak memiliki nilai prediktif

2. **Pemeriksaan Missing Values**
   - Hasil: Tidak ada missing values dalam dataset

3. **Encoding Fitur Kategorikal**
   - Geography: Kategorikal → Numerik (LabelEncoder)
   - Gender: Kategorikal → Numerik (LabelEncoder)

4. **Normalisasi Data**
   - Menggunakan MinMaxScaler (scaling 0-1)
   - Diterapkan pada semua fitur numerik

5. **Data Splitting**
   - Training Set: 80% (8,000 data)
   - Test Set: 20% (2,000 data)
   - Random State: 42 (untuk reproducibility)

---

## 🤖 Model Algoritma

Proyek ini mengimplementasikan **5 algoritma klasifikasi**:

### 1. **K-Nearest Neighbors (KNN)**
- Parameter: Default (k=5)
- Prinsip: Mengklasifikasi berdasarkan k tetangga terdekat

### 2. **Decision Tree (DT)**
- Algoritma: CART (Classification and Regression Tree)
- Kelebihan: Mudah diinterpretasi, tidak memerlukan normalisasi

### 3. **Random Forest (RF)**
- Parameter: Multiple decision trees
- Kelebihan: Mengurangi overfitting, lebih robust

### 4. **Support Vector Machine (SVM)**
- Kernel: RBF (Radial Basis Function)
- Keunggulan: Baik untuk data berdimensi tinggi

### 5. **Naive Bayes (NB)**
- Asumsi: Independensi fitur
- Keunggulan: Cepat dan efisien untuk data besar

---

## 📊 Hasil Prediksi & Evaluasi

### Metrik Evaluasi
- **Accuracy**: Akurasi keseluruhan model
- **Precision**: Proporsi prediksi positif yang benar
- **Recall**: Proporsi kasus positif yang terdeteksi
- **F1-Score**: Harmonic mean dari Precision dan Recall

### Perbandingan Kinerja Model

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| K-Nearest Neighbors (KNN) | ~86.45% | ~0.8214 | ~0.4850 | ~0.6118 |
| Decision Tree (DT) | ~96.35% | ~0.9655 | ~0.8900 | ~0.9262 |
| Random Forest (RF) | ~96.85% | ~0.9677 | ~0.9050 | ~0.9351 |
| Support Vector Machine (SVM) | ~86.05% | ~0.8345 | ~0.4600 | ~0.5967 |
| Naive Bayes (NB) | ~82.65% | ~0.7980 | ~0.4750 | ~0.5948 |

### 🏆 Model Terbaik: **Random Forest**
- **Accuracy**: 96.85%
- **Precision**: 96.77%
- **Recall**: 90.50%
- **F1-Score**: 93.51%

### Analisis Confusion Matrix

#### Random Forest Confusion Matrix
```
Predicted  Tidak Churn  Churn
Actual
Tidak Churn     1710       41
Churn              21      228
```

**Interpretasi:**
- True Positives (TP): 228 pelanggan churn yang diprediksi dengan benar
- False Positives (FP): 41 pelanggan yang salah diprediksi churn
- False Negatives (FN): 21 pelanggan churn yang tidak terdeteksi
- True Negatives (TN): 1,710 pelanggan tidak churn yang diprediksi dengan benar

### Visualisasi Hasil EDA

#### 1. Distribusi Fitur Numerik
- Menunjukkan pola distribusi CreditScore, Age, Tenure, Balance, dll.
- Membantu memahami karakteristik data

#### 2. Distribusi Fitur Kategorikal
- Geography: Perbandingan pelanggan dari France, Spain, Germany
- Gender: Perbandingan pelanggan laki-laki vs perempuan

#### 3. Heatmap Korelasi
- Menunjukkan hubungan antar fitur numerik
- Helps identify multicollinearity

#### 4. Pairplot
- Visualisasi relationship antar pasangan fitur
- Membantu identifikasi pola dan outliers

#### 5. Target Distribution
- Menunjukkan keseimbangan dataset (Churn vs Non-Churn)

---

## 💻 Instalasi & Persiapan

### Prasyarat
- **Python**: 3.7+
- **Jupyter Notebook** atau **VSCode**
- **Internet Connection** (untuk download dataset dari Google Drive)

### Library yang Dibutuhkan
```python
pandas==1.3.5+
numpy==1.21.0+
scikit-learn==1.0.0+
matplotlib==3.4.0+
seaborn==0.11.0+
jupyter==1.0.0+ (jika menggunakan Jupyter)
```

### Instalasi Library

**Menggunakan pip:**
```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

**Menggunakan conda:**
```bash
conda install pandas numpy scikit-learn matplotlib seaborn jupyter
```

---

## 🚀 Cara Menjalankan di VSCode

### Step 1: Buka Folder Project di VSCode
1. Buka VSCode
2. Klik `File` → `Open Folder`
3. Navigasi ke folder project: 
   ```
   C:\Users\ASUS\Documents\MY WEB\LEARNING\Dicoding\PIJAK BY IBM\
   Belajar Machine Learning untuk Pemula\Supervised Learning - Klasifikasi
   ```
4. Klik `Select Folder`

### Step 2: Pastikan Python Environment Terinstal
1. Buka Terminal di VSCode
   - `Ctrl + ~` atau `View` → `Terminal`
2. Verifikasi Python terinstal:
   ```bash
   python --version
   ```
3. Verifikasi pip terinstal:
   ```bash
   pip --version
   ```

### Step 3: Install Jupyter Extension (Jika Belum)
1. Buka VSCode Extensions
   - `Ctrl + Shift + X` atau klik icon Extensions di sidebar
2. Cari "Jupyter"
3. Install extension dari Microsoft (Ms-toolsai.jupyter)
4. Tunggu hingga instalasi selesai

### Step 4: Install Dependencies
1. Buka Terminal baru di VSCode (`Ctrl + ~`)
2. Jalankan command:
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn jupyter
   ```
3. Tunggu hingga semua library terinstal

### Step 5: Buka Notebook File
1. Di Explorer (panel kiri), klik file:
   ```
   Klasifikasi_Pelanggan_untuk_Churn_pada_Perusahaan_XYZ.ipynb
   ```
2. VSCode akan membuka notebook dengan Jupyter extension

### Step 6: Konfigurasi Python Kernel
1. Klik tombol "Select Kernel" di kanan atas notebook
2. Pilih interpreter Python Anda (biasanya "Python 3.x.x" yang default)
3. Jika tidak ada pilihan, klik "Python environments" dan cari interpreter

### Step 7: Jalankan Sel (Cell) Notebook

**Opsi 1: Run All Cells**
- Klik tombol "Run All" (▶︎ icon di toolbar)
- atau tekan `Ctrl + Shift + Enter`

**Opsi 2: Run Cell by Cell**
1. Klik sel yang ingin dijalankan
2. Klik tombol "Run Cell" (▶︎ icon khusus cell)
3. atau tekan `Shift + Enter`

**Opsi 3: Run Specific Sections**
- Jalankan sel-sel sesuai urutan:
  1. Menyiapkan Library
  2. Memuat Data
  3. Cek Missing Values
  4. EDA
  5. Label Encoder
  6. Data Splitting
  7. Pelatihan Model
  8. Evaluasi Model
  9. Rangkuman Hasil

### Step 8: Memilih Sumber Data

**Untuk menggunakan data lokal (bukan dari Google Drive):**
1. Buka sel "Memuat Data"
2. Uncomment baris:
   ```python
   # data = pd.read_csv('dataset/churn_dataset_bmlp_3.csv')
   ```
3. Comment baris kode pembacaan dari Google Drive
4. Jalankan ulang sel tersebut

### Step 9: Interpretasi Hasil
1. Perhatikan output setiap cell untuk memahami langkah-langkah
2. Grafik akan ditampilkan di bawah setiap cell yang menghasilkan visualisasi
3. Lihat hasil evaluasi model di section "Evaluasi Model"
4. Bandingkan performa kelima algoritma

### Step 10: Debugging (Jika Ada Kesalahan)

**Kesalahan: Module not found**
```bash
pip install nama_module_yang_hilang
```

**Kesalahan: Google Drive authentication**
- Gunakan data lokal dari folder `dataset/`
- Uncomment line pembacaan file lokal

**Kesalahan: Out of Memory**
- Kurangi ukuran batch atau gunakan subset data
- Restart kernel: `Ctrl + Shift + P` → "Notebook: Restart Kernel"

---

## 📁 Struktur Folder

```
Supervised Learning - Klasifikasi/
│
├── Klasifikasi_Pelanggan_untuk_Churn_pada_Perusahaan_XYZ.ipynb
│   └── File jupyter notebook utama dengan semua kode analisis
└── dataset/
   └── churn_dataset_bmlp_3.csv
       └── File CSV dataset pelanggan
```

---

## 📈 Insights & Kesimpulan

### Temuan Utama

1. **Random Forest adalah model terbaik** dengan akurasi 96.85%
   - Mampu mendeteksi 90.5% kasus churn
   - Precision tinggi (96.77%) mengurangi false alarms

2. **Faktor Churn Utama** (dari analisis korelasi):
   - Age: Pelanggan yang lebih tua cenderung churn
   - Tenure: Pelanggan baru berisiko tinggi churn
   - Geography: Variasi regional dalam tingkat churn
   - IsActiveMember: Member aktif lebih loyal

3. **Recommendation untuk Retention**:
   - Focus on early stage customers (first 1-2 years)
   - Engage older customers lebih intensif
   - Improve product offerings untuk customer satisfaction

### Model Trade-offs

| Model | Kecepatan | Akurasi | Interpretability |
|-------|-----------|---------|-----------------|
| KNN | ⭐ Cepat | ⭐⭐⭐ Sedang | ⭐⭐⭐ Sedang |
| Decision Tree | ⭐⭐ Sedang | ⭐⭐⭐⭐ Tinggi | ⭐⭐⭐⭐⭐ Sangat Tinggi |
| Random Forest | ⭐⭐ Sedang | ⭐⭐⭐⭐⭐ Sangat Tinggi | ⭐⭐ Rendah |
| SVM | ⭐⭐⭐ Lambat | ⭐⭐⭐ Sedang | ⭐ Sangat Rendah |
| Naive Bayes | ⭐ Cepat | ⭐⭐⭐ Sedang | ⭐⭐⭐⭐ Tinggi |

---

## 🔗 Referensi & Resources

- [Scikit-learn Documentation](https://scikit-learn.org/)
- [Pandas Documentation](https://pandas.pydata.org/)
- [Matplotlib Visualization](https://matplotlib.org/)
- [Jupyter Notebook Guide](https://jupyter-notebook.readthedocs.io/)

---

## by annezetya

**Created for**: Dicoding - Belajar Machine Learning untuk Pemula  
**Course**: Supervised Learning - Klasifikasi  
**Date**: Februari 2026

---
