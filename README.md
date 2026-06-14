# Staircase Point Cloud Segmentation

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

Eksperimen segmentasi point cloud untuk deteksi permukaan tangga menggunakan tiga metode: **RANSAC**, **PCA + Normal Vector**, dan **DBSCAN**.

## 📋 Deskripsi

Proyek ini mengimplementasikan dan membandingkan tiga algoritma segmentasi point cloud untuk mendeteksi permukaan tangga (tread dan riser) dari data point cloud 3D. Tujuan utama adalah mengidentifikasi permukaan yang dapat dilalui (walkable surface) untuk aplikasi navigasi robot.

### Metode yang Diimplementasikan

1. **RANSAC (RANdom SAmple Consensus)** - Deteksi bidang menggunakan metode iteratif dengan sampling acak
2. **PCA + Normal Vector** - Analisis vektor normal berdasarkan Principal Component Analysis dengan estimasi normal lokal
3. **DBSCAN** - Clustering berbasis density dengan analisis height histogram untuk identifikasi lapisan tangga

## 🎯 Hasil Eksperimen

### Perbandingan Performa (PCA + Normal Vector - Metode Terbaik)

| Metrik | Nilai |
|--------|-------|
| **Accuracy** | 86.5% |
| **Precision** | 96.5% |
| **Recall** | 84.0% |
| **F1-Score** | 0.898 |
| **IoU** | 0.815 |
| **Runtime** | ~1.03 detik (17,000 points) |

PCA + Normal Vector menunjukkan performa terbaik dengan precision tinggi (96.5%), yang sangat penting untuk aplikasi keselamatan robot (minimalkan false positive).

## 🚀 Quick Start

### 1. Clone Repository

```bash
git clone https://github.com/yourusername/staircase-point-cloud-segmentation.git
cd staircase-point-cloud-segmentation
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

**Dependencies utama:**
- numpy
- scipy
- scikit-learn
- open3d
- matplotlib
- seaborn

### 3. Jalankan Eksperimen Utama

```bash
python main.py
```

Script ini akan:
- ✅ Generate point cloud tangga sintetis (17,000 points)
- ✅ Menjalankan ketiga metode segmentasi (RANSAC, PCA, DBSCAN)
- ✅ Menghitung metrik evaluasi (Accuracy, Precision, Recall, F1-Score, IoU)
- ✅ Menghasilkan visualisasi 3D dan confusion matrix
- ✅ Menyimpan semua hasil ke folder `output/`

### 4. Analisis Tambahan (Opsional)

**Analisis Runtime:**
```bash
python runtime_analysis.py
```
Mengukur waktu eksekusi dan kompleksitas komputasi setiap metode dengan berbagai ukuran point cloud.

**Visualisasi 3D Interaktif:**
```bash
python visualize_3d.py
```
Menghasilkan visualisasi 3D dari berbagai sudut pandang untuk analisis detail hasil segmentasi.

## 📁 Struktur Proyek

```
.
├── main.py                      # Script utama eksperimen
├── generate_pointcloud.py       # Generator data point cloud sintetis
├── segmentation.py              # Implementasi ketiga algoritma segmentasi
├── evaluation.py                # Metrik evaluasi dan analisis performa
├── runtime_analysis.py          # Analisis performa komputasi
├── visualize_3d.py              # Visualisasi 3D multi-angle
├── staircase_segmentation.ipynb # Jupyter notebook untuk eksplorasi interaktif
├── requirements.txt             # Dependencies Python
├── README.md                    # Dokumentasi ini
├── LICENSE                      # MIT License
└── output/                      # Hasil eksperimen (auto-generated)
    ├── figures/                 # Visualisasi dan grafik
    │   ├── ground_truth_multi_angle.png
    │   ├── segmentation_results.png
    │   ├── confusion_matrix_*.png
    │   └── ... (25 file PNG)
    ├── pointcloud.npy           # Data point cloud (17K points)
    ├── ground_truth_labels.npy  # Label ground truth
    ├── pred_ransac.npy          # Prediksi RANSAC
    ├── pred_pca.npy             # Prediksi PCA
    ├── pred_dbscan.npy          # Prediksi DBSCAN
    ├── pred_hybrid.npy          # Prediksi hybrid
    ├── runtime_analysis.npy     # Data runtime
    └── results_summary.json     # Ringkasan hasil eksperimen
```

## 📊 Dataset

Proyek ini menggunakan dataset sintetis yang di-generate secara programatik:

| Kategori | Jumlah Points | Persentase |
|----------|---------------|------------|
| **Tread** (permukaan horizontal) | 12,000 | 70.6% |
| **Riser** (permukaan vertikal) | 4,500 | 26.5% |
| **Noise** (outliers) | 500 | 2.9% |
| **Total** | **17,000** | **100%** |

Data di-generate dengan noise Gaussian (σ = 0.01m) untuk mensimulasikan kondisi pengukuran LiDAR real-world.

### Spesifikasi Tangga

- **Jumlah anak tangga:** 4 steps
- **Lebar tangga:** 1.2 meter
- **Kedalaman tread:** 0.3 meter
- **Tinggi riser:** 0.18 meter

## 🔧 Penggunaan Jupyter Notebook

Untuk eksplorasi interaktif dan pemahaman mendalam:

```bash
jupyter notebook staircase_segmentation.ipynb
```

Notebook ini menyediakan:
- 📖 Penjelasan step-by-step setiap algoritma
- 🎨 Visualisasi interaktif dengan Open3D
- 🎛️ Parameter tuning dan eksperimen
- 📈 Analisis detail hasil segmentasi
- 🧪 Kode yang dapat dimodifikasi untuk eksperimen lanjutan

## 📈 Metrik Evaluasi

Proyek ini menggunakan 5 metrik evaluasi untuk penilaian komprehensif:

1. **Accuracy** - Rasio prediksi benar terhadap total prediksi
2. **Precision** - Rasio true positive terhadap semua prediksi positive (penting untuk safety)
3. **Recall** - Rasio true positive terhadap semua actual positive
4. **F1-Score** - Harmonic mean dari precision dan recall (balanced metric)
5. **IoU (Intersection over Union)** - Rasio irisan terhadap gabungan (segmentation quality)

## 🎯 Parameter Penting

### Generate Point Cloud

| Parameter | Default | Deskripsi |
|-----------|---------|-----------|
| `num_steps` | 4 | Jumlah anak tangga |
| `width` | 1.2 | Lebar tangga (meter) |
| `depth` | 0.3 | Kedalaman tread (meter) |
| `height` | 0.18 | Tinggi riser (meter) |
| `points_per_tread` | 3000 | Jumlah titik per tread |
| `points_per_riser` | 2500 | Jumlah titik per riser |
| `noise_std` | 0.01 | Standard deviasi noise Gaussian |

### RANSAC

| Parameter | Default | Deskripsi |
|-----------|---------|-----------|
| `distance_threshold` | 0.02 | Threshold jarak inlier (meter) |
| `max_iterations` | 1000 | Jumlah iterasi maksimum |
| `ransac_n` | 3 | Jumlah titik untuk model plane |

### PCA + Normal Vector

| Parameter | Default | Deskripsi |
|-----------|---------|-----------|
| `k_neighbors` | 20 | Jumlah tetangga untuk PCA |
| `normal_threshold` | 45 | Threshold sudut normal (derajat) |

### DBSCAN

| Parameter | Default | Deskripsi |
|-----------|---------|-----------|
| `eps` | 0.05 | Radius neighborhood (meter) |
| `min_samples` | 10 | Minimum points untuk cluster |

## 🔬 Metodologi

### 1. Data Generation
Point cloud di-generate menggunakan distribusi uniform untuk posisi titik dengan noise Gaussian. Ground truth label ditentukan berdasarkan posisi geometris (tread vs riser).

### 2. Preprocessing
- Normalisasi koordinat
- Filtering noise (opsional)
- Downsampling (opsional untuk eksperimen skala besar)

### 3. Segmentation
Setiap metode diimplementasikan secara independen:
- **RANSAC:** Iterative plane fitting dengan inlier/outlier classification
- **PCA:** Local normal estimation + normal direction classification
- **DBSCAN:** Density-based clustering dengan height histogram analysis

### 4. Evaluation
- Binary classification metrics (tread vs non-tread)
- Multi-class confusion matrix
- Computational complexity analysis
- Runtime benchmarking

## 📚 Paper & Referensi

Proyek ini merupakan bagian dari penelitian:

**"Staircase Point Cloud Segmentation Using RANSAC, PCA, and DBSCAN Methods: A Comprehensive Comparative Analysis"**
- Format: IEEE Conference Paper
- Referensi: 32 paper dari jurnal dan konferensi internasional
- Tahun: 2026

### Referensi Utama

1. Fischler, M. A., & Bolles, R. C. (1981). Random sample consensus: a paradigm for model fitting with applications to image analysis and automated cartography. *Communications of the ACM*.

2. Rusu, R. B., & Cousins, S. (2011). 3D is here: Point Cloud Library (PCL). *IEEE International Conference on Robotics and Automation (ICRA)*.

3. Ester, M., et al. (1996). A density-based algorithm for discovering clusters in large spatial databases with noise. *KDD*.

4. Hoppe, H., et al. (1992). Surface reconstruction from unorganized points. *SIGGRAPH*.

## 🛠️ Teknologi yang Digunakan

- **Python 3.8+** - Bahasa pemrograman utama
- **NumPy** - Komputasi numerik dan array operations
- **SciPy** - Scientific computing dan spatial operations
- **scikit-learn** - Machine learning algorithms (DBSCAN, metrics)
- **Open3D** - 3D data processing dan visualisasi
- **Matplotlib** - Plotting dan visualisasi 2D
- **Seaborn** - Statistical data visualization
- **Jupyter** - Interactive computing environment

## 📝 Lisensi

Proyek ini dilisensikan di bawah **MIT License** - lihat file [LICENSE](LICENSE) untuk detail.

## 👤 Author

**Ainul Muhlasin**  
Program Magister Teknik Elektronika  
Politeknik Elektronika Negeri Surabaya (PENS)  
📧 Email: ainulmuhaslin@pasca.student.pens.ac.id

## 🤝 Kontribusi

Kontribusi, issues, dan feature requests sangat diterima! Silakan:

1. Fork repository ini
2. Buat branch fitur baru (`git checkout -b feature/AmazingFeature`)
3. Commit perubahan (`git commit -m 'Add some AmazingFeature'`)
4. Push ke branch (`git push origin feature/AmazingFeature`)
5. Buat Pull Request

## 📞 Kontak

Untuk pertanyaan atau kolaborasi:
- 📧 Email: ainulmuhaslin@pasca.student.pens.ac.id
- 🏫 Institusi: Politeknik Elektronika Negeri Surabaya (PENS)

## 🙏 Acknowledgments

Terima kasih kepada:
- Dosen pembimbing dan penguji
- Electronic Engineering Polytechnic Institute of Surabaya (PENS)
- Komunitas Open Source (NumPy, SciPy, scikit-learn, Open3D)

---

**Catatan:** Proyek ini dibuat untuk keperluan akademik - Tugas Akhir S2 Teknik Elektronika PENS.

**Keywords:** point cloud segmentation, staircase detection, RANSAC, PCA, DBSCAN, 3D vision, robot navigation, LiDAR
