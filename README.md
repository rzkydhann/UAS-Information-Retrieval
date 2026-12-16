# 📚 PaperSearch — Academic Paper Search Engine

**PaperSearch** adalah aplikasi mesin pencari makalah ilmiah berbasis web yang dikembangkan menggunakan Python dan Streamlit. Aplikasi ini dirancang untuk membantu pengguna menemukan makalah ilmiah berdasarkan kata kunci pencarian pada bidang Informatika Pertanian.

Proyek ini dikembangkan sebagai bagian dari tugas akhir mata kuliah **Information Retrieval**.

## 🎯 Overview

PaperSearch menerapkan pendekatan Information Retrieval untuk melakukan pencarian dan pemeringkatan dokumen ilmiah berdasarkan tingkat kemiripan antara query pengguna dan dokumen.

Sistem menyediakan dua metode pencarian yang dapat dibandingkan untuk melihat pengaruh penggunaan Word2Vec Query Expansion terhadap hasil retrieval.

## ✨ Features

- Pencarian makalah ilmiah berdasarkan query.
- Menampilkan hasil pencarian berdasarkan skor kemiripan.
- Menampilkan judul, penulis, tahun, abstrak, dan informasi dokumen.
- Membandingkan hasil dari dua metode pencarian.
- Menampilkan tautan menuju sumber makalah apabila tersedia.
- Evaluasi hasil pencarian menggunakan Precision@5 dan Recall@5.

## 🔎 Search Methods

### Method A — TF-IDF + Cosine Similarity

Menggunakan TF-IDF untuk merepresentasikan bobot kata pada dokumen dan query, kemudian Cosine Similarity untuk menghitung tingkat kemiripan.

### Method B — TF-IDF + Word2Vec Query Expansion + Cosine Similarity

Menggunakan Word2Vec untuk memperluas query dengan kata-kata yang memiliki kemiripan kontekstual. Hasil ekspansi digunakan dalam pembentukan vektor query berbobot TF-IDF, kemudian dilakukan pemeringkatan menggunakan Cosine Similarity.

## 📊 Dataset

Dataset PaperSearch terdiri dari **300 makalah ilmiah** yang berfokus pada bidang Informatika Pertanian.

Kategori penelitian meliputi:

1. Pest Detection Using Deep Learning
2. Plant Disease Classification Using Deep Learning
3. Machine Learning in Agriculture
4. IoT-Based Smart Agriculture
5. Crop Yield Prediction Using Machine Learning

Informasi dokumen mencakup judul, penulis, abstrak, kata kunci, tahun publikasi, kategori, dan sumber publikasi jika tersedia.

## 🛠️ Tech Stack

- **Programming Language:** Python
- **Web Framework:** Streamlit
- **Data Processing:** Pandas, NumPy
- **Information Retrieval:** Scikit-learn
- **Text Preprocessing:** NLTK
- **Word Embedding:** Gensim (Word2Vec)

## 📁 Project Structure

```text
PaperSearch/
│
├── app.py
├── requirements.txt
│
├── data/
│   ├── raw/
│   │   └── PaperSearch_Dataset_300_Standar.csv
│   │
│   └── processed/
│       ├── papers_processed.csv
│       ├── inverted_index.json
│       └── word2vec.model
│
├── src/
│   ├── preprocessing.py
│   ├── search_engine.py
│   ├── query_expansion.py
│   ├── test_comparison.py
│   └── export_comparison.py
│
└── README.md
```

*Catatan: Sesuaikan struktur direktori di atas dengan file yang benar-benar tersedia di repository.*

## ⚙️ Installation

### 1. Clone Repository

```bash
git clone https://github.com/rzkydhann/UAS-Information-Retrieval.git
```

### 2. Masuk ke Direktori Proyek

```bash
cd UAS-Information-Retrieval
```

### 3. Buat Virtual Environment

```bash
py -3.11 -m venv venv
```

### 4. Aktifkan Virtual Environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 6. Jalankan Aplikasi

```bash
streamlit run app.py
```

Aplikasi akan berjalan melalui browser menggunakan alamat lokal yang ditampilkan oleh Streamlit.

## 📈 Evaluation

Evaluasi sistem dilakukan menggunakan 10 query pencarian dengan dua metode retrieval.

Metrik evaluasi yang digunakan:

- **Precision@5:** Mengukur proporsi dokumen relevan dalam lima hasil teratas.
- **Recall@5:** Mengukur proporsi dokumen relevan yang berhasil ditemukan dalam lima hasil teratas dibandingkan seluruh dokumen relevan.

Selain evaluasi kuantitatif, dilakukan evaluasi persepsi pengguna melalui Google Form.

## 🖥️ Application Screenshots

Tambahkan dokumentasi screenshot aplikasi pada bagian ini.

Contoh:
- Halaman utama.
- Form pencarian.
- Hasil pencarian Method A.
- Hasil pencarian Method B.

## 👥 Contributors

Tambahkan nama dan identitas anggota kelompok yang terlibat dalam pengembangan proyek.

## 📄 License

Tambahkan informasi lisensi apabila repository telah menggunakan lisensi tertentu.
