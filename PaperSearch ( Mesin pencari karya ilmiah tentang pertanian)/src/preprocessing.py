
import re
import nltk
import pandas as pd

from pathlib import Path
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer


# ==========================================
# 1. KONFIGURASI PATH
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "raw" / "PaperSearch_Dataset_300_Standar.csv"

OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_FILE = OUTPUT_DIR / "papers_processed.csv"


# ==========================================
# 2. DOWNLOAD KEBUTUHAN NLTK
# ==========================================

nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("stopwords")


# ==========================================
# 3. INISIALISASI PREPROCESSING
# ==========================================

stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()


# ==========================================
# 4. FUNGSI CLEANING
# ==========================================

def clean_text(text):

    if pd.isna(text):
        return ""

    text = str(text).lower()

    # Menghapus URL
    text = re.sub(r"http\S+|www\S+", " ", text)

    # Menghapus angka dan karakter khusus
    text = re.sub(r"[^a-z\s]", " ", text)

    # Menghapus spasi berlebih
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ==========================================
# 5. FUNGSI PREPROCESSING
# ==========================================

def preprocess_text(text):

    text = clean_text(text)

    # Tokenization
    tokens = word_tokenize(text)

    # Stopword Removal
    tokens = [
        word for word in tokens
        if word not in stop_words and len(word) > 1
    ]

    # Stemming
    tokens = [
        stemmer.stem(word)
        for word in tokens
    ]

    return " ".join(tokens)


# ==========================================
# 6. MEMPROSES DATASET
# ==========================================

def process_dataset():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {INPUT_FILE}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_FILE)

    print("Jumlah data:", len(df))

    # Kolom yang digunakan untuk pencarian
    searchable_columns = [
        "title",
        "authors",
        "abstract",
        "keywords",
        "category",
        "journal_source"
    ]

    # Menggabungkan seluruh kolom pencarian
    df["searchable_text"] = (
        df[searchable_columns]
        .fillna("")
        .astype(str)
        .agg(" ".join, axis=1)
    )

    # Preprocessing teks gabungan
    df["processed_text"] = df["searchable_text"].apply(
        preprocess_text
    )

    # Menyimpan hasil
    df.to_csv(OUTPUT_FILE, index=False)

    print("\nPreprocessing selesai!")
    print("Jumlah dokumen:", len(df))
    print("Lokasi hasil:", OUTPUT_FILE)

    print("\nContoh hasil preprocessing:")
    print("Sebelum:", df["searchable_text"].iloc[0][:300])
    print("Sesudah:", df["processed_text"].iloc[0][:300])


# ==========================================
# 7. EKSEKUSI PROGRAM
# ==========================================

if __name__ == "__main__":
    process_dataset()
