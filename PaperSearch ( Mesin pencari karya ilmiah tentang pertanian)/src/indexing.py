
import pandas as pd
import json
from pathlib import Path
from collections import defaultdict


# ==========================================
# 1. KONFIGURASI PATH
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "processed" / "papers_processed.csv"

OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_FILE = OUTPUT_DIR / "inverted_index.json"


# ==========================================
# 2. MEMBANGUN INVERTED INDEX
# ==========================================

def build_inverted_index(df):

    inverted_index = defaultdict(list)

    for index, row in df.iterrows():

        document_id = str(row["id"])

        words = set(str(row["processed_text"]).split())

        for word in words:
            inverted_index[word].append(document_id)

    return dict(inverted_index)


# ==========================================
# 3. MENYIMPAN INVERTED INDEX
# ==========================================

def save_inverted_index(inverted_index):

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

        json.dump(
            inverted_index,
            file,
            ensure_ascii=False,
            indent=4
        )


# ==========================================
# 4. EKSEKUSI PROGRAM
# ==========================================

def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"File tidak ditemukan: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    inverted_index = build_inverted_index(df)

    save_inverted_index(inverted_index)

    print("Inverted Index berhasil dibuat!")
    print("Jumlah dokumen:", len(df))
    print("Jumlah kata unik:", len(inverted_index))
    print("Lokasi file:", OUTPUT_FILE)

    print("\nContoh Inverted Index:")

    for word, documents in list(inverted_index.items())[:10]:

        print(f"{word}: {documents}")


if __name__ == "__main__":
    main()
