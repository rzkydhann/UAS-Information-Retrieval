"""Ekspor Top 5 metode A dan B untuk 10 query ke hasil_top5.csv.

Simpan di folder yang sama dengan search_engine.py, lalu jalankan:
    python ekspor_top5.py
"""
import pandas as pd

from preprocessing import preprocess_text
from search_engine import PaperSearchEngine  # sesuaikan dengan nama file Anda

QUERIES = [
    "plant disease classification using deep learning",
    "pest detection using deep learning",
    "machine learning in agriculture",
    "IoT based smart agriculture",
    "crop yield prediction using machine learning",
    "soil moisture monitoring using IoT sensors",
    "leaf disease detection using convolutional neural network",
    "insect detection in agricultural fields",
    "smart irrigation system using IoT",
    "crop production forecasting",
]

engine = PaperSearchEngine()
rows = []

for number, query in enumerate(QUERIES, start=1):
    processed = preprocess_text(query)
    expanded = engine.query_expander.expand_query(processed, top_n=2)

    methods = [
        ("TF-IDF", engine.search, ""),
        ("Word2Vec", engine.search_word2vec, ", ".join(expanded)),
    ]

    for method, search, terms in methods:
        results = search(query, top_n=5)
        print(f"Q{number} {method}: {len(results)} hasil")

        for rank, (_, row) in enumerate(results.iterrows(), start=1):
            rows.append({
                "nomor_query": number,
                "query": query,
                "metode": method,
                "peringkat": rank,
                "id_dokumen": row["id"],
                "judul": row["title"],
                "skor": row["similarity_score"],
                "kata_ekspansi": terms,
            })

pd.DataFrame(rows).to_csv("hasil_top5.csv", index=False, encoding="utf-8-sig")
print(f"Selesai: {len(rows)} baris disimpan di hasil_top5.csv")
