
import pandas as pd
from pathlib import Path

from search_engine import PaperSearchEngine


BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_FILE = OUTPUT_DIR / "hasil_perbandingan_pencarian.xlsx"


# 10 query dan maksud pencariannya
queries = [
    {
        "query": "plant disease classification using deep learning",
        "intent": "Menemukan makalah tentang klasifikasi penyakit tanaman menggunakan Deep Learning."
    },
    {
        "query": "pest detection using deep learning",
        "intent": "Menemukan makalah tentang deteksi hama pertanian menggunakan Deep Learning."
    },
    {
        "query": "machine learning in agriculture",
        "intent": "Menemukan makalah tentang penerapan Machine Learning dalam bidang pertanian."
    },
    {
        "query": "IoT based smart agriculture",
        "intent": "Menemukan makalah tentang penerapan Internet of Things dalam pertanian cerdas."
    },
    {
        "query": "crop yield prediction using machine learning",
        "intent": "Menemukan makalah tentang prediksi hasil panen menggunakan Machine Learning."
    },
    {
        "query": "soil moisture monitoring using IoT sensors",
        "intent": "Menemukan makalah tentang pemantauan kelembapan tanah menggunakan sensor IoT."
    },
    {
        "query": "leaf disease detection using convolutional neural network",
        "intent": "Menemukan makalah tentang deteksi penyakit daun menggunakan Convolutional Neural Network."
    },
    {
        "query": "insect detection in agricultural fields",
        "intent": "Menemukan makalah tentang deteksi serangga atau hama di area pertanian."
    },
    {
        "query": "smart irrigation system using IoT",
        "intent": "Menemukan makalah tentang sistem irigasi cerdas berbasis Internet of Things."
    },
    {
        "query": "crop production forecasting",
        "intent": "Menemukan makalah tentang peramalan produksi tanaman pertanian."
    }
]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Memuat mesin pencari PaperSearch...")
    engine = PaperSearchEngine()

    all_results = []

    for number, item in enumerate(queries, start=1):
        query = item["query"]
        intent = item["intent"]

        print(f"\nMemproses query {number}: {query}")

        # Menjalankan kedua metode
        results_a = engine.search(query, top_n=5)
        results_b = engine.search_word2vec(query, top_n=5)

        methods = [
            ("List A - TF-IDF", results_a),
            ("List B - TF-IDF + Word2Vec", results_b)
        ]

        for method_name, results in methods:
            for rank, (_, row) in enumerate(
                results.iterrows(), start=1
            ):
                abstract = str(row.get("abstract", ""))

                # Menyiapkan cuplikan abstrak untuk kuesioner
                abstract_snippet = abstract[:500]

                if len(abstract) > 500:
                    abstract_snippet += "..."

                all_results.append({
                    "nomor_query": number,
                    "query": query,
                    "maksud_pencarian": intent,
                    "metode": method_name,
                    "peringkat": rank,
                    "id_dokumen": row.get("id", ""),
                    "judul": row.get("title", ""),
                    "penulis": row.get("authors", ""),
                    "tahun": row.get("year", ""),
                    "kategori": row.get("category", ""),
                    "skor_similarity": round(
                        float(row["similarity_score"]), 4
                    ),
                    "cuplikan_abstrak": abstract_snippet,
                    "abstrak_lengkap": abstract,
                    "doi": row.get("doi", ""),
                    "url": row.get("url", "")
                })

    # Membuat DataFrame
    df_results = pd.DataFrame(all_results)

    # Informasi ringkasan query
    df_queries = pd.DataFrame(queries)
    df_queries.insert(
        0,
        "nomor_query",
        range(1, len(df_queries) + 1)
    )

    # Menyimpan ke Excel dengan dua sheet
    with pd.ExcelWriter(
        OUTPUT_FILE,
        engine="openpyxl"
    ) as writer:

        df_results.to_excel(
            writer,
            sheet_name="Hasil Pencarian",
            index=False
        )

        df_queries.to_excel(
            writer,
            sheet_name="Daftar Query",
            index=False
        )

        # Mengatur lebar kolom
        worksheet = writer.sheets["Hasil Pencarian"]

        column_widths = {
            "A": 12,
            "B": 48,
            "C": 65,
            "D": 30,
            "E": 12,
            "F": 14,
            "G": 65,
            "H": 30,
            "I": 12,
            "J": 35,
            "K": 18,
            "L": 75,
            "M": 100,
            "N": 30,
            "O": 50
        }

        for column, width in column_widths.items():
            worksheet.column_dimensions[column].width = width

        worksheet.freeze_panes = "A2"
        worksheet.auto_filter.ref = worksheet.dimensions

        worksheet_query = writer.sheets["Daftar Query"]
        worksheet_query.column_dimensions["B"].width = 55
        worksheet_query.column_dimensions["C"].width = 100

    print("\n===================================")
    print("EKSPOR HASIL PENCARIAN BERHASIL!")
    print("Jumlah baris:", len(df_results))
    print("Lokasi file:", OUTPUT_FILE)
    print("===================================")


if __name__ == "__main__":
    main()
