
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "data" / "processed" / "papers_processed.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "processed" / "template_relevance_judgment.xlsx"
)

queries = [
    {
        "nomor_query": 1,
        "query": "plant disease classification using deep learning",
        "maksud_pencarian": "Menemukan makalah tentang klasifikasi penyakit tanaman menggunakan Deep Learning."
    },
    {
        "nomor_query": 2,
        "query": "pest detection using deep learning",
        "maksud_pencarian": "Menemukan makalah tentang deteksi hama pertanian menggunakan Deep Learning."
    },
    {
        "nomor_query": 3,
        "query": "machine learning in agriculture",
        "maksud_pencarian": "Menemukan makalah tentang penerapan Machine Learning dalam bidang pertanian."
    },
    {
        "nomor_query": 4,
        "query": "IoT based smart agriculture",
        "maksud_pencarian": "Menemukan makalah tentang penerapan Internet of Things dalam pertanian cerdas."
    },
    {
        "nomor_query": 5,
        "query": "crop yield prediction using machine learning",
        "maksud_pencarian": "Menemukan makalah tentang prediksi hasil panen menggunakan Machine Learning."
    },
    {
        "nomor_query": 6,
        "query": "soil moisture monitoring using IoT sensors",
        "maksud_pencarian": "Menemukan makalah tentang pemantauan kelembapan tanah menggunakan sensor IoT."
    },
    {
        "nomor_query": 7,
        "query": "leaf disease detection using convolutional neural network",
        "maksud_pencarian": "Menemukan makalah tentang deteksi penyakit daun menggunakan CNN."
    },
    {
        "nomor_query": 8,
        "query": "insect detection in agricultural fields",
        "maksud_pencarian": "Menemukan makalah tentang deteksi serangga atau hama di area pertanian."
    },
    {
        "nomor_query": 9,
        "query": "smart irrigation system using IoT",
        "maksud_pencarian": "Menemukan makalah tentang sistem irigasi cerdas berbasis IoT."
    },
    {
        "nomor_query": 10,
        "query": "crop production forecasting",
        "maksud_pencarian": "Menemukan makalah tentang peramalan produksi tanaman pertanian."
    }
]


def main():
    print("Membaca dataset makalah...")

    papers = pd.read_csv(INPUT_FILE)

    required_columns = [
        "id", "title", "authors", "year",
        "category", "abstract"
    ]

    for column in required_columns:
        if column not in papers.columns:
            raise ValueError(
                f"Kolom '{column}' tidak ditemukan dalam dataset."
            )

    rows = []

    for query_info in queries:
        for _, paper in papers.iterrows():
            rows.append({
                "nomor_query": query_info["nomor_query"],
                "query": query_info["query"],
                "maksud_pencarian": query_info["maksud_pencarian"],
                "id_dokumen": paper["id"],
                "judul": paper["title"],
                "penulis": paper["authors"],
                "tahun": paper["year"],
                "kategori": paper["category"],
                "abstrak": paper["abstract"],
                "relevansi (1/0)": "",
                "catatan_penilai": "",
                "nama_penilai": ""
            })

    df = pd.DataFrame(rows)

    with pd.ExcelWriter(
        OUTPUT_FILE,
        engine="openpyxl"
    ) as writer:

        df.to_excel(
            writer,
            sheet_name="Penilaian Relevansi",
            index=False
        )

        worksheet = writer.sheets["Penilaian Relevansi"]

        widths = {
            "A": 13,
            "B": 48,
            "C": 65,
            "D": 14,
            "E": 65,
            "F": 35,
            "G": 12,
            "H": 40,
            "I": 100,
            "J": 18,
            "K": 45,
            "L": 25
        }

        for column, width in widths.items():
            worksheet.column_dimensions[column].width = width

        worksheet.freeze_panes = "A2"
        worksheet.auto_filter.ref = worksheet.dimensions

    print("\nTemplate berhasil dibuat!")
    print("Jumlah dokumen:", len(papers))
    print("Jumlah query:", len(queries))
    print("Jumlah baris penilaian:", len(df))
    print("Lokasi:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
