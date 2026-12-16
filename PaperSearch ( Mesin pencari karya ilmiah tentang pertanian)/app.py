
import streamlit as st
import pandas as pd
import sys
from pathlib import Path

# Menambahkan folder src ke Python path
BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR / "src"))

from search_engine import PaperSearchEngine


# ==========================================
# 1. KONFIGURASI HALAMAN
# ==========================================

st.set_page_config(
    page_title="PaperSearch",
    page_icon="📚",
    layout="wide"
)


# ==========================================
# 2. MEMUAT SEARCH ENGINE
# ==========================================

@st.cache_resource
def load_search_engine():
    return PaperSearchEngine()


engine = load_search_engine()


# ==========================================
# 3. FUNGSI MENAMPILKAN HASIL
# ==========================================

def display_results(results):

    if results.empty:
        st.info("Tidak ditemukan makalah yang sesuai.")
        return

    for rank, (_, row) in enumerate(
        results.iterrows(),
        start=1
    ):

        with st.container(border=True):

            st.markdown(
                f"### {rank}. {row['title']}"
            )

            st.write(
                f"**Penulis:** {row['authors']}"
            )

            st.write(
                f"**Tahun:** {row['year']}"
            )

            st.write(
                f"**Kategori:** {row['category']}"
            )

            st.write(
                f"**Skor Kemiripan:** "
                f"{row['similarity_score']:.4f}"
            )

            with st.expander("Lihat abstrak"):
                st.write(row["abstract"])

            if (
                pd.notna(row["url"])
                and str(row["url"]).strip()
            ):

                st.markdown(
                    f"[Buka Makalah]({row['url']})"
                )


# ==========================================
# 4. HEADER
# ==========================================

st.title("📚 PaperSearch")

st.subheader(
    "Agricultural Informatics Research Paper Search Engine"
)

st.write(
    "Temukan makalah ilmiah di bidang informatika pertanian "
    "berdasarkan judul, abstrak, penulis, dan kata kunci."
)

st.divider()


# ==========================================
# 5. INFORMASI DATASET
# ==========================================

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Jumlah Makalah", len(engine.df))

with col2:
    st.metric(
        "Jumlah Kategori",
        engine.df["category"].nunique()
    )

with col3:
    st.metric(
        "Jumlah Kata Unik",
        len(engine.vectorizer.vocabulary_)
    )

st.divider()


# ==========================================
# 6. FORM PENCARIAN
# ==========================================

st.header("Pencarian Makalah")

with st.form("search_form"):

    query = st.text_input(
        "Masukkan kata kunci",
        placeholder=(
            "Contoh: plant disease classification "
            "using deep learning"
        )
    )

    top_n = st.selectbox(
        "Jumlah hasil pencarian",
        [5, 10, 20, 50],
        index=1
    )

    search_button = st.form_submit_button(
        "🔍 Cari Makalah",
        type="primary"
    )


# ==========================================
# 7. MENAMPILKAN HASIL PENCARIAN
# ==========================================

if search_button:

    if not query.strip():

        st.warning(
            "Masukkan kata kunci terlebih dahulu."
        )

    else:

        # Menjalankan kedua metode pencarian
        with st.spinner("Sedang mencari makalah..."):

            results_tfidf = engine.search(
                query,
                top_n=top_n
            )

            results_word2vec = engine.search_word2vec(
                query,
                top_n=top_n
            )

        st.divider()

        st.subheader("Hasil Pencarian")

        st.write(
            f"Ditemukan hasil untuk query: **{query}**"
        )

        # Membuat dua tab metode pencarian
        tab1, tab2 = st.tabs([
            "Metode A: TF-IDF",
            "Metode B: TF-IDF + Word2Vec"
        ])

        # --------------------------------------
        # METODE A
        # --------------------------------------

        with tab1:

            st.subheader(
                "TF-IDF + Cosine Similarity"
            )

            st.caption(
                "Pencarian menggunakan bobot TF-IDF "
                "dan pengukuran Cosine Similarity."
            )

            st.write(
                f"Ditemukan {len(results_tfidf)} makalah."
            )

            display_results(results_tfidf)

        # --------------------------------------
        # METODE B
        # --------------------------------------

        with tab2:

            st.subheader(
                "TF-IDF + Word2Vec Query Expansion"
            )

            st.caption(
                "Pencarian menggunakan ekspansi query "
                "dengan kata-kata yang memiliki kemiripan "
                "berdasarkan model Word2Vec."
            )

            st.write(
                f"Ditemukan {len(results_word2vec)} makalah."
            )

            display_results(results_word2vec)
