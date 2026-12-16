
import pandas as pd
import numpy as np

from pathlib import Path
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from preprocessing import preprocess_text
from query_expansion import QueryExpander


BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "data" / "processed" / "papers_processed.csv"


class PaperSearchEngine:
    def __init__(self):
        self.df = pd.read_csv(INPUT_FILE)

        self.df["processed_text"] = (
            self.df["processed_text"].fillna("").astype(str)
        )

        # Membangun TF-IDF dokumen
        self.vectorizer = TfidfVectorizer()
        self.tfidf_matrix = self.vectorizer.fit_transform(
            self.df["processed_text"]
        )

        # Memuat model Word2Vec
        self.query_expander = QueryExpander()

        print("TF-IDF berhasil dibangun!")
        print("Jumlah dokumen:", self.tfidf_matrix.shape[0])
        print("Jumlah fitur:", self.tfidf_matrix.shape[1])

    # LIST A: TF-IDF + Cosine Similarity
    def search(self, query, top_n=10):
        if not query or not query.strip():
            return pd.DataFrame()

        processed_query = preprocess_text(query)

        if not processed_query:
            return pd.DataFrame()

        query_vector = self.vectorizer.transform(
            [processed_query]
        )

        scores = cosine_similarity(
            query_vector,
            self.tfidf_matrix
        ).flatten()

        return self._rank_results(scores, top_n)

    # LIST B: TF-IDF + Word2Vec + Cosine Similarity
    def search_word2vec(self, query, top_n=10):
        if not query or not query.strip():
            return pd.DataFrame()

        processed_query = preprocess_text(query)

        if not processed_query:
            return pd.DataFrame()

        original_tokens = processed_query.split()

        # Mengambil maksimal 2 kata mirip untuk setiap token
        expanded_terms = self.query_expander.expand_query(
            processed_query,
            top_n=2
        )

        # Menyusun bobot term query
        term_weights = {}

        # Kata asli memiliki bobot TF sesuai frekuensinya
        for token in original_tokens:
            term_weights[token] = term_weights.get(token, 0) + 1.0

        # Kata hasil ekspansi memiliki bobot tambahan 0.3
        for term in expanded_terms:
            if term not in term_weights:
                term_weights[term] = 0.3

        # Mengubah term menjadi vektor TF-IDF
        vocabulary = self.vectorizer.vocabulary_
        idf = self.vectorizer.idf_

        indices = []
        values = []

        for term, weight in term_weights.items():
            if term in vocabulary:
                index = vocabulary[term]
                indices.append(index)
                values.append(weight * idf[index])

        if not indices:
            return pd.DataFrame()

        query_vector = csr_matrix(
            (
                values,
                ([0] * len(indices), indices)
            ),
            shape=(1, len(vocabulary))
        )

        # Normalisasi agar dapat dibandingkan dengan vektor dokumen
        query_vector = normalize(query_vector, norm="l2")

        scores = cosine_similarity(
            query_vector,
            self.tfidf_matrix
        ).flatten()

        return self._rank_results(scores, top_n)

    # Mengurutkan hasil pencarian
    def _rank_results(self, scores, top_n):
        results = self.df.copy()

        results["similarity_score"] = scores

        results = results.sort_values(
            by="similarity_score",
            ascending=False
        )

        results = results[
            results["similarity_score"] > 0
        ]

        return results.head(top_n)


if __name__ == "__main__":
    engine = PaperSearchEngine()

    query = "plant disease classification"

    # Pengujian List A
    results_a = engine.search(query, top_n=5)

    # Pengujian List B
    results_b = engine.search_word2vec(query, top_n=5)

    print("\nQUERY:", query)

    print("\n=== LIST A: TF-IDF ===")
    for _, row in results_a.iterrows():
        print(
            row["id"],
            row["title"],
            round(row["similarity_score"], 4)
        )

    print("\n=== LIST B: TF-IDF + WORD2VEC ===")
    for _, row in results_b.iterrows():
        print(
            row["id"],
            row["title"],
            round(row["similarity_score"], 4)
        )
