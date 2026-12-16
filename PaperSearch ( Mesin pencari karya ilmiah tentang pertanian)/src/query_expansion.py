
from pathlib import Path
from gensim.models import Word2Vec

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_FILE = BASE_DIR / "data" / "processed" / "word2vec.model"


class QueryExpander:
    def __init__(self):
        if not MODEL_FILE.exists():
            raise FileNotFoundError(
                f"Model Word2Vec tidak ditemukan: {MODEL_FILE}"
            )

        self.model = Word2Vec.load(str(MODEL_FILE))

    def expand_query(self, processed_query, top_n=2):
        tokens = processed_query.split()

        expanded_terms = []

        for token in tokens:
            if token not in self.model.wv:
                continue

            similar_words = self.model.wv.most_similar(
                token,
                topn=top_n
            )

            for word, similarity in similar_words:
                if word != token and word not in tokens:
                    if word not in expanded_terms:
                        expanded_terms.append(word)

        return expanded_terms


if __name__ == "__main__":
    expander = QueryExpander()

    query = "plant disease classification"
    expanded = expander.expand_query(query)

    print("Query asli:", query)
    print("Kata tambahan:", expanded)
