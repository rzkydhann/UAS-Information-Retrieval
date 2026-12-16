
import pandas as pd
from pathlib import Path
from gensim.models import Word2Vec

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "processed" / "papers_processed.csv"
OUTPUT_DIR = BASE_DIR / "data" / "processed"
MODEL_FILE = OUTPUT_DIR / "word2vec.model"


def train_word2vec():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {INPUT_FILE}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_FILE)

    # Mengambil teks hasil preprocessing
    sentences = [
        str(text).split()
        for text in df["processed_text"].fillna("")
        if str(text).strip()
    ]

    print("Jumlah dokumen:", len(sentences))

    # Melatih model Word2Vec
    model = Word2Vec(
        sentences=sentences,
        vector_size=100,
        window=5,
        min_count=1,
        workers=1,
        sg=1,
        epochs=100,
        seed=42
    )

    model.save(str(MODEL_FILE))

    print("\nPelatihan Word2Vec selesai!")
    print("Jumlah kosakata:", len(model.wv))
    print("Model disimpan di:", MODEL_FILE)

    return model


if __name__ == "__main__":
    model = train_word2vec()

    # Menguji kemiripan kata
    test_word = "plant"

    if test_word in model.wv:
        print(f"\nKata yang mirip dengan '{test_word}':")

        for word, score in model.wv.most_similar(
            test_word,
            topn=5
        ):
            print(f"{word}: {score:.4f}")
    else:
        print(f"Kata '{test_word}' tidak ditemukan.")
