
from search_engine import PaperSearchEngine

engine = PaperSearchEngine()

queries = [
    "plant disease classification using deep learning",
    "pest detection using deep learning",
    "machine learning in agriculture",
    "IoT based smart agriculture",
    "crop yield prediction using machine learning",
    "soil moisture monitoring using IoT sensors",
    "leaf disease detection using convolutional neural network",
    "insect detection in agricultural fields",
    "smart irrigation system using IoT",
    "crop production forecasting"
]

for number, query in enumerate(queries, start=1):
    print("\n" + "=" * 80)
    print(f"QUERY {number}: {query}")

    results_a = engine.search(query, top_n=5)
    results_b = engine.search_word2vec(query, top_n=5)

    print("\nLIST A - TF-IDF")
    for rank, (_, row) in enumerate(results_a.iterrows(), start=1):
        print(
            f"{rank}. ID {row['id']} | "
            f"{row['title']} | "
            f"Skor: {row['similarity_score']:.4f}"
        )

    print("\nLIST B - TF-IDF + WORD2VEC")
    for rank, (_, row) in enumerate(results_b.iterrows(), start=1):
        print(
            f"{rank}. ID {row['id']} | "
            f"{row['title']} | "
            f"Skor: {row['similarity_score']:.4f}"
        )
