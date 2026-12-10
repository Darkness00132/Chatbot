import faiss
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import EmbeddingConfig, Paths
from src.embedder import TextEmbedder
from src.models import Article
from src.storage import load_articles, save_faiss, save_tfidf


def build_tfidf_index(articles: list[Article]) -> tuple[tuple[int, int], int]:
    texts = []
    for article in articles:
        texts.append(article.processed_text)

    vectorizer = TfidfVectorizer(
        ngram_range=EmbeddingConfig.NGRAM_RANGE,
        sublinear_tf=True,
        min_df=1,
    )
    matrix = vectorizer.fit_transform(texts)
    save_tfidf(vectorizer, matrix)
    return matrix.shape, len(vectorizer.vocabulary_)


def build_faiss_index(articles: list[Article], embedder: TextEmbedder) -> tuple[int, int]:
    search_texts = []
    for article in articles:
        search_texts.append(article.search_text)

    vectors = embedder.encode_passages(search_texts)
    dimension = vectors.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(vectors)
    save_faiss(index)
    return index.ntotal, dimension


def run_indexing() -> tuple[int, int]:
    articles = load_articles(Paths.PREPROCESSED_ARTICLES)
    embedder = TextEmbedder()

    matrix_shape, vocab_size = build_tfidf_index(articles)
    vector_count, dimension = build_faiss_index(articles, embedder)

    print(
        f"[Stage 4 - Indexing] TF-IDF (shape={matrix_shape}, vocab={vocab_size}) "
        f"| FAISS (vectors={vector_count}, dim={dimension})"
    )
    return vocab_size, vector_count
