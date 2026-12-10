from src.arabic_utils import stem_arabic_text
from src.config import Paths
from src.models import Article
from src.storage import load_articles, save_articles


def run_preprocessing() -> list[Article]:
    articles = load_articles(Paths.CLEAN_ARTICLES)
    total_words = 0

    for article in articles:
        article.processed_text = stem_arabic_text(article.clean_text)
        article.search_text = (
            f"{article.source} - مادة {article.article_number}: {article.clean_text}"
        )
        total_words += len(article.processed_text.split())

    save_articles(articles, Paths.PREPROCESSED_ARTICLES)
    avg_words = total_words / len(articles)
    print(
        f"[Stage 3 - Preprocessing] {len(articles)} articles "
        f"(avg {avg_words:.1f} stemmed words/article)"
    )
    return articles
