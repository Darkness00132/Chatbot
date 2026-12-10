import re
from sklearn.metrics.pairwise import cosine_similarity

from src.arabic_utils import normalize_arabic, stem_arabic_text, to_english_digits
from src.config import Paths, SearchConfig, Sources
from src.embedder import TextEmbedder
from src.models import SearchMatch
from src.storage import load_articles, load_faiss, load_tfidf

ARTICLE_NUMBER_PATTERN = re.compile(r"(?:مادة|المادة)\s*[\(\[\s]*([0-9٠-٩۰-۹]+)")


class HybridRetriever:
    def __init__(self, embedder: TextEmbedder | None = None) -> None:
        self.articles = load_articles(Paths.PREPROCESSED_ARTICLES)
        self.vectorizer, self.tfidf_matrix = load_tfidf()
        self.faiss_index = load_faiss()
        self.embedder = embedder or TextEmbedder()

    def get_meaning_scores(self, question: str) -> list[float]:
        total = len(self.articles)
        query_vector = self.embedder.encode_query(question)
        similarities, indices = self.faiss_index.search(query_vector, total)

        scores = [0.0] * total
        for position in range(len(indices[0])):
            article_index = int(indices[0][position])
            scores[article_index] = float(similarities[0][position])
        return scores

    def get_keyword_scores(self, question: str) -> list[float]:
        clean_query = stem_arabic_text(question)
        query_vector = self.vectorizer.transform([clean_query])
        similarities = cosine_similarity(query_vector, self.tfidf_matrix)[0]

        scores = []
        for value in similarities:
            scores.append(float(value))
        return scores

    def extract_article_number(self, text: str) -> int | None:
        match = ARTICLE_NUMBER_PATTERN.search(text)
        if not match:
            return None
        return int(to_english_digits(match.group(1)))

    def detect_source_hint(self, normalized_question: str) -> tuple[str | None, float]:
        if SearchConfig.CONSTITUTION_HINT in normalized_question:
            return Sources.CONSTITUTION, SearchConfig.CONSTITUTION_BOOST
        if SearchConfig.LABOR_HINT in normalized_question:
            return Sources.LABOR_LAW, SearchConfig.LABOR_BOOST
        return None, 0.0

    def apply_exact_boosts(self, question: str, scores: list[float]) -> list[float]:
        normalized_question = normalize_arabic(question)
        asked_number = self.extract_article_number(normalized_question)
        asked_source, source_boost = self.detect_source_hint(normalized_question)

        updated_scores = list(scores)
        for index, article in enumerate(self.articles):
            if asked_number is not None and article.article_number == asked_number:
                updated_scores[index] += SearchConfig.ARTICLE_MATCH_BOOST
            if asked_source is not None and article.source == asked_source:
                updated_scores[index] += source_boost
        return updated_scores

    def retrieve(self, question: str, top_k: int = SearchConfig.TOP_K) -> list[SearchMatch]:
        meaning_scores = self.get_meaning_scores(question)
        keyword_scores = self.get_keyword_scores(question)

        combined_scores = []
        for index in range(len(self.articles)):
            score = (
                SearchConfig.MEANING_WEIGHT * meaning_scores[index]
                + SearchConfig.KEYWORD_WEIGHT * keyword_scores[index]
            )
            combined_scores.append(score)

        final_scores = self.apply_exact_boosts(question, combined_scores)

        ranked = []
        for index, score in enumerate(final_scores):
            ranked.append((score, index))
        ranked.sort(reverse=True)

        matches = []
        for score, index in ranked[:top_k]:
            matches.append(SearchMatch(article=self.articles[index], score=float(score)))
        return matches
