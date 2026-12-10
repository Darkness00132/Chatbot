from dataclasses import dataclass


@dataclass
class Article:
    article_id: str
    source: str
    article_number: int
    raw_text: str = ""
    clean_text: str = ""
    processed_text: str = ""
    search_text: str = ""


@dataclass
class SearchMatch:
    article: Article
    score: float


@dataclass
class ChatReply:
    answer: str
    generated_text: str
    matches: list[SearchMatch]
