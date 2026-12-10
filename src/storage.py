from dataclasses import asdict
import json
from pathlib import Path
import pickle
import sys
import faiss
import pandas as pd

from src.config import Paths
from src.models import Article


def setup_console_utf8() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")


def load_articles(path: Path) -> list[Article]:
    table = pd.read_csv(path, keep_default_na=False)
    articles = []
    for _, row in table.iterrows():
        articles.append(
            Article(
                article_id=str(row.get("article_id", "")),
                source=str(row.get("source", "")),
                article_number=int(row["article_number"]),
                raw_text=str(row.get("raw_text", "")),
                clean_text=str(row.get("clean_text", "")),
                processed_text=str(row.get("processed_text", "")),
                search_text=str(row.get("search_text", "")),
            )
        )
    return articles


def save_articles(articles: list[Article], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for article in articles:
        rows.append(asdict(article))
    table = pd.DataFrame(rows)
    table.to_csv(path, index=False, encoding="utf-8-sig")


def read_json(path: Path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def write_json(data, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def load_tfidf():
    with open(Paths.TFIDF_INDEX, "rb") as file:
        saved = pickle.load(file)
    return saved["vectorizer"], saved["matrix"]


def save_tfidf(vectorizer, matrix) -> None:
    Paths.TFIDF_INDEX.parent.mkdir(parents=True, exist_ok=True)
    saved = {"vectorizer": vectorizer, "matrix": matrix}
    with open(Paths.TFIDF_INDEX, "wb") as file:
        pickle.dump(saved, file)


def load_faiss():
    return faiss.read_index(str(Paths.FAISS_INDEX))


def save_faiss(index) -> None:
    Paths.FAISS_INDEX.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(Paths.FAISS_INDEX))
