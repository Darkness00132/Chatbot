import re
import unicodedata
import pandas as pd
from pypdf import PdfReader

from src.arabic_utils import to_english_digits
from src.config import Paths, Sources
from src.models import Article
from src.storage import save_articles

ARTICLE_HEADER_PATTERN = re.compile(r"(?m)^\s*مادة\s*[\(\)]\s*([٠-٩۰-۹0-9]+)\s*[\(\)]\s*:")


def extract_labor_law() -> list[Article]:
    reader = PdfReader(str(Paths.LABOR_PDF))
    end_page = len(reader.pages) - Sources.PDF_SKIP_END_PAGES

    pages = []
    for page_index in range(Sources.PDF_START_PAGE, end_page):
        page_text = reader.pages[page_index].extract_text() or ""
        pages.append(unicodedata.normalize("NFKC", page_text))

    full_text = "\n".join(pages)
    matches = list(ARTICLE_HEADER_PATTERN.finditer(full_text))
    if len(matches) != Sources.LABOR_ARTICLE_COUNT:
        raise ValueError(
            f"Expected {Sources.LABOR_ARTICLE_COUNT} Labor Law articles, found {len(matches)}"
        )

    articles = []
    for index, match in enumerate(matches):
        article_number = index + 1
        start = match.end()
        if index + 1 < len(matches):
            end = matches[index + 1].start()
        else:
            end = len(full_text)

        articles.append(
            Article(
                article_id=f"labor_{article_number}",
                source=Sources.LABOR_LAW,
                article_number=article_number,
                raw_text=full_text[start:end].strip(),
            )
        )
    return articles


def extract_constitution() -> list[Article]:
    table = pd.read_csv(Paths.SOURCE_CSV, keep_default_na=False)
    articles = []

    for _, row in table.iterrows():
        if str(row["source"]) != Sources.CSV_CONSTITUTION_TAG:
            continue
        number_text = to_english_digits(str(row["Arabic Number"]).strip())
        article_number = int(number_text)
        articles.append(
            Article(
                article_id=f"const_{article_number}",
                source=Sources.CONSTITUTION,
                article_number=article_number,
                raw_text=str(row["Text"]).strip(),
            )
        )
    return articles


def run_extraction() -> list[Article]:
    labor_articles = extract_labor_law()
    constitution_articles = extract_constitution()
    all_articles = labor_articles + constitution_articles

    save_articles(all_articles, Paths.RAW_ARTICLES)
    print(
        f"[Stage 1 - Extraction] {len(labor_articles)} Labor Law + "
        f"{len(constitution_articles)} Constitution = {len(all_articles)} articles"
    )
    return all_articles
