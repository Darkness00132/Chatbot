import re
import unicodedata

from src.config import Paths, Sources, TextConfig
from src.models import Article
from src.pipeline import regex_rules as rules
from src.storage import load_articles, save_articles


def fix_unicode(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u06cc", "\u0649")
    text = rules.DIRECTION_MARKS_PATTERN.sub("", text)
    return rules.KASHIDA_PATTERN.sub("", text)


def fix_reversed_digits(text: str) -> str:
    def flip_digits(match: re.Match) -> str:
        number_text = match.group(0)
        if len(number_text) > 1:
            return number_text[::-1]
        return number_text

    return rules.REVERSED_PDF_DIGITS_PATTERN.sub(flip_digits, text)


def remove_next_chapter_title(text: str) -> str:
    text = text.strip()
    for _ in range(4):
        previous = text
        match = rules.TRAILING_HEADING_WITH_SUBTITLE_PATTERN.search(text)
        if match:
            last_line = match.group(0).split("\n")[-1]
            if not re.search(r"[.،؛:]", last_line):
                text = text[: match.start()].strip()
        text = rules.TRAILING_HEADING_PATTERN.sub("", text).strip()
        if text == previous:
            break
    return text


def clean_labor_text(raw_text: str) -> str:
    if not raw_text:
        return ""
    text = fix_unicode(raw_text)
    text = rules.LABOR_PUNISH_TYPO_PATTERN.sub("يُعاقب", text)
    text = rules.PUA_PATTERN.sub("", text)
    text = rules.LABOR_FORBID_PREFIX_PATTERN.sub("يُحظر", text)

    # pypdf reverses visual parentheses and multi-digit Arabic numbers in RTL lines
    text = text.translate(rules.PARENTHESIS_FLIP_TABLE)
    text = rules.GAZETTE_HEADER_PATTERN.sub("", text)
    text = rules.PAGE_NUMBER_LINE_PATTERN.sub("", text)
    text = fix_reversed_digits(text)
    text = remove_next_chapter_title(text)

    text = re.sub(r"\bف\s+ى\b", "فى", text)
    text = re.sub(r"([أ-ي])\s+([ًٌٍَُِّْ])\s*([أ-ي])?", r"\1\2\3", text)
    text = re.sub(r"\s+([،؛\.:])", r"\1", text)
    text = re.sub(r"\(\s+", "(", text)
    text = re.sub(r"\s+\)", ")", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    text = re.sub(r"(?<!\n)\n(?!\s*(?:\d{1,2}-|\([أ-ي]\)))", " ", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


def clean_constitution_text(raw_text: str) -> str:
    if not raw_text or raw_text.lower() == "nan":
        return ""
    text = fix_unicode(raw_text)
    text = rules.PUA_PATTERN.sub("", text)
    text = rules.CONSTITUTION_PAGE_BREAK_PATTERN.sub(" ", text)
    text = text.replace("»", "،")

    text = rules.CONSTITUTION_LEADING_OCR_PATTERN.sub("", text)
    text = rules.CONSTITUTION_LEADING_PUNCT_PATTERN.sub("", text)
    text = re.sub(r"\s+([،؛\.:])", r"\1", text)
    text = re.sub(r"[،]{2,}", "،", text)
    text = re.sub(r"\.{2,}", ".", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def run_cleaning() -> list[Article]:
    raw_articles = load_articles(Paths.RAW_ARTICLES)
    cleaned_articles = []
    seen_keys = set()

    for article in raw_articles:
        if article.source == Sources.LABOR_LAW:
            clean_text = clean_labor_text(article.raw_text)
        else:
            clean_text = clean_constitution_text(article.raw_text)

        if len(clean_text) < TextConfig.MIN_TEXT_LENGTH:
            continue

        dedup_key = (article.source, clean_text)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        article.clean_text = clean_text
        cleaned_articles.append(article)

    save_articles(cleaned_articles, Paths.CLEAN_ARTICLES)
    print(f"[Stage 2 - Cleaning] {len(raw_articles)} -> {len(cleaned_articles)} articles")
    return cleaned_articles
