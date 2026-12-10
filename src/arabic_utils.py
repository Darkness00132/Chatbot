import re
import nltk
from nltk.corpus import stopwords
from nltk.stem.isri import ISRIStemmer
from nltk.tokenize import word_tokenize

from src.config import TextConfig

DIACRITICS_PATTERN = re.compile(r"[\u0617-\u061a\u064b-\u065f\u0670]")
KASHIDA_PATTERN = re.compile(r"\u0640+")
NON_WORD_PATTERN = re.compile(r"[^\u0621-\u064Aa-zA-Z0-9\s]")
WORD_PATTERN = re.compile(r"[\u0621-\u064Aa-zA-Z0-9]+")
DIGIT_TABLE = str.maketrans(TextConfig.ARABIC_DIGITS, TextConfig.ENGLISH_DIGITS)

_stemmer = ISRIStemmer()
_stopwords_cache: set[str] | None = None


def to_english_digits(text: str) -> str:
    return text.translate(DIGIT_TABLE)


def normalize_arabic(text: str) -> str:
    if not text:
        return ""
    text = DIACRITICS_PATTERN.sub("", text)
    text = KASHIDA_PATTERN.sub("", text)
    text = re.sub(r"[أإآٱ]", "ا", text)
    text = text.replace("ى", "ي")
    text = text.replace("ة", "ه")
    text = text.replace("ؤ", "و")
    text = text.replace("ئ", "ي")
    return to_english_digits(text)


def extract_words(text: str) -> list[str]:
    return WORD_PATTERN.findall(normalize_arabic(text))


def get_arabic_stopwords() -> set[str]:
    global _stopwords_cache
    if _stopwords_cache is not None:
        return _stopwords_cache

    try:
        raw_stopwords = stopwords.words("arabic")
    except LookupError:
        nltk.download("stopwords", quiet=True)
        raw_stopwords = stopwords.words("arabic")

    result = set(TextConfig.EXTRA_STOPWORDS)
    for word in raw_stopwords:
        result.add(normalize_arabic(word))

    _stopwords_cache = result
    return _stopwords_cache


def stem_arabic_text(text: str) -> str:
    normalized = normalize_arabic(text)
    only_words = NON_WORD_PATTERN.sub(" ", normalized)
    tokens = word_tokenize(only_words)
    arabic_stopwords = get_arabic_stopwords()

    words = []
    for token in tokens:
        if token in arabic_stopwords:
            continue
        if token.isdigit():
            words.append(token)
        elif len(token) >= TextConfig.MIN_WORD_LENGTH:
            root = _stemmer.stem(token)
            if len(root) >= TextConfig.MIN_WORD_LENGTH:
                words.append(root)

    return " ".join(words)
