import os
from pathlib import Path


class Paths:
    ROOT_DIR = Path(__file__).resolve().parent.parent
    RAW_DIR = ROOT_DIR / "data" / "raw"
    PROCESSED_DIR = ROOT_DIR / "data" / "processed"
    INDEX_DIR = ROOT_DIR / "index"

    LABOR_PDF = RAW_DIR / "labor_law_2025.pdf"
    SOURCE_CSV = RAW_DIR / "all_legal_articles.csv"

    RAW_ARTICLES = PROCESSED_DIR / "raw_articles.csv"
    CLEAN_ARTICLES = PROCESSED_DIR / "clean_articles.csv"
    PREPROCESSED_ARTICLES = PROCESSED_DIR / "preprocessed_articles.csv"

    TFIDF_INDEX = INDEX_DIR / "tfidf.pkl"
    FAISS_INDEX = INDEX_DIR / "faiss.index"

    EVAL_DATASET = ROOT_DIR / "eval_dataset.json"
    EVAL_REPORT = ROOT_DIR / "evaluation_results.json"


class Sources:
    LABOR_LAW = "قانون العمل المصري رقم 14 لسنة 2025"
    CONSTITUTION = "الدستور المصري"
    CSV_CONSTITUTION_TAG = "constitution"
    ALL = [LABOR_LAW, CONSTITUTION]

    PDF_START_PAGE = 5
    PDF_SKIP_END_PAGES = 1
    LABOR_ARTICLE_COUNT = 298


class TextConfig:
    MIN_TEXT_LENGTH = 10
    MIN_WORD_LENGTH = 2
    ARABIC_DIGITS = "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹"
    ENGLISH_DIGITS = "01234567890123456789"
    EXTRA_STOPWORDS = {
        "ماده",
        "قانون",
        "احكام",
        "هذا",
        "هذه",
        "التي",
        "الذي",
        "وفقا",
        "بشان",
        "علي",
        "في",
        "من",
        "الي",
        "عن",
    }


class EmbeddingConfig:
    MODEL_NAME = "intfloat/multilingual-e5-small"
    PASSAGE_PREFIX = "passage: "
    QUERY_PREFIX = "query: "
    BATCH_SIZE = 32
    NGRAM_RANGE = (1, 2)


class SearchConfig:
    TOP_K = 3
    MEANING_WEIGHT = 0.90
    KEYWORD_WEIGHT = 0.10
    ARTICLE_MATCH_BOOST = 0.50
    CONSTITUTION_BOOST = 0.20
    LABOR_BOOST = 0.15
    RELATED_MIN_RATIO = 0.96
    CONSTITUTION_HINT = "دستور"
    LABOR_HINT = "قانون العمل"


class LLMConfig:
    PROVIDER = os.getenv("LLM_PROVIDER", "ollama")
    TEMPERATURE = 0.1
    MAX_TOKENS = 160

    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:2b")
    OLLAMA_CTX_SIZE = 1024
    OLLAMA_KEEP_ALIVE = "60m"
    OLLAMA_TOP_K = 20
    OLLAMA_TOP_P = 0.8
    OLLAMA_TIMEOUT = 60

    OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    OPENAI_TIMEOUT = 60


class EvalConfig:
    ROUGE_TYPES = ["rouge1", "rouge2", "rougeL"]
    START_TOKEN = "<s>"
    END_TOKEN = "</s>"
    HUMAN_EVAL_RUBRIC = {
        "scale": "1 (Poor) to 5 (Excellent)",
        "criteria": [
            {
                "criterion": "Response Relevance",
                "description": "Does the response address the user's legal question?",
            },
            {
                "criterion": "Factual Correctness",
                "description": "Is the cited article and legal rule accurate?",
            },
        ],
    }


class UIConfig:
    TITLE = "⚖️ الشات بوت القانوني المصري"
    SUBTITLE = "اسأل في قانون العمل المصري رقم 14 لسنة 2025 والدستور المصري"
    WELCOME_MESSAGE = (
        "مرحبًا! أنا مساعدك القانوني. اسألني أي سؤال عن قانون العمل المصري الجديد "
        "(رقم 14 لسنة 2025) أو الدستور المصري، وهجيب لك الشرح والمادة المختصة فورًا."
    )
    INPUT_PLACEHOLDER = "اكتب سؤالك القانوني هنا..."
    LOADING_TEXT = "جاري تجهيز الإجابة..."
    NOT_FOUND_MESSAGE = "عذرًا، لم أتمكن من العثور على مادة قانونية مطابقة لسؤالك."
