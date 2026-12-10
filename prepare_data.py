from src.pipeline.cleaner import run_cleaning
from src.pipeline.extractor import run_extraction
from src.pipeline.indexer import run_indexing
from src.pipeline.preprocessor import run_preprocessing
from src.storage import setup_console_utf8


def main() -> None:
    setup_console_utf8()
    print("=== Building Legal RAG Data & Indexes (Stages 1 -> 4) ===")
    run_extraction()
    run_cleaning()
    run_preprocessing()
    run_indexing()
    print("=== Data preparation finished successfully! ===")


if __name__ == "__main__":
    main()
