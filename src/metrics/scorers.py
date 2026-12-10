from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from rouge_score import rouge_scorer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.arabic_utils import extract_words
from src.config import EvalConfig, Sources
from src.metrics.bigram_lm import BigramLanguageModel


class ArabicWordTokenizer:
    def tokenize(self, text: str) -> list[str]:
        return extract_words(text)


def create_rouge_scorer() -> rouge_scorer.RougeScorer:
    return rouge_scorer.RougeScorer(
        EvalConfig.ROUGE_TYPES,
        use_stemmer=False,
        tokenizer=ArabicWordTokenizer(),
    )


def compute_source_metrics(true_sources: list[str], predicted_sources: list[str]) -> dict:
    matrix = confusion_matrix(true_sources, predicted_sources, labels=Sources.ALL)
    return {
        "accuracy": round(float(accuracy_score(true_sources, predicted_sources)), 4),
        "precision_macro": round(
            float(precision_score(true_sources, predicted_sources, average="macro", zero_division=0)),
            4,
        ),
        "recall_macro": round(
            float(recall_score(true_sources, predicted_sources, average="macro", zero_division=0)),
            4,
        ),
        "f1_macro": round(
            float(f1_score(true_sources, predicted_sources, average="macro", zero_division=0)),
            4,
        ),
        "labels": Sources.ALL,
        "confusion_matrix": matrix.tolist(),
    }


def compute_generation_scores(
    reference: str,
    generated: str,
    rouge_eval: rouge_scorer.RougeScorer,
    language_model: BigramLanguageModel,
    smoothing,
) -> dict:
    ref_words = extract_words(reference)
    gen_words = extract_words(generated)

    bleu = float(sentence_bleu([ref_words], gen_words, smoothing_function=smoothing))
    rouge = rouge_eval.score(reference, generated)
    ppl = language_model.perplexity(generated)

    return {
        "bleu": round(bleu, 4),
        "rouge1": round(rouge["rouge1"].fmeasure, 4),
        "rouge2": round(rouge["rouge2"].fmeasure, 4),
        "rougeL": round(rouge["rougeL"].fmeasure, 4),
        "perplexity": round(ppl, 2),
    }
