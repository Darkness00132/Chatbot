from nltk.translate.bleu_score import SmoothingFunction

from src.config import EvalConfig, LLMConfig, Paths, SearchConfig
from src.metrics import (
    BigramLanguageModel,
    compute_generation_scores,
    compute_source_metrics,
    create_rouge_scorer,
)
from src.rag import LegalChatbot
from src.storage import load_articles, read_json, setup_console_utf8, write_json


def evaluate_question(
    chatbot: LegalChatbot,
    item: dict,
    rouge_eval,
    language_model: BigramLanguageModel,
    smoothing,
) -> dict:
    question = item["question"]
    expected_source = item["expected_source"]
    expected_article = int(item["expected_article"])
    reference = item["reference_answer"]

    reply = chatbot.ask(question, top_k=SearchConfig.TOP_K)
    top_article = reply.matches[0].article

    is_top1 = (
        top_article.source == expected_source
        and top_article.article_number == expected_article
    )

    is_top3 = False
    for match in reply.matches:
        if (
            match.article.source == expected_source
            and match.article.article_number == expected_article
        ):
            is_top3 = True
            break

    text_scores = compute_generation_scores(
        reference,
        reply.generated_text,
        rouge_eval,
        language_model,
        smoothing,
    )

    return {
        "question": question,
        "expected": f"{expected_source} - مادة {expected_article}",
        "predicted_top1": f"{top_article.source} - مادة {top_article.article_number}",
        "predicted_source": top_article.source,
        "generated_answer": reply.generated_text,
        "top1_match": is_top1,
        "top3_match": is_top3,
        "bleu": text_scores["bleu"],
        "rouge1": text_scores["rouge1"],
        "rouge2": text_scores["rouge2"],
        "rougeL": text_scores["rougeL"],
        "perplexity": text_scores["perplexity"],
    }


def print_report(report: dict, top1_hits: int, top3_hits: int) -> None:
    total = report["total_questions"]
    source_scores = report["source_classification"]
    text_scores = report["generation_metrics"]

    print("\n=== Stage 6: Legal RAG Evaluation Results ===")
    print(f"LLM Provider          : {report['llm_provider']} ({report['llm_model']})")
    print(f"Total Questions       : {total}")
    print(f"Top-1 Article Accuracy: {report['top1_article_accuracy'] * 100:.1f}% ({top1_hits}/{total})")
    print(f"Top-3 Article Recall  : {report['top3_article_recall'] * 100:.1f}% ({top3_hits}/{total})")
    print(
        f"Source Classification : Acc={source_scores['accuracy'] * 100:.1f}% | "
        f"P={source_scores['precision_macro'] * 100:.1f}% | "
        f"R={source_scores['recall_macro'] * 100:.1f}% | "
        f"F1={source_scores['f1_macro'] * 100:.1f}%"
    )
    print(f"Confusion Matrix      : {source_scores['confusion_matrix']}  (Labels: Labor Law, Constitution)")
    print(
        f"RAG Text Metrics      : BLEU={text_scores['avg_bleu']:.4f} | "
        f"ROUGE-1={text_scores['avg_rouge1']:.4f} | ROUGE-2={text_scores['avg_rouge2']:.4f} | "
        f"ROUGE-L={text_scores['avg_rougeL']:.4f} | Perplexity={text_scores['avg_perplexity']:.2f}"
    )

    print("\nPer-Question Check:")
    for row in report["per_question"]:
        tag = "PASS" if row["top1_match"] else ("TOP3" if row["top3_match"] else "MISS")
        print(f"  [{tag}] Expected: {row['expected']} | Got: {row['predicted_top1']} | R-L={row['rougeL']}")

    print(f"\nSaved detailed report -> {Paths.EVAL_REPORT}")


def main() -> dict:
    setup_console_utf8()
    eval_items = read_json(Paths.EVAL_DATASET)
    articles = load_articles(Paths.PREPROCESSED_ARTICLES)

    corpus_texts = []
    for article in articles:
        corpus_texts.append(article.clean_text)

    language_model = BigramLanguageModel(corpus_texts)
    chatbot = LegalChatbot()
    rouge_eval = create_rouge_scorer()
    smoothing = SmoothingFunction().method1

    true_sources = []
    predicted_sources = []
    question_results = []
    top1_hits = 0
    top3_hits = 0

    bleu_sum = 0.0
    rouge1_sum = 0.0
    rouge2_sum = 0.0
    rougeL_sum = 0.0
    ppl_sum = 0.0

    for item in eval_items:
        result = evaluate_question(chatbot, item, rouge_eval, language_model, smoothing)
        true_sources.append(item["expected_source"])
        predicted_sources.append(result.pop("predicted_source"))
        question_results.append(result)

        if result["top1_match"]:
            top1_hits += 1
        if result["top3_match"]:
            top3_hits += 1

        bleu_sum += result["bleu"]
        rouge1_sum += result["rouge1"]
        rouge2_sum += result["rouge2"]
        rougeL_sum += result["rougeL"]
        ppl_sum += result["perplexity"]

    total = len(eval_items)
    report = {
        "llm_provider": LLMConfig.PROVIDER,
        "llm_model": chatbot.llm.model_name,
        "total_questions": total,
        "top1_article_accuracy": round(top1_hits / total, 4),
        "top3_article_recall": round(top3_hits / total, 4),
        "source_classification": compute_source_metrics(true_sources, predicted_sources),
        "generation_metrics": {
            "avg_bleu": round(bleu_sum / total, 4),
            "avg_rouge1": round(rouge1_sum / total, 4),
            "avg_rouge2": round(rouge2_sum / total, 4),
            "avg_rougeL": round(rougeL_sum / total, 4),
            "avg_perplexity": round(ppl_sum / total, 2),
        },
        "human_evaluation_template": EvalConfig.HUMAN_EVAL_RUBRIC,
        "per_question": question_results,
    }

    write_json(report, Paths.EVAL_REPORT)
    print_report(report, top1_hits, top3_hits)
    return report


if __name__ == "__main__":
    main()
