from collections import Counter
import math

from src.arabic_utils import extract_words
from src.config import EvalConfig


class BigramLanguageModel:
    def __init__(self, texts: list[str]) -> None:
        self.unigrams: Counter[str] = Counter()
        self.bigrams: Counter[tuple[str, str]] = Counter()

        for text in texts:
            tokens = [EvalConfig.START_TOKEN] + extract_words(text) + [EvalConfig.END_TOKEN]
            self.unigrams.update(tokens)
            for index in range(len(tokens) - 1):
                pair = (tokens[index], tokens[index + 1])
                self.bigrams[pair] += 1

        self.vocab_size = len(self.unigrams)

    def perplexity(self, text: str) -> float:
        tokens = [EvalConfig.START_TOKEN] + extract_words(text) + [EvalConfig.END_TOKEN]
        if len(tokens) < 2:
            return float("inf")

        log_sum = 0.0
        pair_count = len(tokens) - 1

        for index in range(pair_count):
            prev_word = tokens[index]
            curr_word = tokens[index + 1]
            numerator = self.bigrams[(prev_word, curr_word)] + 1
            denominator = self.unigrams[prev_word] + self.vocab_size
            log_sum += math.log(numerator / denominator)

        return math.exp(-log_sum / pair_count)
