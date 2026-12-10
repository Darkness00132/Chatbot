import re

THINK_TAG_PATTERN = re.compile(r"<think>.*?</think>", flags=re.DOTALL)


def strip_thinking_tags(text: str) -> str:
    return THINK_TAG_PATTERN.sub("", text).strip()


class LLMProvider:
    model_name: str = ""

    def warmup(self) -> None:
        pass

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        raise NotImplementedError("Subclasses must implement generate()")
