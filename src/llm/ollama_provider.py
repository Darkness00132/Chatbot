import requests

from src.config import LLMConfig
from src.llm.base import LLMProvider, strip_thinking_tags


class OllamaProvider(LLMProvider):
    def __init__(
        self,
        base_url: str = LLMConfig.OLLAMA_BASE_URL,
        model_name: str = LLMConfig.OLLAMA_MODEL,
        temperature: float = LLMConfig.TEMPERATURE,
        max_tokens: int = LLMConfig.MAX_TOKENS,
        timeout: int = LLMConfig.OLLAMA_TIMEOUT,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model_name,
            "think": False,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            },
        }

        try:
            response = requests.post(url, json=payload, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
        except requests.RequestException as error:
            raise RuntimeError(
                f"تعذر الاتصال بخادم Ollama على {self.base_url} "
                f"(الموديل: {self.model_name}): {error}"
            ) from error

        content = data.get("message", {}).get("content", "")
        return strip_thinking_tags(content)
