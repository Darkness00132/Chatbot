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
        ctx_size: int = LLMConfig.OLLAMA_CTX_SIZE,
        keep_alive: str = LLMConfig.OLLAMA_KEEP_ALIVE,
        top_k: int = LLMConfig.OLLAMA_TOP_K,
        top_p: float = LLMConfig.OLLAMA_TOP_P,
        timeout: int = LLMConfig.OLLAMA_TIMEOUT,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.ctx_size = ctx_size
        self.keep_alive = keep_alive
        self.top_k = top_k
        self.top_p = top_p
        self.timeout = timeout
        self.session = requests.Session()

    def warmup(self) -> None:
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model_name,
            "think": False,
            "stream": False,
            "keep_alive": self.keep_alive,
            "messages": [],
            "options": {"num_ctx": self.ctx_size},
        }
        try:
            self.session.post(url, json=payload, timeout=self.timeout)
        except requests.RequestException:
            pass

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model_name,
            "think": False,
            "stream": False,
            "keep_alive": self.keep_alive,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": {
                "temperature": self.temperature,
                "num_ctx": self.ctx_size,
                "num_predict": self.max_tokens,
                "top_k": self.top_k,
                "top_p": self.top_p,
            },
        }

        try:
            response = self.session.post(url, json=payload, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
        except requests.RequestException as error:
            raise RuntimeError(
                f"تعذر الاتصال بخادم Ollama على {self.base_url} "
                f"(الموديل: {self.model_name}): {error}"
            ) from error

        content = data.get("message", {}).get("content", "")
        return strip_thinking_tags(content)
