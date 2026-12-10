import requests

from src.config import LLMConfig
from src.llm.base import LLMProvider, strip_thinking_tags


class OpenAIProvider(LLMProvider):
    def __init__(
        self,
        api_key: str = LLMConfig.OPENAI_API_KEY,
        model_name: str = LLMConfig.OPENAI_MODEL,
        base_url: str = LLMConfig.OPENAI_BASE_URL,
        temperature: float = LLMConfig.TEMPERATURE,
        max_tokens: int = LLMConfig.MAX_TOKENS,
        timeout: int = LLMConfig.OPENAI_TIMEOUT,
    ) -> None:
        self.api_key = api_key
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        if not self.api_key:
            raise RuntimeError(
                "مفتاح OPENAI_API_KEY غير موجود. أضفه في متغيرات البيئة أو في ملف src/config.py."
            )

        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

        try:
            response = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
        except requests.RequestException as error:
            raise RuntimeError(
                f"تعذر الاتصال بواجهة OpenAI (الموديل: {self.model_name}): {error}"
            ) from error

        content = data["choices"][0]["message"]["content"]
        return strip_thinking_tags(content)
