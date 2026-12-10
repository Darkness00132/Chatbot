from src.config import LLMConfig
from src.llm.base import LLMProvider
from src.llm.ollama_provider import OllamaProvider
from src.llm.openai_provider import OpenAIProvider


def create_llm_provider(provider_name: str = LLMConfig.PROVIDER) -> LLMProvider:
    name = provider_name.strip().lower()
    if name == "ollama":
        return OllamaProvider()
    if name == "openai":
        return OpenAIProvider()
    raise ValueError(f"Unsupported LLM provider: {provider_name}")
