from src.config import SearchConfig, UIConfig
from src.llm import LLMProvider, create_llm_provider
from src.models import Article, ChatReply, SearchMatch
from src.rag.prompts import LEGAL_SYSTEM_PROMPT, build_rag_prompt, format_final_answer
from src.rag.retriever import HybridRetriever


class LegalChatbot:
    def __init__(
        self,
        retriever: HybridRetriever | None = None,
        llm_provider: LLMProvider | None = None,
    ) -> None:
        self.retriever = retriever or HybridRetriever()
        self.llm = llm_provider or create_llm_provider()

    def select_context_articles(
        self,
        matches: list[SearchMatch],
    ) -> tuple[Article, Article | None]:
        primary = matches[0].article
        related = None
        if len(matches) > 1:
            second = matches[1]
            if second.score >= matches[0].score * SearchConfig.RELATED_MIN_RATIO:
                related = second.article
        return primary, related

    def ask(self, question: str, top_k: int = SearchConfig.TOP_K) -> ChatReply:
        matches = self.retriever.retrieve(question, top_k=top_k)
        if not matches:
            return ChatReply(
                answer=UIConfig.NOT_FOUND_MESSAGE,
                generated_text=UIConfig.NOT_FOUND_MESSAGE,
                matches=[],
            )

        primary, related = self.select_context_articles(matches)
        context_articles = [primary]
        if related is not None:
            context_articles.append(related)

        user_prompt = build_rag_prompt(question, context_articles)
        generated_text = self.llm.generate(LEGAL_SYSTEM_PROMPT, user_prompt)
        full_answer = format_final_answer(generated_text, primary, related)

        return ChatReply(
            answer=full_answer,
            generated_text=generated_text,
            matches=matches,
        )
