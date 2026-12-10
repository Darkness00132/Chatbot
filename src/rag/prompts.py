from src.models import Article

LEGAL_SYSTEM_PROMPT = (
    "أنت مساعد قانوني مصري دقيق. أجب عن السؤال مباشرة وباختصار في جملتين إلى أربع جمل فقط "
    "بالاعتماد الحصري على المادة القانونية المرفقة دون مقدمات إنشائية. "
    "التزم بالأرقام والشروط كما وردت في النص واذكر اسم المصدر ورقم المادة، ولا تضف شيئًا من خارج النص."
)


def build_rag_prompt(question: str, context_articles: list[Article]) -> str:
    context_blocks = []
    for article in context_articles:
        block = f"[{article.source} - المادة {article.article_number}]:\n{article.clean_text}"
        context_blocks.append(block)

    joined_context = "\n\n".join(context_blocks)
    return f"المواد القانونية المرجعية:\n{joined_context}\n\nسؤال المستخدم: {question}"


def format_article_citation(title: str, article: Article) -> str:
    return (
        f"**{title}:** {article.source} — **المادة ({article.article_number})**"
        f"\n\n{article.clean_text}"
    )


def format_final_answer(
    generated_text: str,
    primary: Article,
    related: Article | None = None,
) -> str:
    parts = [
        generated_text.strip(),
        "---\n" + format_article_citation("النص القانوني المرجعي", primary),
    ]
    if related is not None:
        parts.append("---\n" + format_article_citation("مادة ذات صلة", related))
    return "\n\n".join(parts)
