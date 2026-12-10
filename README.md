# ⚖️ الشات بوت القانوني المصري (Egyptian Legal RAG Chatbot)

مشروع معالجة لغة طبيعية (**NLP**) لبناء **شات بوت قانوني بنظام RAG (Retrieval-Augmented Generation)** باللغة العربية يغطي **قانون العمل المصري الجديد رقم 14 لسنة 2025** و**الدستور المصري**، بهيكل معماري نظيف ومفصول الطبقات يسهل قراءته وتغيير نموذج اللغة (`Ollama` محليًا أو `OpenAI`) بدون تعديل كود الشات بوت أو البحث.

---

## من أين تبدأ؟ (Quick Start)

عند فتح المشروع لأول مرة، توجد **3 أوامر رئيسية فقط** من المجلد `c:\codes\NLP`:

1. **لتشغيل الشات بوت على المتصفح** *(تأكد أولًا من تشغيل `Ollama` محليًا إذا كنت على المزود الافتراضي)*:
   ```powershell
   streamlit run app.py
   ```
2. **لإعادة بناء البيانات والفهارس من الصفر** *(ينفذ مراحل تجهيز البيانات 1 ← 4 بالترتيب)*:
   ```powershell
   python prepare_data.py
   ```
3. **لتشغيل التقييم الكامل للـ RAG** *(يختبر الاسترجاع + توليد الإجابات على الـ 16 سؤالًا)*:
   ```powershell
   python evaluate.py
   ```

> 📘 **شرح الكود سطرًا بسطر:** لقراءة شرح تفصيلي كامل باللغة العربية لكل ملف ولكل سطر في المشروع (`27` ملفًا / `1,369` سطرًا)، راجع ملف [`Code_Explanation_Guide.pdf`](Code_Explanation_Guide.pdf).

---

## هيكل المشروع (Project Structure)

```text
c:\codes\NLP\
├── app.py                              # واجهة الشات بوت عبر Streamlit (عربي RTL)
├── prepare_data.py                     # تشغيل مراحل تجهيز البيانات والفهرسة (1 -> 4)
├── evaluate.py                         # تشغيل التقييم الكامل وطباعة وحفظ النتائج
├── eval_dataset.json                   # 16 سؤالًا معياريًا (10 قانون عمل + 6 دستور)
├── evaluation_results.json             # تقرير التقييم التفصيلي المحفوظ
├── requirements.txt                    # المكتبات المطلوبة للمشروع
├── README.md                           # دليل المشروع
├── data\
│   ├── raw\
│   │   ├── labor_law_2025.pdf          # PDF قانون العمل المصري رقم 14 لسنة 2025 (112 صفحة)
│   │   └── all_legal_articles.csv      # ملف البيانات المصدر (يُقرأ منه الدستور المصري)
│   └── processed\
│       ├── raw_articles.csv            # مخرجات المرحلة 1: 560 مادة خام
│       ├── clean_articles.csv          # مخرجات المرحلة 2: 559 مادة منظفة
│       └── preprocessed_articles.csv   # مخرجات المرحلة 3: النصوص بعد المعالجة المسبقة
├── index\
│   ├── tfidf.pkl                       # فهرس الكلمات (TF-IDF)
│   └── faiss.index                     # فهرس المعنى الدلالي (FAISS)
└── src\
    ├── __init__.py
    ├── config.py                       # كل الإعدادات منظمة في كلاسات (Paths, LLMConfig, SearchConfig...)
    ├── models.py                       # كائنات البيانات البسيطة: Article, SearchMatch, ChatReply
    ├── storage.py                      # دوال القراءة والحفظ الموحدة للمقالات والفهارس وJSON
    ├── arabic_utils.py                 # دوال اللغة العربية المشتركة (التوحيد، التقطيع، Stopwords، ISRIStemmer)
    ├── embedder.py                     # مغلف TextEmbedder لنموذج الـ Embeddings (منفصل عن البحث والفهرسة)
    │
    ├── pipeline\                       # مراحل تجهيز البيانات (Stages 1 -> 4)
    │   ├── extractor.py                # المرحلة 1 (Data Acquisition): استخراج 298 عمل + 262 دستور
    │   ├── regex_rules.py              # تعبيرات Regex الخاصة بضوضاء الـ PDF والـ OCR معزولة في ملف مستقل
    │   ├── cleaner.py                  # المرحلة 2 (Text Cleaning): تنظيف النصوص وحذف الفارغ والمكرر
    │   ├── preprocessor.py             # المرحلة 3 (Preprocessing): تجهيز processed_text و search_text
    │   └── indexer.py                  # المرحلة 4 (Feature Engineering): بناء وحفظ TF-IDF و FAISS
    │
    ├── llm\                            # طبقة نماذج اللغة المفصولة (Decoupled LLM Providers)
    │   ├── base.py                     # الواجهة الأساسية LLMProvider.generate(system_prompt, user_prompt)
    │   ├── ollama_provider.py          # الاتصال بنموذج Ollama المحلي (الافتراضي: qwen3.5:2b)
    │   ├── openai_provider.py          # الاتصال بواجهة OpenAI (الافتراضي: gpt-4o-mini)
    │   └── factory.py                  # دالة create_llm_provider() لاختيار المزود حسب الإعدادات
    │
    ├── rag\                            # محرك الـ RAG وقت المحادثة (Stage 5)
    │   ├── retriever.py                # HybridRetriever: بحث هجين (FAISS 90% + TF-IDF 10% + تعزيز رقم المادة)
    │   ├── prompts.py                  # قوالب الأوامر القانونية وتنسيق الإجابة مع النص المرجعي
    │   └── chatbot.py                  # LegalChatbot: يجمع HybridRetriever مع LLMProvider
    │
    └── metrics\                        # أدوات التقييم (Stage 6)
        ├── bigram_lm.py                # BigramLanguageModel بتنعيم لابلاس لحساب Perplexity
        └── scorers.py                  # مقاييس التصنيف (Accuracy/F1/Confusion Matrix) وBLEU وROUGE
```

---

## كيف يعمل نظام الـ RAG في المشروع؟

1. **التمثيل الرقمي (`TextEmbedder` + `TF-IDF`)**:
   * يحوّل نموذج `intfloat/multilingual-e5-small` نصوص المواد الـ `559` إلى متجهات دلالية بطول `384` داخل `FAISS` (`IndexFlatIP`)، مع فهرس `TF-IDF` ثنائي `1-2 ngrams` لحساب تطابق الجذور العربية بعد الـ Stemming.
2. **الاسترجاع الهجين (`HybridRetriever`)**:
   * يدمج تشابه المعنى من `FAISS` (`90%`) مع تشابه الكلمات من `TF-IDF` (`10%`)، ويعزز الدرجة عند ذكر رقم مادة أو اسم المصدر (`دستور` / `قانون العمل`).
3. **التوليد بالـ LLM (`LegalChatbot` + `LLMProvider`)**:
   * يرسل أعلى مادة قانونية مطابقة (والمادة الثانية إذا كانت قريبة جدًا في الدرجة) إلى المزود المفعّل في `LLMConfig` لصياغة إجابة عربية دقيقة ومقيدة بالنص، ثم يلحق النص القانوني المرجعي أسفل الإجابة لمنع أي هلوسة.

---

## كيفية التبديل بين `Ollama` و`OpenAI`

بفضل فصل طبقة الـ LLM داخل `src/llm/`، لا تحتاج لتعديل أي سطر في كود الشات بوت أو البحث. يمكنك التبديل بطريقتين:

### الطريقة 1: من ملف الإعدادات `src/config.py` (مباشرة)
داخل كلاس `LLMConfig`:
```python
class LLMConfig:
    PROVIDER = os.getenv("LLM_PROVIDER", "openai")  # بدّل "ollama" إلى "openai"
    ...
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "sk-...")
    OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
```

### الطريقة 2: عبر متغيرات البيئة في PowerShell (بدون تعديل الكود)
```powershell
$env:LLM_PROVIDER = "openai"
$env:OPENAI_API_KEY = "sk-your-key-here"
$env:OPENAI_MODEL = "gpt-4o-mini"
streamlit run app.py
```

---

## نتائج التقييم الفعلية (Evaluation Results)

النتائج المقاسة في [`evaluation_results.json`](evaluation_results.json) بعد تشغيل `python evaluate.py` باستخدام **`ollama (qwen3.5:2b)`**:

| المقياس | النتيجة |
| :--- | :--- |
| **نموذج التوليد المستخدم** | `ollama (qwen3.5:2b)` |
| **عدد أسئلة الاختبار** | `16` سؤالًا (10 قانون عمل + 6 دستور) |
| **دقة المادة الأولى (`Top-1 Article Accuracy`)** | **`100.0%`** (`16 / 16`) |
| **استدعاء أعلى 3 مواد (`Top-3 Recall`)** | **`100.0%`** (`16 / 16`) |
| **تصنيف المصدر (`Accuracy / Precision / Recall / F1`)** | **`100.0%`** |
| **مصفوفة الارتباك (`Confusion Matrix`)** | `[[10, 0], [0, 6]]` (`قانون العمل` / `الدستور`) |
| **متوسط `BLEU` (لإجابة الـ RAG)** | **`0.3951`** |
| **متوسط `ROUGE-1`** | **`0.6483`** |
| **متوسط `ROUGE-2`** | **`0.5272`** |
| **متوسط `ROUGE-L`** | **`0.6026`** |
| **متوسط `Perplexity` (Bigram + Add-1)** | **`3290.14`** |

---

## أمثلة أسئلة للتجربة

1. `ما هي مدة إجازة الوضع للعاملة في قانون العمل الجديد؟` *(قانون العمل 2025 - مادة 54)*
2. `ما هي مدة الإجازة السنوية للعامل في السنة الأولى والثانية وبعد عشر سنوات ولذوي الإعاقة؟` *(قانون العمل 2025 - مادة 124)*
3. `ما هو الحد الأقصى لساعات العمل اليومية والأسبوعية؟` *(قانون العمل 2025 - مادة 117)*
4. `ما هو دين الدولة واللغة الرسمية والمصدر الرئيسي للتشريع في الدستور المصري؟` *(الدستور المصري - مادة 2)*
5. `من يُعد طفلاً وفقًا للدستور المصري وما هي حقوقه الأساسية؟` *(الدستور المصري - مادة 80)*
