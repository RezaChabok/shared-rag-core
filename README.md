# هستهٔ مشترک RAG

این بسته، کد مستقل و کم‌وابستگی برای بازیابی متن میان پروژه‌های محلی است. وابستگی زمان اجرا ندارد و روی SQLite/FTS5 موجود در هر پروژه کار می‌کند.

## قابلیت‌ها

- نرمال‌سازی Unicode و یکسان‌سازی ی/ي، ک/ك و نیم‌فاصله برای فارسی و عربی
- قطعه‌بندی محدودشده با هم‌پوشانی و offset دقیق به متن اصلی
- استخراج امن عبارت جست‌وجو و ساخت query لفظی FTS5
- ادغام رتبه‌ها با Reciprocal Rank Fusion (RRF)، بدون مقایسهٔ نمره‌های ناسازگار
- API جست‌وجوی ترکیبی با جست‌وجوی واژگانی اجباری و جست‌وجوی dense اختیاری
- سنجش Recall@K، MRR@K، nDCG@K و نرخ خروجی خالی برای پرسش‌های بی‌پاسخ، بدون وابستگی تازه

## نصب

بعد از clone این مخزن، در venv پروژه:

```bash
python -m pip install .
```

برای توسعهٔ خود هسته، از نصب editable استفاده کنید:

```bash
python -m pip install -e .
```

پروژهٔ بعدی این بسته را به‌عنوان وابستگی نصب می‌کند و adapterهای خودش را به `hybrid_search` می‌دهد. هر adapter باید شناسهٔ پایدار و namespace پروژه را برگرداند و فیلترهای دسترسی را پیش از بازگرداندن نتیجه اعمال کند.

نمونه:

```python
from rag_core import hybrid_search

results = hybrid_search(
    query,
    lexical_search=project_fts_search,
    dense_search=project_vector_search,  # اختیاری
    limit=5,
    candidate_limit=50,
)
```

بدون dense backend، مسیر فقط FTS5 است. با dense backend، RRF رتبه‌ها را ادغام می‌کند. کتابخانه، پایگاه‌داده، دسترسی کاربر، مدل embedding یا vector store را به پروژه تحمیل نمی‌کند.

## ارزیابی بازیابی

برای سنجش آفلاین، `rag_core.evaluation` قرارداد dataset نسخهٔ ۱ را می‌خواند و نتایج هر adapter را با شناسهٔ پایدار سندها امتیاز می‌دهد. هر query باید `id`، `text`، `category`، `answerable` و نگاشت `relevant` داشته باشد؛ درجهٔ ارتباط هر سند از ۱ تا ۳ است. داده‌ها و متن اسناد را هر پروژه در مخزن خودش نگه می‌دارد.

```python
from rag_core.evaluation import evaluate_rankings, load_dataset

dataset = load_dataset("benchmarks/datasets/retrieval-v1.json")
# project_search is the adapter being measured and must return stable doc IDs.
rankings = {
    query["id"]: [row["id"] for row in project_search(query["text"])]
    for query in dataset["queries"]
}
report = evaluate_rankings(dataset, rankings)
```

Recall، MRR و nDCG میانگین macro روی queryهای پاسخ‌پذیر هستند. `empty@K` فقط روی queryهای صریحاً بی‌پاسخ سنجیده می‌شود. شناسه‌های تکراری نتایج یک‌بار شمرده می‌شوند. مجموعه‌های هر پروژه باید مصنوعی یا به‌طور مشخص برای انتشار بی‌خطر شده باشند؛ سنجهٔ بازیابی به‌تنهایی کیفیت پاسخ‌سازی، groundedness یا ایمنی agent را تأیید نمی‌کند.

## تصمیم معماری

SQLite FTS5/BM25 مسیر پیش‌فرض سبک و آفلاین است. برای جست‌وجوی معنایی، dense retrieval یک افزونهٔ اختیاری است؛ وزن مدل یا پایگاه برداری خودکار دانلود/فعال نمی‌شود. ابتدا باید کیفیت آن روی داده و پرسش‌های واقعی هر پروژه سنجیده شود. RRF نمرهٔ خام BM25 را با cosine جمع نمی‌زند؛ فقط رتبه‌ها را ترکیب می‌کند.

پروژه‌ها موتور و قرارداد بازیابی را مشترک می‌کنند اما جدول‌ها، پایگاه‌داده‌ها و مرزهای دسترسی‌شان جدا می‌ماند. این جداسازی، اتصال پروژهٔ جدید را ساده می‌کند و از آمیختن workspace یا دادهٔ خصوصی جلوگیری می‌کند.
