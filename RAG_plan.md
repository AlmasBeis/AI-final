# План: RAG-система ответов на вопросы по материалам курсов (SIS Endterm)

## Context
Презентация «RAG_SIS_Proposal_with_Architecture» описывает проект: QA-система по учебным материалам (силлабусы, лекции, раздаточные материалы). Исследовательский вопрос: **повышает ли RAG точность ответов LLM по сравнению с той же LLM без retrieval?**
Нужно: (1) собрать данные, (2) построить RAG-пайплайн, (3) сделать baseline без retrieval, (4) провести оценку по 5 метрикам, (5) сделать демо в Streamlit.
Стек из презентации: Python 3.11, PyMuPDF + python-docx, LangChain text splitter, sentence-transformers `multilingual-e5`, ChromaDB, Qwen2.5-7B через Ollama, Streamlit, pandas, config.yaml.

---

## Часть 1. Какие данные нужны

### 1.1 Корпус документов (база знаний)
| Что | Детали |
|---|---|
| Типы | Силлабусы, слайды/конспекты лекций, раздаточные материалы, правила оценивания, расписания дедлайнов |
| Форматы | PDF, DOCX (сканы — либо OCR, либо исключить) |
| Объём (рекомендация) | 3–5 курсов, ~30–80 документов, ~500–1500 страниц — достаточно для осмысленного Recall@k |
| Язык | EN / RU / смешанный — `multilingual-e5` покрывает оба |
| Доступ | Собственные курсы участников; **получить разрешение преподавателей** (заполнить в слайде 6) |
| Обязательно | В силлабусах должны быть конкретные факты (даты, веса оценок, политики), которых LLM «не знает» — именно на них RAG выигрывает у baseline |

Структура хранения:
```
data/raw/<course_code>/<file>.pdf|.docx
data/processed/chunks.jsonl   # text, course, file, page, chunk_id
```

### 1.2 Тестовый набор (Week 10)
`data/eval/questions.csv`, 30–50 вопросов (лучше ~50 для статистики):
| колонка | пример |
|---|---|
| `id` | q01 |
| `course` | CS501 |
| `question` | Какой вес у Attestation 1? |
| `reference_answer` | 30% итоговой оценки |
| `source_file` | CS501_syllabus.pdf |
| `source_page` | 3 |
| `type` | factual / definition / policy / multi-hop / unanswerable |

Рекомендации по составу: ~40% факты из силлабуса (даты, веса), ~30% определения из лекций, ~15% вопросы с перефразом («midterm» vs «Attestation 1»), ~10% multi-hop (два документа), ~5% «нет ответа в материалах» (проверка отказа). Вопросы пишут разные участники; reference-ответ и страницу проверяет второй человек.

### 1.3 Данные, которые порождает система
- `results/runs/<run_id>.csv`: id, system (rag/baseline), answer, retrieved_chunks (file,page), latency_s
- Ручная разметка: `correct` (0/1), `citation_supports` (0/1), `unsupported_claim` (0/1) — два аннотатора, спорные случаи обсуждаются.

---

## Часть 2. Как сделать RAG — пошагово

### Структура проекта
```
rag_sis/
  config.yaml          # пути, модели, chunk_size, overlap, top_k, temperature=0
  requirements.txt
  src/
    ingest.py          # парсинг PDF/DOCX → страницы + метаданные
    chunk.py           # разбиение на чанки с overlap
    index.py           # эмбеддинги + запись в ChromaDB
    retrieve.py        # запрос → top-k чанков
    generate.py        # промпт + вызов Ollama (rag / baseline)
    pipeline.py        # answer(question, use_retrieval=True)
    evaluate.py        # прогон тест-сета, метрики
  app.py               # Streamlit
  data/ ...  results/ ...
```

### Шаг 1 — Окружение (Week 8)
- `ollama pull qwen2.5:7b-instruct`; `pip install pymupdf python-docx langchain-text-splitters sentence-transformers chromadb streamlit pandas pyyaml`
- Зафиксировать модели в `config.yaml` (`intfloat/multilingual-e5-base` или `-large`).

### Шаг 2 — Парсинг (`ingest.py`)
- PDF: `fitz.open()` → по страницам `page.get_text()`, сохраняем `{course, file, page, text}`.
- DOCX: python-docx по параграфам и таблицам; страниц нет → использовать номер раздела/заголовок как «page».
- Очистка: удалить повторяющиеся колонтитулы (строки, встречающиеся на >50% страниц файла), номера страниц, пустые строки; таблицы — в строки «ячейка | ячейка».
- Сканы: если текста < 50 символов на странице → пометить; OCR (pytesseract) по желанию или исключить.

### Шаг 3 — Чанкинг (`chunk.py`)
- `RecursiveCharacterTextSplitter` по токенам, размер 300/400/500, overlap ~15%.
- Чанкинг внутри страницы (чтобы цитата = одна страница); метаданные копируются в каждый чанк.
- Вручную просмотреть ~20 чанков (слайд 5, пункт 02).

### Шаг 4 — Индексация (`index.py`)
- e5 требует префиксы: `"passage: " + text` при индексации, `"query: " + q` при поиске.
- ChromaDB `PersistentClient`, коллекция на конфигурацию чанкинга (`chunks_400`), cosine distance, метаданные course/file/page.

### Шаг 5 — Retrieval (`retrieve.py`)
- top_k = 5 (сравнить 3/5/8). Опционально фильтр `where={"course": ...}`, если пользователь выбрал курс в UI.

### Шаг 6 — Генерация (`generate.py`)
- Ollama API (`/api/chat`), temperature 0, одна модель для обоих режимов.
- RAG-промпт: «Отвечай только по приведённым фрагментам. Если ответа нет — скажи "В материалах нет ответа". Указывай [file, p.N]». Фрагменты нумеруются с file/page.
- Baseline: тот же системный промпт без блока контекста (только вопрос) — retrieval единственное отличие.

### Шаг 7 — Streamlit (`app.py`)
- Поле вопроса, выбор курса, переключатель RAG/baseline, ответ + раскрываемый список источников (file, page, фрагмент), время ответа; каждая сессия логируется в CSV.

### Шаг 8 — Пилот (Week 11)
- 10 вопросов: сравнить chunk size 300/400/500 и top_k по Recall@k, починить парсинг и промпт. **После этого заморозить config.yaml** (git tag).

### Шаг 9 — Финальная оценка (`evaluate.py`)
| Метрика | Как считать |
|---|---|
| Answer accuracy (главная) | доля `correct`=1 vs reference, RAG и baseline |
| Recall@k | reference (file,page) ∈ top-k — автоматически |
| Citation correctness | доля цитат, поддерживающих ответ (ручная) |
| Unsupported answers | доля ответов с утверждениями вне материалов, оба режима |
| Response time | медиана latency_s |
- Значимость разницы accuracy: тест Макнемара (парные ответы на одни и те же вопросы).
- Error analysis для ошибок RAG: retrieval miss (нет в top-k) / generation error / LLM знала и без RAG.

### Шаг 10 — Отчёт
Таблица метрик, график accuracy RAG vs baseline, 3–5 примеров (удачных и ошибочных), выводы по исследовательскому вопросу.

---

## Распределение по ролям (5 человек, предложение)
- Данные и разрешения + тест-сет: 2 человека
- Ingest/chunk/index: 1
- Retrieval/generation/pipeline + Ollama: 1
- Streamlit + evaluate.py + отчёт: 1

## Verification
1. `python src/ingest.py && python src/index.py` → в Chroma число чанков > 0, у каждого есть course/file/page.
2. Вручную 5 вопросов через `pipeline.answer()` — цитаты указывают на реальную страницу.
3. `python src/evaluate.py --config config.yaml` → CSV с результатами для обоих режимов и сводная таблица 5 метрик.
4. `streamlit run app.py` — вопрос → ответ + источники за < ~10 с на ноутбуке.
