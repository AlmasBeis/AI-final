"""Streamlit demo: question -> answer + sources. Run: streamlit run app.py"""
from __future__ import annotations

import csv
from datetime import datetime

import requests
import streamlit as st

from src.config import chunks_path, load_config, resolve
from src.pipeline import RAGPipeline
from src.retrieve import METHODS

ALL = "Все предметы"
NAMES = {"CSE2378": "Game Programming Patterns", "CSM": "Cyber Security Management",
         "PaDP": "Privacy and Data Protection", "NLP": "Natural Language Processing",
         "PP1": "Programming Principles I"}
EXAMPLES = {
    "CSE2378": "Какой курс указан в качестве пререквизита?",
    "CSM": "What topic is scheduled for week 7 of CSM and why is the administrator’s work continuous?",
    "PaDP": "Разрешён ли генеративный ИИ по правилам PaDP?",
    "NLP": "What is retrieval-augmented generation?",
    "PP1": "Что возвращают s.size() и s.length() для строки в C++?",
}

st.set_page_config(page_title="SyllabusRAG · Вопросы по курсам", page_icon="📚")


@st.cache_resource
def get_pipeline(cfg: dict, chunks_modified: int) -> RAGPipeline:
    # Invalidate cached Chroma and BM25 references when the corpus is rebuilt.
    return RAGPipeline(cfg)


def log(res: dict, course: str) -> None:
    path = resolve(pipe.cfg["paths"]["app_log"])
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "system", "course", "question", "answer", "sources", "latency_s"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), res["system"], course, res["question"],
                    res["answer"], "; ".join(f"{s['course']}/{s['file']}:{s['page']}" for s in res["sources"]), res["latency_s"]])


def choose_example(code):
    st.session_state.subject = code
    st.session_state.question = EXAMPLES[code]
    st.session_state.pop("last", None)


cfg = load_config()
chunks = chunks_path(cfg, cfg["chunking"]["chunk_size"])
pipe = get_pipeline(cfg, chunks.stat().st_mtime_ns if chunks.exists() else 0)
st.caption("SYLLABUS RAG   /   БИБЛИОТЕКА КУРСОВ")
st.title("Вопросы по курсам")
st.write("Спросите о лекции, задании или правилах курса на русском или английском языке.")
courses = [ALL]
try:
    courses += pipe.retriever.courses()
except Exception as e:
    st.error(f"Индекс недоступен. Запустите python -m src.rebuild и перезапустите приложение. {e}")
    st.stop()

st.caption("Выберите готовый пример или напишите свой вопрос")
examples = [code for code in EXAMPLES if code in courses]
for start in range(0, len(examples), 3):
    row = examples[start:start + 3]
    for col, code in zip(st.columns(len(row)), row):
        col.button(NAMES[code], on_click=choose_example, args=(code,), use_container_width=True)

with st.sidebar:
    st.subheader("Настройки")
    mode = st.radio("Режим", ["RAG", "Без материалов"])
    method = st.selectbox("Поиск", METHODS, disabled=mode != "RAG",
                          index=METHODS.index(pipe.cfg["retrieval"].get("method", "dense")))
    k = st.slider("Фрагментов на запрос", 1, 10, pipe.cfg["retrieval"]["top_k"], disabled=mode != "RAG")
    save = st.checkbox("Сохранять вопросы и ответы в локальный CSV")
    st.caption(f"Локальная модель · {pipe.cfg['llm']['model']}")
    st.caption("Первый ответ может занять около минуты. Для проверки оценки или срока откройте цитату.")

course = st.selectbox("Предмет", courses, key="subject", disabled=mode != "RAG",
                      format_func=lambda c: f"{c} · {NAMES[c]}" if c in NAMES else c)
with st.form("ask"):
    question = st.text_input("Ваш вопрос", key="question", placeholder="Например, сколько баллов даёт финальный экзамен?")
    submitted = st.form_submit_button("Получить ответ", type="primary", use_container_width=True)
if submitted:
    st.session_state.pop("last", None)
    if not question.strip():
        st.info("Введите вопрос или выберите пример выше.")
        st.stop()
    with st.spinner("Готовлю ответ…"):
        try:
            res = pipe.answer(question.strip(), use_retrieval=(mode == "RAG"),
                              course=None if course == ALL else course, k=k, method=method)
        except requests.Timeout:
            st.error("Модель не успела ответить. Попробуйте уменьшить число фрагментов.")
            st.stop()
        except requests.ConnectionError:
            st.error("Запустите Ollama и повторите запрос.")
            st.stop()
        except requests.HTTPError as error:
            st.error(f"Ошибка Ollama {error.response.status_code}. Проверьте модель командой ollama list.")
            st.stop()
    if save:
        log(res, course)
    st.session_state.last = (res, course, method, k)

if "last" in st.session_state:
    res, selected, search, depth = st.session_state.last
    st.divider()
    st.subheader("Ответ")
    st.caption(res["question"])
    st.markdown(res["answer"])
    info = f"{selected} · {search} · top-{depth}" if res["system"] == "rag" else "Без материалов"
    st.caption(f"{info} · {res['latency_s']} с")
    if res["steps"]:
        with st.expander("Шаги поиска"):
            for i, step in enumerate(res["steps"], 1):
                st.caption(f"{i} · {step['scope']} · {step['hits']} passages · {step['status']}")
                st.text(step["query"])
    if res["status"] == "invalid_evidence":
        st.warning("Цитату не удалось проверить. Ниже можно прочитать найденные фрагменты.")
    if res["evidence"]:
        with st.expander("Цитаты из материалов", expanded=True):
            for item in res["evidence"]:
                st.caption(item["citation"])
                st.text(item["quote"])
    if res["sources"]:
        st.subheader("Найденные фрагменты")
        for i, s in enumerate(res["sources"], start=1):
            with st.expander(f"[{i}] {s['course']} / {s['file']}, p. {s['page']} · score {s['score']:.2f}"):
                st.write(s["text"])
