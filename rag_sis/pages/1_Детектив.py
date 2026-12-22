"""Detective page: predict the murderer from the part of a book already read."""
from __future__ import annotations

import sys
from pathlib import Path

import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.book import FORMATS  # noqa: E402
from src.config import load_config, resolve  # noqa: E402
from src.detective import Detective  # noqa: E402

UPLOAD = "Загрузить свой файл"

st.set_page_config(page_title="Кто убийца?", page_icon="🔎")


@st.cache_resource
def get_detective() -> Detective:
    return Detective(load_config())


@st.cache_resource(max_entries=3, show_spinner="Читаю книгу и строю индекс…")
def get_book(name: str, data: bytes):
    return get_detective().load(name, data)


cfg = load_config()
library = {}
for key, label in (("books_dir", "Книга"), ("samples_dir", "Пример")):
    folder = resolve(cfg["detective"][key])
    for path in sorted(folder.glob("*")) if folder.exists() else []:
        if path.suffix.lower().lstrip(".") in FORMATS:
            library[f"{label} · {path.stem}"] = path

st.title("Кто убийца?")
st.write("Выберите детектив и отметьте, докуда вы дочитали. Модель назовёт подозреваемых только по этой части.")

choice = st.selectbox("Книга", [*library, UPLOAD])
if choice == UPLOAD:
    upload = st.file_uploader("Файл книги", type=list(FORMATS))
    if not upload:
        st.info("Подойдут txt, pdf, epub, fb2 и docx с текстовым слоем.")
        st.stop()
    name, data = upload.name, upload.getvalue()
else:
    name, data = library[choice].name, library[choice].read_bytes()

try:
    book = get_book(name, data)
except Exception as error:
    st.error(f"Не удалось прочитать книгу. {error}")
    st.stop()

percent = st.slider("Прочитано, %", 5, 100, 60, step=5)
cutoff = book.cutoff(percent)
st.caption("Закладка стоит здесь:")
st.text("… " + " ".join(book.text[max(0, cutoff - 220):cutoff].split()))
if percent > 85:
    st.warning("В последних главах обычно уже есть разгадка. Для честного предсказания поставьте закладку раньше.")

if st.button("Предсказать убийцу", type="primary", use_container_width=True):
    st.session_state.pop("case", None)
    bar = st.progress(0.0, "Открываю дело…")
    try:
        result = get_detective().predict(book, cutoff=cutoff, progress=lambda share, text: bar.progress(share, text))
        st.session_state.case = (name, cutoff, result)
    except requests.Timeout:
        st.error("Модель не успела ответить. Попробуйте ещё раз.")
    except requests.ConnectionError:
        st.error("Запустите Ollama и повторите запрос.")
    except requests.HTTPError as error:
        st.error(f"Ошибка Ollama {error.response.status_code}. Проверьте модель командой ollama list.")
    except ValueError as error:
        st.error(str(error))
    bar.empty()

saved = st.session_state.get("case")
if not saved or saved[:2] != (name, cutoff):  # another book or bookmark
    st.stop()
result = saved[2]
st.divider()
if not result["ranking"]:
    st.info("В прочитанной части пока нет подозреваемых. Передвиньте закладку дальше.")
    st.stop()

leader = result["ranking"][0]
st.subheader(f"Главный подозреваемый: {leader['name']}")
st.write(result["reasoning"])
st.caption(f"Жертва: {result['victim'] or 'пока неизвестна'} · прочитано {result['read_percent']}% · {result['latency_s']} с")

for person in result["ranking"]:
    st.progress(person["share"] / 100, f"{person['name']} · {person['share']}%")
    with st.expander(f"Досье: {person['name']}", expanded=person is leader):
        st.write(person["reason"])
        confirmed = "подтверждено" if person["alibi_confirmed"] else "не подтверждено"
        st.markdown(f"**Мотив:** {person['motive']}  \n**Алиби:** {person['alibi']} ({confirmed})  \n"
                    f"**Ложь или оговорка:** {person['lie']}")
        for clue in person["clues"]:
            side = "против" if clue["points"] == "guilty" else "в пользу"
            st.caption(f"Улика {side} подозреваемого · {clue['position']} · {clue['meaning']}")
            st.text(f"«{clue['quote'].strip('«»')}»")
st.caption("Проценты показывают, как модель делит подозрение между людьми. Это не вероятность. "
           "Цитаты проверены по тексту, выводы модели могут быть ошибочными.")
