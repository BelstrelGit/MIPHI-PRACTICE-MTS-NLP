"""Streamlit demo for the telecom triage pipeline.

Запуск: streamlit run app.py
"""

import json
import os
from pathlib import Path

import streamlit as st

from pipeline import TicketTriage

MODELS = Path("checkpoints")
ARTICLES = Path("data/kb/articles.json")
GENERATION_MODE = os.environ.get("TELECOM_GENERATION_MODE", "free")
if GENERATION_MODE not in ("free", "controlled"):
    raise ValueError("TELECOM_GENERATION_MODE must be free or controlled")
EXAMPLES = [
    "My mobile data stopped working after I changed my SIM card. I need it for work tomorrow.",
    "I was charged 45 dollars extra this month and nobody can explain what for.",
    "I am travelling to Germany next week and I want to make sure my phone works there.",
    "My calls keep dropping and the internet is very slow. I called three times already.",
    "Someone accessed my account and changed my password. I am worried.",
    "Can you tell me the weather in Berlin tomorrow?",
    "Please cancel my Netflix subscription.",
]


@st.cache_resource(show_spinner="Загружаю модели...")
def load_pipeline() -> TicketTriage:
    if GENERATION_MODE == "controlled":
        from controlled_rag import ControlledTicketTriage
        return ControlledTicketTriage(models_dir=MODELS, articles_path=ARTICLES)
    return TicketTriage(models_dir=MODELS, articles_path=ARTICLES)


def render(result) -> None:
    left, right = st.columns([1, 1])

    with left:
        st.subheader("Разбор обращения")
        st.metric("intent", result.intent)
        st.metric("sub-intent", result.sub_intent)
        st.metric("sentiment", result.sentiment)
        label = "high" if result.high_urgency else result.urgency
        st.metric("urgency", label)
        if result.entities:
            st.write("**Сущности**")
            st.write(", ".join(f"{item['text']} ({item['type']})" for item in result.entities))
        else:
            st.write("**Сущности** — не найдены")

    with right:
        st.subheader("Статьи базы знаний")
        for index, article in enumerate(result.articles):
            marker = " ← выбрана" if article["article_id"] == result.chosen_article else ""
            st.write(f"{index + 1}. {article['title']} · сходство {article['score']}{marker}")

        st.subheader("Черновик ответа")
        if result.answerable and result.draft:
            st.success(result.draft)
            st.caption(f"Основание: {result.reason}")
        else:
            st.warning("Отказ: подходящей статьи не нашлось.")
            if result.reason:
                st.caption(result.reason)


def main() -> None:
    st.set_page_config(page_title="Telecom triage", page_icon="📞", layout="wide")
    st.title("Помощник оператора поддержки")
    st.caption("Классификация → сущности → поиск по базе знаний → черновик с опорой на статью")

    with st.sidebar:
        st.header("Примеры")
        picked = st.selectbox("Готовые обращения", ["—"] + EXAMPLES)
        st.divider()
        st.caption("Режим: контролируемая генерация, Qwen3.5-4B" if GENERATION_MODE == "controlled"
                   else "Режим: исходная свободная генерация")

    default = "" if picked == "—" else picked
    text = st.text_area("Сообщение клиента", value=default, height=120,
                        placeholder="Например: my data stopped after I changed my SIM")

    if st.button("Разобрать", type="primary", disabled=not text.strip()):
        with st.spinner("Считаю..."):
            result = load_pipeline().run(text)
        render(result)
        with st.expander("JSON результата"):
            st.json(json.loads(json.dumps(result.as_dict(), ensure_ascii=False)))


if __name__ == "__main__":
    main()
