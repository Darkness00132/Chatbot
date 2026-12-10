import streamlit as st

from src.config import UIConfig
from src.rag import LegalChatbot

st.set_page_config(
    page_title=UIConfig.TITLE,
    page_icon="⚖️",
    layout="centered",
)

st.markdown(
    """
    <style>
    .stApp, .stChatMessage, .stChatInput {
        direction: rtl;
        text-align: right;
    }
    .stChatMessage p, .stChatMessage li {
        direction: rtl;
        text-align: right;
        line-height: 1.8;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_chatbot() -> LegalChatbot:
    bot = LegalChatbot()
    bot.llm.warmup()
    return bot


st.title(UIConfig.TITLE)
st.caption(UIConfig.SUBTITLE)

chatbot = load_chatbot()

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": UIConfig.WELCOME_MESSAGE}]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_question = st.chat_input(UIConfig.INPUT_PLACEHOLDER)
if user_question:
    st.session_state.messages.append({"role": "user", "content": user_question})
    with st.chat_message("user"):
        st.markdown(user_question)

    with st.chat_message("assistant"):
        try:
            with st.spinner(UIConfig.LOADING_TEXT):
                reply = chatbot.ask(user_question)
            st.markdown(reply.answer)
            st.session_state.messages.append({"role": "assistant", "content": reply.answer})
        except RuntimeError as error:
            st.error(str(error))
