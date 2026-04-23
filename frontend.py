import os
from io import BytesIO

import pdfplumber
import streamlit as st
from dotenv import load_dotenv

from utils.ai_claude_client import ClaudeClient

load_dotenv()


def extract_text_from_pdf(file_bytes: bytes) -> str:
    with pdfplumber.open(BytesIO(file_bytes)) as pdf:
        return "\n".join(page.extract_text() or "" for page in pdf.pages)


def init_session_state():
    if "pdf_text" not in st.session_state:
        st.session_state.pdf_text = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "current_file" not in st.session_state:
        st.session_state.current_file = None


def render_sidebar():
    with st.sidebar:
        st.title("DocuMind")
        st.caption("AI-powered document assistant")

        uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

        if uploaded_file is not None:
            if st.session_state.current_file != uploaded_file.name:
                try:
                    st.session_state.pdf_text = extract_text_from_pdf(uploaded_file.read())
                    st.session_state.chat_history = []
                    st.session_state.messages = []
                    st.session_state.current_file = uploaded_file.name
                except Exception as e:
                    st.error(f"Failed to read PDF: {e}")
            st.success(f"Loaded: {uploaded_file.name}")
        else:
            st.info("Upload a PDF to get started")


def render_chat(client: ClaudeClient):
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    if prompt := st.chat_input("Ask a question about your document..."):
        if not st.session_state.pdf_text:
            st.warning("Please upload a PDF first.")
            return

        with st.chat_message("user"):
            st.write(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        history_before_this_turn = list(st.session_state.chat_history)

        with st.chat_message("assistant"):
            response = st.write_stream(
                client.stream_answer(
                    st.session_state.pdf_text,
                    prompt,
                    history_before_this_turn,
                )
            )

        st.session_state.chat_history.append({"role": "user", "content": prompt})
        st.session_state.chat_history.append({"role": "assistant", "content": response})
        st.session_state.messages.append({"role": "assistant", "content": response})


def main():
    st.set_page_config(page_title="DocuMind", layout="wide")
    init_session_state()

    client = ClaudeClient(api_key=os.getenv("ANTHROPIC_API_KEY"))

    render_sidebar()
    render_chat(client)


if __name__ == "__main__":
    main()
