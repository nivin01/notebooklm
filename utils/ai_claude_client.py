from typing import Generator
import anthropic

MODEL = "claude-sonnet-4-6"
MAX_TOKENS = 4096

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions based on only the documents that are provided to you." \
    "Every answer you give should be based on the documents provided, and you should not use any outside knowledge " \
    "or information that is not contained in the documents. When answering questions, mention which part of the document your answer" \
    "comes from. If the answer is not found in the documents, say so clearly and do not guess." \
       
)

class ClaudeClient:
    def __init__(self, api_key: str):
        self.client = anthropic.Anthropic(api_key=api_key)
    def _build_messages(self, document_text: str, chat_history: list) -> list:
        messages = [{"role": "system", "content": 
                     [{"type": "text", "text": (f"<document>\n{document_text}\n\n\n I've uploaded a document." 
                                                "Answer my questions based on its content."), "cache_control": {"type": "ephemeral"}}]},
                                                {"role": "assistant", "content": "I've read the document and ready to answer questions."}]
        for turn in chat_history:
            messages.append(turn)
        return messages
    def stream_answer(self, document_text: str, question: str, chat_history: list) -> Generator[str, None, None]:
        messages = self._build_messages(document_text, chat_history)
        messages.append({"role": "user", "content": question})
        with self.client.messages.stream(model = MODEL, max_tokens = MAX_TOKENS, system= SYSTEM_PROMPT, messages = messages) as stream:
            for text in stream.text_stream:
                yield text
