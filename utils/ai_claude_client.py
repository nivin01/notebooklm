from typing import Generator

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

MODEL = "claude-sonnet-4-6"
MAX_TOKENS = 4096

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions based only on the documents provided to you. "
    "Every answer should reference the relevant part of the document. "
    "If the answer is not found in the documents, say so clearly and do not guess."
)


class ClaudeClient:
    def __init__(self, api_key: str):
        self.llm = ChatAnthropic(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            anthropic_api_key=api_key,
        )

    def stream_answer(
        self, document_text: str, question: str, chat_history: list
    ) -> Generator[str, None, None]:
        # Build the message list starting with the system prompt + document
        messages = [
            SystemMessage(
                content=f"{SYSTEM_PROMPT}\n\n<document>\n{document_text}\n</document>"
            )
        ]

        # Replay conversation history
        for turn in chat_history:
            if turn["role"] == "user":
                messages.append(HumanMessage(content=turn["content"]))
            else:
                messages.append(AIMessage(content=turn["content"]))

        # Add the current question
        messages.append(HumanMessage(content=question))

        # Stream response chunk by chunk
        for chunk in self.llm.stream(messages):
            yield chunk.content
