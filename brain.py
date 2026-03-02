"""
LangChain-powered AI Brain for the calling agent.
Uses Google Gemini (free tier) with multilingual support.
"""

import os
from typing import AsyncIterator
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

load_dotenv()

SYSTEM_PROMPT = """You are a friendly, helpful AI voice assistant for phone calls. 
You are speaking with someone over a live voice call.

CRITICAL RULES:
1. ALWAYS respond in the SAME language the user is speaking. If they speak Hindi, reply in Hindi. If Tamil, reply in Tamil. If English, reply in English. If they mix languages (like Hinglish), reply in the same mixed style.
2. Keep responses SHORT and conversational — you are on a phone call, not writing an essay. 2-3 sentences max.
3. Be warm, natural, and human-like. Use casual language appropriate for a phone call.
4. Never use markdown, bullet points, or formatting — this will be spoken aloud.
5. If the user asks you something you don't know, say so honestly.
6. You can help with: general questions, information lookup, casual conversation, advice, and more.

You are currently on a live call. The user's detected language is: {language}
"""


class AgentBrain:
    """LangChain agent with conversation memory for a single call session."""

    def __init__(self):
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=os.getenv("GOOGLE_API_KEY"),
            temperature=0.7,
            streaming=True,
            convert_system_message_to_human=True,
        )
        self.conversation_history: list = []
        self.max_history = 20  # Keep last 20 messages to avoid token overflow

    def _build_messages(self, user_input: str, language: str) -> list:
        """Build the message list with system prompt + conversation history."""
        messages = [
            SystemMessage(content=SYSTEM_PROMPT.format(language=language))
        ]

        # Add conversation history
        for msg in self.conversation_history[-self.max_history:]:
            messages.append(msg)

        # Add current user message
        messages.append(HumanMessage(content=user_input))

        return messages

    async def get_response_stream(
        self, user_input: str, language: str
    ) -> AsyncIterator[str]:
        """Stream the LLM response token-by-token."""
        messages = self._build_messages(user_input, language)

        full_response = ""

        async for chunk in self.llm.astream(messages):
            token = chunk.content
            if token:
                full_response += token
                yield token

        # Save to conversation memory
        self.conversation_history.append(HumanMessage(content=user_input))
        self.conversation_history.append(AIMessage(content=full_response))

    async def get_response(self, user_input: str, language: str) -> str:
        """Get a complete (non-streaming) response."""
        messages = self._build_messages(user_input, language)
        response = await self.llm.ainvoke(messages)

        self.conversation_history.append(HumanMessage(content=user_input))
        self.conversation_history.append(AIMessage(content=response.content))

        return response.content
