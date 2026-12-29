"""
LangChain chat model backed by the GitHub Copilot SDK.

Each call opens a short-lived Copilot session with tools disabled and the
system prompt replaced by the system messages of the LangChain prompt, so the
model behaves as a plain chat completion. Authentication relies on the local
GitHub Copilot login (or GITHUB_TOKEN / COPILOT_GITHUB_TOKEN).
"""

import asyncio
import threading
from typing import Any, List, Optional

from copilot import CopilotClient
from copilot.session import PermissionHandler
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr


class _CopilotRuntime:
    """Owns a background event loop and a single started CopilotClient."""

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        self._client: Optional[CopilotClient] = None

    def run(self, coro, timeout: float):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout)

    async def get_client(self) -> CopilotClient:
        if self._client is None:
            client = CopilotClient(mode="coding-agent")
            await client.start()
            self._client = client
        return self._client

    def close(self) -> None:
        if self._loop.is_closed():
            return
        if self._client is not None:
            try:
                self.run(self._client.stop(), timeout=15)
            except Exception:
                pass
            self._client = None
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)


_runtime: Optional[_CopilotRuntime] = None
_runtime_lock = threading.Lock()


def _get_runtime() -> _CopilotRuntime:
    global _runtime
    with _runtime_lock:
        if _runtime is None:
            _runtime = _CopilotRuntime()
        return _runtime


def shutdown_copilot() -> None:
    """Stop the shared Copilot client; call before the interpreter exits."""
    global _runtime
    with _runtime_lock:
        runtime, _runtime = _runtime, None
    if runtime is not None:
        runtime.close()


def _render_transcript(messages: List[BaseMessage]) -> str:
    parts = []
    for message in messages:
        role = {"human": "User", "ai": "Assistant"}.get(message.type, message.type.capitalize())
        parts.append(f"{role}: {message.content}")
    return "\n\n".join(parts)


class ChatCopilot(BaseChatModel):
    """Chat model that delegates generation to the GitHub Copilot SDK."""

    model: str = "auto"
    timeout: float = 300

    _runtime: _CopilotRuntime = PrivateAttr(default_factory=_get_runtime)

    @property
    def _llm_type(self) -> str:
        return "github-copilot-sdk"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model": self.model}

    async def _complete(self, system: str, prompt: str) -> str:
        client = await self._runtime.get_client()
        session_kwargs: dict[str, Any] = {
            "model": self.model,
            "tools": {"available_tools": []},
            "permissions": {"on_request": PermissionHandler.approve_all},
        }
        if system:
            session_kwargs["system_message"] = {"mode": "replace", "content": system}

        async with await client.create_session(**session_kwargs) as session:
            event = await session.send_and_wait(prompt, timeout=self.timeout)
        return (event.data.content or "") if event else ""

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        system = "\n\n".join(str(m.content) for m in messages if isinstance(m, SystemMessage))
        conversation = [m for m in messages if not isinstance(m, SystemMessage)]
        prompt = (
            conversation[0].content
            if len(conversation) == 1
            else _render_transcript(conversation)
        )

        text = self._runtime.run(self._complete(system, str(prompt)), timeout=self.timeout + 30)

        if stop:
            for token in stop:
                text = text.split(token)[0]

        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])
