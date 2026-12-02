from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import compose_answer, estimate_tokens, extract_profile_updates, merge_facts
from model_provider import build_chat_model, input_tokens_from_usage, message_text

# ---------------------------------------------------------------------------
# Bonus B3: helper gọi model thật, dùng chung cho Baseline và Advanced
# ---------------------------------------------------------------------------

LIVE_STYLE_INSTRUCTION = (
    "Bạn là trợ lý AI. Trả lời bằng tiếng Việt, ngắn gọn (tối đa 3 bullet). "
    "Nếu người dùng chỉ chia sẻ thông tin thì xác nhận ngắn gọn trong một câu. "
    "Nếu được hỏi về người dùng mà không có thông tin thì nói rõ là chưa biết, không bịa."
)

_last_live_call = 0.0


def invoke_live(chat_model, messages: list) -> tuple[str, int | None]:
    """Gọi chat model với giãn nhịp + retry khi bị rate limit (429 / quota).

    - `LIVE_MIN_INTERVAL_SEC` (mặc định 4s ~ 15 request/phút) giữ dưới giới hạn RPM của free tier.
    - Lỗi rate limit: chờ lũy thừa (10s, 20s, 40s...) tối đa `LIVE_MAX_RETRIES` lần (mặc định 4).
    Trả về (text, input_tokens provider báo về hoặc None).
    """

    global _last_live_call
    min_interval = float(os.getenv("LIVE_MIN_INTERVAL_SEC", "4"))
    retries = int(os.getenv("LIVE_MAX_RETRIES", "4"))
    for attempt in range(retries + 1):
        wait = _last_live_call + min_interval - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        try:
            _last_live_call = time.monotonic()
            reply = chat_model.invoke(messages)
            return message_text(reply).strip(), input_tokens_from_usage([reply])
        except Exception as exc:  # SDK mỗi provider ném lớp lỗi khác nhau
            text = f"{type(exc).__name__}: {exc}".lower()
            rate_limited = any(k in text for k in ("429", "rate", "quota", "resource_exhausted", "resourceexhausted"))
            if not rate_limited or attempt == retries:
                raise
            time.sleep(10 * 2**attempt)
    raise RuntimeError("unreachable")


def to_langchain_messages(system_text: str, history: list[dict[str, str]]) -> list:
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

    messages = [SystemMessage(content=system_text)]
    for item in history:
        cls = HumanMessage if item["role"] == "user" else AIMessage
        messages.append(cls(content=item["content"]))
    return messages


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0
    # Fact rút ra từ chính thread này (chỉ nằm trên RAM, mất khi sang thread mới).
    facts: dict[str, str] = field(default_factory=dict)
    # Bonus B3: input tokens do provider báo về (chỉ có ở live mode).
    live_input_tokens: int = 0


class BaselineAgent:
    """Agent A: chỉ nhớ trong một thread.

    - Mỗi `thread_id` có một `SessionState` riêng trên RAM.
    - Không có `User.md`: thread mới = trí nhớ trống, kể cả cùng user.
    - Prompt mỗi lượt = TOÀN BỘ lịch sử thread (không nén), nên tăng dần theo độ dài hội thoại.
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        # Bonus B3: chỉ bật live khi KHÔNG ép offline và config có provider + credentials.
        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả về dict có `response` (str). Offline xác định; live là bonus B3."""

        if self.langchain_agent is not None:
            return self._reply_live(thread_id, message)
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def live_input_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.live_input_tokens if session else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())

        # 1. Lưu message của user vào lịch sử thread.
        session.messages.append({"role": "user", "content": message})

        # 2. Prompt lượt này = toàn bộ lịch sử thread (đã gồm message hiện tại, đếm đúng 1 lần).
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        session.prompt_tokens_processed += prompt_tokens

        # 3. "Đọc" lịch sử thread: rút fact từ message user (chỉ trong thread này).
        updates = extract_profile_updates(message, self.config.confidence_threshold)
        session.facts = merge_facts(session.facts, updates)

        # 4. Sinh câu trả lời bằng hàm dùng chung với Advanced.
        response = compose_answer(message, session.facts, updates)

        # 5. Lưu câu trả lời và cộng token hội thoại (user + assistant, mỗi thứ 1 lần).
        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)

        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _reply_live(self, thread_id: str, message: str) -> dict[str, Any]:
        """Bonus B3: cùng phạm vi nhớ (chỉ lịch sử thread), nhưng câu trả lời do model thật sinh."""

        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        # Prompt = system + toàn bộ lịch sử thread; đo bằng CÙNG estimator để so với offline.
        prompt_tokens = estimate_tokens(LIVE_STYLE_INSTRUCTION) + sum(
            estimate_tokens(m["content"]) for m in session.messages
        )
        session.prompt_tokens_processed += prompt_tokens

        response, provider_input = invoke_live(
            self.langchain_agent, to_langchain_messages(LIVE_STYLE_INSTRUCTION, session.messages)
        )
        session.live_input_tokens += provider_input or 0

        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        return {
            "response": response,
            "prompt_tokens": prompt_tokens,
            "provider_input_tokens": provider_input,
            "mode": "live",
        }

    def _maybe_build_langchain_agent(self):
        """Bonus B3: chat model của provider trong config (openai/gemini/anthropic/ollama/...).

        Không dùng agent/tool ở đây: Baseline chỉ cần model sinh câu trả lời từ lịch sử thread;
        lịch sử do chính agent giữ (tương đương InMemorySaver theo thread).
        """

        return build_chat_model(self.config.model)
