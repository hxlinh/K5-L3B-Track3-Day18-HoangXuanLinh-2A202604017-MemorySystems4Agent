from __future__ import annotations

import json
import sys
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import estimate_tokens


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Đọc dataset JSON (list conversation: id, user_id, turns, recall_questions)."""

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path} phải là một list conversation")
    return data


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def _hits(answer: str, expected: list[str]) -> int:
    normalized = _norm(answer)
    return sum(1 for item in expected if _norm(item) in normalized)


def recall_points(answer: str, expected: list[str]) -> float:
    """Đủ mọi chuỗi kỳ vọng = 1, có một phần = 0.5, không có (hoặc expected rỗng) = 0."""

    if not expected:
        return 0.0
    hits = _hits(answer, expected)
    if hits == len(expected):
        return 1.0
    return 0.5 if hits > 0 else 0.0


_UNKNOWN_MARKERS = ("chưa có thông tin", "không biết", "chưa rõ", "không nhớ")
CONCISE_TOKENS = 80
VERBOSE_TOKENS = 160


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Điểm chất lượng heuristic 0–5 (KHÔNG phải đánh giá ngữ nghĩa của model thật).

    - Câu trả lời rỗng -> 0.
    - Độ phủ (0–3): 3 × (số chuỗi kỳ vọng xuất hiện / tổng số chuỗi kỳ vọng).
    - Dứt khoát (0–1): +1 nếu không chứa cụm "chưa có thông tin" / "không biết" / "chưa rõ" / "không nhớ".
    - Ngắn gọn (0–1): +1 nếu <= 80 token ước lượng, +0.5 nếu <= 160, 0 nếu dài hơn.
    """

    if not (answer or "").strip():
        return 0.0
    coverage = _hits(answer, expected) / len(expected) if expected else 0.0
    score = 3 * coverage
    if not any(marker in _norm(answer) for marker in _UNKNOWN_MARKERS):
        score += 1
    tokens = estimate_tokens(answer)
    score += 1 if tokens <= CONCISE_TOKENS else 0.5 if tokens <= VERBOSE_TOKENS else 0
    return round(min(max(score, 0.0), 5.0), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Chạy một agent qua toàn bộ conversation của một suite theo giao thức thống nhất.

    1. Mỗi conversation: nạp toàn bộ `turns` vào một training thread riêng.
    2. Ngay sau đó hỏi từng câu recall, MỖI CÂU một thread mới chưa có message.
       Chỉ chuỗi `question` đi vào agent; `expected_contains` chỉ dùng để chấm.
    3. Cộng token / prompt / compaction của MỌI thread (training + recall).
    4. Memory growth = tổng (kích thước profile sau - trước) của mọi user trong suite.
    """

    users = sorted({conv["user_id"] for conv in conversations})
    size_before = {user: agent.memory_file_size(user) for user in users}

    threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for index, conv in enumerate(conversations):
        user_id = conv["user_id"]
        # Tiền tố số thứ tự đảm bảo thread không trùng kể cả khi dataset lặp id.
        conv_key = f"{index:03d}-{conv.get('id', 'conv')}"

        train_thread = f"{conv_key}::train"
        threads.append(train_thread)
        for turn in conv["turns"]:
            agent.reply(user_id, train_thread, turn)

        for q_index, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{conv_key}::recall-{q_index}"
            threads.append(recall_thread)
            answer = agent.reply(user_id, recall_thread, item["question"])["response"]
            expected = list(item.get("expected_contains", []))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    growth = sum(agent.memory_file_size(user) - size_before[user] for user in users)

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(t) for t in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(t) for t in threads),
        recall_score=round(sum(recall_scores) / len(recall_scores), 3) if recall_scores else 0.0,
        response_quality=round(sum(quality_scores) / len(quality_scores), 2) if quality_scores else 0.0,
        memory_growth_bytes=growth,
        compactions=sum(agent.compaction_count(t) for t in threads),
    )


COLUMNS = (
    "Agent",
    "Agent tokens only",
    "Prompt tokens processed",
    "Cross-session recall",
    "Response quality",
    "Memory growth (bytes)",
    "Compactions",
)


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Bảng markdown đủ 6 chỉ số."""

    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "|".join(["---"] + ["---:"] * (len(COLUMNS) - 1)) + "|"]
    for row in rows:
        lines.append(
            f"| {row.agent_name} | {row.agent_tokens_only} | {row.prompt_tokens_processed} | "
            f"{row.recall_score:.3f} | {row.response_quality:.2f} | {row.memory_growth_bytes} | {row.compactions} |"
        )
    return "\n".join(lines)


def run_suite(title: str, path: Path, config) -> str:
    """Chạy Baseline và Advanced trên cùng một dataset, mỗi agent một state tạm sạch."""

    conversations = load_conversations(path)
    n_turns = sum(len(c["turns"]) for c in conversations)
    n_recall = sum(len(c.get("recall_questions", [])) for c in conversations)

    rows = []
    with tempfile.TemporaryDirectory(prefix="day18-bench-") as tmp:
        for name, agent_cls in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
            suite_config = replace(config, state_dir=Path(tmp) / name.lower())
            agent = agent_cls(suite_config, force_offline=True)
            rows.append(run_agent_benchmark(name, agent, conversations, suite_config))

    header = (
        f"## {title}\n"
        f"Dataset: {path.name} — {len(conversations)} conversation, {n_turns} lượt, {n_recall} câu recall\n"
    )
    return header + "\n" + format_rows(rows) + "\n"


# ---------------------------------------------------------------------------
# Bonus — chạy riêng bằng `--bonus` / `--live`, không ảnh hưởng bảng bắt buộc
# ---------------------------------------------------------------------------


class _Recorder:
    """Bọc agent để ghi lại (thread, message, response) — chỉ phục vụ chấm, không đổi hành vi."""

    def __init__(self, agent) -> None:
        self._agent = agent
        self.log: list[tuple[str, str, str]] = []

    def reply(self, user_id, thread_id, message):
        result = self._agent.reply(user_id, thread_id, message)
        self.log.append((thread_id, message, result["response"]))
        return result

    def __getattr__(self, name):
        return getattr(self._agent, name)


def _recall_answers(recorder: _Recorder) -> list[tuple[str, str]]:
    return [(msg, resp) for thread, msg, resp in recorder.log if "::recall-" in thread]


def _wrong_fact_rate(conversations, answers: list[tuple[str, str]]) -> float:
    """Tỷ lệ câu recall có nhắc fact SAI/đã hết hiệu lực (`forbidden`, chỉ dùng để chấm)."""

    forbidden = {q["question"]: q.get("forbidden", []) for c in conversations for q in c.get("recall_questions", [])}
    if not answers:
        return 0.0
    wrong = sum(1 for question, answer in answers if _hits(answer, forbidden.get(question, [])) > 0)
    return round(wrong / len(answers), 3)


# Dữ liệu tự tạo cho B1 (không thuộc dataset đề): câu rào đón chứa fact "trông giống" đính chính.
B1_CONVERSATIONS = [
    {
        "id": "b1-hedge",
        "user_id": "bonus_b1",
        "turns": [
            "Chào bạn, mình tên là Thu Hà.",
            "Mình đang sống ở Huế và làm data engineer cho một công ty logistics.",
            "Đồ uống yêu thích là trà gừng.",
            "Hình như sang năm mình sẽ chuyển sang sống ở Hà Nội, nhưng chưa chốt.",
            "Mình đang cân nhắc chuyển sang product manager.",
            "Có lẽ đồ uống yêu thích của mình là cà phê đen, mình chưa chắc.",
        ],
        "recall_questions": [
            {
                "question": "Hiện tại mình đang ở đâu, làm nghề gì và thích uống gì?",
                "expected_contains": ["Huế", "data engineer", "trà gừng"],
                "forbidden": ["Hà Nội", "product manager", "cà phê đen"],
            }
        ],
    },
    {
        "id": "b1-confirmed",
        "user_id": "bonus_b1",
        "turns": [
            "Cập nhật nhé: giờ mình đã chuyển sang sống ở Đà Lạt rồi.",
            "Nghề của mình vẫn là data engineer.",
        ],
        "recall_questions": [
            {
                "question": "Tên mình là gì và hiện mình đang ở đâu?",
                "expected_contains": ["Thu Hà", "Đà Lạt"],
                "forbidden": ["Huế", "Hà Nội"],
            }
        ],
    },
]


def _bonus_table(header: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
    lines += ["| " + " | ".join(str(x) for x in row) + " |" for row in rows]
    return "\n".join(lines)


def run_bonus_b1(config) -> str:
    """B1: cùng dữ liệu, ba ngưỡng confidence -> recall, tỷ lệ fact sai, kích thước hồ sơ."""

    rows = []
    for threshold in (0.0, 0.7, 0.95):
        with tempfile.TemporaryDirectory(prefix="day18-b1-") as tmp:
            cfg = replace(config, state_dir=Path(tmp), confidence_threshold=threshold)
            agent = _Recorder(AdvancedAgent(cfg, force_offline=True))
            row = run_agent_benchmark(f"Advanced (threshold={threshold})", agent, B1_CONVERSATIONS, cfg)
            profile = agent.profile_store.read_text("bonus_b1").strip().replace("\n", " ⏎ ")
            rows.append(
                [row.agent_name, f"{row.recall_score:.3f}", _wrong_fact_rate(B1_CONVERSATIONS, _recall_answers(agent)),
                 row.prompt_tokens_processed, row.memory_growth_bytes, f"`{profile}`"]
            )
    header = ["Agent", "Recall", "Wrong-fact rate", "Prompt tokens", "Memory growth (bytes)", "User.md cuối"]
    return "## Bonus B1 — Confidence threshold\n" + _bonus_table(header, rows) + "\n"


def run_bonus_b2(config) -> str:
    """B2: Standard suite với decay tắt / half-life dài / ngắn -> đánh đổi prompt và recall."""

    conversations = load_conversations(config.data_dir / "conversations.json")
    rows = []
    for half_life in (0, 30, 10, 5):
        with tempfile.TemporaryDirectory(prefix="day18-b2-") as tmp:
            cfg = replace(config, state_dir=Path(tmp))
            agent = AdvancedAgent(cfg, force_offline=True, decay_half_life_turns=half_life)
            row = run_agent_benchmark("Advanced", agent, conversations, cfg)
            facts, _ = agent._profile_for_prompt("dungct")
            stored = agent.profile_store.read_facts("dungct")
            label = "tắt" if half_life == 0 else f"{half_life} lượt"
            rows.append(
                [f"Advanced (half-life {label})", f"{row.recall_score:.3f}", f"{row.response_quality:.2f}",
                 row.prompt_tokens_processed, f"{len(facts)}/{len(stored)}", ", ".join(sorted(set(stored) - set(facts))) or "—"]
            )
    header = ["Agent", "Recall", "Quality", "Prompt tokens", "Fact active/lưu (cuối)", "Fact đã mờ (cuối)"]
    return "## Bonus B2 — Memory decay (Standard suite)\n" + _bonus_table(header, rows) + "\n"


def run_live(config, suite: str, limit: int | None, agents: list[str]) -> str:
    """B3: chạy cùng dữ liệu ở live mode và offline, in hai bảng + câu trả lời recall live."""

    import time

    if not config.live_mode:
        raise SystemExit(
            "Live mode chưa bật: tạo .env với LLM_PROVIDER, LLM_MODEL, API key và LAB_FORCE_OFFLINE=0 "
            "(xem lab/config/env.example)."
        )
    paths = {"stress": "advanced_long_context.json", "standard": "conversations.json"}
    names = list(paths) if suite == "both" else [suite]
    classes = {"baseline": ("Baseline", BaselineAgent), "advanced": ("Advanced", AdvancedAgent)}
    out = [f"# Bonus B3 — Live mode: provider={config.model.provider}, model={config.model.model_name}\n"]
    for name in names:
        conversations = load_conversations(config.data_dir / paths[name])[: limit or None]
        n_turns = sum(len(c["turns"]) for c in conversations)
        n_recall = sum(len(c.get("recall_questions", [])) for c in conversations)
        out.append(f"## {name}: {len(conversations)} conversation, {n_turns} lượt, {n_recall} câu recall\n")
        for mode in ("offline", "live"):
            rows, extra, transcripts = [], [], []
            for key in agents:
                label, cls = classes[key]
                with tempfile.TemporaryDirectory(prefix="day18-live-") as tmp:
                    cfg = replace(config, state_dir=Path(tmp))
                    agent = _Recorder(cls(cfg, force_offline=(mode == "offline")))
                    start = time.monotonic()
                    row = run_agent_benchmark(f"{label} ({mode})", agent, conversations, cfg)
                    elapsed = time.monotonic() - start
                    rows.append(row)
                    threads = {t for t, _m, _r in agent.log}
                    provider = sum(agent.live_input_token_usage(t) for t in threads)
                    extra.append([row.agent_name, len(agent.log), provider if mode == "live" else "—", f"{elapsed:.1f}"])
                    transcripts += [f"- **{label}** · Q: {q}\n  A: {a.replace(chr(10), ' / ')}" for q, a in _recall_answers(agent)]
            out.append(f"### {mode}\n" + format_rows(rows) + "\n")
            out.append(_bonus_table(["Agent", "LLM calls", "Provider input tokens", "Thời gian (s)"], extra) + "\n")
            out.append("Câu trả lời recall:\n" + "\n".join(transcripts) + "\n")
    return "\n".join(out)


def main() -> None:
    """Chạy hai suite: Standard và Long-Context Stress, so sánh Baseline vs Advanced.

    `--bonus`: in thêm thí nghiệm B1/B2 (offline). `--live`: thí nghiệm B3 (cần .env, gọi API thật).
    """

    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bonus", action="store_true", help="chạy thí nghiệm bonus B1 + B2 (offline)")
    parser.add_argument("--live", action="store_true", help="chạy thí nghiệm bonus B3 (live, gọi API)")
    parser.add_argument("--suite", choices=("stress", "standard", "both"), default="stress")
    parser.add_argument("--limit", type=int, default=None, help="chỉ lấy N conversation đầu (giới hạn số lần gọi API)")
    parser.add_argument("--agents", default="baseline,advanced")
    args = parser.parse_args()

    # Khi pipe sang `tee`/file trên Windows, stdout có thể là cp1252 -> lỗi khi in tiếng Việt.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    config = load_config(Path(__file__).resolve().parents[2])
    data_dir = config.data_dir

    if args.live:
        print(run_live(config, args.suite, args.limit, [a.strip() for a in args.agents.split(",") if a.strip()]))
        return
    if args.bonus:
        print("# Day18 Track3 — Bonus experiments (offline, deterministic)\n")
        print(run_bonus_b1(config))
        print(run_bonus_b2(config))
        return

    print("# Day18 Track3 — Memory benchmark (offline, deterministic)")
    print(
        f"compact_threshold_tokens={config.compact_threshold_tokens}, "
        f"compact_keep_messages={config.compact_keep_messages}, estimator=ceil(len/4)\n"
    )
    print(run_suite("Standard benchmark", data_dir / "conversations.json", config))
    print(run_suite("Long-Context Stress benchmark", data_dir / "advanced_long_context.json", config))


if __name__ == "__main__":
    main()
