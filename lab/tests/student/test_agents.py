from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens


def make_config(tmp_path: Path):
    """Config cô lập cho từng test: state nằm trong tmp_path, ngưỡng compact nhỏ."""

    config = load_config(tmp_path)
    return replace(
        config,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=80,
        compact_keep_messages=2,
    )


def _answer(agent, user_id: str, thread_id: str, message: str) -> str:
    result = agent.reply(user_id, thread_id, message)
    assert isinstance(result, dict) and isinstance(result["response"], str)
    return result["response"].casefold()


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """User.md: tạo, đọc lại (kể cả từ instance mới), sửa đúng một lần, tách user, chặn path traversal."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("bao") == ""  # chưa có file -> rỗng
    assert store.file_size("bao") == 0

    path = store.write_text("bao", "Nơi ở: Cần Thơ\nGhi chú: Cần Thơ mùa nước nổi\n")
    store.write_text("khoa", "Nơi ở: Vinh\n")
    assert path == store.path_for("bao") and path.name == "User.md"
    assert path.parent.parent == (tmp_path / "profiles").resolve()

    # Sửa đúng lần xuất hiện ĐẦU TIÊN.
    assert store.edit_text("bao", "Cần Thơ", "Đà Lạt") is True
    assert store.read_text("bao") == "Nơi ở: Đà Lạt\nGhi chú: Cần Thơ mùa nước nổi\n"
    # Không tìm thấy -> False và nội dung giữ nguyên.
    assert store.edit_text("bao", "Hải Phòng", "x") is False
    assert store.read_text("bao") == "Nơi ở: Đà Lạt\nGhi chú: Cần Thơ mùa nước nổi\n"

    # User khác không bị ảnh hưởng; kích thước tính theo byte UTF-8.
    assert store.read_text("khoa") == "Nơi ở: Vinh\n"
    assert store.file_size("bao") == len("Nơi ở: Đà Lạt\nGhi chú: Cần Thơ mùa nước nổi\n".encode("utf-8"))

    # Đọc lại từ instance mới -> dữ liệu nằm trên đĩa.
    assert UserProfileStore(tmp_path / "profiles").read_text("bao").startswith("Nơi ở: Đà Lạt")

    # ID không an toàn bị từ chối, không ghi ra ngoài root.
    for bad in ("../escape", "..\\escape", "C:/escape", ""):
        with pytest.raises(ValueError):
            store.path_for(bad)
    assert not (tmp_path / "escape").exists()


def test_compact_trigger(tmp_path: Path) -> None:
    """Thread dài phải compact: giữ đúng recent, summary kế thừa fact cũ, thread khác không bị ảnh hưởng."""

    manager = CompactMemoryManager(threshold_tokens=80, keep_messages=2)
    manager.append("long", "user", "Mình tên là Quốc Bảo.")
    long_texts = [("Nhật ký vận hành pipeline dữ liệu rất dài. " * 10) + f"#{i}" for i in range(12)]
    for text in long_texts:
        manager.append("long", "user", text)

    ctx = manager.context("long")
    assert manager.compaction_count("long") >= 2
    assert ctx["compactions"] == manager.compaction_count("long")
    # Recent giữ nguyên văn, đúng thứ tự.
    assert ctx["messages"] == [{"role": "user", "content": t} for t in long_texts[-2:]]
    # Summary kế thừa fact từ lần compact đầu tiên dù đã nén nhiều lần.
    assert "quốc bảo" in ctx["summary"].casefold()
    # Summary ngắn hơn hẳn phần lịch sử nó thay thế (nén thật, không chỉ chép lại).
    replaced = estimate_tokens("Mình tên là Quốc Bảo.") + sum(estimate_tokens(t) for t in long_texts[:-2])
    assert 0 < estimate_tokens(ctx["summary"]) < replaced / 3
    # Thread khác độc lập.
    manager.append("other", "user", "ngắn")
    assert manager.compaction_count("other") == 0
    assert manager.context("other")["messages"] == [{"role": "user", "content": "ngắn"}]

    # Agent Advanced dùng cùng cơ chế trên thread dài.
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    for text in long_texts[:6]:
        agent.reply("bao", "agent-long", text)
    assert agent.compaction_count("agent-long") > 0
    assert agent.compaction_count("never-used") == 0


def test_cross_session_recall(tmp_path: Path) -> None:
    """Advanced nhớ qua instance + thread mới (kể cả đính chính); Baseline quên ở thread mới."""

    config = make_config(tmp_path)
    teach = [
        "Chào bạn, mình tên là Quốc Bảo.",
        "Mình đang sống ở Cần Thơ và làm data analyst.",
        "Mình không còn ở Cần Thơ, giờ mình chuyển sang sống ở Đà Lạt.",
        "Vũng Tàu chỉ là nơi mình đi công tác, mình không sống ở đó.",
        "Mình có sống ở Cần Thơ không?",  # câu hỏi chứa địa danh cũ: không được ghi đè hồ sơ
    ]
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    for message in teach:
        baseline.reply("bao", "learn", message)
        advanced.reply("bao", "learn", message)

    question = "Mình tên gì, đang ở đâu và làm nghề gì?"

    # Baseline: cùng thread vẫn nhớ, thread mới thì quên; không tạo User.md.
    assert "quốc bảo" in _answer(baseline, "bao", "learn", question)
    fresh_baseline = _answer(baseline, "bao", "fresh", question)
    assert "quốc bảo" not in fresh_baseline and "đà lạt" not in fresh_baseline
    assert baseline.memory_file_size("bao") == 0

    # Advanced: instance MỚI + thread MỚI vẫn nhớ, và chỉ nhớ fact hiện tại.
    restarted = AdvancedAgent(config, force_offline=True)
    answer = _answer(restarted, "bao", "fresh", question)
    assert "quốc bảo" in answer and "đà lạt" in answer and "data analyst" in answer
    assert "cần thơ" not in answer and "vũng tàu" not in answer
    assert restarted.memory_file_size("bao") > 0

    # User khác không thấy hồ sơ của "bao".
    other = _answer(restarted, "khoa", "fresh", question)
    assert "quốc bảo" not in other and "đà lạt" not in other


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Luồng dài: Advanced compact nên tổng prompt nhỏ hơn Baseline và prompt mỗi lượt không tăng mãi."""

    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    messages = ["Mình tên là Quốc Bảo."] + [
        ("Báo cáo sự cố hệ thống và bối cảnh kỹ thuật kéo dài. " * 8) + str(i) for i in range(30)
    ]
    base_last = adv_last = 0
    for message in messages:
        base_last = baseline.reply("bao", "long", message)["prompt_tokens"]
        adv_last = advanced.reply("bao", "long", message)["prompt_tokens"]

    assert advanced.compaction_count("long") > 0
    assert 0 < advanced.prompt_token_usage("long") < baseline.prompt_token_usage("long") / 2
    # Prompt lượt cuối của Advanced bị chặn, của Baseline tăng theo toàn bộ lịch sử.
    assert adv_last * 5 < base_last
    # Nén không làm mất fact bền vững: thread mới vẫn trả lời được tên.
    assert "quốc bảo" in _answer(advanced, "bao", "after", "Mình tên gì?")
