"""Test cho phần bonus (B1 confidence, B2 decay, B3 live wiring). Tách riêng khỏi 4 test bắt buộc."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import MemoryDecay, extract_fact_candidates, extract_profile_updates


def make_config(tmp_path: Path, **changes):
    config = load_config(tmp_path)
    settings = {"state_dir": tmp_path / "state", "compact_threshold_tokens": 80, "compact_keep_messages": 2}
    settings.update(changes)
    return replace(config, **settings)


def ask(agent, user_id: str, thread_id: str, message: str) -> str:
    return agent.reply(user_id, thread_id, message)["response"].casefold()


# ---------------------------------------------------------------- B1: confidence threshold


def test_b1_hedged_statements_get_low_confidence() -> None:
    confident = dict((k, c) for k, _v, c in extract_fact_candidates("Mình đang sống ở Cần Thơ."))
    hedged = dict((k, c) for k, _v, c in extract_fact_candidates("Hình như sang năm mình sẽ chuyển sang sống ở Vinh."))
    assert confident["location"] >= 0.7 > hedged["location"]
    # Lọc trước rồi mới gộp: câu rào đón phía sau không xoá fact chắc chắn phía trước trong cùng message.
    message = "Mình đang sống ở Cần Thơ. Có lẽ mình sẽ chuyển sang sống ở Vinh."
    assert extract_profile_updates(message, 0.7) == {"location": "Cần Thơ"}
    assert extract_profile_updates(message, 0.0)["location"] == "Vinh"


def test_b1_threshold_changes_what_is_written(tmp_path: Path) -> None:
    turns = [
        "Mình tên là Thu Hà. Mình đang sống ở Huế.",
        "Hình như sang năm mình sẽ chuyển sang sống ở Hà Nội.",
        "Mình đang cân nhắc chuyển sang product manager.",
    ]
    question = "Hiện tại mình đang ở đâu và làm nghề gì?"

    results = {}
    for threshold in (0.0, 0.7):
        agent = AdvancedAgent(make_config(tmp_path / str(threshold), confidence_threshold=threshold), force_offline=True)
        for turn in turns:
            agent.reply("ha", "learn", turn)
        results[threshold] = ask(agent, "ha", "fresh", question)

    # Trước (ngưỡng 0): câu rào đón ghi đè nơi ở thật và thêm nghề chưa chắc chắn.
    assert "hà nội" in results[0.0] and "product manager" in results[0.0]
    # Sau (ngưỡng 0.7): giữ nơi ở chắc chắn, không lưu nghề chỉ đang cân nhắc.
    assert "huế" in results[0.7] and "hà nội" not in results[0.7] and "product manager" not in results[0.7]

    # Đính chính dứt khoát vẫn đi qua ngưỡng.
    agent = AdvancedAgent(make_config(tmp_path / "0.7", confidence_threshold=0.7), force_offline=True)
    agent.reply("ha", "learn-2", "Giờ mình đã chuyển sang sống ở Đà Lạt rồi.")
    answer = ask(agent, "ha", "fresh-2", question)
    assert "đà lạt" in answer and "huế" not in answer


# ---------------------------------------------------------------- B2: memory decay


def test_b2_decay_formula_is_deterministic() -> None:
    decay = MemoryDecay(half_life_turns=4, min_strength=0.35)
    entry = {"confidence": 0.9, "last_turn": 10, "count": 1}
    assert decay.strength("location", entry, now_turn=10) == 0.9
    assert abs(decay.strength("location", entry, now_turn=14) - 0.45) < 1e-9  # đúng 1 half-life
    # Nhắc 3 lần -> half-life x3 -> mờ chậm hơn.
    assert decay.strength("location", {**entry, "count": 3}, 14) > decay.strength("location", entry, 14)
    # Field được ghim không mờ; decay tắt thì không mờ.
    assert decay.strength("name", entry, now_turn=1000) == 0.9
    assert MemoryDecay(half_life_turns=0).strength("location", entry, now_turn=1000) == 0.9


def test_b2_decay_forgets_unmentioned_fact_and_refreshes_on_mention(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    agent = AdvancedAgent(config, force_offline=True, decay_half_life_turns=3)
    agent.reply("lan", "t", "Mình tên là Lan. Mình đang sống ở Cần Thơ.")
    assert "cần thơ" in ask(agent, "lan", "q1", "Mình đang ở đâu?")

    for index in range(6):  # 6 lượt không nhắc lại nơi ở
        agent.reply("lan", "t", f"Hôm nay mình đọc tài liệu số {index}.")
    restarted = AdvancedAgent(config, force_offline=True, decay_half_life_turns=3)  # metadata nằm trên đĩa
    faded = ask(restarted, "lan", "q2", "Mình tên gì và đang ở đâu?")
    assert "cần thơ" not in faded and "chưa có thông tin" in faded
    assert "lan" in faded  # tên được ghim, không mờ
    assert "Cần Thơ" in restarted.profile_store.read_text("lan")  # soft decay: dữ liệu vẫn còn trên đĩa

    restarted.reply("lan", "t", "Mình vẫn đang sống ở Cần Thơ.")  # nhắc lại -> sống lại
    assert "cần thơ" in ask(restarted, "lan", "q3", "Mình đang ở đâu?")

    # Cùng kịch bản nhưng tắt decay -> vẫn nhớ.
    plain = AdvancedAgent(make_config(tmp_path / "off"), force_offline=True)
    plain.reply("lan", "t", "Mình đang sống ở Cần Thơ.")
    for index in range(6):
        plain.reply("lan", "t", f"Hôm nay mình đọc tài liệu số {index}.")
    assert "cần thơ" in ask(plain, "lan", "q", "Mình đang ở đâu?")


def test_b2_decay_reduces_prompt_profile(tmp_path: Path) -> None:
    config = make_config(tmp_path, compact_threshold_tokens=10_000)
    with_decay = AdvancedAgent(config, force_offline=True, decay_half_life_turns=2)
    without = AdvancedAgent(make_config(tmp_path / "off", compact_threshold_tokens=10_000), force_offline=True)
    for agent in (with_decay, without):
        agent.reply("an", "t", "Mình đang sống ở Huế. Mình làm data engineer. Món ăn yêu thích là bún bò.")
        for index in range(8):
            agent.reply("an", f"other-{index}", "Xin chào")
    last_with = with_decay.reply("an", "last", "Xin chào")["prompt_tokens"]
    last_without = without.reply("an", "last", "Xin chào")["prompt_tokens"]
    assert last_with < last_without


# ---------------------------------------------------------------- B3: live wiring (model giả, không gọi mạng)


class FakeChatModel:
    """Giả lập chat model LangChain: ghi lại messages và trả lời bằng nội dung <profile>."""

    def __init__(self) -> None:
        self.calls: list[list] = []

    def invoke(self, messages):
        from langchain_core.messages import AIMessage

        self.calls.append(messages)
        system = messages[0].content
        # Thẻ dữ liệu là thẻ <profile> CUỐI (chữ "<profile>" cũng xuất hiện trong câu chỉ dẫn).
        profile = system.rsplit("<profile>", 1)[1].split("</profile>")[0].strip() if "</profile>" in system else ""
        return AIMessage(
            content=f"Theo hồ sơ: {profile}" if profile else "Mình chưa biết.",
            usage_metadata={"input_tokens": 123, "output_tokens": 7, "total_tokens": 130},
        )


def test_b3_live_path_uses_same_memory_and_counts_provider_tokens(tmp_path: Path, monkeypatch) -> None:
    import pytest

    pytest.importorskip("langchain_core")
    monkeypatch.setenv("LIVE_MIN_INTERVAL_SEC", "0")
    config = make_config(tmp_path)

    advanced = AdvancedAgent(config, force_offline=True)
    advanced.langchain_agent = FakeChatModel()  # bật đường live với model giả
    result = advanced.reply("bao", "learn", "Mình tên là Quốc Bảo. Mình đang sống ở Cần Thơ.")
    assert result["mode"] == "live" and result["provider_input_tokens"] == 123

    restarted = AdvancedAgent(config, force_offline=True)
    restarted.langchain_agent = fake = FakeChatModel()
    answer = restarted.reply("bao", "fresh", "Mình tên gì?")["response"]
    # Model nhận hồ sơ bền vững trong system prompt -> trả lời được ở thread mới.
    assert "Quốc Bảo" in answer and "Cần Thơ" in fake.calls[0][0].content
    assert restarted.live_input_token_usage("fresh") == 123
    assert restarted.token_usage("fresh") > 0 and restarted.prompt_token_usage("fresh") > 0

    baseline = BaselineAgent(config, force_offline=True)
    baseline.langchain_agent = base_fake = FakeChatModel()
    baseline.reply("bao", "fresh", "Mình tên gì?")
    assert "<profile>" not in base_fake.calls[0][0].content  # Baseline không có hồ sơ bền vững
    assert baseline.live_input_token_usage("fresh") == 123
