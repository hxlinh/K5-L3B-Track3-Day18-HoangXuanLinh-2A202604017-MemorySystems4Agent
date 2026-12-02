"""Test bổ sung ngoài dataset: cách diễn đạt khác (C6) và summary giữ chủ đề qua nhiều lần compact (C3)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from config import load_config
from memory_store import CompactMemoryManager, extract_profile_updates, extract_topics


@pytest.mark.parametrize(
    "message, expected",
    [
        ("Mình tên Khánh Linh.", {"name": "Khánh Linh"}),
        ("Cứ gọi mình là Bin nhé.", {"name": "Bin"}),
        ("Chào bạn, mình tên là Tuấn.", {"name": "Tuấn"}),
        ("Tháng trước mình đã dọn về Đà Lạt.", {"location": "Đà Lạt"}),
        ("Mình mới chuyển ra Hải Phòng làm việc.", {"location": "Hải Phòng"}),
        ("Gia đình mình định cư tại Quy Nhơn.", {"location": "Quy Nhơn"}),
        ("Mình làm kiến trúc sư.", {"profession": "kiến trúc sư"}),
        ("Mình là nhân viên kinh doanh.", {"profession": "nhân viên kinh doanh"}),
    ],
)
def test_other_phrasings_are_extracted(message: str, expected: dict[str, str]) -> None:
    assert extract_profile_updates(message) == expected


@pytest.mark.parametrize(
    "message",
    [
        "Bé corgi của mình tên Bơ.",  # tên thú cưng, không phải tên user
        "Mình đã rời Huế từ năm ngoái.",  # rời đi -> không phải nơi ở hiện tại
        "Đà Lạt chỉ là nơi mình đi du lịch.",  # nhiễu
        "Quê mình ở Nam Định nhưng mình không sống ở đó.",  # quê != nơi ở
        "Mình tên gì nhỉ?",  # câu hỏi
        "Nếu mình chuyển về Hà Nội thì sao?",  # giả định + câu hỏi
        "Đây là phần sinh viên học được nhiều nhất.",  # "sinh viên" không phải nghề của user
    ],
)
def test_noise_and_non_facts_are_ignored(message: str) -> None:
    updates = extract_profile_updates(message)
    assert "name" not in updates and "location" not in updates and "profession" not in updates


def test_correction_with_other_phrasing_end_to_end(tmp_path: Path) -> None:
    config = replace(load_config(tmp_path), state_dir=tmp_path / "state")
    agent = AdvancedAgent(config, force_offline=True)
    for message in (
        "Cứ gọi mình là Bin nhé. Mình làm kiến trúc sư và đang sống ở Vinh.",
        "Tháng trước mình đã dọn về Đà Lạt.",
        "Vinh giờ chỉ là quê cũ, mình không ở đó nữa.",
        "Mình còn sống ở Vinh không?",
    ):
        agent.reply("bin", "learn", message)
    answer = AdvancedAgent(config, force_offline=True).reply("bin", "new", "Mình tên gì, ở đâu, làm nghề gì?")
    text = answer["response"].casefold()
    assert "bin" in text and "đà lạt" in text and "kiến trúc sư" in text
    assert "vinh" not in text


def test_summary_keeps_topics_across_many_compactions() -> None:
    assert {"Artemis III", "X-59", "WMO"} <= set(
        extract_topics("Tin NASA về Artemis III, máy bay X-59 đạt Mach 1.1 và cảnh báo của WMO năm 2026.")
    )
    manager = CompactMemoryManager(threshold_tokens=80, keep_messages=2)
    manager.append("t", "user", "Bản tin đầu tiên nói về kính viễn vọng James Webb và sứ mệnh Europa Clipper.")
    manager.append("t", "user", "Tin thứ hai: James Webb chụp được ảnh mới, còn Europa Clipper đã qua sao Hỏa.")
    for index in range(15):
        manager.append("t", "user", ("Phần thảo luận dài về vận hành hệ thống dữ liệu nội bộ. " * 6) + str(index))
    context = manager.context("t")
    assert manager.compaction_count("t") >= 10
    # Hai tin đầu đã bị nén từ rất lâu (ghi chú 60 ký tự đã trôi khỏi summary) nhưng chủ đề vẫn còn.
    assert "James Webb" in context["summary"] and "Europa Clipper" in context["summary"]
    assert "kính viễn vọng" not in context["summary"]  # nội dung chi tiết thì không giữ -> summary vẫn ngắn
