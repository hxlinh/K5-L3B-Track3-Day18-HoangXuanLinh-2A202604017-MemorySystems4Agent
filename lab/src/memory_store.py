from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

# Field kiểu "danh sách cộng dồn": fact mới không xoá fact cũ mà được nối thêm (giới hạn số mục).
# Các field còn lại là "giá trị đơn": fact mới (đính chính) GHI ĐÈ fact cũ.
LIST_FIELDS = {"response_style": 3, "interests": 8}
LIST_SEPARATOR = " | "


# ---------------------------------------------------------------------------
# 1. Token estimator — dùng chung cho mọi agent và benchmark
# ---------------------------------------------------------------------------


def estimate_tokens(text: str) -> int:
    """Ước lượng token xác định: ceil(số ký tự sau khi strip / 4).

    - Chuỗi rỗng hoặc chỉ có khoảng trắng -> 0.
    - Chuỗi có nội dung -> luôn >= 1 (nhờ ceil).
    - Chuẩn hoá NFC trước khi đếm để cùng một chữ tiếng Việt (NFC/NFD) luôn ra cùng số.
    """

    stripped = unicodedata.normalize("NFC", text or "").strip()
    if not stripped:
        return 0
    return math.ceil(len(stripped) / 4)


# ---------------------------------------------------------------------------
# 2. Persistent memory: một file User.md cho mỗi user
# ---------------------------------------------------------------------------

# Chỉ chấp nhận ID gồm chữ/số ASCII, `_`, `-`, `.`; không bắt đầu bằng dấu chấm.
_SAFE_USER_ID = re.compile(r"^[A-Za-z0-9_-][A-Za-z0-9_.-]{0,127}$")
_PROFILE_LINE = re.compile(r"^- (?P<key>[a-z_]+)(?: \([^)]*\))?: (?P<value>.*)$")


@dataclass
class UserProfileStore:
    """Persistent storage cho `User.md`: `<root_dir>/<user_id>/User.md`."""

    root_dir: Path

    def __post_init__(self) -> None:
        self.root_dir = Path(self.root_dir)

    def path_for(self, user_id: str) -> Path:
        # Từ chối thay vì "làm sạch" ID: làm sạch có thể khiến hai user khác nhau
        # (vd `a/b` và `a_b`) dùng chung một file.
        if not isinstance(user_id, str) or not _SAFE_USER_ID.match(user_id) or ".." in user_id:
            raise ValueError(f"Unsafe user id: {user_id!r}")
        root = self.root_dir.resolve()
        path = (root / user_id / "User.md").resolve()
        # Lớp bảo vệ thứ hai: dù regex có sót, đường dẫn cuối vẫn phải nằm trong root.
        if not path.is_relative_to(root):
            raise ValueError(f"User path escapes root: {user_id!r}")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_bytes().decode("utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Ghi bytes để Windows không tự đổi `\n` thành `\r\n` (làm sai file_size).
        path.write_bytes(content.encode("utf-8"))
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        content = self.read_text(user_id)
        if search_text not in content:
            return False
        self.write_text(user_id, content.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    # --- Helper có cấu trúc (không bắt buộc, dùng cho Advanced agent) ---

    def read_facts(self, user_id: str) -> dict[str, str]:
        return parse_profile(self.read_text(user_id))

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> bool:
        """Gộp fact mới vào hồ sơ; chỉ ghi file khi nội dung thật sự thay đổi."""

        if not updates:
            return False
        current = self.read_facts(user_id)
        merged = merge_facts(current, updates)
        if merged == current:
            return False
        self.write_text(user_id, render_profile(merged))
        return True

    # --- Metadata cho bonus B1/B2 (file riêng, không nạp vào prompt) ---

    def meta_path(self, user_id: str) -> Path:
        return self.path_for(user_id).with_name("memory_meta.json")

    def read_meta(self, user_id: str) -> dict:
        path = self.meta_path(user_id)
        if not path.exists():
            return {"turn": 0, "facts": {}}
        return json.loads(path.read_bytes().decode("utf-8"))

    def write_meta(self, user_id: str, meta: dict) -> None:
        path = self.meta_path(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(json.dumps(meta, ensure_ascii=False, indent=1, sort_keys=True).encode("utf-8"))

    def record_turn(
        self, user_id: str, before: dict[str, str], updates: dict[str, str], confidences: dict[str, float]
    ) -> dict:
        """Tăng đồng hồ lượt của user và cập nhật metadata cho fact vừa được nhắc.

        - Cùng giá trị được nhắc lại (xác nhận) -> `count` + 1.
        - Giá trị mới (đính chính) -> `count` reset về 1.
        - Mọi fact được nhắc -> `last_turn` = lượt hiện tại, `confidence` = độ tin cậy mới nhất.
        """

        meta = self.read_meta(user_id)
        meta["turn"] = int(meta.get("turn", 0)) + 1
        for key, value in updates.items():
            entry = meta["facts"].get(key)
            same = key in LIST_FIELDS or _norm_key(before.get(key, "")) == _norm_key(normalize_text(value))
            count = int(entry["count"]) + 1 if entry and same else 1
            meta["facts"][key] = {
                "confidence": confidences.get(key, FIELD_CONFIDENCE.get(key, 0.7)),
                "last_turn": meta["turn"],
                "count": count,
            }
        self.write_meta(user_id, meta)
        return meta


# --- Bonus B2: memory decay theo số lượt ---


@dataclass
class MemoryDecay:
    """Fact "mờ dần" khi lâu không được nhắc lại.

    strength = confidence × 0.5 ^ (tuổi / (half_life × min(count, max_count_boost)))
    - tuổi = số lượt user (của chính user đó) kể từ lần nhắc gần nhất -> xác định, không phụ thuộc giờ máy.
    - fact được nhắc nhiều lần (count lớn) có half-life dài hơn -> quên chậm hơn.
    - field trong `pinned` (mặc định: tên) không bao giờ mờ.
    - fact có strength < min_strength bị LOẠI KHỎI PROMPT và câu trả lời, nhưng vẫn nằm trong User.md
      (soft decay): nhắc lại là "sống lại" ngay, không mất dữ liệu.
    `half_life_turns <= 0` = tắt decay.
    """

    half_life_turns: float = 0
    min_strength: float = 0.35
    max_count_boost: int = 4
    pinned: tuple[str, ...] = ("name",)

    @property
    def enabled(self) -> bool:
        return self.half_life_turns > 0

    def strength(self, key: str, entry: dict | None, now_turn: int) -> float:
        if entry is None:
            return FIELD_CONFIDENCE.get(key, 0.7)  # fact không có metadata (vd ghi tay) -> không mờ
        confidence = float(entry.get("confidence", FIELD_CONFIDENCE.get(key, 0.7)))
        if not self.enabled or key in self.pinned:
            return confidence
        age = max(0, now_turn - int(entry.get("last_turn", now_turn)))
        half_life = self.half_life_turns * min(max(int(entry.get("count", 1)), 1), self.max_count_boost)
        return confidence * 0.5 ** (age / half_life)

    def active_facts(self, facts: dict[str, str], meta: dict) -> dict[str, str]:
        if not self.enabled:
            return dict(facts)
        now = int(meta.get("turn", 0))
        return {
            key: value
            for key, value in facts.items()
            if self.strength(key, meta.get("facts", {}).get(key), now) >= self.min_strength
        }


def render_profile(facts: dict[str, str]) -> str:
    lines = ["# User Profile", ""]
    for key in PROFILE_FIELDS:
        if facts.get(key):
            lines.append(f"- {key} ({PROFILE_FIELDS[key]}): {facts[key]}")
    for key in sorted(set(facts) - set(PROFILE_FIELDS)):
        lines.append(f"- {key}: {facts[key]}")
    return "\n".join(lines) + "\n"


def parse_profile(text: str) -> dict[str, str]:
    facts: dict[str, str] = {}
    for line in (text or "").splitlines():
        match = _PROFILE_LINE.match(line.strip())
        if match:
            facts[match.group("key")] = match.group("value").strip()
    return facts


def _norm_key(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold().strip()


def merge_facts(current: dict[str, str], updates: dict[str, str]) -> dict[str, str]:
    """Field đơn: ghi đè (correction). Field danh sách: nối thêm, bỏ trùng, giữ N mục mới nhất."""

    merged = dict(current)
    for key, value in updates.items():
        value = normalize_text(value)
        if not value:
            continue
        if key in LIST_FIELDS:
            items = [x for x in merged.get(key, "").split(LIST_SEPARATOR) if x.strip()]
            for new_item in value.split(LIST_SEPARATOR):
                new_item = new_item.strip()
                if not new_item:
                    continue
                # Mục đã có thì chuyển xuống cuối (coi như vừa được nhắc lại).
                items = [x for x in items if _norm_key(x) != _norm_key(new_item)]
                items.append(new_item)
            merged[key] = LIST_SEPARATOR.join(items[-LIST_FIELDS[key]:])
        else:
            merged[key] = value
    return merged


# ---------------------------------------------------------------------------
# 3. Trích fact từ câu của user
# ---------------------------------------------------------------------------

_QUESTION_WORDS = re.compile(
    r"(?<!\w)(gì|bao nhiêu|là ai|thế nào|như nào|phải không|có phải)(?!\w)"
    r"|(?<!\w)đâu(?!\w)(?!\s+(cả|hết))",
    re.IGNORECASE,
)
_REQUEST_PREFIXES = ("nhắc lại", "hãy nhắc", "tóm tắt", "cho mình biết", "kể lại")
# Yêu cầu nhắc lại nằm giữa câu: "Sang thread mới rồi, nhắc lại giúp mình tên..."
_REQUEST_ANYWHERE = re.compile(r"(?<!\w)(?:nhắc lại|tóm tắt|kể lại) (?:giúp|cho|hộ)(?!\w)")
_CLAUSE_SPLIT = re.compile(r"[,;:]|\s(?:nhưng|chứ)\s", re.IGNORECASE)


def _fold(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def is_question(sentence: str) -> bool:
    s = normalize_text(sentence)
    return s.endswith("?") or bool(_QUESTION_WORDS.search(s))


def is_recall_request(sentence: str) -> bool:
    """Câu hỏi hoặc câu yêu cầu nhắc lại — không phải lời khẳng định fact."""

    folded = _fold(sentence)
    return is_question(sentence) or folded.startswith(_REQUEST_PREFIXES) or bool(_REQUEST_ANYWHERE.search(folded))


def _is_hypothetical(sentence: str) -> bool:
    # "Nếu ... thì ..." là giả định, không phải fact hiện tại.
    return _fold(sentence).startswith(("nếu", "giả sử"))


def _clauses(sentence: str) -> list[str]:
    return [c.strip() for c in _CLAUSE_SPLIT.split(sentence) if c and c.strip()]


def _has_word(text: str, words: tuple[str, ...]) -> bool:
    folded = _fold(text)
    return any(re.search(rf"(?<!\w){re.escape(w)}(?!\w)", folded) for w in words)


# --- name ---
# "tên (mình) là X", "(mình) tên X" (chủ ngữ là người nói), "gọi mình là X", "cứ gọi mình là X".
_NAME_PATTERN = re.compile(
    r"(?:(?<!\w)tên (?:mình |tôi |em |anh |chị )?là"
    # Chỉ khi "mình" đứng đầu câu/mệnh đề: tránh "Bé corgi của mình tên Bơ".
    r"|(?:^|[,:;]\s*)(?:mình|tôi|em) tên(?! là)"
    r"|(?<!\w)gọi (?:mình|tôi|em) là)\s+([^,.;!?]+)",
    re.IGNORECASE,
)


def _extract_name(sentence: str) -> str | None:
    match = _NAME_PATTERN.search(sentence)
    if not match:
        return None
    words = []
    for word in match.group(1).split():
        if not word[0].isupper():  # Tên riêng viết hoa; gặp "và", "hiện"... thì dừng.
            break
        words.append(word)
    return " ".join(words[:4]) or None


# --- location ---
_LOCATION_NOISE = ("họp", "công tác", "du lịch", "đùa", "quê", "sinh ra", "lớn lên", "ví dụ cũ", "đi chơi", "chỉ là")
_LOCATION_NEGATION = ("không", "chưa", "từ", "trước", "cũ", "khỏi", "rời", "đừng")
_LOCATION_CUE = re.compile(
    r"(?:(?<!\w)ở|sống tại|(?<!\w)tại|(?<!\w)sang|nơi ở(?: hiện tại)? là"
    # "chuyển/dọn (nhà) về|ra|vào|tới|đến Đà Lạt", "định cư tại", "nhà mình ở"
    r"|(?:chuyển|dọn)(?: nhà)? (?:về|ra|vào|tới|đến)|định cư(?: tại)?)\s*$"
)
_UNKNOWN_LOCATION = re.compile(
    r"(?:sống ở|sống tại|đang ở|hiện ở|định cư (?:ở|tại)|(?:chuyển|dọn)(?: nhà)? (?:về|ra|vào|tới|đến)(?: sống)?(?: ở)?"
    r"|chuyển sang sống ở)\s+"
    r"((?:[A-ZĐÀ-Ỹ][\wÀ-ỹ.]*)(?:\s+[A-ZĐÀ-Ỹ][\wÀ-ỹ.]*){0,3})"
)


def _extract_location(sentence: str) -> str | None:
    """Trả về nơi ở *khẳng định cuối cùng* trong câu, bỏ qua phủ định và nhiễu."""

    found = None
    for clause in _clauses(sentence):
        if _has_word(clause, _LOCATION_NOISE):
            continue
        mentions = find_known_locations(clause)
        clause_norm = normalize_text(clause)
        if not mentions:
            match = _UNKNOWN_LOCATION.search(clause_norm)
            if match:
                before = " ".join(clause_norm[: match.start()].split()[-3:])
                if not _has_word(before, _LOCATION_NEGATION):
                    found = match.group(1)
            continue
        prev_end = 0
        for name, start in mentions:
            # Chỉ xét đoạn chữ giữa địa danh trước và địa danh này ("từ Huế sang Đà Nẵng").
            prefix = clause_norm[prev_end:start]
            prev_end = start + len(name)
            last_words = " ".join(prefix.split()[-4:])
            if _has_word(last_words, _LOCATION_NEGATION):
                continue
            if _LOCATION_CUE.search(_fold(prefix.strip())):
                found = name
    return found


# --- profession ---
_EN_ROLE = re.compile(
    r"(?<!\w)((?:[A-Za-z][A-Za-z0-9+#./-]*\s+){0,2}"
    r"(?:engineer|developer|scientist|manager|designer|analyst|architect|researcher|consultant|tester|intern))(?![A-Za-z])",
    re.IGNORECASE,
)
_VI_ROLE = re.compile(
    r"(?<!\w)((?:kỹ sư|nhân viên|chuyên viên|trưởng nhóm)(?: (?!cho|tại|ở|và|của)\w+){0,2}"
    r"|lập trình viên|giáo viên|giảng viên|bác sĩ|dược sĩ|y tá|điều dưỡng|kế toán|luật sư|kiến trúc sư|nhà báo"
    r"|sinh viên|nhà thiết kế|nhà nghiên cứu|freelancer)(?!\w)",
    re.IGNORECASE,
)
# Từ tiếng Việt không dấu có thể lọt vào regex ASCII ở trên, vd "sang MLOps engineer".
_ASCII_STOPWORDS = {"sang", "cho", "con", "nay", "tin", "va", "la", "lam", "toi", "em", "anh", "chi", "ban", "minh", "hay", "thi", "vi", "a", "an"}
_ROLE_NEGATION = ("không còn", "không phải", "đừng", "đùa", "từng", "trước đây", "cũ", "không làm")
# Từ chỉ nghề phải đứng NGAY trước tên nghề: "làm X", "vẫn là X", "nghề X", "chuyển sang X".
# (Tránh bắt nhầm "đây là phần sinh viên học được".)
_ROLE_CUE = re.compile(r"(?<!\w)(?:làm|là|nghề|sang|vị trí|công việc)(?: một| nghề)?\s*$", re.IGNORECASE)


def _extract_profession(sentence: str) -> str | None:
    found = None
    for clause in _clauses(sentence):
        if _has_word(clause, _ROLE_NEGATION):
            continue
        for pattern in (_EN_ROLE, _VI_ROLE):
            for match in pattern.finditer(clause):
                words = match.group(1).split()
                dropped = []
                while len(words) > 1 and words[0].casefold() in _ASCII_STOPWORDS:
                    dropped.append(words.pop(0))
                role = " ".join(words)
                # Chữ bị bỏ (vd "sang") thuộc về prefix: "chuyển sang | MLOps engineer".
                prefix = clause[: match.start()] + " ".join(dropped)
                if _ROLE_CUE.search(_fold(prefix).rstrip()):
                    found = role
    return found


# --- response style ---
_STYLE_PREF = ("muốn", "thích", "hãy", "nên", "mong", "style")
_STYLE_META = ("nhớ", "hỏi")  # "nhớ giúp style...", "hỏi lại về style..." không phải là style.


def _extract_style(sentence: str) -> str | None:
    folded = _fold(sentence)
    idx = folded.rfind("trả lời")
    if idx < 0 or not _has_word(folded, _STYLE_PREF) or _has_word(folded, _STYLE_META):
        return None
    if _has_word(folded, ("không thích", "không muốn")) and idx < folded.find("không"):
        return None
    phrase = normalize_text(sentence[idx + len("trả lời"):]).strip(" .,:;!-")
    if ":" in phrase[:40]:  # "vẫn giữ nguyên: 3 bullet ngắn..." -> lấy phần sau dấu ":"
        phrase = phrase.split(":", 1)[1].strip()
    phrase = re.sub(r"^(?:mình |bạn )?(?:thành|theo dạng|theo|kiểu|dạng)\s+", "", phrase)
    return phrase if len(phrase.split()) >= 2 else None


# --- interests ---
_INTEREST_PATTERN = re.compile(r"(?<!\w)(?<!không )(?<!giải )(?<!yêu )(?:thích|quan tâm(?: nhiều)?(?: đến| tới)?)\s+(.+)$", re.IGNORECASE)
_INTEREST_BAD = ("này", "đó", "cách", "kiểu", "câu trả lời", "trả lời")


def _extract_interests(sentence: str) -> str | None:
    if "yêu thích" in _fold(sentence):  # "đồ uống yêu thích" thuộc field khác.
        return None
    match = _INTEREST_PATTERN.search(normalize_text(sentence).rstrip(".!"))
    if not match:
        return None
    body = re.split(r"\s(?:vì|để|hơn|khi|nếu)\s", match.group(1))[0]
    items = []
    for item in re.split(r",|\svà\s", body):
        item = item.strip(" .")
        if item.casefold().startswith("và "):
            item = item[3:]
        if 1 <= len(item.split()) <= 4 and not _has_word(item, _INTEREST_BAD):
            items.append(item)
    return LIST_SEPARATOR.join(items) or None


# --- drink / food / pet ---
_VALUE_END = r"([^,.;!?]+?)(?=\s+(?:và|nhưng|vì|như)\s|[,.;!?]|$)"
_DRINK_PATTERN = re.compile(r"đồ uống (?:yêu thích|ưa thích|ruột)(?: của (?:mình|tôi))?(?: vẫn)? là\s+" + _VALUE_END, re.IGNORECASE)
_FOOD_PATTERN = re.compile(r"món(?: ăn)? (?:yêu thích|ưa thích|ruột)(?: của (?:mình|tôi))?(?: vẫn)? là\s+" + _VALUE_END, re.IGNORECASE)
_PET_PATTERN = re.compile(
    r"(?<!không )nuôi (?:một |hai |\d+ )?(?:bé |con |chú |em )?([^\s,.;!?]+(?: tên [^\s,.;!?]+)?)",
    re.IGNORECASE,
)


def _extract_simple(pattern: re.Pattern[str], sentence: str) -> str | None:
    match = pattern.search(normalize_text(sentence))
    return match.group(1).strip() if match else None


# --- Bonus B1: độ tin cậy của fact ---
# Độ tin cậy gốc theo loại field: field trích bằng mẫu chặt (tên, "đồ uống yêu thích là ...") cao hơn
# field trích bằng mẫu lỏng (sở thích từ "thích ...").
FIELD_CONFIDENCE = {
    "name": 0.95,
    "location": 0.9,
    "profession": 0.9,
    "favorite_drink": 0.9,
    "favorite_food": 0.9,
    "pet": 0.9,
    "response_style": 0.8,
    "interests": 0.75,
}
UNKNOWN_LOCATION_CONFIDENCE = 0.75  # địa danh ngoài KNOWN_LOCATIONS, chỉ đoán từ chữ viết hoa
HEDGE_PENALTY = 0.45
# Cụm rào đón / dự định / phỏng đoán: câu vẫn có dạng khẳng định nhưng người nói chưa chắc.
_HEDGES = re.compile(
    r"(?<!\w)(?:hình như|có lẽ|chắc là|chưa chắc|không chắc|đang cân nhắc|cân nhắc|dự định|định chuyển"
    r"|sắp chuyển|sẽ chuyển|có khả năng|nghĩ là|đoán là|biết đâu|thử làm)(?!\w)"
)


def _confidence(key: str, value: str, sentence: str) -> float:
    score = FIELD_CONFIDENCE.get(key, 0.7)
    if key == "location" and not find_known_locations(value):
        score = UNKNOWN_LOCATION_CONFIDENCE
    if _HEDGES.search(_fold(sentence)):
        score -= HEDGE_PENALTY
    return round(max(0.0, min(score, 1.0)), 2)


_EXTRACTORS = {
    "name": _extract_name,
    "location": _extract_location,
    "profession": _extract_profession,
    "response_style": _extract_style,
    "interests": _extract_interests,
    "favorite_drink": lambda s: _extract_simple(_DRINK_PATTERN, s),
    "favorite_food": lambda s: _extract_simple(_FOOD_PATTERN, s),
    "pet": lambda s: _extract_simple(_PET_PATTERN, s),
}


def extract_fact_candidates(message: str) -> list[tuple[str, str, float]]:
    """Mọi ứng viên fact theo thứ tự xuất hiện: (field, giá trị, độ tin cậy 0–1).

    1. Tách câu; bỏ câu hỏi / yêu cầu nhắc lại / câu giả định "Nếu ...".
    2. Mỗi field có bộ trích riêng, xét theo mệnh đề để tách đính chính
       ("không còn ở A, giờ ở B") và nhiễu ("A chỉ là nơi đi họp", "X chỉ là câu đùa").
    3. Gắn độ tin cậy: theo loại field, trừ điểm nếu câu có cụm rào đón ("hình như", "sẽ chuyển"...).
    """

    candidates: list[tuple[str, str, float]] = []
    for sentence in split_sentences(message):
        if is_recall_request(sentence) or _is_hypothetical(sentence):
            continue
        for key, extractor in _EXTRACTORS.items():
            value = extractor(sentence)
            if value:
                candidates.append((key, value, _confidence(key, value, sentence)))
    return candidates


def extract_profile_updates(message: str, min_confidence: float = 0.0) -> dict[str, str]:
    """Chuyển lời user thành fact ổn định (dict field -> giá trị).

    Chỉ giữ ứng viên có độ tin cậy >= `min_confidence` (bonus B1; mặc định 0 = giữ tất cả).
    Lọc TRƯỚC rồi mới gộp, nên câu rào đón phía sau không xoá được fact chắc chắn phía trước
    trong cùng message. Trong số fact được giữ, câu sau ghi đè câu trước.
    """

    updates: dict[str, str] = {}
    for key, value, confidence in extract_fact_candidates(message):
        if confidence < min_confidence:
            continue
        if key in LIST_FIELDS and key in updates:
            updates[key] = merge_facts({key: updates[key]}, {key: value})[key]
        else:
            updates[key] = value
    return updates


def fact_confidences(message: str, min_confidence: float = 0.0) -> dict[str, float]:
    """Độ tin cậy của fact cuối cùng được giữ cho mỗi field (dùng để ghi metadata)."""

    result: dict[str, float] = {}
    for key, _value, confidence in extract_fact_candidates(message):
        if confidence >= min_confidence:
            result[key] = confidence
    return result


# ---------------------------------------------------------------------------
# 3b. Sinh câu trả lời offline từ fact — dùng CHUNG cho Baseline và Advanced
# ---------------------------------------------------------------------------

# Từ khoá trong câu hỏi -> field cần trả lời.
_FIELD_KEYWORDS = {
    "name": ("tên",),
    "location": ("nơi ở", "ở đâu", "sống", "đang ở", "còn ở"),
    "profession": ("nghề", "làm gì", "công việc"),
    "response_style": ("style", "trả lời"),
    "interests": ("quan tâm", "sở thích"),
    "favorite_drink": ("đồ uống", "uống gì"),
    "favorite_food": ("món ăn", "ăn gì"),
    "pet": ("nuôi", "thú cưng"),
}
_OVERVIEW_KEYWORDS = ("là ai", "tóm tắt", "mô tả")
_OVERVIEW_FIELDS = ("name", "profession", "location", "interests")


def requested_fields(message: str) -> list[str]:
    folded = _fold(message)
    fields = [key for key, words in _FIELD_KEYWORDS.items() if any(w in folded for w in words)]
    if any(w in folded for w in _OVERVIEW_KEYWORDS):
        fields += [f for f in _OVERVIEW_FIELDS if f not in fields]
    return fields


def _display(key: str, value: str) -> str:
    items = [x.strip() for x in value.split(LIST_SEPARATOR) if x.strip()]
    return ("; " if key == "response_style" else ", ").join(items)


def compose_answer(message: str, facts: dict[str, str], updates: dict[str, str] | None = None) -> str:
    """Câu trả lời xác định (không gọi model).

    - Câu hỏi/yêu cầu nhắc lại: liệt kê đúng các field được hỏi, chỉ dùng giá trị HIỆN TẠI trong `facts`
      (nên không bao giờ nhắc lại fact cũ đã bị đính chính).
    - Câu khẳng định: xác nhận ngắn những fact vừa ghi nhận.
    """

    sentences = split_sentences(message)
    if any(is_recall_request(s) for s in sentences):
        fields = requested_fields(message)
        if not fields:
            return "Mình chưa rõ bạn muốn hỏi thông tin nào."
        lines = []
        for key in fields:
            label = PROFILE_FIELDS[key]
            value = facts.get(key)
            lines.append(f"- {label}: {_display(key, value)}" if value else f"- {label}: mình chưa có thông tin này.")
        return "\n".join(lines)
    if updates:
        noted = "; ".join(f"{PROFILE_FIELDS.get(k, k)} = {_display(k, v)}" for k, v in updates.items())
        return f"Đã ghi nhận: {noted}."
    return "Đã ghi nhận."


# ---------------------------------------------------------------------------
# 4. Compact memory: tóm tắt phần lịch sử cũ của một thread
# ---------------------------------------------------------------------------

_NOTE_CHARS = 60
MAX_TOPICS = 15
_EDGE_PUNCT = "\"'“”‘’()[]{},;:!?…"


def extract_topics(text: str) -> list[str]:
    """Cụm "đáng nhớ" trong một đoạn: tên riêng, viết tắt, mã có chữ số (Artemis III, X-59, WMO, 2027...).

    Một token được coi là nổi bật nếu: có >= 2 chữ hoa (NASA, MLOps), hoặc có chữ số và không chỉ là số
    ngắn (X-59, Mach 1.1, 2027), hoặc viết hoa chữ đầu mà KHÔNG đứng đầu câu (Orion, Huế).
    Token nổi bật liền nhau được ghép thành một cụm (tối đa 4 token).
    """

    raws = normalize_text(text).split()
    tokens = [raw.strip(_EDGE_PUNCT).rstrip(".") for raw in raws]
    starts = [index == 0 or raws[index - 1][-1] in ".!?:" for index in range(len(raws))]

    def strong(index: int) -> bool:
        token = tokens[index]
        if not token:
            return False
        digits = sum(ch.isdigit() for ch in token)
        uppers = sum(ch.isupper() for ch in token)
        return (
            uppers >= 2
            or bool(digits and (digits >= 4 or digits < len(token.replace(".", ""))))
            or (token[0].isupper() and not starts[index])
        )

    phrases: list[str] = []
    current: list[str] = []
    for index, raw in enumerate(raws):
        token = tokens[index]
        salient = strong(index) or (
            # Đầu câu: "Artemis III cho mình..." -> "Artemis" tính nếu token liền sau nổi bật.
            bool(token) and token[0].isupper() and starts[index] and index + 1 < len(raws)
            and raw[-1] not in ".!?;:,…" and strong(index + 1)
        )
        if salient:
            current.append(token)
        if (not salient or raw[-1] in ".!?;:,…") and current:
            phrases.append(" ".join(current[:4]))
            current = []
    if current:
        phrases.append(" ".join(current[:4]))
    return phrases


def _summary_parts(
    messages: list[dict[str, str]], max_items: int
) -> tuple[dict[str, str], list[str], list[str]]:
    """Tách lịch sử thành (fact có cấu trúc, ghi chú ngắn về các message gần nhất, chủ đề nổi bật)."""

    facts: dict[str, str] = {}
    notes: list[str] = []
    topics: list[str] = []
    for message in messages:
        content = normalize_text(message.get("content", ""))
        if not content:
            continue
        if message.get("role") == "user":
            facts = merge_facts(facts, extract_profile_updates(content))
            topics += extract_topics(content)
        snippet = content if len(content) <= _NOTE_CHARS else content[:_NOTE_CHARS].rstrip() + "…"
        notes.append(f"{message.get('role', 'user')}: {snippet}")
    return facts, notes[-max_items:], topics


def _rank_topics(counter: dict[str, list], limit: int = MAX_TOPICS) -> list[str]:
    """Giữ `limit` chủ đề được nhắc nhiều nhất; hoà thì giữ chủ đề xuất hiện sớm hơn.

    `counter[key] = [số lần nhắc, thứ tự xuất hiện đầu tiên, cách viết gốc]`.
    """

    ranked = sorted(counter.values(), key=lambda entry: (-entry[0], entry[1]))
    return [entry[2] for entry in ranked[:limit]]


def _count_topics(counter: dict[str, list], topics: list[str], start_order: int) -> None:
    for offset, topic in enumerate(topics):
        key = _norm_key(topic)
        if key in counter:
            counter[key][0] += 1
        else:
            counter[key] = [1, start_order + offset, topic]


def render_summary(facts: dict[str, str], notes: list[str], topics: list[str] | None = None) -> str:
    lines = []
    if facts:
        lines.append("Facts: " + "; ".join(f"{PROFILE_FIELDS.get(k, k)}={v}" for k, v in facts.items()))
    if topics:
        lines.append("Topics: " + ", ".join(topics))
    if notes:
        lines.append("Earlier: " + " / ".join(notes))
    return "\n".join(lines)


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Summary heuristic: fact trích được + chủ đề nổi bật + ghi chú cắt ngắn của tối đa `max_items` message."""

    facts, notes, topics = _summary_parts(messages, max_items)
    counter: dict[str, list[int]] = {}
    _count_topics(counter, topics, 0)
    return render_summary(facts, notes, _rank_topics(counter))


@dataclass
class CompactMemoryManager:
    """Giữ nguyên `keep_messages` message gần nhất; phần cũ hơn được nén vào summary."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)
    max_summary_notes: int = 6

    def _thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [], "summary": "", "compactions": 0, "facts": {}, "notes": [], "topics": {}, "seen": 0,
            }
        return self.state[thread_id]

    def context_tokens(self, thread_id: str) -> int:
        """Số token của summary + toàn bộ message đang giữ (dùng cùng estimator)."""

        thread = self.state.get(thread_id)
        if not thread:
            return 0
        return estimate_tokens(thread["summary"]) + sum(estimate_tokens(m["content"]) for m in thread["messages"])

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._thread(thread_id)
        thread["messages"].append({"role": role, "content": content})
        if self.context_tokens(thread_id) > self.threshold_tokens and len(thread["messages"]) > self.keep_messages:
            self._compact(thread)

    def _compact(self, thread: dict[str, object]) -> None:
        keep = max(self.keep_messages, 0)
        messages: list[dict[str, str]] = thread["messages"]
        old, recent = (messages[:-keep], messages[-keep:]) if keep else (messages, [])
        if not old:
            return
        new_facts, new_notes, new_topics = _summary_parts(old, self.max_summary_notes)
        # Kế thừa summary cũ: fact cũ + fact mới (mới ghi đè), ghi chú nối tiếp rồi cắt,
        # chủ đề cộng dồn số lần nhắc qua MỌI lần compact rồi giữ top MAX_TOPICS.
        thread["facts"] = merge_facts(thread["facts"], new_facts)
        thread["notes"] = (thread["notes"] + new_notes)[-self.max_summary_notes:]
        _count_topics(thread["topics"], new_topics, thread["seen"])
        thread["seen"] += len(new_topics)
        thread["summary"] = render_summary(thread["facts"], thread["notes"], _rank_topics(thread["topics"]))
        thread["messages"] = list(recent)
        thread["compactions"] += 1

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if not thread:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(m) for m in thread["messages"]],
            "summary": thread["summary"],
            "compactions": thread["compactions"],
        }

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        return int(thread["compactions"]) if thread else 0
