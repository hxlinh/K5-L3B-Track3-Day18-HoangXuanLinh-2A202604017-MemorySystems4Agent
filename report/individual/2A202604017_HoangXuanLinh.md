# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Hoàng Xuân Lĩnh
- MSSV: 2A202604017
- Link repo và commit code đã chạy: https://github.com/hxlinh/K5-L3B-Track3-Day18-HoangXuanLinh-2A202604017-MemorySystems4Agent — commit: `[điền hash commit nộp bài]`
- Môi trường: Python 3.13.7, Windows 11 (10.0.26200), Git Bash. Phần bắt buộc chạy hoàn toàn offline, không API key; chỉ bonus B3 dùng API (môi trường riêng `.venv-live`).

```bash
python -m venv .venv && source .venv/Scripts/activate      # PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r lab/config/requirements.txt
python lab/tools/check_frozen.py                            # FROZEN OK: 39/39
python lab/tools/test_lab.py lab/tests/autograder -q        # 27 passed
python lab/tools/test_lab.py lab/tests/student -q           # 26 passed, 1 skipped (4 bắt buộc + 17 bổ sung + 6 bonus; test B3 cần langchain)
python lab/src/benchmark.py                                 # 2 bảng, xem lab/results/benchmark.txt
python lab/src/benchmark.py --bonus                         # bonus B1 + B2 (offline)
```

## Thiết kế CP1–CP3

**Ba lớp nhớ, tách vai trò rõ ràng:**

| Lớp | Nơi lưu | Phạm vi | Code |
|---|---|---|---|
| Short-term (recent) | RAM, theo `thread_id` | 1 thread | `CompactMemoryManager.state[thread]["messages"]` |
| Compact summary | RAM, theo `thread_id` | 1 thread | `CompactMemoryManager._compact`, `render_summary` |
| Persistent profile | `state/profiles/<user_id>/User.md` | Mọi thread, mọi instance | `UserProfileStore`, `upsert_facts` |

**Estimator** (`estimate_tokens`): `ceil(len(NFC(text).strip()) / 4)`; rỗng → 0, có nội dung → ≥ 1. Cả Baseline, Advanced và benchmark import cùng một hàm nên hai agent được đo cùng thước.

**Hồ sơ `User.md`:** markdown có cấu trúc theo `PROFILE_FIELDS`, ví dụ:

```markdown
# User Profile

- location (Nơi ở hiện tại): Huế
- profession (Nghề nghiệp hiện tại): backend engineer
```

`merge_facts` có hai chế độ: field đơn (tên, nơi ở, nghề, đồ uống, món ăn, thú cưng) **ghi đè** → đây là cơ chế correction; field danh sách (`response_style` ≤ 3 cụm, `interests` ≤ 8 mục) **nối thêm, bỏ trùng, giữ N mục mới nhất** → giới hạn tăng trưởng file.

**Bảo vệ đường dẫn** (`path_for`): chỉ chấp nhận ID khớp `^[A-Za-z0-9_-][A-Za-z0-9_.-]*$`, không chứa `..`; ID khác → `ValueError`. Tôi chọn từ chối thay vì "làm sạch" để hai ID khác nhau (`a/b`, `a_b`) không bao giờ dùng chung file. Sau đó kiểm tra lần hai `resolve().is_relative_to(root)`. File ghi bằng bytes UTF-8 để Windows không đổi `\n` → `\r\n` làm sai `file_size`.

**Trích fact** (`extract_profile_updates`):
1. Tách câu (`split_sentences`); bỏ câu hỏi (`?` hoặc từ hỏi "gì/đâu/là ai/bao nhiêu…"), câu yêu cầu nhắc lại ("Nhắc lại giúp…", "Tóm tắt…") và câu giả định ("Nếu…").
2. Tách mệnh đề theo `, ; :`, "nhưng", "chứ" để "giờ ở Huế **chứ** không còn ở Đà Nẵng" thành hai mệnh đề.
3. Nơi ở: địa danh (`find_known_locations`, hoặc cụm viết hoa sau "sống ở/đang ở") phải có từ báo hiệu ngay trước ("ở", "sống ở", "sang", "nơi ở hiện tại là"); bỏ nếu 4 từ trước có phủ định ("không", "từ", "chưa", "cũ") — chỉ xét đoạn giữa địa danh trước và địa danh này, để "từ Huế **sang** Đà Nẵng" cho ra Đà Nẵng; bỏ cả mệnh đề nếu chứa từ nhiễu ("họp", "công tác", "đùa", "chỉ là", "quê").
4. Nghề: cụm tiếng Anh kết thúc bằng engineer/developer/manager/… hoặc danh sách nghề tiếng Việt; từ báo hiệu ("làm", "là", "nghề", "sang") phải đứng **ngay trước**; bỏ mệnh đề có "không còn", "đừng", "đùa", "cũ".
5. Câu sau trong cùng message ghi đè câu trước.

Các cách diễn đạt được hỗ trợ ngoài dataset (khoá bằng `lab/tests/student/test_extra.py`): tên — "tên (mình) là X", "Mình tên X" (chỉ khi "mình" đứng đầu câu/mệnh đề, để "corgi của mình tên Bơ" không thành tên user), "gọi mình là X"; nơi ở — "sống ở/tại", "đang ở", "chuyển/dọn (nhà) về/ra/vào/tới/đến", "định cư tại", "nơi ở hiện tại là"; nghề — engineer/developer/manager…, kỹ sư/nhân viên/chuyên viên + 2 từ, kiến trúc sư, nhà báo, dược sĩ… Nhiễu được bỏ: "rời Huế", "chỉ là nơi đi du lịch/họp", "quê mình ở…", câu hỏi, câu "Nếu…".

**Compact** (`CompactMemoryManager.append`): sau mỗi `append`, nếu `tokens(summary) + Σ tokens(messages) > threshold_tokens` **và** số message > `keep_messages` thì chuyển phần cũ vào summary, giữ nguyên văn `keep_messages` message cuối, tăng counter của đúng thread đó. Summary **kế thừa** ba thành phần lưu riêng cho từng thread, render lại thành `Facts: … / Topics: … / Earlier: …`:
- `facts`: fact có cấu trúc, gộp bằng `merge_facts` (fact mới ghi đè) → fact ở lần compact đầu vẫn còn sau nhiều lần (test `test_repeated_compaction_preserves_earlier_stable_fact`).
- `topics`: chủ đề nổi bật (`extract_topics`: cụm viết hoa không ở đầu câu, viết tắt như WMO/NASA, mã có chữ số như X-59/2027), **cộng dồn số lần nhắc qua mọi lần compact**, giữ top 15 → chủ đề được nhắc nhiều không bị trôi. Ở stress, sau 13 lần compact summary vẫn còn Artemis III, X-59, WMO, BC, NASA (test `test_summary_keeps_topics_across_many_compactions`).
- `notes`: tối đa 6 ghi chú gần nhất, mỗi ghi chú cắt 60 ký tự → giới hạn độ dài summary.

**Baseline** (`agent_baseline.py`): mỗi thread một `SessionState`; prompt mỗi lượt = toàn bộ lịch sử thread (đã gồm message hiện tại); fact rút từ chính thread chỉ nằm trên RAM; không tạo `User.md`.

**Advanced** (`AdvancedAgent._reply_offline`) theo thứ tự: (1) trích fact → (2) ghi `User.md` → (3) append user vào compact → (4) prompt = `User.md` + summary + recent (recent đã chứa message hiện tại, không cộng lần hai) → (5) trả lời từ hồ sơ đọc lại từ đĩa → (6) append assistant, cộng `token(user) + token(response)`.

**Sinh câu trả lời** (`compose_answer`, dùng chung cho cả hai agent để chỉ khác nhau ở memory): câu hỏi → dò từ khoá để biết field nào được hỏi, liệt kê **giá trị hiện tại** của field đó; thiếu → "mình chưa có thông tin này". Vì chỉ đọc giá trị hiện tại, fact đã bị đính chính không bao giờ xuất hiện trong câu trả lời.

## Hai bảng benchmark CP4

Nguồn: [`lab/results/benchmark.txt`](../../lab/results/benchmark.txt) (`compact_threshold_tokens=600`, `compact_keep_messages=4`).

**Standard benchmark** — 10 conversation, 101 lượt, 14 câu recall

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2728 | 11737 | 0.000 | 1.00 | 0 | 0 |
| Advanced | 2667 | 24992 | 1.000 | 5.00 | 621 | 0 |

**Long-Context Stress benchmark** — 1 conversation, 16 lượt, 3 câu recall

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2808 | 22632 | 0.000 | 1.00 | 0 | 0 |
| Advanced | 2859 | 9375 | 1.000 | 5.00 | 499 | 13 |

**Định nghĩa chỉ số:**
- *Recall:* chuẩn hoá NFC + `casefold()` cả câu trả lời và chuỗi kỳ vọng; đủ mọi chuỗi = 1, một phần = 0.5, không có hoặc `expected` rỗng = 0; lấy trung bình trên mọi câu recall.
- *Response quality (0–5, heuristic offline, không phải đánh giá ngữ nghĩa của model thật):* `3 × (số chuỗi kỳ vọng tìm thấy / tổng)` + `1` nếu không chứa cụm "chưa có thông tin / không biết / chưa rõ / không nhớ" + `1` nếu ≤ 80 token (`0.5` nếu ≤ 160). Baseline được 1.00 chỉ nhờ điểm ngắn gọn.
- *Agent tokens only:* Σ `token(user) + token(response)` của mọi lượt, gồm lượt recall; mỗi message tính một lần.
- *Prompt tokens processed:* Σ context thực sự dùng ở mỗi lượt — Baseline: toàn bộ lịch sử thread; Advanced: `User.md` + summary + recent; message hiện tại đúng một lần; không có system prompt.
- *Memory growth:* Σ (kích thước `User.md` sau − trước) cho mọi user trong suite; Baseline = 0.
- *Compactions:* Σ số lần compact trên mọi training và recall thread.

**Giao thức:** mỗi suite một `TemporaryDirectory`, mỗi agent một thư mục con (`dataclasses.replace(config, state_dir=…)`), không đụng `state/` thật; hai agent nhận cùng conversations, cùng thứ tự; sau mỗi conversation hỏi recall ngay, **mỗi câu một thread mới** (`000-conv-01::recall-0`, …); chỉ `question` đi vào agent, `expected_contains` chỉ vào hàm chấm; hồ sơ được giữ giữa các conversation trong cùng suite.

**Đối chiếu hai lần chạy:** chạy `benchmark.py` hai lần liên tiếp, `cmp` hai output → giống hệt từng byte. Offline xác định + state tạm sạch nên không có chênh lệch giữa các lần chạy.

## Phân tích và test CP5

**Recall qua instance mới.** Baseline đạt 0 ở cả hai suite vì mỗi câu recall ở thread mới — nó vẫn nhớ trong thread cũ (test `test_baseline_same_thread_and_fresh_thread`) nhưng không có gì mang sang thread mới. Advanced đạt 1.0 vì `User.md` nằm trên đĩa: `test_advanced_recalls_after_instance_restart` tạo instance mới từ cùng `state_dir` vẫn trả lời được tên và nơi ở.

**Vì sao Advanced tốn hơn ở hội thoại ngắn (Standard: 24992 vs 11737, ×2.1).** Mỗi conversation Standard chỉ ~10 lượt ngắn, lịch sử không bao giờ vượt 600 token nên compact = 0 — Advanced không được lợi gì từ nén, nhưng phải nạp `User.md` (~600 byte ≈ 150 token) vào **mọi** lượt trong 115 lượt. Đây là chi phí cố định để đổi lấy recall 1.0. Cùng lý do, lượt 1 của stress: Baseline 187 token, Advanced 250 token (63 token là hồ sơ vừa được ghi từ chính câu đó).

**Compact thay đổi prompt load ở thread dài.** Prompt từng lượt của training thread stress (đo bằng `reply()["prompt_tokens"]`):

| Lượt | 1 | 3 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | Tổng 16 lượt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 187 | 542 | 702 | 1023 | 1342 | 1664 | 1974 | 2251 | 2568 | 22560 |
| Advanced | 250 | 605 | 507 | 548 | 560 | 615 | 645 | 596 | 613 | 8985 |

Baseline tăng tuyến tính mỗi lượt (lượt k nạp 2k − 1 message) nên tổng tăng gần bậc hai; Advanced đi ngang ~500–650 sau khi compact bắt đầu ở lượt 4, tổng giảm ~60%. (Bảng benchmark là 22632/9375 vì cộng thêm 3 thread recall.) *Agent tokens only* gần bằng nhau ở hai agent (cùng input) — cột này không phản ánh chi phí gọi model; chi phí input thật tương ứng với *Prompt tokens processed*.

**Memory growth.** 621 byte (Standard) / 499 byte (Stress). Hồ sơ bị chặn tăng trưởng nhờ field đơn ghi đè và field danh sách giới hạn N mục; nhưng mỗi byte hồ sơ là chi phí token lặp lại ở mọi lượt, nên hồ sơ càng dài thì overhead càng lớn.

**Rủi ro và giới hạn heuristic:**
- *Fact sai:* trích fact bằng từ khoá — cách nói ngoài mẫu ("dọn về Huế", "gọi mình là An") bị bỏ sót; câu phủ định phức tạp có thể bị hiểu sai. Địa danh chỉ nhận trong `KNOWN_LOCATIONS` hoặc cụm viết hoa sau "sống ở/đang ở".
- *Field danh sách không xoá được:* "Mình không thích bullet nữa" không xoá style cũ; style trong stress còn lặp ý ("3 bullet ngắn…" hai lần) → câu trả lời dài hơn cần thiết dù quality heuristic vẫn 5.00.
- *Summary mất chi tiết:* summary giữ fact và **tên chủ đề** (Artemis III, X-59, WMO, BC) nhưng không giữ nội dung/lập luận (vd "pattern readiness – externality – uncertainty – efficiency" của user trong stress). Phiên bản đầu chỉ giữ 60 ký tự đầu mỗi message nên mất cả tên chủ đề; tôi bổ sung `extract_topics` để sửa. Test prompt-load chứng minh có nén, không chứng minh summary đủ ý — muốn giữ lập luận cần summary bằng LLM.
- *Giới hạn so khớp chuỗi:* recall/quality chỉ kiểm tra chuỗi có xuất hiện; một câu trả lời liệt kê cả nơi cũ lẫn nơi mới vẫn được điểm recall. Test correction (`test_correction_questions_and_noise` và test cá nhân) bổ sung assertion *không được xuất hiện* để bù.
- *Giới hạn mô phỏng offline:* estimator `len/4` không phải tokenizer thật; không có system prompt, prompt caching hay giá output; response là template xác định, không phải LLM.

**Bốn test cá nhân** ([`lab/tests/student/test_agents.py`](../../lab/tests/student/test_agents.py), log [`pytest-student.txt`](../../lab/results/pytest-student.txt): cả 4 test bắt buộc passed; cùng thư mục có [`test_extra.py`](../../lab/tests/student/test_extra.py) — 17 ca ngoài dataset cho cách diễn đạt khác, nhiễu và summary giữ chủ đề — và `test_bonus.py` của phần bonus). Tất cả dùng `tmp_path`, `make_config` đặt `state_dir` trong `tmp_path`, ngưỡng compact 80/keep 2, và dùng giá trị **ngoài dataset** (Quốc Bảo, Cần Thơ, Đà Lạt, Vũng Tàu, data analyst):
1. `test_user_markdown_read_write_edit` — đọc file chưa có, ghi/đọc lại từ instance mới, `edit_text` chỉ thay lần đầu (chuỗi "Cần Thơ" xuất hiện 2 lần), không tìm thấy → `False` và nội dung giữ nguyên, tách user, `file_size` theo byte UTF-8, 4 ID độc hại → `ValueError`.
2. `test_compact_trigger` — ≥ 2 lần compact, recent giữ nguyên văn và thứ tự, summary vẫn chứa tên từ message đầu, summary < 1/3 phần lịch sử nó thay thế, thread khác không bị ảnh hưởng; Advanced compact trên thread dài.
3. `test_cross_session_recall` — chuỗi đính chính Cần Thơ → Đà Lạt, nhiễu "Vũng Tàu chỉ là nơi đi công tác", câu hỏi chứa địa danh cũ; Baseline nhớ cùng thread / quên thread mới / không tạo file; Advanced instance mới + thread mới trả lời đúng tên, nơi ở, nghề và **không** chứa "cần thơ", "vũng tàu"; user khác không thấy hồ sơ.
4. `test_compact_reduces_prompt_load_on_long_thread` — 31 lượt dài: tổng prompt Advanced < 1/2 Baseline, prompt lượt cuối Advanced nhỏ hơn 1/5 Baseline, và tên học ở lượt 1 vẫn được nhớ ở thread mới sau nhiều lần compact.

Log core: [`pytest-core.txt`](../../lab/results/pytest-core.txt) — 27 passed; toàn bộ `python lab/tools/test_lab.py -q` — 73 passed, 1 skipped trong `.venv` (74 passed trong `.venv-live`, log [`bonus-pytest-live-env.txt`](../../lab/results/bonus-pytest-live-env.txt)).

**Lỗi đã tìm được và cách sửa.** Autograder CP1 pass ngay lần đầu, nhưng khi chạy trích fact trên toàn bộ dataset để tự kiểm tra, hồ sơ sau conv-03 vẫn ghi nơi ở là Đà Nẵng. Nguyên nhân: regex tách mệnh đề có từ "còn", nên câu "giờ mình đang ở Huế chứ không **còn** ở Đà Nẵng" bị cắt thành `"không"` | `"ở Đà Nẵng mỗi ngày nữa"` — mệnh đề thứ hai mất từ phủ định nên Đà Nẵng được coi là nơi ở mới. Sửa: bỏ "còn" khỏi `_CLAUSE_SPLIT`. Kiểm lại: chạy lại script trích fact trên dataset → sau conv-03 `location = Huế`, sau stress `location = Đà Nẵng`; test cá nhân `test_cross_session_recall` khoá hành vi này với câu "Mình không còn ở Cần Thơ, giờ…". Các lỗi khác tìm được cùng cách: "làm backend engineer" bị trích thành "m backend engineer" (regex ASCII coi "à" là ranh giới từ), "giải thích benchmark" bị hiểu là sở thích, "Sang thread mới rồi, nhắc lại giúp mình…" không được nhận là câu hỏi recall (recall stress câu 1 = 0 trước khi sửa).

## Bonus và tự đánh giá

Thực hiện cả ba bonus. Mọi bonus **tách khỏi phần bắt buộc**: decay tắt mặc định, live chỉ bật khi có `.env`, và `python lab/src/benchmark.py` cho ra bảng bắt buộc giống hệt từng byte trước khi thêm bonus. Log bonus riêng: [`bonus-offline.txt`](../../lab/results/bonus-offline.txt), [`bonus-live-standard.txt`](../../lab/results/bonus-live-standard.txt), [`bonus-live-stress.txt`](../../lab/results/bonus-live-stress.txt), [`bonus-live-stress-run2.txt`](../../lab/results/bonus-live-stress-run2.txt), [`bonus-live-standard3.txt`](../../lab/results/bonus-live-standard3.txt), [`bonus-pytest-live-env.txt`](../../lab/results/bonus-pytest-live-env.txt); test: [`lab/tests/student/test_bonus.py`](../../lab/tests/student/test_bonus.py).

### B1 — Confidence threshold

`extract_fact_candidates` trả mọi ứng viên fact kèm độ tin cậy: theo loại field (tên 0.95; nơi ở/nghề/đồ uống/món ăn/thú cưng 0.9; style 0.8; sở thích và địa danh ngoài danh sách 0.75), **trừ 0.45** nếu câu có cụm rào đón ("hình như", "có lẽ", "chưa chắc", "đang cân nhắc", "sẽ chuyển"…). `extract_profile_updates(message, min_confidence)` **lọc trước rồi mới gộp**, nên câu rào đón phía sau không xoá được fact chắc chắn phía trước trong cùng message. Cả hai agent dùng `config.confidence_threshold` (mặc định 0.7).

Đối chứng trên dữ liệu tự tạo (không thuộc dataset đề; `forbidden` chỉ dùng để chấm), `python lab/src/benchmark.py --bonus`:

| Ngưỡng | Recall | Tỷ lệ câu nhắc fact sai | Prompt tokens | `User.md` cuối |
|---|---:|---:|---:|---|
| 0.0 (tin mọi câu) | 0.500 | 0.5 | 888 | Đà Lạt, data engineer, **cà phê đen** (đồ uống từ câu "Có lẽ…") |
| **0.7** | **1.000** | **0.0** | 857 | Đà Lạt, data engineer, trà gừng |
| 0.95 | 0.250 | 0.0 | 478 | chỉ còn tên |

Ngưỡng 0 để câu "Hình như sang năm mình sẽ chuyển sang sống ở Hà Nội" và "đang cân nhắc chuyển sang product manager" ghi đè fact thật → 50% câu recall trả lời sai. Ngưỡng 0.95 quá chặt, bỏ cả fact chắc chắn → recall 0.25. Đính chính dứt khoát ("giờ mình đã chuyển sang sống ở Đà Lạt") vẫn đi qua ngưỡng 0.7. **Rủi ro:** độ tin cậy là heuristic từ khoá — câu chắc chắn nhưng dùng từ "có lẽ" theo thói quen bị bỏ; câu rào đón theo cách diễn đạt khác vẫn lọt.

### B2 — Memory decay

`MemoryDecay`: `strength = confidence × 0.5^(tuổi / (half_life × min(count, 4)))`, với *tuổi* = số lượt của user kể từ lần nhắc gần nhất (đồng hồ logic, xác định, lưu trong `memory_meta.json` cạnh `User.md` nên sống qua instance mới). Nhắc lại cùng giá trị → `count + 1` (mờ chậm hơn); đính chính → `count = 1`. Field `name` được ghim. Fact có `strength < 0.35` bị **loại khỏi prompt và câu trả lời nhưng vẫn còn trong `User.md`** (soft decay) — nhắc lại là dùng được ngay. Bật bằng `AdvancedAgent(..., decay_half_life_turns=N)` hoặc env `MEMORY_DECAY_HALF_LIFE_TURNS`.

Đối chứng trên Standard suite (115 lượt):

| Half-life | Recall | Quality | Prompt tokens | Fact còn dùng / đã lưu (cuối) | Fact đã mờ |
|---|---:|---:|---:|---:|---|
| tắt | 1.000 | 5.00 | 24992 | 8/8 | — |
| 30 lượt | 0.821 | 4.14 | 23154 | 5/8 | đồ uống, món ăn, thú cưng |
| 10 lượt | 0.786 | 3.96 | 20442 | 5/8 | đồ uống, món ăn, thú cưng |
| 5 lượt | 0.464 | 2.48 | 18572 | 3/8 | + nơi ở, nghề |

**Tác động recall và nguy cơ quên fact còn đúng:** decay giảm prompt tối đa ~26% nhưng recall giảm theo. Món ăn (mì Quảng) và thú cưng (corgi) chỉ được *khai báo* ở conv-04 — các lượt sau nhắc "Con Bơ…", "ăn mì Quảng" nhưng không khớp mẫu trích fact nên không làm mới — đến conv-08/conv-10 đã mờ dù **vẫn đúng**. Decay theo thời gian không phân biệt được "cũ" với "hết hiệu lực"; correction mới là cơ chế đúng để thay fact sai. Với dataset này decay không có lợi; nó hợp với fact tạm thời (dự án đang làm, nơi công tác) hơn fact ổn định (tên, thú cưng, sở thích lâu dài). Test: `test_b2_decay_*` (công thức, quên sau 6 lượt + sống lại khi nhắc, giảm prompt).

### B3 — Live mode

Thiết kế: **lớp nhớ giữ nguyên** (trích fact, `User.md`, compact, summary vẫn do code xác định), model thật chỉ thay phần **sinh câu trả lời**. Advanced gửi `system` = chỉ dẫn + `<profile>` + `<summary>`, sau đó là recent messages; Baseline gửi `system` + toàn bộ lịch sử thread. `_maybe_build_langchain_agent` dùng `build_chat_model(self.config.model)` nên đổi provider chỉ bằng `.env` (`LLM_PROVIDER=gemini|openai|…`). `invoke_live` giãn nhịp gọi (`LIVE_MIN_INTERVAL_SEC=4` ≈ 15 RPM) và retry lũy thừa khi gặp 429/quota. Core không bị ảnh hưởng: test cố định ép offline, benchmark bắt buộc tạo agent với `force_offline=True`.

Chạy: `python -m venv .venv-live` → `pip install -r lab/config/requirements-live.txt` → tạo `.env` (không commit) với `LAB_FORCE_OFFLINE=0`, `LLM_PROVIDER=gemini`, `LLM_MODEL=gemini-3.5-flash-lite`, `GEMINI_API_KEY=…` → `.venv-live/Scripts/python.exe lab/src/benchmark.py --live --suite stress`. Chọn Gemini 3.5 Flash Lite vì là model text mới nhất có hạn mức free 15 RPM / 500 RPD trên project (các model Flash chỉ 20 RPD — không đủ cho 38 lần gọi; Gemma 4 có 14.4K RPD nhưng chỉ 16K TPM, không đủ cho prompt của Baseline ở stress).

**Standard suite đầy đủ — offline vs live** (10 conversation, 115 lần gọi mỗi agent; log [`bonus-live-standard.txt`](../../lab/results/bonus-live-standard.txt)):

| Agent | Agent tokens only | Prompt tokens (estimator) | Input tokens provider báo | Recall | Quality | Memory growth | Compactions |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline offline | 2728 | 11737 | — | 0.000 | 1.00 | 0 | 0 |
| Advanced offline | 2667 | 24992 | — | 1.000 | 5.00 | 621 | 0 |
| Baseline live | 5365 | 28936 | 31579 | 0.107 | 1.57 | 0 | 0 |
| Advanced live | 5064 | 49093 | 57591 | 0.964 | 4.95 | 621 | 2 |

**Stress suite — offline vs live, chạy live 2 lần** (19 lần gọi mỗi agent mỗi lần; log [`bonus-live-stress.txt`](../../lab/results/bonus-live-stress.txt) = lần 1, [`bonus-live-stress-run2.txt`](../../lab/results/bonus-live-stress-run2.txt) = lần 2):

| Agent | Agent tokens only | Prompt tokens (estimator) | Input tokens provider báo | Recall | Quality | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline offline | 2808 | 22632 | — | 0.000 | 1.00 | 0 |
| Advanced offline | 2859 | 9375 | — | 1.000 | 5.00 | 13 |
| Baseline live — lần 1 | 4481 | 35542 | 37697 | 0.000 | 1.00 | 0 |
| Advanced live — lần 1 | 3531 | 12969 | 14518 | 0.667 | 4.25 | 22 |
| Baseline live — lần 2 | 3941 | 32689 | 34906 | 0.000 | 1.00 | 0 |
| Advanced live — lần 2 | 3303 | 13126 | 15008 | 0.667 | 4.25 | 19 |

(Lần 1 chạy trước khi summary có dòng `Topics`; lần 2 chạy trên code nộp bài. Log [`bonus-live-standard3.txt`](../../lab/results/bonus-live-standard3.txt) là lần thử đầu với 3 conversation.)

Nhận xét:
- **Lớp nhớ hoạt động y hệt ở live:** Advanced vẫn trả lời đúng DũngCT Stress, MLOps engineer, Đà Nẵng ở thread mới; Baseline live nói "chưa có thông tin… do đây là thread mới".
- **Đánh đổi ngắn/dài giữ nguyên ở live, đo bằng tokenizer thật:** Standard (hội thoại ngắn) Advanced tốn input gấp **1.82×** Baseline (57591 vs 31579; offline 2.13×); Stress (hội thoại dài) Advanced tiết kiệm **57–61%** (offline 59%).
- **Recall live của Advanced thấp hơn offline nhưng không phải vì quên:** (1) stress — model viết lại style thành "Gọn, có cấu trúc, kèm ví dụ thực chiến…", đúng ý nhưng thiếu chuỗi "3 bullet" → 0.5 điểm/câu, lặp lại ở cả hai lần chạy; (2) Standard conv-09 — câu hỏi đòi "**hai** mối quan tâm chính", model chọn "AI agent, benchmark memory" và bỏ "Python". Giới hạn của chấm bằng so khớp chuỗi; live cần LLM-judge hoặc chấm ngữ nghĩa.
- **Recall Baseline live 0.107 là dương tính giả, không phải trí nhớ:** model lặp lại chữ có sẵn trong câu hỏi ("Bạn biết DũngCT là ai…", "…còn ở Huế không?"), hoặc lấy "ngắn gọn (tối đa 3 bullet)" từ chính system prompt của bài rồi gán thành sở thích của user. Ở câu DũngCT, model còn **bịa** DũngCT là một streamer nổi tiếng (hallucination) — rủi ro khi agent không có memory mà vẫn cố trả lời. Đây là lý do test correction của bài kiểm tra cả chuỗi *không được xuất hiện*.
- **Câu trả lời live dài hơn** (agent tokens gần gấp đôi ở Standard) → nhiều compaction hơn (stress 19–22 so với 13) và prompt lớn hơn.
- **Độ lặp lại:** model bỏ qua `temperature` (cảnh báo "fixed sampling defaults"). Hai lần chạy stress lệch −7% (Baseline) / +3% (Advanced) input tokens, recall và quality giống nhau. Offline (xác định, trùng từng byte) là phép đo chính; live là đối chứng.
- **Estimator `len/4` thấp hơn tokenizer thật 6–19%** (vd 28936 vs 31579; 49093 vs 57591) — đủ để so sánh tương đối, không dùng làm hoá đơn.
- **Chi phí:** 374 lần gọi benchmark + 1 lần gọi thử, ~213K input tokens provider báo, trong hạn mức free (15 RPM / 500 RPD, 0 đồng); Standard đầy đủ mất ~7.6 phút mỗi agent do giãn nhịp 4 s. Với giá trả phí, chi phí tỷ lệ với cột *input tokens*.
- **Rủi ro khác:** free tier có thể dùng dữ liệu gửi lên để cải thiện sản phẩm → chỉ gửi dữ liệu giả lập; key nằm trong `.env` (bị `.gitignore`), mọi log/báo cáo đã quét không chứa key; rate limit có thể làm benchmark chậm/thất bại (đã có retry lũy thừa).

| Mã | Tiêu chí | Tự chấm | Ghi chú |
|---|---|---:|---|
| C1 | Estimator | 5/5 | Dùng chung, xác định |
| C2 | CRUD + đường dẫn | 10/10 | Từ chối ID không an toàn, tách user |
| C3 | Compact | 15/15 | Giữ recent, summary kế thừa fact + chủ đề qua nhiều lần compact, counter theo thread, giảm prompt ~59% ở stress |
| C4 | Baseline | 10/10 | |
| C5 | Persistent recall | 15/15 | Đọc lại sau instance mới |
| C6 | Correction / nhiễu / tách user | 10/10 | Đúng trên dataset và 17 ca ngoài dataset (cách nói khác, nhiễu); giới hạn heuristic đã nêu ở trên |
| C7 | Định nghĩa chỉ số | 10/10 | |
| C8 | Giao thức benchmark | 10/10 | |
| C9 | Test cá nhân | 5/5 | |
| C10 | Báo cáo | 10/10 | Đủ mục; hash commit ở đầu báo cáo |
| | **Tổng bắt buộc** | **100/100** | |
| B1 | Confidence threshold | 3/3 | Đối chứng 3 ngưỡng, test trước/sau |
| B2 | Memory decay | 3/3 | Test xác định theo lượt, phân tích nguy cơ quên fact đúng |
| B3 | Live mode | 4/4 | Provider qua config, Gemini thật trên cả hai suite đầy đủ, stress chạy 2 lần, so offline/live, chi phí/rủi ro, log không có secret |
| | **Tổng bonus** | **10/10** | |

Tự chấm đối chiếu từng điều kiện trong `docs/RUBRIC.md`; điểm cuối cùng do TA quyết định sau khi đọc code và vấn đáp.

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI:** Claude Code (Claude Opus 5.5) được dùng để hỗ trợ code, giảng bài và chỉnh sửa báo cáo.
- **Cách kiểm chứng:** ngoài autograder, chạy script trích fact trên toàn bộ hai dataset để xem hồ sơ sau từng conversation; chạy recall thủ công từng câu; in prompt từng lượt của stress test; chạy benchmark hai lần và so sánh byte.
- **Tài liệu:** đề bài trong repo (`docs/contracts.md`, `docs/student_guide.md`, `docs/RUBRIC.md`), helper `vi_text.py`; bảng hạn mức rate limit của project trong Google AI Studio để chọn model cho B3.
- **Dịch vụ ngoài (bonus B3):** Gemini API (`gemini-3.5-flash-lite`, free tier) chỉ nhận dữ liệu giả lập của lab.
- **Khó khăn:** trích fact tiếng Việt bằng heuristic mà không khớp câu chữ dataset — đặc biệt phân biệt đính chính ("không còn ở A, giờ ở B"), nhiễu ("chỉ là nơi đi họp") và câu hỏi có chứa địa danh. Quyết định tôi giải thích được: tách mệnh đề rồi xét từ báo hiệu ngay trước thực thể; field đơn ghi đè, field danh sách giới hạn N; trả lời chỉ từ giá trị hiện tại của hồ sơ.
