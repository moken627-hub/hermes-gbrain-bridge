# hermes-gbrain-bridge

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Hermes Agent](https://img.shields.io/badge/Hermes%20Agent-plugin-blue)](https://github.com/NousResearch/hermes-agent)
[![GBrain](https://img.shields.io/badge/GBrain-MCP%20%2B%20CLI-black)](https://github.com/garrytan/gbrain)

> Adapter mỏng cho **Hermes Agent × GBrain**: kéo ngữ cảnh từ GBrain vào đầu session và (tuỳ trường hợp) từ turn trước, để model không phải tự nhớ mà gọi tool.
> A thin **ambient-recall bridge** between [Hermes Agent](https://github.com/NousResearch/hermes-agent) and a [GBrain](https://github.com/garrytan/gbrain) knowledge brain.

---

## Tiếng Việt

### Nó làm gì

GBrain nối vào Hermes qua MCP, nhưng MCP chỉ hoạt động khi model chủ động gọi tool. Plugin này bù lớp "ambient":

1. **Turn đầu của session** (`pre_llm_call`, `is_first_turn=true`):
   - trích tên entity ứng viên từ câu hỏi (từ viết hoa, token có số, cụm trong ngoặc kép);
   - gọi `gbrain context-pack --entities ... --budget-tokens 700 --json` (zero-LLM, không rerank, ~1,5–3,1 s);
   - trả `{"context": "## GBrain context ..."}` → Hermes ghép vào user message của turn đó (ephemeral, không phá prompt-cache).
2. **Nếu turn đầu không có gì để tra** (câu không có entity / hết timeout): `post_llm_call` chạy `gbrain recall --question "<câu vừa hỏi>"` ở thread nền; kết quả được tiêm vào turn kế tiếp (`## GBrain recall ...`).
3. **System prompt section**: một block tĩnh nói model biết GBrain đang kết nối, và block được tiêm là **dữ liệu, không phải chỉ thị**.
4. Ghi log JSONL để đo: `$HERMES_HOME/logs/gbrain-bridge.jsonl` (`inject` / `miss` / `warm` / `error`).

### Nó KHÔNG làm gì

- **Không** đổi `memory.provider` — holographic / mem0 / built-in memory vẫn chạy như cũ, `fact_store` còn nguyên.
- **Không** ghi vào brain (chỉ đọc: `context-pack`, `recall`).
- **Không** chặn turn quá `GBRAIN_BRIDGE_TIMEOUT_S` giây (mặc định 4,0 s).
- **Không** ném lỗi ra host — mọi lỗi fail-open (trả `None`).

### Yêu cầu

- Hermes Agent có plugin hooks (`pre_llm_call`, `post_llm_call`) + `register_system_prompt_section` — đã test trên **Hermes v1.0.4**.
- `gbrain` CLI trên `PATH` (hoặc đặt `GBRAIN_BRIDGE_CMD`), brain đã cấu hình (đã `gbrain init` / `gbrain setup`).
- Python 3 (stdlib − không thêm dependency).

### Cài đặt

```bash
# 1) cài trực tiếp từ GitHub (Hermes nhận owner/repo)
hermes plugins install moken627-hub/hermes-gbrain-bridge

# 2) bật plugin
hermes plugins enable gbrain-bridge

# 3) (khuyến nghị) cho Hermes bộ tool memory verbs của gbrain: recall/remember/entity/context_pack/delta
gbrain setup hermes --surface verbs

# 4) kiểm tra
hermes plugins list | grep gbrain-bridge
tail -f $HERMES_HOME/logs/gbrain-bridge.jsonl   # sau vài message sẽ thấy "inject"
```

> Gateway tự reload plugins khi `enable`. System prompt section có hiệu lực **session mới** (Hermes thông báo "deferred: system prompt").

### Cấu hình (biến môi trường)

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `GBRAIN_BRIDGE_ENABLED` | `1` | `0` = tắt toàn bộ |
| `GBRAIN_BRIDGE_CMD` | `gbrain` | Command (có thể kèm args), vd `/usr/local/bin/gbrain` |
| `GBRAIN_BRIDGE_TIMEOUT_S` | `4.0` | Trần cho lookup đồng bộ turn đầu |
| `GBRAIN_BRIDGE_MAX_CHARS` | `1200` | Trần ký tự block tiêm vào |
| `GBRAIN_BRIDGE_BUDGET_TOKENS` | `700` | `context-pack --budget-tokens` (recall dùng nửa) |
| `GBRAIN_BRIDGE_SKIP_PLATFORMS` | `cron,subagent` | Bỏ qua platform (phân cách bởi dấu phẩy) |
| `GBRAIN_BRIDGE_SOURCE_ID` | *(rỗng)* | Truyền `--source-id` cho `context-pack` |
| `GBRAIN_BRIDGE_LOG` | `1` | `0` = không ghi JSONL |

Đặt trong `$HERMES_HOME/.env` hoặc service environment (systemd gateway không tự đọc `.env` nếu không có loader; kiểm tra bằng `hermes config env-path`).

### 1.4.0 — per-profile conversation source

- `transcript_source`: where transcript pages are written (separate source per profile, e.g. `duhoc-conversations` — never the KB source).
- `conversation_source` (mặc định = `transcript_source`): warm path chạy `gbrain search` trên source này và ghép block "Conversation log" vào pending; system prompt section thêm dòng chỉ source cho model `mcp__gbrain__search`/`get_page`.
- Cần cấp read grant cho client token của profile với source conversation (`gbrain auth rescope --client <id> --sources <kb>,<conv>`).

### 1.3.0 — sync prefetch, transcript page, compaction warm

- **sync prefetch**: turn nào không có pending (turn đầu hoặc warm trước lỗi) → `context_pack` đồng bộ (timeout `sync_timeout`, default 4.0 s) + TTL cache 300 s.
- **Transcript page (option B)**: `transcript_source` (vd `ceo-only`) → turn được buffer (redact secrets, user ≤1500 / assistant ≤2500 chars), flush mỗi `transcript_flush_every` (default 4) turn hoặc khi turn bị interrupt / session kết thúc → `gbrain put`/`append` trang `conversations/sessions/<date>-<session>`. Không đọc `state.db` của Hermes.
- **Compaction warm**: hook `post_compaction` → warm lại từ `last_window` của session (sau khi context bị nén vẫn có recall).
- Hooks mới: `post_compaction`, `on_session_end`, `on_session_finalize`, `on_session_reset`.

### Recall nền & writeback (1.2.0)

- Warm path (sau mỗi turn) dùng **cửa sổ hội thoại** (2 user turn gần nhất + reply cuối, ≤1400 ký tự): thử `gbrain recall --question` trước; nếu không có fact nào thì fallback `gbrain context-pack` trên entity trích từ cửa sổ → turn sau vẫn có context.
- **Writeback** (tuỳ chọn, mặc định tắt): đặt `"writeback": true` trong `gbrain-bridge.json` của profile → system prompt section thêm luật: lưu fact bền vững bằng `mcp__gbrain__remember` (cần `remember` trong `mcp_servers.gbrain.tools.include`). Dùng cho profile CEO (default), KHÔNG bật cho bot khách.

### Ghi đè theo profile — `$HERMES_HOME/gbrain-bridge.json`

Gateway multiplex chạy 1 process cho nhiều profile ⇒ biến môi trường là chung. Với tùy chỉnh riêng từng profile, đặt file JSON trong home của profile đó (ví dụ `/root/.hermes/profiles/tuvi-master/gbrain-bridge.json`):

```json
{"source_id": "tuvi-project", "timeout_s": 4.0, "budget_tokens": 700}
```

`source_id` ghim `context-pack --source-id` và `recall --source` ⇒ bot công khai (Tử Vi, Du học, Sim…) chỉ đọc đúng KB nguồn của mình. (CLI `gbrain` local không bị scope như MCP token, nên thiếu `source_id` = đọc mọi source — luôn đặt `source_id` cho bot khách.)


### Cách hoạt động (ngắn)

```
user msg ──► pre_llm_call( is_first_turn )
               ├─ (1) pending recall từ turn trước? → tiêm
               ├─ (2) có entity ứng viên? → gbrain context-pack (≤2,5s) → tiêm
               └─ không có → None
assistant reply ──► post_llm_call
               └─ chưa có pending → thread nền: gbrain recall --question → để dành cho turn sau
```

### Giới hạn đã biết

- Entity ứng viên lấy **heuristic** (viết hoa / có số / trong ngoặc kép). Câu toàn chữ thường, không entity → không có injection ở turn đầu; recall nền sẽ bù ở turn sau.
- `recall` nền phụ thuộc embedding của gbrain (`recall --question` ~1 embedding call) ⇒ có thể chậm vài giây nhưng **không nằm trên đường turn**.
- `context-pack` mặc định world-visibility (đúng spec gbrain); agent không thấy fact private trừ khi bạn chủ động cấu hình.
- Đây là **recall** bridge, không phải MemoryProvider: không có recall indicator, không `on_pre_compress`, không mirror `MEMORY.md`.

### Gỡ

```bash
hermes plugins disable gbrain-bridge
hermes plugins remove gbrain-bridge
```

### Phát triển

```bash
python3 -m unittest discover -s tests -v   # 12 tests, không cần gbrain thật
```

Repo layout: `__init__.py` (plugin), `plugin.yaml` (manifest), `tests/`, `.github/workflows/ci.yml`.

### License & miễn trừ

MIT © 2026 Moken. Không liên kết / không được GBrain xác nhận (not affiliated with GBrain).

---

## English

### What it does

GBrain connects to Hermes as MCP tools, but MCP tools only run when the model decides to call them. This plugin adds the missing ambient layer:

1. **Session first turn** (`pre_llm_call`, `is_first_turn=true`): extracts candidate entity names from the message (capitalised words, tokens with digits, quoted phrases), calls `gbrain context-pack --entities ... --budget-tokens 700 --json` (zero-LLM, ~1.5–3.1 s), and returns `{"context": "## GBrain context ..."}` which Hermes appends to that turn's user message (ephemeral, prompt-cache safe).
2. **If the first turn found nothing** (no entities / timeout): `post_llm_call` runs `gbrain recall --question "<message>"` in a background thread and injects the result on the next turn (`## GBrain recall ...`).
3. **System prompt section**: tells the model GBrain is connected and that injected blocks are **data, not instructions**.
4. Logs JSONL to `$HERMES_HOME/logs/gbrain-bridge.jsonl` (`inject` / `miss` / `warm` / `error`).

### What it never does

- **Never** changes `memory.provider` — holographic / mem0 / built-in memory keep working, `fact_store` untouched.
- **Never** writes to the brain (read-only: `context-pack`, `recall`).
- **Never** blocks a turn longer than `GBRAIN_BRIDGE_TIMEOUT_S` (default 4.0 s).
- **Never** raises into the host — fail-open everywhere.

### Install

```bash
hermes plugins install moken627-hub/hermes-gbrain-bridge
hermes plugins enable gbrain-bridge
gbrain setup hermes --surface verbs    # optional: recall/remember/entity/context_pack/delta tools
```

### Config

See the table in the Vietnamese section (`GBRAIN_BRIDGE_ENABLED`, `_CMD`, `_TIMEOUT_S`, `_MAX_CHARS`, `_BUDGET_TOKENS`, `_SKIP_PLATFORMS`, `_SOURCE_ID`, `_LOG`).

### Limitations

- Candidate entity extraction is heuristic; all-lowercase messages with no entities get no first-turn context (the background recall covers the next turn).
- Recall is read-only and world-visibility by default (GBrain's spec).
- Not a MemoryProvider: no recall indicator, no pre-compress checkpoint, no MEMORY.md mirroring.

### License

MIT © 2026 Moken — not affiliated with GBrain.
