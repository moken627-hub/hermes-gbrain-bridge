"""Unit tests for gbrain-bridge (no network, no real gbrain needed)."""

from __future__ import annotations

import importlib.util
import json
import os
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]


def _load_plugin():
    spec = importlib.util.spec_from_file_location("gbrain_bridge_under_test", ROOT / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


bridge = _load_plugin()

CONTEXT_PACK_JSON = json.dumps({
    "text": "## Standing entities\n- **5ac.vn** -> `companies/5ac-vn`",
    "cards": [{"slug": "companies/5ac-vn"}],
    "budget_used": 40,
})
RECALL_JSON = json.dumps({"facts": [{"id": 1, "fact": "5ac runs on Hermes."}]})


class TestHelpers(unittest.TestCase):
    def test_candidates_capitalised_and_digits(self):
        cands = bridge._candidates("Moken ơi, cho hỏi giá nội bộ của 5ac thế nào?")
        self.assertIn("Moken", cands)
        self.assertIn("5ac", cands)

    def test_candidates_quoted(self):
        cands = bridge._candidates('xem lại "model routing" giúp tôi')
        self.assertIn("model routing", cands)

    def test_has_signal(self):
        self.assertFalse(bridge._has_signal("ok"))
        self.assertFalse(bridge._has_signal("cảm ơn"))
        self.assertFalse(bridge._has_signal("/help"))
        self.assertFalse(bridge._has_signal(""))
        self.assertTrue(bridge._has_signal("giải thích giúp tôi giá nội bộ model routing"))

    def test_truncate(self):
        self.assertEqual(bridge._truncate("abc", 10), "abc")
        self.assertEqual(len(bridge._truncate("x" * 100, 10)), 10)


class TestHooks(unittest.TestCase):
    def setUp(self):
        import tempfile
        bridge._sessions.clear()
        bridge._lookup_cache.clear()
        os.environ.pop("GBRAIN_BRIDGE_ENABLED", None)
        os.environ.pop("GBRAIN_BRIDGE_SOURCE_ID", None)
        self._old_log = os.environ.get("GBRAIN_BRIDGE_LOG")
        os.environ["GBRAIN_BRIDGE_LOG"] = "0"  # tests never write the measurement log
        # isolate the host's profile settings file (gbrain-bridge.json)
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self._home_patch = mock.patch.object(bridge, "_home", return_value=Path(self._tmp.name))
        self._home_patch.start()
        self.addCleanup(self._home_patch.stop)

    def tearDown(self):
        if self._old_log is None:
            os.environ.pop("GBRAIN_BRIDGE_LOG", None)
        else:
            os.environ["GBRAIN_BRIDGE_LOG"] = self._old_log

    def test_first_turn_context_pack_injected(self):
        with mock.patch.object(bridge, "_run", return_value=(0, CONTEXT_PACK_JSON, 120)) as run:
            out = bridge._pre_llm_call(
                session_id="s1", user_message="Moken cho tôi xem 5ac thế nào",
                is_first_turn=True, platform="telegram",
            )
        self.assertIsNotNone(out)
        self.assertIn("GBrain context", out)
        self.assertIn("5ac.vn", out)
        called = run.call_args[0][0]
        self.assertEqual(called[1], "context-pack")
        self.assertIn("5ac", called[called.index("--entities") + 1])

    def test_first_turn_timeout_returns_none(self):
        with mock.patch.object(bridge, "_run", return_value=(None, "", 2500)):
            out = bridge._pre_llm_call(
                session_id="s2", user_message="5ac giá nội bộ thế nào",
                is_first_turn=True, platform="telegram",
            )
        self.assertIsNone(out)

    def test_pending_recall_injected_once(self):
        st = bridge._session_state("s3")
        st["pending"], st["pending_kind"] = "- 5ac runs on Hermes.", "recall"
        out = bridge._pre_llm_call(
            session_id="s3", user_message="còn cái đó thì sao", is_first_turn=False, platform="cli"
        )
        self.assertIsNotNone(out)
        self.assertIn("GBrain recall", out)
        out2 = bridge._pre_llm_call(
            session_id="s3", user_message="còn cái đó thì sao", is_first_turn=False, platform="cli"
        )
        self.assertIsNone(out2)

    def test_cron_platform_skipped(self):
        out = bridge._pre_llm_call(
            session_id="s4", user_message="5ac giá nội bộ thế nào",
            is_first_turn=True, platform="cron",
        )
        self.assertIsNone(out)

    def test_disabled_by_env(self):
        os.environ["GBRAIN_BRIDGE_ENABLED"] = "0"
        try:
            out = bridge._pre_llm_call(
                session_id="s5", user_message="Moken 5ac là ai", is_first_turn=True, platform="cli"
            )
            self.assertIsNone(out)
        finally:
            os.environ.pop("GBRAIN_BRIDGE_ENABLED", None)

    def test_post_llm_call_warms_in_background(self):
        with mock.patch.object(bridge, "_spawn") as spawn:
            bridge._post_llm_call(
                session_id="s6", user_message="Moken ơi cho hỏi về 5ac", platform="cli"
            )
        spawn.assert_called_once()
        self.assertTrue(bridge._session_state("s6")["warm"])

    def test_background_recall_stores_pending(self):
        with mock.patch.object(bridge, "_run", return_value=(0, RECALL_JSON, 900)):
            bridge._background_recall("s7", "Moken ơi cho hỏi về 5ac", 2.5)
        st = bridge._session_state("s7")
        self.assertEqual(st["pending_kind"], "recall")
        self.assertIn("5ac runs on Hermes.", st["pending"])

    def test_profile_settings_file_overrides_source(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "gbrain-bridge.json").write_text(json.dumps({"source_id": "tuvi-project"}))
            with mock.patch.object(bridge, "_home", return_value=Path(tmp)):
                self.assertEqual(bridge._source_id(), "tuvi-project")
                with mock.patch.object(bridge, "_run", return_value=(0, CONTEXT_PACK_JSON, 50)) as run:
                    bridge._pre_llm_call(session_id="s8", user_message="Moken hỏi lá số 5ac",
                                         is_first_turn=True, platform="telegram")
                called = run.call_args[0][0]
                self.assertIn("--source-id", called)
                self.assertEqual(called[called.index("--source-id") + 1], "tuvi-project")

    def test_window_query_includes_previous_turns(self):
        hist = [
            {"role": "user", "content": "câu cũ một"},
            {"role": "assistant", "content": "trả lời cũ"},
            {"role": "user", "content": "câu hiện tại"},
        ]
        w = bridge._window_query("câu hiện tại", "trả lời mới", hist)
        self.assertIn("câu cũ một", w)
        self.assertIn("câu hiện tại", w)
        self.assertIn("trả lời mới", w)

    def test_warm_falls_back_to_context_pack(self):
        def fake(args, timeout):
            if args[1] == "recall":
                return (0, json.dumps({"facts": []}), 10)
            return (0, CONTEXT_PACK_JSON, 20)
        with mock.patch.object(bridge, "_run", side_effect=fake) as run:
            bridge._background_recall("s9", "Moken ơi cho tôi hỏi giá 5ac thế nào", 4.0)
        st = bridge._session_state("s9")
        self.assertEqual(st["pending_kind"], "context_pack")
        self.assertIn("5ac.vn", st["pending"])
        self.assertEqual([c.args[0][1] for c in run.call_args_list], ["recall", "context-pack"])

    def test_prompt_section_writeback_only_when_enabled(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(bridge, "_home", return_value=Path(tmp)):
                self.assertNotIn("mcp__gbrain__remember", bridge._prompt_section())
                Path(tmp, "gbrain-bridge.json").write_text(json.dumps({"writeback": True}))
                self.assertIn("mcp__gbrain__remember", bridge._prompt_section())

    def test_sync_prefetch_when_no_pending(self):
        bridge._sessions.clear()
        bridge._lookup_cache.clear()
        with mock.patch.object(bridge, "_candidates_lookup", return_value=("5ac.vn data", "context_pack")) as lk:
            out = bridge._pre_llm_call(session_id="s10", user_message="Moken 5ac có gì mới",
                                       is_first_turn=False, platform="cli")
        self.assertIsNotNone(out)
        self.assertIn("5ac.vn data", out)
        lk.assert_called_once()

    def test_transcript_buffer_redacts_and_flushes(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "gbrain-bridge.json").write_text(json.dumps({"transcript_source": "ceo-only",
                                                                  "transcript_flush_every": 2}))
            with mock.patch.object(bridge, "_home", return_value=Path(tmp)):
                with mock.patch.object(bridge, "_spawn") as spawn:
                    bridge._sessions.clear()
                    bridge._buffer_turn("sx", "dùng key sk-ABCdef1234567890 nhé", "ok")
                    self.assertEqual(len(bridge._session_state("sx")["buffer"]), 1)
                    self.assertIn("[REDACTED]", bridge._session_state("sx")["buffer"][0])
                    bridge._buffer_turn("sx", "câu 2 5ac", "trả lời 2")
                    spawn.assert_called_once()
                # flush: first get fails (page absent) -> put
                def fake(args, timeout, input_text=None):
                    if args[1] == "get":
                        return (1, "", 5)
                    return (0, "{}", 10)
                with mock.patch.object(bridge, "_run", side_effect=fake) as run:
                    bridge._flush_transcript("sx")
                self.assertEqual(bridge._session_state("sx")["buffer"], [])
                self.assertIn("put", [c.args[0][1] for c in run.call_args_list])
                put_args = run.call_args_list[-1].args[0]
                self.assertEqual(put_args[put_args.index("--source-id") + 1], "ceo-only")

    def test_post_compaction_rewarms(self):
        bridge._sessions.clear()
        st = bridge._session_state("sc")
        st["last_window"] = "câu hỏi cũ"
        with mock.patch.object(bridge, "_spawn") as spawn:
            bridge._post_compaction(session_id="sc", kind="summary", reason="threshold")
        spawn.assert_called_once()

    def test_conversation_lookup_and_warm_block(self):
        import tempfile
        rows = [{"slug": "conversations/sessions/2026-12-29-x", "chunk_text": "chi phí du học Mỹ 30k"}]
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "gbrain-bridge.json").write_text(json.dumps({"transcript_source": "duhoc-conversations"}))
            with mock.patch.object(bridge, "_home", return_value=Path(tmp)):
                self.assertEqual(bridge._conv_source(), "duhoc-conversations")
                def fake(args, timeout, input_text=None):
                    if args[1] == "recall":
                        return (0, json.dumps({"facts": []}), 10)
                    if args[1] == "context-pack":
                        return (0, CONTEXT_PACK_JSON, 10)
                    return (0, json.dumps(rows), 10)
                with mock.patch.object(bridge, "_run", side_effect=fake):
                    bridge._background_recall("scv", "chi phí du học Mỹ", 4.0)
                st = bridge._session_state("scv")
                self.assertIn("Conversation log", st["pending"])
                self.assertIn("duhoc-conversations", bridge._prompt_section())

    def test_register_wires_surfaces(self):
        ctx = mock.MagicMock()
        bridge.register(ctx)
        ctx.register_system_prompt_section.assert_called_once()
        names = {call.args[0] for call in ctx.register_hook.call_args_list}
        self.assertEqual(names, {"pre_llm_call", "post_llm_call", "post_compaction",
                                 "on_session_end", "on_session_finalize", "on_session_reset"})


if __name__ == "__main__":
    unittest.main()
