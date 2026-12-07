"""Offline test of :class:`SessionRecorder` delta storage and duplicate dedup.

The dedup this pins: a lost-response retry is re-served the already-committed
turn (``rollout_provider`` via ``token_stream.cached_turn``). The handler
serializes generation through recording, so the retry delivers the same turn
after the original pipeline finishes. Direct callers may also repeat a delivery.
``record_completion`` must record the turn exactly once — recording the duplicate
would append a bogus full-stored copy of the turn, and the trainer's delta
reconstruction would double the stream.

Run:
    python test/test-recorder.py
"""

from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from proxyserver.recorder import _TOMBSTONE_TTL, SessionRecorder
from offline_common import check

U1 = {"role": "user", "content": "hi"}
A1 = {"role": "assistant", "content": "hello"}
U2 = {"role": "user", "content": "more"}
A2 = {"role": "assistant", "content": "t2"}
U3 = {"role": "user", "content": "next"}

P1 = [1, 2, 3]          # full engine prompt of turn 1
C1 = [900, 901]         # completion of turn 1
D2 = [4, 5]             # prompt delta of turn 2
C2 = [910, 911, 912]    # completion of turn 2
P2 = P1 + C1 + D2       # full engine prompt of turn 2
D3 = [6, 7]             # prompt delta of turn 3
P3 = P2 + C2 + D3       # full engine prompt of turn 3


def record_turn1(rec: SessionRecorder) -> None:
    rec.ensure_session("s", model_name="m")
    rec.record_completion("s", [U1], "hello", C1, [-0.1, -0.2], finish_reason="stop", prompt_token_ids=P1)


def record_turn2(rec: SessionRecorder) -> None:
    rec.record_completion("s", [U1, A1, U2], "t2", C2, [-0.3, -0.4, -0.5], finish_reason="stop", prompt_token_ids=P2)


def test_delta_storage() -> None:
    print("Turns are stored delta-only")
    rec = SessionRecorder()
    record_turn1(rec)
    record_turn2(rec)
    turns = rec.dump_session("s")["turns"]
    check("two turns recorded", len(turns) == 2)
    check("turn 1 stores the full render",
          turns[0]["new_conversation"] and turns[0]["prompt_token_ids"] == P1)
    check("turn 2 stores only its delta, without the assistant echo",
          not turns[1]["new_conversation"]
          and turns[1]["prompt_token_ids"] == D2
          and [m["role"] for m in turns[1]["request_messages"]] == ["user"])


def test_duplicate_delivery_dedup() -> None:
    print("\nA duplicate delivery of the last turn is recorded exactly once")
    rec = SessionRecorder()
    record_turn1(rec)
    record_turn2(rec)

    # The re-served retry hands the recorder an identical payload again —
    # it must not append a second copy.
    record_turn2(rec)
    turns = rec.dump_session("s")["turns"]
    check("duplicate of the last turn is dropped", len(turns) == 2)

    # A genuinely new turn still extends the record afterwards.
    rec.record_completion("s", [U1, A1, U2, A2, U3], "t3", [920], [-0.6],
                          finish_reason="stop", prompt_token_ids=P3)
    turns = rec.dump_session("s")["turns"]
    check("a following turn still lands as a delta",
          len(turns) == 3
          and not turns[2]["new_conversation"]
          and turns[2]["prompt_token_ids"] == D3
          and [m["role"] for m in turns[2]["request_messages"]] == ["user"])

    # Same shape but a different completion (a real re-sample, e.g. after a
    # new_conversation reset) is NOT treated as a duplicate.
    rec2 = SessionRecorder()
    record_turn1(rec2)
    record_turn2(rec2)
    rec2.record_completion("s", [U1, A1, U2], "t2'", [990, 991, 992], [-0.7, -0.8, -0.9],
                           finish_reason="stop", prompt_token_ids=P2, segment_index=1)
    check("a different completion for the same request is kept (stored full)",
          len(rec2.dump_session("s")["turns"]) == 3)


def test_duplicate_opening_turn_dedup() -> None:
    print("\nA duplicate delivery of an *opening* turn is recorded once too")
    # The opening request stores a full prompt. Its retry must deduplicate
    # against the same segment, just like a continuation retry.
    rec = SessionRecorder()
    record_turn1(rec)
    record_turn1(rec)
    turns = rec.dump_session("s")["turns"]
    check("duplicate of the opening turn is dropped", len(turns) == 1)

    # A genuinely new conversation on the same session still lands.
    rec.record_completion("s", [{"role": "user", "content": "phase 2"}], "p2",
                          [930], [-0.9], finish_reason="stop", prompt_token_ids=[8, 9], segment_index=1)
    turns = rec.dump_session("s")["turns"]
    check("a different opening request still opens a new conversation",
          len(turns) == 2 and turns[1]["new_conversation"])

    # ...and so does a re-sample of the same opening prompt that produced
    # different tokens (nothing about it is a duplicate delivery).
    rec2 = SessionRecorder()
    record_turn1(rec2)
    rec2.record_completion("s", [U1], "hello", [990, 991], [-0.1, -0.2],
                           finish_reason="stop", prompt_token_ids=P1, segment_index=1)
    check("a different completion for the same opening request is kept",
          len(rec2.dump_session("s")["turns"]) == 2)

    # The continuation after a deduped opening turn still lands as a delta —
    # dropping the duplicate must not disturb the delta baseline.
    rec3 = SessionRecorder()
    record_turn1(rec3)
    record_turn1(rec3)
    record_turn2(rec3)
    turns = rec3.dump_session("s")["turns"]
    check("the following turn still lands as a delta on the deduped opening turn",
          len(turns) == 2 and not turns[1]["new_conversation"]
          and turns[1]["prompt_token_ids"] == D2)


def test_multi_agent_interleaving() -> None:
    print("\nAgents' turns interleave in one record; deltas and dedup are per agent")
    B1 = {"role": "user", "content": "b task"}
    B2 = [B1, {"role": "assistant", "content": "b1"},
          {"role": "user", "content": "b more"}]
    rec = SessionRecorder()
    rec.ensure_session("s", model_name="m")
    # Agent a opens, agent b opens in between, agent a continues: b's
    # opener must not reset a's delta baseline.
    rec.record_completion("s", [U1], "hello", C1, [-0.1, -0.2],
                          finish_reason="stop", prompt_token_ids=P1, agent_id="a")
    rec.record_completion("s", [B1], "b1", [800], [-0.3],
                          finish_reason="stop", prompt_token_ids=[50, 51], agent_id="b")
    rec.record_completion("s", [U1, A1, U2], "t2", C2, [-0.3, -0.4, -0.5],
                          finish_reason="stop", prompt_token_ids=P2, agent_id="a")
    turns = rec.dump_session("s")["turns"]
    check("turns land in recorder append order, tagged per agent",
          [t["agent_id"] for t in turns] == ["a", "b", "a"])
    check("b's interleaved opener stores its full render",
          turns[1]["new_conversation"] and turns[1]["prompt_token_ids"] == [50, 51])
    check("a's continuation is a delta over a's own turns",
          not turns[2]["new_conversation"] and turns[2]["prompt_token_ids"] == D2)

    # A duplicate delivery of a's last turn lands AFTER b recorded another
    # turn: the dedup must still spot it among a's turns, not compare it
    # against the session's overall last turn.
    rec.record_completion("s", B2, "b2", [810, 811], [-0.5, -0.6],
                          finish_reason="stop", prompt_token_ids=[50, 51, 800, 60], agent_id="b")
    rec.record_completion("s", [U1, A1, U2], "t2", C2, [-0.3, -0.4, -0.5],
                          finish_reason="stop", prompt_token_ids=P2, agent_id="a")
    turns = rec.dump_session("s")["turns"]
    check("duplicate of a's last turn is dropped despite b's turn in between",
          [t["agent_id"] for t in turns] == ["a", "b", "a", "b"])
    check("b's continuation stayed a delta of b's own stream",
          not turns[3]["new_conversation"] and turns[3]["prompt_token_ids"] == [60])

    # A programmatic recorder caller without an agent ID uses the default
    # agent (agent_id None), independently of the named agents.
    rec.record_completion("s", [U1], "hello", [990], [-0.1], finish_reason="stop", prompt_token_ids=P1)
    turns = rec.dump_session("s")["turns"]
    check("an agent-less turn opens its own stream",
          len(turns) == 5 and turns[4]["agent_id"] is None
          and turns[4]["new_conversation"])


def test_extracted_completion_fields() -> None:
    print("\nDumps carry the extracted content/reasoning_content, and no assistant echo in deltas")
    # The provider supplies the cached, parsed agent-visible
    # content and reasoning_content from completion_text; the recorder
    # stores them verbatim alongside the raw completion_text.
    rec = SessionRecorder()
    rec.ensure_session("q", model_name="Qwen3.5-9B")
    rec.record_completion("q", [U1], "<think>weighing it</think>hello", C1, [-0.1, -0.2],
                          finish_reason="stop", prompt_token_ids=P1,
                          content="hello", reasoning_content="weighing it")
    rec.record_completion("q", [U1, A1, U2], "<think>\n\n</think>t2", C2, [-0.3, -0.4, -0.5],
                          finish_reason="stop", prompt_token_ids=P2, content="t2")
    turns = rec.dump_session("q")["turns"]
    check("a turn carries the extracted content and reasoning_content",
          turns[0]["content"] == "hello" and turns[0]["reasoning_content"] == "weighing it")
    check("reasoning_content is None when the model emitted none",
          turns[1]["content"] == "t2" and turns[1]["reasoning_content"] is None)
    check("no stored message carries reasoning_content",
          all("reasoning_content" not in m for t in turns for m in t["request_messages"]))
    check("the continuation's assistant echo is not stored",
          [m["role"] for m in turns[1]["request_messages"]] == ["user"])

    # A new_conversation request with pre-existing assistant history keeps
    # it: no recorded turn could restore those messages.
    rec2 = SessionRecorder()
    rec2.ensure_session("h", model_name="m")
    rec2.record_completion("h", [U1, A1, U2], "t2", C2, [-0.3, -0.4, -0.5],
                           finish_reason="stop", prompt_token_ids=P2)
    turns = rec2.dump_session("h")["turns"]
    check("an opening turn keeps its pre-existing assistant history",
          turns[0]["new_conversation"]
          and [m["role"] for m in turns[0]["request_messages"]] == ["user", "assistant", "user"])


def test_weight_version_recorded_per_turn() -> None:
    print("\nEach turn records the engine's policy weight version")
    # An RL trainer that updates weights between rollout steps needs this to
    # prove a session was on-policy: turns carrying two versions straddled an
    # update, and the samples they yield silently mix two policies.
    rec = SessionRecorder()
    rec.ensure_session("w", model_name="m")
    rec.record_completion("w", [U1], "hello", C1, [-0.1, -0.2],
                          finish_reason="stop", prompt_token_ids=P1, weight_version="step-7")
    rec.record_completion("w", [U1, A1, U2], "t2", C2, [-0.3, -0.4, -0.5],
                          finish_reason="stop", prompt_token_ids=P2, weight_version="step-8")
    rec.record_completion("w", [U1, A1, U2, A2, U3], "t3", [920], [-0.6],
                          finish_reason="stop", prompt_token_ids=P3)
    turns = rec.dump_session("w")["turns"]
    check("the version rides on each turn",
          [t["weight_version"] for t in turns] == ["step-7", "step-8", None])
    check("a session that straddled an update is detectable from the record",
          len({t["weight_version"] for t in turns if t["weight_version"]}) == 2)
    check("an engine that reports none records None, not a mismatch",
          turns[2]["weight_version"] is None)


def test_provider_fields_validated_before_routing_merge() -> None:
    rec = SessionRecorder()
    rec.ensure_session("s")
    routing = {"data": "AQ==", "rows": 1, "cols": 1}
    for fields in (
        {"tool_calls": [{"function": {"arguments": ["\udfff"]}}]},
        {"tool_calls": [{"function": {"arguments": [float("nan")]}}]},
        {"sampling_params": {"\ud800": 0.5}},
        {"reasoning_content": "bad\ud800"},
    ):
        try:
            rec.record_completion("s", [U1], "ok", [2], [-0.1], prompt_token_ids=[1],
                                  agent_id="a", routed_experts=routing, **fields)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted invalid provider field {next(iter(fields))}")
        assert rec.routed_experts_prior("s", "a", 0) is None
        assert rec.get_session("s").turns == []

    # Malformed optional routing metadata is dropped while the valid turn is kept.
    rec.record_completion("s", [U1], "ok", [2], [-0.1], prompt_token_ids=[1],
                          agent_id="a", routed_experts={**routing, "dtype": "\ud800"})
    assert rec.routed_experts_prior("s", "a", 0) is None
    assert len(rec.get_session("s").turns) == 1


def test_deleted_session_tombstone() -> None:
    print("\nA deleted session's late turns are dropped, not resurrected")
    # Deletion races the session's own in-flight turns: the driver deletes a
    # cancelled trial mid-generation, and the turn-preserving delivery paths
    # (detached completion pipelines) hand the turn
    # to the recorder afterwards.  Recording it would re-create the record —
    # and the driver deletes exactly once, so nothing would ever free it.
    rec = SessionRecorder()
    record_turn1(rec)
    rec.delete_session("s")
    check("deleted session is tombstoned", rec.is_deleted("s"))
    check("the record is gone", rec.dump_session("s") is None)

    record_turn2(rec)
    check("a turn delivered after deletion does not re-create the record", rec.dump_session("s") is None)
    rec.ensure_session("s", model_name="m")
    check("ensure_session does not re-create a tombstoned session", rec.dump_session("s") is None)

    # A trial cancelled during its very first turn has stragglers too: the
    # delete may land before any turn was recorded, and must still tombstone.
    rec.delete_session("never-served")
    check("deleting a never-served session still tombstones its id", rec.is_deleted("never-served"))
    check("an unrelated live session is not tombstoned", not rec.is_deleted("other"))

    rec._deleted["s"] -= 2 * _TOMBSTONE_TTL
    check("the tombstone expires", not rec.is_deleted("s"))
    record_turn1(rec)
    check("an expired id records again", rec.dump_session("s") is not None and len(rec.dump_session("s")["turns"]) == 1)


def blob(rows: int) -> dict:
    """A routed-experts blob in the shared uint8 recording format (R3)."""
    import base64

    data = base64.b64encode(bytes(range(6)) * rows).decode("ascii")
    return {"data": data, "rows": rows, "cols": 6, "dtype": "uint8"}


def test_routed_experts_latest_supersedes() -> None:
    print("\nRouted-experts coverage grows independently per agent and segment")
    # Within a segment, wider captures supersede earlier ones; narrower
    # out-of-order captures must not shrink the stored coverage.
    rec = SessionRecorder()
    rec.ensure_session("s", model_name="m")
    rec.record_completion("s", [U1], "hello", C1, [-0.1, -0.2],
                          finish_reason="stop", prompt_token_ids=P1, agent_id="a",
                          routed_experts=blob(len(P1) + len(C1) - 1))
    rec.record_completion("s", [U1, A1, U2], "t2", C2, [-0.3, -0.4, -0.5],
                          finish_reason="stop", prompt_token_ids=P2, agent_id="a",
                          routed_experts=blob(len(P2) + len(C2) - 1))
    dump = rec.dump_session("s")
    check("one capture map per agent, one blob per segment", list(dump["segment_routed_experts"]) == ["a"])
    check("the newer, wider capture superseded turn 1's",
          dump["segment_routed_experts"]["a"][0]["rows"] == len(P2) + len(C2) - 1)

    rec.record_completion("s", [U1], "hello", C1, [-0.1, -0.2],
                          finish_reason="stop", prompt_token_ids=P1, agent_id="b",
                          routed_experts=blob(len(P1) + len(C1) - 1))
    dump = rec.dump_session("s")
    check("agents keep independent blobs",
          dump["segment_routed_experts"]["b"][0]["rows"] == len(P1) + len(C1) - 1
          and dump["segment_routed_experts"]["a"][0]["rows"] == len(P2) + len(C2) - 1)

    # A continuation carrying narrower whole-stream coverage (an out-of-order
    # capture of an older turn): dropped.
    rec.record_completion("s", [U1, A1, U2, A2, U3], "t3", [920], [-0.6],
                          finish_reason="stop", prompt_token_ids=P3, agent_id="a",
                          routed_experts=blob(len(P1) + len(C1) - 1))
    check("an out-of-order capture on a continuation cannot shrink the stored coverage",
          rec.dump_session("s")["segment_routed_experts"]["a"][0]["rows"] == len(P2) + len(C2) - 1)

    # A turn recorded without a blob (capture toggled off mid-run) keeps the
    # stored one — the record never loses data it already holds.
    rec.record_completion("s", [U1, A1, U2, A2, U3, {"role": "assistant", "content": "t3"},
                                                    {"role": "user", "content": "u4"}],
                          "t4", [930], [-0.7], finish_reason="stop",
                          prompt_token_ids=P3 + [920, 8], agent_id="a")
    check("a blob-less turn leaves the stored blob in place",
          rec.dump_session("s")["segment_routed_experts"]["a"][0]["rows"] == len(P2) + len(C2) - 1)

    # A new segment has independent capture, retaining the previous segment.
    rec.record_completion("s", [{"role": "user", "content": "phase 2"}], "p2", [940], [-0.8],
                          finish_reason="stop", prompt_token_ids=[8, 9], agent_id="a",
                          routed_experts=blob(2), segment_index=1)
    captures = rec.dump_session("s")["segment_routed_experts"]["a"]
    check("a narrower segment capture preserves the preceding segment",
          captures[1]["rows"] == 2 and captures[0]["rows"] == len(P2) + len(C2) - 1)


def test_routed_experts_delta_append() -> None:
    print("\nA delta blob is appended to the stored capture; a stale one is dropped")
    import base64

    def rows_blob(rows: int, start: int, fill: int) -> dict:
        return {"data": base64.b64encode(bytes([fill]) * (rows * 6)).decode("ascii"),
                "rows": rows, "cols": 6, "dtype": "uint8", "start": start}

    rec = SessionRecorder()
    rec.ensure_session("s", model_name="m")
    r1 = len(P1) + len(C1) - 1                      # turn 1: whole stream, start 0
    rec.record_completion("s", [U1], "hello", C1, [-0.1, -0.2],
                          finish_reason="stop", prompt_token_ids=P1, agent_id="a",
                          routed_experts=rows_blob(r1, 0, 1))
    r2 = len(P2) + len(C2) - 1 - r1                 # turn 2: only the rows since
    rec.record_completion("s", [U1, A1, U2], "t2", C2, [-0.3, -0.4, -0.5],
                          finish_reason="stop", prompt_token_ids=P2, agent_id="a",
                          routed_experts=rows_blob(r2, r1, 2))
    stored = rec.dump_session("s")["segment_routed_experts"]["a"][0]
    data = base64.b64decode(stored["data"])
    check("the delta was appended: rows cover the whole stream",
          stored["rows"] == len(P2) + len(C2) - 1 and stored["start"] == 0)
    check("bytes are turn 1's rows followed by turn 2's",
          data == bytes([1]) * (r1 * 6) + bytes([2]) * (r2 * 6))

    # A duplicate delivery must not append turn 2's delta twice.
    rec.record_completion("s", [U1, A1, U2], "t2", C2, [-0.3, -0.4, -0.5],
                          finish_reason="stop", prompt_token_ids=P2, agent_id="a",
                          routed_experts=rows_blob(r2, r1, 9))
    check("a duplicate delivery cannot append its routing delta twice",
          base64.b64decode(rec.dump_session("s")["segment_routed_experts"]["a"][0]["data"]) == data)

    # A new turn with a stale offset must reach the routing merge, rather
    # than returning early through the duplicate-turn guard above.
    rec.record_completion("s", [U1, A1, U2, A2, U3], "t3", [920], [-0.6],
                          finish_reason="stop", prompt_token_ids=P3, agent_id="a",
                          routed_experts=rows_blob(r2, r1, 9))
    dump = rec.dump_session("s")
    check("a fresh turn is recorded while its stale routing delta is dropped",
          len(dump["turns"]) == 3 and not dump["turns"][-1]["new_conversation"]
          and dump["segment_routed_experts"]["a"][0] == stored)


def test_routing_byte_count_checked_per_capture() -> None:
    import base64

    rec = SessionRecorder()
    rec.ensure_session("s")
    rows = len(P1) + len(C1) - 1
    prefix = blob(rows)
    rec.record_completion("s", [U1], "hello", C1, [-0.1, -0.2], prompt_token_ids=P1,
                          agent_id="a", routed_experts=prefix)

    # The provider requests each delta from the recorder's last accepted row.
    # If both size errors are accepted, the final byte count looks correct.
    for messages, prompt, completion, byte_error in (
        ([U1, A1, U2], P2, C2, -1),
        ([U1, A1, U2, A2, U3], P3, [920], 1),
    ):
        start, cols = rec.routed_experts_prior("s", "a", 0)
        delta_rows = len(prompt) + len(completion) - 1 - start
        data = base64.b64encode(bytes(delta_rows * cols + byte_error)).decode("ascii")
        rec.record_completion("s", messages, "ok", completion, [-0.1] * len(completion),
                              prompt_token_ids=prompt, agent_id="a",
                              routed_experts={"start": start, "rows": delta_rows, "cols": cols, "data": data})

    dump = rec.dump_session("s")
    check("all three turns survive the malformed routing deltas", len(dump["turns"]) == 3)
    check("short and long deltas preserve the last valid routing offset and bytes",
          rec.routed_experts_prior("s", "a", 0) == (rows, prefix["cols"])
          and dump["segment_routed_experts"]["a"][0] == {**prefix, "start": 0})


def test_invalid_opening_capture_requests_full_recovery() -> None:
    for invalid in (
        {"rows": 2, "cols": 1, "data": "AWM="},  # only one row is capturable
        {"rows": 0, "cols": 0, "data": ""},
        {"rows": -1, "cols": -1, "data": "AQ=="},
        {"rows": True, "cols": 1, "data": "AQ=="},
    ):
        rec = SessionRecorder()
        rec.ensure_session("s")
        rec.record_completion("s", [U1], "hello", [2], [-0.1], prompt_token_ids=[1],
                              agent_id="a", routed_experts=invalid)
        assert rec.routed_experts_prior("s", "a", 0) is None
        full = {"rows": 3, "cols": 1, "data": "AQID"}
        rec.record_completion("s", [U1, A1, U2], "t2", [4], [-0.1], prompt_token_ids=[1, 2, 3],
                              agent_id="a", routed_experts=full)
        record = rec.dump_session("s")
        assert len(record["turns"]) == 2
        assert record["segment_routed_experts"]["a"][0] == {**full, "start": 0, "dtype": "uint8"}


def test_routing_coverage_and_dtype_recovery() -> None:
    import base64

    # The second turn has three capturable rows in total. Every rejected
    # capture has the correct byte count for its declared shape.
    for invalid in (
        {"start": 0, "rows": 4, "cols": 1, "data": "CQkJCQ=="},
        {"start": 1, "rows": 3, "cols": 1, "data": "CQkJ"},
        {"start": 1, "rows": 2, "cols": 1, "data": "/wk=", "dtype": "int8"},
    ):
        rec = SessionRecorder()
        rec.ensure_session("s")
        prefix = {"start": 0, "rows": 1, "cols": 1, "dtype": "uint8", "data": "AQ=="}
        rec.record_completion("s", [U1], "hello", [2], [-0.1], prompt_token_ids=[1],
                              agent_id="a", routed_experts=prefix)
        rec.record_completion("s", [U1, A1, U2], "t2", [4], [-0.1], prompt_token_ids=[1, 2, 3],
                              agent_id="a", routed_experts=invalid)
        assert rec.dump_session("s")["segment_routed_experts"]["a"][0] == prefix
        start, cols = rec.routed_experts_prior("s", "a", 0)
        assert (start, cols) == (1, 1)

        # Request all missing rows from the last good offset on the next turn.
        expected = bytes([1, 2, 3, 4, 5])
        delta = {"start": start, "rows": len(expected) - start, "cols": cols,
                 "data": base64.b64encode(expected[start:]).decode("ascii")}
        rec.record_completion("s", [U1, A1, U2, A2, U3], "t3", [6], [-0.1],
                              prompt_token_ids=[1, 2, 3, 4, 5], agent_id="a", routed_experts=delta)
        rec.finalize_session("s")
        record = rec.dump_session("s")
        assert [turn["completion_token_ids"] for turn in record["turns"]] == [[2], [4], [6]]
        stored = record["segment_routed_experts"]["a"][0]
        assert stored["rows"] == len(expected) and base64.b64decode(stored["data"]) == expected


def test_routing_snapshots_only_encode_on_read() -> None:
    import base64
    import json
    import tempfile
    from unittest.mock import patch
    from proxyserver.recorder import SessionStore

    # Cross both a JSON streaming block boundary and a base64 padding boundary.
    first = bytes(range(251)) * 800
    second = b"xyz12"
    first_prompt = [1] * (len(first) - len(C1) + 1)
    second_prompt = first_prompt + C1 + D2
    with tempfile.TemporaryDirectory() as root:
        store = SessionStore(Path(root))
        rec = SessionRecorder(store=store)
        rec.ensure_session("s")

        def capture(data, start):
            return {"rows": len(data), "cols": 1, "start": start, "data": base64.b64encode(data).decode("ascii")}

        first_blob, second_blob = capture(first, 0), capture(second, len(first))
        # Default disk persistence and prior lookups must never encode the prefix.
        with patch("proxyserver.recorder.base64.b64encode", side_effect=AssertionError("encoded during append")), patch(
            "proxyserver.recorder.base64.b64decode", wraps=base64.b64decode,
        ) as decode:
            rec.record_completion("s", [U1], "λ", C1, [-0.1] * 2, prompt_token_ids=first_prompt,
                                  agent_id="a", routed_experts=first_blob)
            earlier = rec.session_json_chunks("s")
            rec.record_completion("s", [U1, A1, U2], "t2", C2, [-0.2] * 3, prompt_token_ids=second_prompt,
                                  agent_id="a", routed_experts=second_blob)
            assert rec.routed_experts_prior("s", "a", 0) == (len(first) + len(second), 1)
            decoded_input = "".join(call.args[0] for call in decode.call_args_list)
            assert decoded_input == first_blob["data"] + second_blob["data"]

        later = rec.session_json_chunks("s")
        expected = json.loads(rec.get_session("s").model_dump_json())
        rec.delete_session("s")
        assert rec.routed_experts_prior("s", "a", 0) is None
        assert earlier is not None and later is not None
        before = json.loads(b"".join(earlier))
        after = json.loads(b"".join(later))
        assert len(before["turns"]) == 1 and before["segment_routed_experts"]["a"]["0"] == {**first_blob, "dtype": "uint8"}
        assert after == expected and len(after["turns"]) == 2
        assert base64.b64decode(after["segment_routed_experts"]["a"]["0"]["data"], validate=True) == first + second
        check("append only decodes new data; streamed snapshots survive append and deletion", True)


def test_snapshot_owns_turn_data_and_batches_small_turns() -> None:
    import json

    rec = SessionRecorder()
    rec.ensure_session("s")
    message = {**U1, "metadata": {"values": [7]}}
    calls = [{"function": {"arguments": {"values": [8]}}}]
    for index in range(50):
        rec.record_completion("s", [message], "hello", C1, [-0.1, -0.2], prompt_token_ids=P1, segment_index=index, tool_calls=calls)

    stream = rec.session_json_chunks("s")
    expected = rec.dump_session("s")
    diagnostic = rec.get_session("s")
    message["metadata"]["values"].clear()
    calls[0]["function"]["arguments"]["values"].clear()
    diagnostic.turns[0].completion_token_ids.clear()
    diagnostic.turns[-1].request_messages[0]["metadata"].clear()

    chunks = list(stream)
    assert len(chunks) == 1
    assert json.loads(b"".join(chunks)) == rec.dump_session("s") == expected
    check("small turns share a response chunk; input and diagnostic edits leave captured turns intact", True)


def test_routed_experts_snapshot_gating() -> None:
    print("\nBlobs stay out of the disk snapshots unless asked for")
    # The store rewrites the full session JSON after every turn; a blob
    # covering a long stream re-written per turn is write amplification for
    # data the trainer fetches over GET /sessions/{id} anyway.
    import json
    import tempfile
    from proxyserver.recorder import SessionStore

    with tempfile.TemporaryDirectory() as root:
        store = SessionStore(Path(root))
        rec = SessionRecorder(store=store, save_routed_experts=False)
        rec.ensure_session("s", model_name="m")
        rec.record_completion("s", [U1], "hello", C1, [-0.1, -0.2],
                              finish_reason="stop", prompt_token_ids=P1, agent_id="a",
                              routed_experts=blob(len(P1) + len(C1) - 1))
        on_disk = json.loads((store.run_dir / "s.json").read_text())
        check("the persisted JSON omits the blobs by default", "segment_routed_experts" not in on_disk)
        check("the in-memory record (GET /sessions/{id}) always carries them",
              rec.dump_session("s")["segment_routed_experts"]["a"][0]["rows"] == len(P1) + len(C1) - 1)

    with tempfile.TemporaryDirectory() as root:
        store = SessionStore(Path(root))
        rec = SessionRecorder(store=store, save_routed_experts=True)
        rec.ensure_session("s", model_name="m")
        rec.record_completion("s", [U1], "hello", C1, [-0.1, -0.2],
                              finish_reason="stop", prompt_token_ids=P1, agent_id="a",
                              routed_experts=blob(len(P1) + len(C1) - 1))
        on_disk = json.loads((store.run_dir / "s.json").read_text())
        check("save_routed_experts=True persists them",
              on_disk["segment_routed_experts"]["a"]["0"]["rows"] == len(P1) + len(C1) - 1)

        # Capture off: the empty dict carries no information — the disk
        # record omits the key so an R3-less run's files keep their shape.
        rec.ensure_session("bare", model_name="m")
        rec.record_completion("bare", [U1], "hello", C1, [-0.1, -0.2],
                              finish_reason="stop", prompt_token_ids=P1, agent_id="a")
        on_disk = json.loads((store.run_dir / "bare.json").read_text())
        check("a capture-off session's file omits the empty key", "segment_routed_experts" not in on_disk)


def test_bad_routed_experts_blobs_never_fail_the_turn() -> None:
    print("\nA malformed or undecodable routed-experts blob is dropped, not the turn")
    # The engine has already committed the turn by the time recording runs,
    # so a blob that cannot be validated or decoded must not fail the turn
    # after the fact: the blob is dropped with a warning (an R3 run then
    # fails loudly at conversion on the missing coverage) and the turn
    # stays in the record.
    import base64

    rec = SessionRecorder()
    rec.ensure_session("s", model_name="m")
    rec.record_completion("s", [U1], "hello", C1, [-0.1, -0.2],
                          finish_reason="stop", prompt_token_ids=P1, agent_id="a",
                          routed_experts={"data": "AAECAwQF", "rows": "many", "cols": 6})
    dump = rec.dump_session("s")
    check("the turn is recorded despite the malformed blob", len(dump["turns"]) == 1)
    check("no blob is stored for the agent", "a" not in dump["segment_routed_experts"])

    # A delta whose payload cannot be decoded (5 base64 chars — 1 more than
    # a multiple of 4): the stored coverage survives and the continuation
    # turn is still recorded.
    r1 = len(P1) + len(C1) - 1
    rec.record_completion("s", [U1], "hello", C1, [-0.1, -0.2],
                          finish_reason="stop", prompt_token_ids=P1, agent_id="b",
                          routed_experts={"data": base64.b64encode(bytes([1] * (r1 * 6))).decode("ascii"),
                                          "rows": r1, "cols": 6, "dtype": "uint8"})
    r2 = len(P2) + len(C2) - 1 - r1
    rec.record_completion("s", [U1, A1, U2], "t2", C2, [-0.3, -0.4, -0.5],
                          finish_reason="stop", prompt_token_ids=P2, agent_id="b",
                          routed_experts={"data": "AAAAA", "rows": r2, "start": r1,
                                          "cols": 6, "dtype": "uint8"})
    dump = rec.dump_session("s")
    check("the continuation is recorded despite the undecodable delta",
          len(dump["turns"]) == 3 and not dump["turns"][2]["new_conversation"])
    check("the stored coverage survives the undecodable delta",
          base64.b64decode(dump["segment_routed_experts"]["b"][0]["data"]) == bytes([1] * (r1 * 6)))


def test_snapshot_order_across_recorders() -> None:
    import json
    import tempfile
    from unittest.mock import patch
    from proxyserver.recorder import SessionStore

    with tempfile.TemporaryDirectory() as root:
        store = SessionStore(Path(root))
        original = SessionRecorder(store)
        original.ensure_session("other")
        original.finalize_session("other")
        record_turn1(original)
        with patch.object(store, "save") as delayed:
            original.finalize_session("s")

        replacement = SessionRecorder(store)
        replacement.ensure_session("s", model_name="replacement")
        record_turn1(replacement)
        path = store.run_dir / "s.json"
        snapshot = json.loads(path.read_text())
        check("the replacement recorder persists its first snapshot", snapshot["model_name"] == "replacement")

        store.save(*delayed.call_args.args)
        check("a delayed flush from the original recorder cannot overwrite it", json.loads(path.read_text()) == snapshot)


def test_snapshot_serialization_failure_is_non_fatal() -> None:
    print("\nA disk-snapshot serialization failure does not lose the turn")
    # The disk record is never read back — the trainer fetches the live
    # record over GET /sessions/{id} — so a payload that cannot be
    # serialized must skip the write, not fail the recording of a turn the
    # engine already committed.
    import json as json_mod
    import tempfile
    from unittest.mock import patch
    from proxyserver.recorder import SessionStore

    with tempfile.TemporaryDirectory() as root:
        store = SessionStore(Path(root))
        rec = SessionRecorder(store=store)
        rec.ensure_session("s", model_name="m")
        with patch("proxyserver.recorder.json.dumps", side_effect=TypeError("not serializable")):
            rec.record_completion("s", [U1], "hello", C1, [-0.1, -0.2],
                                  finish_reason="stop", prompt_token_ids=P1)
        check("the turn is recorded in memory", len(rec.dump_session("s")["turns"]) == 1)
        check("no file was written for the failed snapshot", not (store.run_dir / "s.json").exists())
        record_turn2(rec)
        on_disk = json_mod.loads((store.run_dir / "s.json").read_text())
        check("later turns still record and persist",
              len(rec.dump_session("s")["turns"]) == 2 and len(on_disk["turns"]) == 2)


def test_recording_failure_refuses_collection() -> None:
    print("\nA session whose recording failed refuses collection")
    # A committed turn that could not be recorded leaves the record
    # silently short; serving it anyway would train on a stream missing
    # the turn's sampled tokens. The recorder refuses to dump it, so the
    # driver's collection fails the trial into a whole-task retry.
    rec = SessionRecorder()
    record_turn1(rec)
    rec.mark_recording_failed("s", messages=[U1, A1, U2], prompt_token_ids=P2, token_ids=C2)
    try:
        rec.dump_session("s")
        check("dump_session refuses a failed recording", False)
    except RuntimeError:
        check("dump_session refuses a failed recording", True)

    # Advancing past the failed turn incorporates its tokens into a prompt
    # delta. Neither a later success nor a late delivery repairs that gap.
    later_messages = [U1, A1, U2, A2, U3]
    rec.record_completion("s", later_messages, "t3", [920], [-0.6],
                          finish_reason="stop", prompt_token_ids=P3)
    # A subsequent failure must not replace the original missing turn.
    rec.mark_recording_failed("s", messages=later_messages, prompt_token_ids=P3, token_ids=[920])
    rec.record_completion("s", later_messages, "t3", [920], [-0.6], finish_reason="stop", prompt_token_ids=P3)
    try:
        record_turn2(rec)
        raise AssertionError("A late retry cannot reset the active segment")
    except ValueError:
        pass
    try:
        rec.dump_session("s")
        check("later turns and late retries cannot hide a missing turn", False)
    except RuntimeError:
        check("later turns and late retries cannot hide a missing turn", True)

    # Deletion still works and clears the marker.
    rec.delete_session("s")
    check("deletion clears the failed-recording marker",
          "s" not in rec._recording_failed and rec.dump_session("s") is None)


def test_recording_failure_recovery_is_per_agent() -> None:
    print("\nEvery failed agent must recover its own committed turn")
    rec = SessionRecorder()
    rec.ensure_session("s")
    for agent in ("a", "b"):
        rec.mark_recording_failed("s", agent_id=agent, messages=[U1], prompt_token_ids=P1, token_ids=C1)
    for agent in ("other", "a", "b"):
        rec.record_completion("s", [U1], "hello", C1, [-0.1, -0.2], prompt_token_ids=P1, agent_id=agent)
        if agent != "b":
            try:
                rec.dump_session("s")
                check("another agent's failure still blocks collection", False)
            except RuntimeError:
                check("another agent's failure still blocks collection", True)
    check("collection resumes once both failed agents recover",
          len(rec.dump_session("s")["turns"]) == 3)


def test_recording_failure_requires_exact_turn() -> None:
    print("\nA different request or token stream cannot clear a recording failure")
    for messages, prompt, tokens in (
        ([{"role": "user", "content": "different request"}], P1, C1),
        ([U1], [999] + P1, C1),
        ([U1], P1, [998, 999]),
    ):
        rec = SessionRecorder()
        rec.ensure_session("s")
        rec.mark_recording_failed("s", messages=[U1], prompt_token_ids=P1, token_ids=C1)
        rec.record_completion("s", messages, "hello", tokens, [-0.1, -0.2], prompt_token_ids=prompt)
        try:
            rec.dump_session("s")
            check("only the failed turn can restore collection", False)
        except RuntimeError:
            check("only the failed turn can restore collection", True)


def main() -> None:
    test_delta_storage()
    test_duplicate_delivery_dedup()
    test_duplicate_opening_turn_dedup()
    test_multi_agent_interleaving()
    test_extracted_completion_fields()
    test_weight_version_recorded_per_turn()
    test_provider_fields_validated_before_routing_merge()
    test_deleted_session_tombstone()
    test_routed_experts_latest_supersedes()
    test_routed_experts_delta_append()
    test_routing_byte_count_checked_per_capture()
    test_invalid_opening_capture_requests_full_recovery()
    test_routing_coverage_and_dtype_recovery()
    test_routing_snapshots_only_encode_on_read()
    test_snapshot_owns_turn_data_and_batches_small_turns()
    test_routed_experts_snapshot_gating()
    test_bad_routed_experts_blobs_never_fail_the_turn()
    test_snapshot_order_across_recorders()
    test_snapshot_serialization_failure_is_non_fatal()
    test_recording_failure_refuses_collection()
    test_recording_failure_recovery_is_per_agent()
    test_recording_failure_requires_exact_turn()
    print("\n" + "=" * 70)
    print("PASS: SessionRecorder stores turns delta-only and records a turn\n"
          "      exactly once — opening turns included — even when a re-served\n"
          "      retry delivers the original completion's payload again;\n"
          "      a multi-agent session's interleaved turns keep per-agent\n"
          "      deltas and per-agent dedup; dumps carry the extracted\n"
          "      content/reasoning_content but never the assistant echo a\n"
          "      delta replays, and each turn carries the engine's weight\n"
          "      version so an off-policy session is detectable; routed-experts\n"
          "      blobs are per-agent, latest-coverage-wins, and stay out of\n"
          "      the per-turn disk rewrites unless save_routed_experts asks;\n"
          "      a malformed or undecodable blob is dropped instead of\n"
          "      failing its committed turn, a snapshot that cannot\n"
          "      serialize skips its disk write, and a session whose\n"
          "      recording failed refuses collection until its exact turn\n"
          "      is recovered before that agent advances.")
    print("=" * 70)


if __name__ == "__main__":
    main()
