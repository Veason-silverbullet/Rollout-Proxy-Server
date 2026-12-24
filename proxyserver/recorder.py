"""Thread-safe session data recorder for the LLM proxy."""

from __future__ import annotations
import base64
import json
import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Iterator
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from .rollout_sessions import CompletionRecord, RoutedExpertsBlob, SessionRecord
from .token_stream import normalize_messages

logger = logging.getLogger(__name__)

# Deleted ids are tombstoned so late requests and deliveries cannot recreate
# them; the oldest fall off first once the bound is reached.
_TOMBSTONE_TTL = 3600.0
_MAX_TOMBSTONES = 8192

# Multiple of four: each full base64 block decodes to whole three-byte groups.
_BASE64_BLOCK_SIZE = 256 * 1024
_JSON_BATCH_SIZE = 64 * 1024


@dataclass
class _FailedTurn:
    """An unresolved recording error and the position an exact retry can repair."""

    messages: list[dict[str, Any]]
    prompt_token_ids: list[int]
    token_ids: list[int]
    recorded_turns: int
    segment_index: int = 0
    purpose: str = "primary"


class SessionStore:
    """Persists :class:`SessionRecord` JSON to
    ``{root}/{server-start-time}/{session_id}.json``, rewritten after every turn.
    """

    def __init__(self, root: Path):
        self._run_dir = root.expanduser().resolve() / time.strftime("%Y-%m-%d-%H-%M-%S")
        self._lock = threading.Lock()
        self._version_lock = threading.Lock()
        self._snapshot_version = 0
        self._latest_version: dict[str, int] = {}

    @property
    def run_dir(self) -> Path:
        return self._run_dir

    def next_snapshot_version(self) -> int:
        """Order snapshots across recorders without waiting for disk writes."""
        with self._version_lock:
            self._snapshot_version += 1
            return self._snapshot_version

    def save(self, session_id: str, payload: str, version: int = 0) -> None:
        """Write one session's JSON, skipping payloads older than ``version``
        already written."""
        try:
            with self._lock:
                if version < self._latest_version.get(session_id, 0):
                    return
                self._latest_version[session_id] = version
                self._run_dir.mkdir(parents=True, exist_ok=True)
                path = self._run_dir / f"{session_id}.json"
                tmp = path.with_name(f"{session_id}.json.tmp")
                tmp.write_text(payload, encoding="utf-8")
                tmp.replace(path)
        except OSError as e:
            logger.warning("Cannot save session record for %s: %s", session_id, e)


def _conversation_extent(turns: list[CompletionRecord]) -> tuple[int, int]:
    """Count non-assistant messages and tokens in the agent's current segment."""
    n_messages = 0
    stream_len = 0
    for turn in reversed(turns):
        n_messages += sum(1 for m in turn.request_messages if m.get("role") != "assistant")
        stream_len += len(turn.prompt_token_ids) + len(turn.completion_token_ids)
        if turn.new_conversation:
            break
    return n_messages, stream_len


@dataclass
class _Capture:
    rows: int
    cols: int
    dtype: str
    chunks: list[bytes]

    def metadata(self) -> RoutedExpertsBlob:
        return RoutedExpertsBlob(rows=self.rows, cols=self.cols, dtype=self.dtype, data="")

    def base64_chunks(self) -> Iterator[bytes]:
        """Emit one base64 string. Only the last block can contain padding."""
        tail = b""
        for chunk in self.chunks:
            block = tail + chunk
            end = len(block) - len(block) % 3
            if end:
                yield base64.b64encode(memoryview(block)[:end])
            tail = block[end:]
        if tail:
            yield base64.b64encode(tail)

    def blob(self) -> RoutedExpertsBlob:
        blob = self.metadata()
        blob.data = b"".join(self.base64_chunks()).decode("ascii")
        return blob


@dataclass
class _SessionSnapshot:
    # Published turns and raw byte chunks are append-only. Copy their container
    # references under the lock so readers can serialize after releasing it.
    record: SessionRecord
    captures: dict[str, dict[int, _Capture]]

    def materialize(self) -> SessionRecord:
        self.record.segment_routed_experts = {
            agent: {index: capture.blob() for index, capture in segments.items()}
            for agent, segments in self.captures.items()
        }
        return self.record

    def json_chunks(self) -> Iterator[bytes]:
        """Batch small fragments for the HTTP writer and pass large fragments through."""
        batch = bytearray()
        for fragment in self._json_fragments():
            if batch and len(batch) + len(fragment) > _JSON_BATCH_SIZE:
                yield bytes(batch)
                batch.clear()
            if len(fragment) >= _JSON_BATCH_SIZE:
                yield fragment
            else:
                batch.extend(fragment)
        if batch:
            yield bytes(batch)

    def _json_fragments(self) -> Iterator[bytes]:
        header = self.record.model_dump_json(exclude={"turns", "segment_routed_experts"})
        yield header[:-1].encode("utf-8") + b',"turns":['
        for i, turn in enumerate(self.record.turns):
            if i:
                yield b","
            yield turn.model_dump_json().encode("utf-8")
        yield b'],"segment_routed_experts":{'
        for i, (agent, segments) in enumerate(self.captures.items()):
            if i:
                yield b","
            yield json.dumps(agent).encode("ascii") + b":{"
            for j, (index, capture) in enumerate(segments.items()):
                if j:
                    yield b","
                meta = capture.metadata().model_dump_json(exclude={"data"})
                yield f'"{index}":'.encode("ascii") + meta[:-1].encode("utf-8") + b',"data":"'
                yield from capture.base64_chunks()
                yield b'"}'
            yield b"}"
        yield b"}}"


def _decode_capture(
    routed_experts: dict[str, Any], session_id: str, agent_id: str, max_rows: int,
) -> tuple[int, _Capture] | None:
    """Decode new rows outside the lock, bounding each codec call even for a full capture."""
    try:
        blob = RoutedExpertsBlob.model_validate(routed_experts)
        if blob.start + blob.rows > max_rows:
            raise ValueError(f"capture ends at row {blob.start + blob.rows}, beyond the turn's {max_rows} rows")
        chunks = []
        for offset in range(0, len(blob.data), _BASE64_BLOCK_SIZE):
            end = offset + _BASE64_BLOCK_SIZE
            block = blob.data[offset:end]
            if end < len(blob.data) and block.endswith("="):
                raise ValueError("unexpected padding before the end of the capture")
            chunks.append(base64.b64decode(block, validate=True))
        if sum(map(len, chunks)) != blob.rows * blob.cols:
            raise ValueError("routed_experts byte count does not match dimensions")
        return blob.start, _Capture(blob.rows, blob.cols, blob.dtype, chunks)
    except ValueError as e:
        logger.warning("Session %s (agent %s): dropping a malformed routed-experts blob (%s)", session_id, agent_id, e)
        return None


def _merge_routed_experts(
    segments: dict[int, _Capture], segment_index: int, start: int, capture: _Capture,
    session_id: str, agent_id: str,
) -> None:
    """Append immutable chunks or replace the segment with a whole-stream capture."""
    prev = segments.get(segment_index)
    if start and prev is not None and start == prev.rows and capture.cols == prev.cols:
        prev.chunks.extend(capture.chunks)
        prev.rows += capture.rows
    elif start == 0 and (prev is None or capture.rows >= prev.rows):
        segments[segment_index] = capture
    else:
        logger.warning(
            "Session %s (agent %s): dropping a routed-experts blob that "
            "neither extends nor supersedes the stored one (start %d, "
            "rows %d, cols %d vs stored rows %s, cols %s)",
            session_id, agent_id, start, capture.rows, capture.cols,
            prev.rows if prev else None, prev.cols if prev else None,
        )


class SessionRecorder:
    """Thread-safe, per-agent delta records of every session.

    All state access synchronizes on one lock; the store numbers snapshots
    so a slow flush cannot overwrite a newer one for the same session. The ``save_*``
    flags only trim disk snapshots; the in-memory record keeps every field.
    """

    def __init__(
        self,
        store: SessionStore | None = None,
        save_logprobs: bool = True,
        save_routed_experts: bool = False,
    ) -> None:
        self._sessions: dict[str, SessionRecord] = {}
        self._captures: dict[str, dict[str, dict[int, _Capture]]] = {}
        self._lock = threading.Lock()
        self._store = store
        self._save_logprobs = save_logprobs
        self._save_routed_experts = save_routed_experts
        # session_id -> monotonic deletion time, in deletion order.
        self._deleted: OrderedDict[str, float] = OrderedDict()
        # First unresolved recording error per agent. An exact retry can
        # repair it only before that agent records another turn; otherwise
        # later deltas may already include the missing completion as prompt.
        self._recording_failed: dict[str, dict[str | None, _FailedTurn]] = {}

    def ensure_session(self, session_id: str, model_name: str | None = None) -> None:
        """Create the session unless it exists or is tombstoned; stamp the
        first validated ``model_name``."""
        with self._lock:
            if self._tombstoned(session_id):
                return
            session = self._sessions.get(session_id)
            if session is None:
                self._sessions[session_id] = SessionRecord(session_id=session_id, model_name=model_name)
            elif session.model_name is None and model_name:
                session.model_name = model_name

    def record_completion(
        self,
        session_id: str,
        messages: list[dict[str, Any]],
        completion_text: str,
        token_ids: list[int],
        logprobs: list[float],
        finish_reason: str | None = None,
        prompt_token_ids: list[int] | None = None,
        agent_id: str | None = None,
        content: str | None = None,
        reasoning_content: str | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
        weight_version: str | None = None,
        routed_experts: dict[str, Any] | None = None,
        sampling_params: dict[str, float | int] | None = None,
        top_p_support: dict[str, str] | None = None,
        segment_index: int = 0,
        purpose: str = "primary",
        image_spans: list[dict] | None = None,
        tokenizer_profile: str | None = None,
    ) -> None:
        """Record one completion, storing only its delta beyond the agent's
        previous turn (see :class:`CompletionRecord`).

        Duplicate deliveries of the agent's last recorded turn (lost-response
        retries) and turns for tombstoned sessions are dropped. Routing blobs
        are merged per agent and segment by :func:`_merge_routed_experts`.
        """
        full_prompt_ids = list(prompt_token_ids or [])
        capture = None
        if routed_experts is not None and agent_id is not None:
            # The last sampled token has no routing row until the next forward pass.
            max_rows = max(0, len(full_prompt_ids) + len(token_ids) - 1)
            capture = _decode_capture(routed_experts, session_id, agent_id, max_rows)
        with self._lock:
            if self._tombstoned(session_id):
                logger.info(
                    "Session %s was deleted; dropping a turn delivered after "
                    "deletion (%d completion tokens) instead of re-creating "
                    "the record",
                    session_id, len(token_ids),
                )
                return
            session = self._sessions.get(session_id)
            if session is None:
                logger.warning("Session %s not found, auto-creating for recording", session_id)
                session = SessionRecord(session_id=session_id)
                self._sessions[session_id] = session

            agent_turns = [t for t in session.turns if t.agent_id == agent_id]
            failed = self._recording_failed.get(session_id, {}).get(agent_id)
            repairs_failure = (
                failed is not None
                and len(agent_turns) == failed.recorded_turns
                and full_prompt_ids == failed.prompt_token_ids
                and token_ids == failed.token_ids
                and normalize_messages(messages) == failed.messages
                and segment_index == failed.segment_index
                and purpose == failed.purpose
            )

            if purpose not in ("primary", "compaction", "auxiliary"):
                raise ValueError("Unsupported recorded request purpose")
            current = agent_turns[-1].segment_index if agent_turns else -1
            if type(segment_index) is not int or segment_index < 0 or segment_index not in {current, current + 1}:
                raise ValueError("Invalid recorded segment sequence")
            new_conversation = segment_index != current
            if not new_conversation:
                n_prev, stream_len = _conversation_extent(agent_turns)
                non_assistant = [m for m in messages if m.get("role") != "assistant"]
                last = agent_turns[-1]
                if (
                    len(non_assistant) == n_prev
                    and token_ids == last.completion_token_ids
                    and len(full_prompt_ids) == stream_len - len(last.completion_token_ids)
                    and purpose == last.purpose
                ):
                    # Duplicate delivery; a real continuation always appends
                    # at least one non-assistant message.
                    logger.info(
                        "Session %s: skipping duplicate delivery of agent %s's "
                        "last recorded turn (%d completion tokens)",
                        session_id, agent_id, len(token_ids),
                    )
                    if repairs_failure:
                        self._clear_recording_failure(session_id, agent_id)
                    return
                if len(non_assistant) <= n_prev or len(full_prompt_ids) < stream_len:
                    raise ValueError("Recorded continuation does not extend its segment")
                messages = non_assistant[n_prev:]
                full_prompt_ids = full_prompt_ids[stream_len:]
            # Like prompt_token_ids, each range is relative to the new delta.
            base = 0 if new_conversation else stream_len
            spans = [{**deepcopy(span), "offset": span["offset"] - base} for span in image_spans or []
                     if span["offset"] >= base]
            record = CompletionRecord(
                image_spans=spans,
                tokenizer_profile=tokenizer_profile,
                agent_id=agent_id,
                request_messages=deepcopy(messages),
                prompt_token_ids=full_prompt_ids,
                new_conversation=new_conversation,
                segment_index=segment_index,
                purpose=purpose,
                completion_text=completion_text,
                completion_token_ids=token_ids,
                completion_logprobs=logprobs,
                finish_reason=finish_reason,
                weight_version=weight_version,
                sampling_params=sampling_params,
                top_p_support=top_p_support,
                content=content,
                reasoning_content=reasoning_content,
                tool_calls=tool_calls,
            )
            if capture is not None and agent_id is not None:
                segments = self._captures.setdefault(session_id, {}).setdefault(agent_id, {})
                start, new_rows = capture
                _merge_routed_experts(segments, segment_index, start, new_rows, session_id, agent_id)
            session.turns.append(record)
            if repairs_failure:
                self._clear_recording_failure(session_id, agent_id)
            snapshot, version = self._snapshot(session)
        self._save(snapshot, version)

    def has_session(self, session_id: str) -> bool:
        with self._lock:
            return session_id in self._sessions

    def routed_experts_prior(self, session_id: str, agent_id: str, segment_index: int) -> tuple[int, int] | None:
        """Look up continuation coverage without serializing any routing data."""
        with self._lock:
            capture = self._captures.get(session_id, {}).get(agent_id, {}).get(segment_index)
            return (capture.rows, capture.cols) if capture is not None else None

    def _copy_session(self, session: SessionRecord, include_captures: bool = True) -> _SessionSnapshot:
        """Take a point-in-time snapshot under the recorder lock."""
        record = session.model_copy(update={"turns": session.turns.copy()})
        captures = {}
        if include_captures:
            captures = {
                agent: {i: replace(c, chunks=c.chunks.copy()) for i, c in segments.items()}
                for agent, segments in self._captures.get(session.session_id, {}).items()
            }
        return _SessionSnapshot(record, captures)

    def get_session(self, session_id: str) -> SessionRecord | None:
        """Retrieve a snapshot, including incomplete sessions for diagnostics."""
        with self._lock:
            session = self._sessions.get(session_id)
            snapshot = self._copy_session(session) if session is not None else None
        if snapshot is None:
            return None
        snapshot.record.turns = deepcopy(snapshot.record.turns)
        return snapshot.materialize()

    def _collection_snapshot(self, session_id: str) -> _SessionSnapshot | None:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return None
            if session_id in self._recording_failed:
                raise RuntimeError(
                    f"Session {session_id} has an unresolved recording failure: "
                    "a committed turn may be missing. Retry the failed turn before "
                    "advancing its agent, or retry the trial on a fresh session."
                )
            return self._copy_session(session)

    def dump_session(self, session_id: str) -> dict[str, Any] | None:
        """Return a consistent collection snapshot as a Python dictionary."""
        snapshot = self._collection_snapshot(session_id)
        return snapshot.materialize().model_dump() if snapshot is not None else None

    def session_json_chunks(self, session_id: str) -> Iterator[bytes] | None:
        """Check collection errors before sending headers; encode the captured snapshot lazily."""
        snapshot = self._collection_snapshot(session_id)
        return snapshot.json_chunks() if snapshot is not None else None

    def finalize_session(self, session_id: str) -> None:
        """Mark a drained recording complete, checking failures atomically.

        The server owns admission/draining.
        """
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                raise RuntimeError("Session disappeared during finalization")
            if session_id in self._recording_failed:
                raise RuntimeError("Session has an unresolved recording failure; retry the trial on a fresh session")
            session.completed = True
            snapshot, version = self._snapshot(session)
        self._save(snapshot, version)

    def mark_recording_failed(
        self,
        session_id: str,
        *,
        agent_id: str | None = None,
        messages: list[dict[str, Any]],
        prompt_token_ids: list[int],
        token_ids: list[int],
        segment_index: int = 0,
        purpose: str = "primary",
    ) -> None:
        """Block collection until this committed turn is recorded or verified.

        Only an exact retry repairs it; a different turn's delta may already
        contain the missing tokens. The first failure per agent is kept.
        """
        with self._lock:
            if self._tombstoned(session_id):
                return
            failures = self._recording_failed.setdefault(session_id, {})
            if agent_id not in failures:
                session = self._sessions.get(session_id)
                failures[agent_id] = _FailedTurn(
                    messages=normalize_messages(messages),
                    prompt_token_ids=list(prompt_token_ids),
                    token_ids=list(token_ids),
                    recorded_turns=sum(t.agent_id == agent_id for t in session.turns) if session else 0,
                    segment_index=segment_index,
                    purpose=purpose,
                )

    def _clear_recording_failure(self, session_id: str, agent_id: str | None) -> None:
        """Resolve only this agent's verified retry; call under the lock."""
        failures = self._recording_failed[session_id]
        del failures[agent_id]
        if not failures:
            del self._recording_failed[session_id]

    def delete_session(self, session_id: str) -> None:
        """Remove a session from memory (its disk snapshot is kept) and
        tombstone its id."""
        with self._lock:
            self._sessions.pop(session_id, None)
            self._captures.pop(session_id, None)
            self._recording_failed.pop(session_id, None)
            self._deleted[session_id] = time.monotonic()
            self._deleted.move_to_end(session_id)
            self._prune_tombstones()

    def is_deleted(self, session_id: str) -> bool:
        """Whether the session was deleted within the tombstone window."""
        with self._lock:
            return self._tombstoned(session_id)

    def _tombstoned(self, session_id: str) -> bool:
        """Live-tombstone check; call under the lock."""
        deleted_at = self._deleted.get(session_id)
        return deleted_at is not None and time.monotonic() - deleted_at < _TOMBSTONE_TTL

    def _prune_tombstones(self) -> None:
        """Drop expired tombstones and bound the table; call under the lock."""
        cutoff = time.monotonic() - _TOMBSTONE_TTL
        while self._deleted:
            deleted_at = next(iter(self._deleted.values()))
            if deleted_at >= cutoff:
                break
            self._deleted.popitem(last=False)
        while len(self._deleted) > _MAX_TOMBSTONES:
            self._deleted.popitem(last=False)

    # -- persistence -------------------------------------------------------

    def _snapshot(self, session: SessionRecord) -> tuple[_SessionSnapshot | None, int]:
        if self._store is None:
            return None, 0
        return self._copy_session(session, self._save_routed_experts), self._store.next_snapshot_version()

    def _save(self, snapshot: _SessionSnapshot | None, version: int) -> None:
        """Serialize and flush a versioned disk snapshot outside the recorder lock."""
        if self._store is None or snapshot is None:
            return
        session = snapshot.materialize()
        exclude: dict[str, Any] = {}
        if not session.segment_routed_experts:
            exclude["segment_routed_experts"] = True
        if not self._save_logprobs:
            exclude["turns"] = {
                "__all__": {"completion_logprobs": True, "top_p_support": {"logprobs"}},
            }
        data = session.model_dump(exclude=exclude)
        for turn_data in data["turns"]:
            for key in ("content", "reasoning_content", "tool_calls"):
                if turn_data.get(key) is None:
                    turn_data.pop(key, None)
        try:
            payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        except (TypeError, ValueError) as e:
            # The disk snapshot is never read back; keep the in-memory record.
            logger.error(
                "Cannot serialize the disk snapshot of session %s (%s); "
                "skipping the write — the in-memory record stays complete",
                session.session_id, e,
            )
            return
        self._store.save(session.session_id, payload, version)
