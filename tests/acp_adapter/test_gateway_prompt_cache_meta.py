"""The prompt cache's end on the gateway path, as an editor is told it (``_meta.hermes.promptCacheWarmUntil``).

The owner's usage dict carries ``prompt_cache_warm_until`` for the live/cold indicator the status bars
and ``/usage`` show. An ACP client is told the same end in the ``_meta`` of a ``session_info_update``:
when a frame changes it, and from every snapshot the adapter adopts. The unit tests pin the projection
against a fake owner; the last one runs an actual ``hermes acp`` stdio process against an ordinary
isolated gateway.
"""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from acp_adapter.gateway_server import GatewayACPAgent
from acp_adapter.gateway_session_meta import cache_end, cache_end_update
from tests.acp_adapter.test_gateway_sessions import editor
from tests.fakes.fake_llm_provider import FakeLLMServer, Text
from tests.waiting import async_wait_until

# The owner's dict after a call (``gateway/session_usage.py::usage_stats``), the keys read here.
COMPLETE = {"api_calls": 3, "input_tokens": 10, "output_tokens": 4, "total_tokens": 14,
            "context_length": 200_000, "context_tokens": 1_200}
WARM, LATER = 1_800_000_000.5, 1_800_000_300.5
COLD_FRAME = {"prompt_cache_warm_until": 0.0}  # ``publish_cold_cache``: a model switch, reset or compaction
KEY = "promptCacheWarmUntil"


def _wire(update):
    return update.model_dump(by_alias=True, exclude_none=True)


def _told(update):
    """The end a ``session_info_update`` states: a float, None for unknown now, ``...`` when it says nothing."""
    return ((update.get("_meta") or {}).get("hermes") or {}).get(KEY, ...)


def test_cache_end_follows_the_frames_that_speak_of_it():
    assert cache_end({**COMPLETE, "prompt_cache_warm_until": WARM}) == (True, WARM)
    assert cache_end(COLD_FRAME) == (True, 0.0)
    assert cache_end(COMPLETE) == (True, None)                  # a complete dict without one: unknown now
    assert cache_end({"context_tokens": 900}) == (False, None)  # a partial frame silent on the cache
    assert cache_end(None) == (False, None)


@pytest.mark.parametrize("end", [float("nan"), float("inf"), -float("inf"), -1.0, 10 ** 400, True, "1800000000"])
def test_an_end_no_json_number_carries_is_unknown(end):
    assert cache_end({**COMPLETE, "prompt_cache_warm_until": end}) == (True, None)


def test_the_update_states_the_end_and_nothing_else_about_the_session():
    assert _wire(cache_end_update(WARM)) == {"sessionUpdate": "session_info_update",
                                             "_meta": {"hermes": {KEY: WARM}}}
    # Unknown now is said, not left out: a client drops the end it held.
    assert _wire(cache_end_update(None)) == {"sessionUpdate": "session_info_update",
                                             "_meta": {"hermes": {KEY: None}}}


def _owner(rpc=None):
    agent = GatewayACPAgent()
    agent._gateway, agent._conn = AsyncMock(), AsyncMock()
    agent._gateway.rpc.side_effect = rpc
    return agent


def _sent(agent, kind):
    return [(call.kwargs["session_id"], _wire(call.kwargs["update"]))
            for call in agent._conn.session_update.call_args_list
            if call.kwargs["update"].session_update == kind]


def _ends(agent):
    return [_told(update) for _, update in _sent(agent, "session_info_update")]


async def _frame(agent, payload, sid="s"):
    await agent._project({"session_id": sid, "type": "session.usage", "payload": payload})


@pytest.mark.asyncio
async def test_editor_is_told_each_change_of_the_end_once():
    agent = _owner()
    await _frame(agent, {**COMPLETE, "prompt_cache_warm_until": WARM})    # a call
    await _frame(agent, {**COMPLETE, "prompt_cache_warm_until": WARM})    # the turn's end: the same window
    await _frame(agent, {"context_tokens": 900})                          # silent on the cache: the end stands
    await _frame(agent, {**COMPLETE, "prompt_cache_warm_until": LATER})   # an idle keep-alive extended it
    await _frame(agent, COLD_FRAME)                                       # the model was switched
    await _frame(agent, COLD_FRAME)
    await _frame(agent, {**COMPLETE, "api_calls": 4})                     # a route whose cache life is unknown
    assert _ends(agent) == [WARM, LATER, 0.0, None]
    # The context indicator is as it was: one reading per frame that has a window, no ``_meta`` on it.
    assert [update for _, update in _sent(agent, "usage_update")] == [
        {"sessionUpdate": "usage_update", "size": 200_000, "used": 1_200}] * 4
    assert agent._usage["s"] == {**COMPLETE, "api_calls": 4}  # the owner's latest dict, replaced as on main


@pytest.mark.asyncio
async def test_cold_frame_reaches_an_editor_that_has_no_context_window():
    # A resume no agent holds: ``session.stats`` has the saved clock's end and no window.
    agent = _owner()
    await _frame(agent, {**COMPLETE, "context_length": None, "prompt_cache_warm_until": WARM})
    await _frame(agent, COLD_FRAME)
    assert _ends(agent) == [WARM, 0.0] and _sent(agent, "usage_update") == []


@pytest.mark.asyncio
async def test_route_with_no_known_cache_life_sends_nothing_new():
    agent = _owner()
    await _frame(agent, COMPLETE)
    await _frame(agent, {**COMPLETE, "api_calls": 4})
    await _frame(agent, {"context_tokens": 900})
    assert _sent(agent, "session_info_update") == [] and len(_sent(agent, "usage_update")) == 2


@pytest.mark.asyncio
async def test_end_is_addressed_to_the_id_the_editor_holds():
    agent = _owner()
    agent._aliases["held"] = "s"  # the editor holds a compression tip's id for the logical session
    await _frame(agent, {**COMPLETE, "prompt_cache_warm_until": WARM})
    await _frame(agent, {**COMPLETE, "prompt_cache_warm_until": WARM})
    await _frame(agent, {**COMPLETE, "prompt_cache_warm_until": LATER}, sid="other")
    assert [(sid, _told(update)) for sid, update in _sent(agent, "session_info_update")] == [
        ("held", WARM), ("other", LATER)]
    assert set(agent._usage) == {"s", "other"}  # the turn's reply reads its counters by the logical id


def _snapshot(seq, usage, epoch=1):
    """A ``session.resume`` snapshot: its watermark and the status-bar ``usage`` of its ``info`` (``snapshot_usage``)."""
    return {"replay_epoch": epoch, "last_sequence": seq, "info": {"usage": usage} if usage is not None else {}}


@pytest.mark.asyncio
async def test_an_adopted_snapshot_states_the_end_it_knows_again():
    agent = _owner()
    agent._aliases["held"] = "s"
    await _frame(agent, {**COMPLETE, "prompt_cache_warm_until": WARM})
    await agent._adopt("s", _snapshot(5, {"calls": 3, "cache_warm_until": WARM}))  # the editor loaded it again
    await _frame(agent, {**COMPLETE, "prompt_cache_warm_until": WARM})
    await agent._adopt("s", _snapshot(5, {"calls": 3, "cache_warm_until": WARM}))  # and again, nothing since
    assert [(sid, _told(update)) for sid, update in _sent(agent, "session_info_update")] == [
        ("held", WARM), ("held", WARM), ("held", WARM)]


@pytest.mark.asyncio
async def test_a_snapshot_covers_the_cold_frame_its_watermark_skips():
    # A model switch: the owner's cold frame is behind the watermark of the snapshot the control adopts.
    agent = _owner()
    await _frame(agent, {**COMPLETE, "prompt_cache_warm_until": WARM})
    await agent._adopt("s", _snapshot(5, {"calls": 3, "cache_warm_until": 0.0}))
    assert _ends(agent) == [WARM, 0.0]


@pytest.mark.asyncio
async def test_a_snapshot_that_no_longer_knows_the_end_says_so_once():
    agent = _owner()
    await agent._adopt("new", _snapshot(1, {"calls": 0}))  # a new session: nothing known, nothing sent
    await agent._adopt("bare", _snapshot(1, None))         # a snapshot with no usage says nothing
    await _frame(agent, {**COMPLETE, "prompt_cache_warm_until": WARM})
    await agent._adopt("s", _snapshot(5, {"calls": 0}))    # after a reset
    await agent._adopt("s", _snapshot(6, {"calls": 0}))
    assert [(sid, _told(update)) for sid, update in _sent(agent, "session_info_update")] == [("s", WARM), ("s", None)]


@pytest.mark.asyncio
async def test_a_snapshot_read_before_newer_frames_does_not_bring_its_end_back():
    agent = _owner()
    await agent._adopt("s", _snapshot(5, {"calls": 3, "cache_warm_until": WARM}))
    agent._snapshots["s"].update(last_sequence=9)  # the pump projected up to 9, the cold frame among them
    await _frame(agent, COLD_FRAME)
    await agent._adopt("s", _snapshot(7, {"calls": 3, "cache_warm_until": WARM}))  # read at 7, adopted late
    assert _ends(agent) == [WARM, 0.0]
    await agent._adopt("s", _snapshot(2, {"calls": 3, "cache_warm_until": LATER}, epoch=2))  # a restarted owner
    assert _ends(agent) == [WARM, 0.0, LATER]


@pytest.mark.asyncio
async def test_a_frame_decides_its_end_before_a_snapshot_adopted_during_its_sends():
    agent = _owner()
    agent._snapshots["s"] = {"replay_epoch": 1, "last_sequence": 5}
    sent, adopted = [], []

    async def session_update(session_id, update):
        sent.append(_wire(update))
        if update.session_update == "usage_update" and not adopted:
            adopted.append(True)  # a control's fresh snapshot lands while this frame's update is on its way
            await agent._adopt("s", _snapshot(6, {"calls": 3, "cache_warm_until": 0.0}))

    agent._conn.session_update = session_update
    await _frame(agent, {**COMPLETE, "prompt_cache_warm_until": WARM})
    assert [_told(update) for update in sent if _told(update) is not ...] == [WARM, 0.0]
    assert agent._cache_ends["s"] == 0.0


@pytest.mark.asyncio
async def test_a_stats_read_is_not_a_source_of_the_end():
    # ``session.stats`` replies (the attach's, ``/reset``'s refresh) have no place in the event order.
    agent = _owner()
    await agent._project_usage("s", "s", {**COMPLETE, "prompt_cache_warm_until": WARM})
    assert _sent(agent, "session_info_update") == [] and len(_sent(agent, "usage_update")) == 1


def test_the_pinned_sdk_carries_the_update_as_written():
    from acp.schema import SessionNotification
    from acp.utils import serialize_params
    for end in (WARM, 0.0, None):
        wire = serialize_params(SessionNotification(session_id="s", update=cache_end_update(end)))
        assert wire == {"sessionId": "s", "update": {"sessionUpdate": "session_info_update",
                                                     "_meta": {"hermes": {KEY: end}}}}
        assert SessionNotification.model_validate(wire).update.field_meta == {"hermes": {KEY: end}}


@pytest.fixture
def model_peer():
    """The daemon's provider reports token usage, so the editor's context indicator is not at zero."""
    with FakeLLMServer([Text("one", prompt_tokens=5000), Text("two", prompt_tokens=5200)]) as provider:
        yield SimpleNamespace(server_port=provider.port)


def _updates(acp, sid, kind, start=0):
    return [frame["params"]["update"] for frame in acp.frames[start:]
            if frame.get("method") == "session/update" and frame["params"].get("sessionId") == sid
            and frame["params"]["update"].get("sessionUpdate") == kind]


@pytest.mark.platforms("linux")
@pytest.mark.asyncio
async def test_editor_is_told_a_reset_left_the_cache_cold(daemon, tmp_path):
    async with editor(daemon, tmp_path) as acp:
        await acp.rpc("initialize", protocolVersion=1, clientCapabilities={})
        sid = (await acp.rpc("session/new", cwd=str(tmp_path), mcpServers=[]))["result"]["sessionId"]
        turn = await acp.rpc("session/prompt", sessionId=sid, prompt=[{"type": "text", "text": "one turn"}])
        assert turn["result"]["stopReason"] == "end_turn", turn
        await async_wait_until(lambda: [u for u in _updates(acp, sid, "usage_update") if u["used"] > 0])
        # The loopback route has no known cache life: nothing is claimed about it.
        assert [u for u in _updates(acp, sid, "session_info_update") if _told(u) is not ...] == []

        start = len(acp.frames)
        reset = await acp.rpc("session/prompt", sessionId=sid, prompt=[{"type": "text", "text": "/reset"}])
        assert reset["result"]["stopReason"] == "end_turn", reset
        again = await acp.rpc("session/prompt", sessionId=sid, prompt=[{"type": "text", "text": "after it"}])
        assert again["result"]["stopReason"] == "end_turn", again
        await async_wait_until(lambda: [u for u in _updates(acp, sid, "usage_update", start) if u["used"] > 0])
        told = [u for u in _updates(acp, sid, "session_info_update", start) if _told(u) is not ...]
        # The owner's cold frame, then unknown again for the emptied conversation; or neither, when the
        # snapshot ``/reset`` adopts was read first and its watermark is past the frame.
        assert [_told(u) for u in told] in ([0.0, None], []), told
        # On the wire it is the cache's end alone: no title or time for the editor to take as changed.
        assert all(set(u) == {"sessionUpdate", "_meta"} for u in told), told
