"""Synthetic WAV through both Responses preflights, stopping before network dispatch."""

import base64
import json
import wave
from types import SimpleNamespace

import pytest

from tests.agent.test_run_agent_codex_responses import RELAY_BASE_URL, _FakeCreateStream, _build_agent, _codex_message_response


def _wav(tmp_path):
    path = tmp_path / "tone.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        wav.writeframes((b"\x00\x10" * 12 + b"\x00\xf0" * 12) * 100)
    return path.read_bytes()


@pytest.mark.parametrize("stream", [False, True])
def test_astra_wav_reaches_codex_dispatch(monkeypatch, tmp_path, stream):
    from agent.codex_responses_adapter import _summarize_user_message_for_log
    from agent.redact_structured import redact_structured
    from agent.tool_dispatch_helpers import _trajectory_normalize_msg
    from agent.trace_upload import _content_to_blocks

    data = base64.b64encode(_wav(tmp_path)).decode()
    audio = {"type": "input_audio", "audio_url": "data:audio/wav;base64," + data}
    parts = [{"type": "input_text", "text": "Listen."}, audio, {"type": "input_text", "text": "Describe."}]
    agent = _build_agent(monkeypatch)
    agent.provider = "openai-codex"
    agent.model = "gpt-6.3-astra"
    agent._disable_streaming = not stream
    captured = {}
    hooks = {}

    def record(name, **kwargs):
        hooks[name] = kwargs
        return []

    monkeypatch.setattr("hermes_cli.lifecycle.has_hook", lambda name: name in ("pre_api_request", "api_request_error"))
    monkeypatch.setattr("hermes_cli.lifecycle.invoke_hook", record)

    def capture(kwargs):
        captured.update(kwargs)
        return _codex_message_response("OK")

    def create(**kwargs):
        captured.update(kwargs)
        return _FakeCreateStream([SimpleNamespace(type="response.completed", response=_codex_message_response("OK"))])

    client = SimpleNamespace(base_url=agent.base_url, responses=SimpleNamespace(create=create))
    monkeypatch.setattr(agent, "_interruptible_api_call", capture)
    monkeypatch.setattr(agent, "_interruptible_streaming_api_call",
                        lambda kw, **opts: agent._run_codex_stream(kw, client=client, **opts))
    agent.run_conversation(parts)
    wire = {**captured, **captured.get("extra_body", {})}
    assert wire.get("stream", False) is stream
    user = next(item for item in wire["input"] if item.get("role") == "user")
    assert [p["type"] for p in user["content"]] == ["input_text", "input_audio", "input_text"]
    assert user["content"][1]["audio_url"] == "data:audio/wav;base64," + data
    if stream:
        client.base_url = RELAY_BASE_URL
        with pytest.raises(ValueError, match="input_audio"):
            agent._run_codex_stream({"model": agent.model, "input": wire["input"], "store": False}, client=client)
    with pytest.raises(ValueError, match="unsupported"):
        agent._get_transport().preflight_kwargs({**wire, "extra_body": {"model": "other"}}, allow_audio=True)
    agent._invoke_api_request_error_hook(task_id="t", turn_id="t", api_request_id="r", api_call_count=1,
        api_start_time=0, api_kwargs=captured, error_type="test", error_message="Bad input: " + audio["audio_url"])
    for name in ("pre_api_request", "api_request_error"):
        assert data[:32] not in str(hooks[name])
    for key in ("user_message", "conversation_history", "request_messages", "request"):
        assert "Listen." in str(hooks["pre_api_request"][key])
    assert audio["audio_url"].endswith(data)
    assert _summarize_user_message_for_log(parts) == "[1 audio] Listen. Describe."
    assert data not in str(redact_structured(captured))
    assert data not in str(_trajectory_normalize_msg(user))
    assert data not in str(_content_to_blocks(parts, redact=False))


def test_audio_override_cannot_bypass_preflight_or_stream(monkeypatch, tmp_path):
    agent = _build_agent(monkeypatch)
    data = base64.b64encode(_wav(tmp_path)).decode()
    audio = {"type": "input_audio", "audio_url": "data:audio/wav;base64," + data}
    request = agent._build_api_kwargs([{"role": "user", "content": "hello"}])
    request["extra_body"] = {"input": [{"role": "user", "content": [audio]}]}
    with pytest.raises(ValueError, match="input_audio"):
        agent._get_transport().preflight_kwargs(request)
    client = SimpleNamespace(base_url=agent.base_url, responses=SimpleNamespace(create=lambda **kw: pytest.fail("sent")))
    with pytest.raises(ValueError, match="input_audio"):
        agent._run_codex_stream(request, client=client)


def test_audio_budget_and_trailing_bytes(monkeypatch, tmp_path):
    from agent import codex_responses_adapter as adapter

    raw = _wav(tmp_path)

    def message(blob):
        url = "data:audio/wav;base64," + base64.b64encode(blob).decode()
        return {"role": "user", "content": [{"type": "input_audio", "audio_url": url}]}

    junk = b"JUNK\x01\x00\x00\x00x\x00"
    shifted = raw[:4] + (len(raw) + len(junk) - 8).to_bytes(4, "little") + raw[8:12] + junk + raw[12:]
    assert adapter._is_pcm16_wav(shifted)
    padded = raw + b"unrelated"
    for blob in (padded, padded[:4] + (len(padded) - 8).to_bytes(4, "little") + padded[8:]):
        with pytest.raises(ValueError, match="WAV"):
            adapter._chat_messages_to_responses_input([message(blob)], allow_audio=True)
    monkeypatch.setattr(adapter, "_MAX_AUDIO_BASE64", len(base64.b64encode(raw)))
    items = adapter._chat_messages_to_responses_input([message(raw)], allow_audio=True)
    with pytest.raises(ValueError, match="limit"):
        adapter._chat_messages_to_responses_input([message(raw), message(raw)], allow_audio=True)
    with pytest.raises(ValueError, match="limit"):
        adapter._preflight_codex_input_items(items * 2, allow_audio=True)


def test_error_dump_omits_echoed_audio(monkeypatch, tmp_path):
    import httpx

    agent = _build_agent(monkeypatch)
    agent.logs_dir = tmp_path
    data = base64.b64encode(_wav(tmp_path)).decode()
    url = "data:audio/wav;base64," + data
    request = {"input": [{"role": "user", "content": [{"type": "input_audio", "audio_url": url}]}]}
    error = httpx.HTTPStatusError("Rejected recording: " + url, request=httpx.Request("POST", agent.base_url),
                                  response=httpx.Response(400, json={"echo": url}))
    path = agent._dump_api_request_debug(request, reason="test", error=error)
    assert path is not None
    dumped = path.read_text(encoding="utf-8")
    info = json.loads(dumped)["error"]
    assert info["response_status"] == 400
    assert "[audio omitted]" in info["message"] and "[audio omitted]" in info["response_text"]
    assert data[:32] not in dumped and data[-32:] not in dumped
    assert request["input"][0]["content"][0]["audio_url"] == url


@pytest.mark.parametrize("offset, replacement", [(34, b"\x0c\x00"), (32, b"\x04\x00"), (28, bytes(4))],
                         ids=["12-bit", "block-alignment", "byte-rate"])
def test_reject_inconsistent_pcm_header(tmp_path, offset, replacement):
    from agent.codex_responses_adapter import _input_audio_part

    raw = bytearray(_wav(tmp_path))
    raw[offset:offset + len(replacement)] = replacement
    url = "data:audio/wav;base64," + base64.b64encode(raw).decode()
    with pytest.raises(ValueError, match="WAV"):
        _input_audio_part({"type": "input_audio", "audio_url": url}, allowed=True)


def test_codex_audio_fails_closed(monkeypatch):
    agent = _build_agent(monkeypatch)
    agent.provider = "openai-codex"
    agent.model = "gpt-6.3-astra"
    audio = {"type": "input_audio", "audio_url": "data:audio/wav;base64,private!"}
    messages = [{"role": "user", "content": [audio]}]
    with pytest.raises(ValueError, match="WAV") as exc:
        agent._build_api_kwargs(messages)
    assert "private" not in str(exc.value)
    for role in ("assistant", "tool"):
        with pytest.raises(ValueError, match="unsupported"):
            agent._build_api_kwargs([{"role": role, "tool_call_id": "call_1", "content": [audio]}])
    agent.request_overrides = {"model": "gpt-5-codex"}
    with pytest.raises(ValueError, match="unsupported"):
        agent._build_api_kwargs(messages)
    agent.request_overrides = {}
    agent.base_url = RELAY_BASE_URL
    with pytest.raises(ValueError, match="unsupported"):
        agent._build_api_kwargs(messages)
    agent.api_mode = "chat_completions"
    with pytest.raises(ValueError, match="unsupported"):
        agent._build_api_kwargs(messages)
