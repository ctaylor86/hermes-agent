"""Synthetic WAV through both Responses preflights, stopping before network dispatch."""

import base64
import wave

import pytest

from tests.agent.test_run_agent_codex_responses import RELAY_BASE_URL, _build_agent, _codex_message_response


def test_astra_wav_reaches_codex_dispatch(monkeypatch, tmp_path):
    from agent.codex_responses_adapter import _summarize_user_message_for_log
    from agent.redact_structured import redact_structured
    from agent.tool_dispatch_helpers import _trajectory_normalize_msg
    from agent.trace_upload import _content_to_blocks

    path = tmp_path / "tone.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        wav.writeframes((b"\x00\x10" * 12 + b"\x00\xf0" * 12) * 100)
    data = base64.b64encode(path.read_bytes()).decode()
    audio = {"type": "input_audio", "audio_url": "data:audio/wav;base64," + data}
    parts = [{"type": "input_text", "text": "Listen."}, audio, {"type": "input_text", "text": "Describe."}]
    agent = _build_agent(monkeypatch)
    agent.provider = "openai-codex"
    agent.model = "gpt-6.3-astra"
    agent._disable_streaming = True
    captured = {}

    def capture(kwargs):
        captured.update(kwargs)
        return _codex_message_response("OK")

    monkeypatch.setattr(agent, "_interruptible_api_call", capture)
    agent.run_conversation(parts)
    user = next(item for item in captured["input"] if item.get("role") == "user")
    assert [p["type"] for p in user["content"]] == ["input_text", "input_audio", "input_text"]
    assert user["content"][1]["audio_url"] == "data:audio/wav;base64," + data
    with pytest.raises(ValueError, match="unsupported"):
        agent._get_transport().preflight_kwargs({**captured, "extra_body": {"model": "other"}}, allow_audio=True)
    assert _summarize_user_message_for_log(parts) == "[1 audio] Listen. Describe."
    assert data not in str(redact_structured(captured))
    assert data not in str(_trajectory_normalize_msg(user))
    assert data not in str(_content_to_blocks(parts, redact=False))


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
