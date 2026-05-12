import json
import threading
import time
import urllib.request
from types import SimpleNamespace

from glm2api import server as server_module
from glm2api.services.anthropic_adapter import anthropic_to_openai
from glm2api.services.glm_auth import GLMAccessTokenManager
from glm2api.services.glm_client import ConcurrentRequestQueue, GLMWebClient, QueueTimeoutError, UpstreamAPIError

from glm2api.services.responses_adapter import ResponsesStreamAccumulator, openai_to_responses, responses_to_openai


class _DummyConfig:
    glm_user_agent = "Mozilla/5.0"


def test_get_browser_headers_includes_random_x_forwarded_for():
    manager = GLMAccessTokenManager.__new__(GLMAccessTokenManager)
    manager.config = _DummyConfig()

    headers = manager.get_browser_headers()
    xff = headers["X-Forwarded-For"]
    octets = xff.split(".")

    assert len(octets) == 4
    assert all(part.isdigit() for part in octets)
    assert 1 <= int(octets[0]) <= 223
    assert int(octets[0]) not in {10, 127, 169, 172, 192}


def test_responses_to_openai_preserves_tool_choice():
    payload = {
        "model": "glm-4",
        "input": "hi",
        "tools": [
            {
                "type": "function",
                "name": "get_weather",
                "description": "查询天气",
                "parameters": {"type": "object"},
            }
        ],
        "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
    }

    converted = responses_to_openai(payload)

    assert converted["tool_choice"] == {"type": "function", "function": {"name": "get_weather"}}


def test_responses_to_openai_accepts_sdk_style_input_messages():
    payload = {
        "model": "glm-4",
        "input": [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": [{"type": "output_text", "text": "hello"}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "look"},
                    {"type": "input_image", "image_url": "data:image/png;base64,abc"},
                ],
            },
        ],
    }

    converted = responses_to_openai(payload)

    assert converted["messages"][0] == {"role": "user", "content": "hi"}
    assert converted["messages"][1] == {"role": "assistant", "content": "hello"}
    assert converted["messages"][2] == {
        "role": "user",
        "content": [
            {"type": "text", "text": "look"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
        ],
    }


def test_openai_to_responses_exposes_output_text_and_standard_fields():
    response = openai_to_responses(
        {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "hello"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 2, "completion_tokens": 3},
        },
        model="glm-4",
    )

    assert response["object"] == "response"
    assert response["output_text"] == "hello"
    assert response["error"] is None
    assert response["incomplete_details"] is None
    assert response["usage"] == {"input_tokens": 2, "output_tokens": 3, "total_tokens": 5}


def test_responses_stream_uses_openai_event_envelope():
    accumulator = ResponsesStreamAccumulator(model="glm-4")

    events = accumulator.start_response()
    events.extend(
        accumulator.feed_chunk(
            b'data: {"choices":[{"delta":{"role":"assistant","content":"hi"},"finish_reason":null}]}\n\n'
            b"data: [DONE]\n\n"
        )
    )

    payloads = [
        json.loads(event.split("data: ", 1)[1])
        for event in events
        if event.startswith("event: ")
    ]

    assert payloads[0]["type"] == "response.created"
    assert payloads[0]["sequence_number"] == 0
    assert payloads[0]["response"]["object"] == "response"
    assert payloads[0]["response"]["usage"] is None
    assert payloads[0]["response"]["parallel_tool_calls"] is True
    text_delta = next(payload for payload in payloads if payload["type"] == "response.output_text.delta")
    assert text_delta["delta"] == "hi"
    assert text_delta["response_id"] == payloads[0]["response"]["id"]
    assert payloads[-1]["type"] == "response.completed"
    assert payloads[-1]["response"]["status"] == "completed"
    assert payloads[-1]["response"]["completed_at"] is not None
    assert payloads[-1]["response"]["usage"]["total_tokens"] == 0
    assert events[-1] == "data: [DONE]\n\n"


def test_responses_stream_buffers_split_sse_blocks_until_done():
    accumulator = ResponsesStreamAccumulator(model="glm-4")

    events = accumulator.feed_chunk(
        b'data: {"choices":[{"delta":{"role":"assistant","content":"hi"},"finish_reason":null}]}\n'
    )
    events.extend(accumulator.feed_chunk(b"\ndata: [DO"))
    events.extend(accumulator.feed_chunk(b"NE]\n\n"))

    payload_events = [event for event in events if event.startswith("event: ")]
    payloads = [json.loads(event.split("data: ", 1)[1]) for event in payload_events]

    assert any(payload["type"] == "response.output_text.delta" and payload["delta"] == "hi" for payload in payloads)
    assert payloads[-1]["type"] == "response.completed"
    assert events[-1] == "data: [DONE]\n\n"


def test_responses_stream_completes_on_finish_reason_without_done_sentinel():
    accumulator = ResponsesStreamAccumulator(model="glm-4")

    events = accumulator.feed_chunk(
        b'data: {"choices":[{"delta":{"role":"assistant","content":"hi"},"finish_reason":null}]}\n\n'
        b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":2,"completion_tokens":3,"total_tokens":5}}\n\n'
    )

    payload_events = [event for event in events if event.startswith("event: ")]
    payloads = [json.loads(event.split("data: ", 1)[1]) for event in payload_events]

    assert payloads[-1]["type"] == "response.completed"
    assert payloads[-1]["response"]["usage"]["input_tokens"] == 2
    assert payloads[-1]["response"]["usage"]["output_tokens"] == 3
    assert events[-1] == "data: [DONE]\n\n"


def test_responses_http_stream_sends_keepalive_while_upstream_is_idle(monkeypatch):
    monkeypatch.setattr(server_module, "RESPONSES_STREAM_HEARTBEAT_SECONDS", 0.01)

    class FakeGLM:
        def stream_chat_completion(self, payload):
            yield b'data: {"choices":[{"delta":{"role":"assistant","content":"hi"},"finish_reason":null}]}\n\n'
            time.sleep(0.05)
            yield b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'

    class FakeLogger:
        def debug(self, *args, **kwargs): pass
        def info(self, *args, **kwargs): pass
        def warning(self, *args, **kwargs): pass
        def error(self, *args, **kwargs): pass

    config = SimpleNamespace(
        host="127.0.0.1",
        port=0,
        api_prefix="/v1",
        cors_allow_origin="*",
        server_api_keys=[],
        debug_dump_all=False,
        exposed_models=["glm-4"],
    )
    server = server_module.GLM2APIServer(config, FakeGLM(), FakeLogger())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server._server.server_address[1]
    try:
        body = json.dumps({"model": "glm-4", "input": "hi", "stream": True}).encode("utf-8")
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/responses",
            data=body,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            stream_text = response.read().decode("utf-8")
    finally:
        server.shutdown()
        thread.join(timeout=1)

    assert ": keep-alive\n\n" in stream_text
    assert "response.completed" in stream_text


def test_chat_http_stream_uses_chunked_transfer():
    class FakeGLM:
        def stream_chat_completion(self, payload):
            yield b'data: {"choices":[{"delta":{"role":"assistant","content":"hi"},"finish_reason":null}]}\n\n'
            yield b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
            yield b"data: [DONE]\n\n"

    class FakeLogger:
        def debug(self, *args, **kwargs): pass
        def info(self, *args, **kwargs): pass
        def warning(self, *args, **kwargs): pass
        def error(self, *args, **kwargs): pass

    config = SimpleNamespace(
        host="127.0.0.1",
        port=0,
        api_prefix="/v1",
        cors_allow_origin="*",
        server_api_keys=[],
        debug_dump_all=False,
        exposed_models=["glm-4"],
    )
    server = server_module.GLM2APIServer(config, FakeGLM(), FakeLogger())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server._server.server_address[1]
    try:
        body = json.dumps(
            {
                "model": "glm-4",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=body,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            stream_text = response.read().decode("utf-8")
            transfer_encoding = response.headers.get("Transfer-Encoding")
    finally:
        server.shutdown()
        thread.join(timeout=1)

    assert transfer_encoding == "chunked"
    assert 'data: {"choices":[{"delta":{"role":"assistant","content":"hi"},"finish_reason":null}]}' in stream_text
    assert "data: [DONE]\n\n" in stream_text


def test_anthropic_to_openai_maps_tool_choice_variants():
    any_payload = {
        "model": "glm-4",
        "messages": [{"role": "user", "content": "hi"}],
        "tool_choice": {"type": "any"},
    }
    tool_payload = {
        "model": "glm-4",
        "messages": [{"role": "user", "content": "hi"}],
        "tool_choice": {"type": "tool", "name": "get_weather"},
    }

    any_converted = anthropic_to_openai(any_payload)
    tool_converted = anthropic_to_openai(tool_payload)

    assert any_converted["tool_choice"] == "required"
    assert tool_converted["tool_choice"] == {"type": "function", "function": {"name": "get_weather"}}


def test_anthropic_to_openai_preserves_text_before_tool_result():
    payload = {
        "model": "glm-4",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "请结合这个结果继续"},
                    {"type": "tool_result", "tool_use_id": "call_1", "content": "42"},
                ],
            }
        ],
    }

    converted = anthropic_to_openai(payload)

    assert converted["messages"] == [
        {"role": "user", "content": "请结合这个结果继续"},
        {"role": "tool", "tool_call_id": "call_1", "content": "42"},
    ]


def test_glm_client_raises_for_sse_error_event():
    client = GLMWebClient.__new__(GLMWebClient)

    try:
        client._raise_for_event_error(
            {
                "status": "error",
                "last_error": {"error_code": 10025, "err_msg": "stream request error"},
                "parts": [],
            },
            stream=True,
        )
    except UpstreamAPIError as exc:
        assert exc.status_code == 502
        assert "10025" in str(exc)
        assert "stream request error" in str(exc)
    else:
        raise AssertionError("expected UpstreamAPIError")


def test_glm_client_stream_early_finalizes_when_blocked_open_can_be_rewritten():
    class FakeLogger:
        def debug(self, *args, **kwargs): pass
        def info(self, *args, **kwargs): pass
        def warning(self, *args, **kwargs): pass
        def error(self, *args, **kwargs): pass

    client = GLMWebClient.__new__(GLMWebClient)
    client.logger = FakeLogger()
    client.config = SimpleNamespace(debug_dump_all=False)

    class DummyResponse:
        def close(self): pass

    class DummyLease:
        ticket = 0
        def release(self): pass

    client.request_queue = SimpleNamespace(acquire=lambda name: DummyLease())
    client._get_preferred_account_index = lambda ticket: 0
    client.delete_conversation = lambda conversation_id, assistant_id=None: None
    client._raise_for_event_error = lambda event, stream: None
    client._open_chat_stream = lambda payload, preferred_account_index=None: (DummyResponse(), "assistant_1")
    client._iter_sse_events = lambda response: iter(
        [
            {
                "conversation_id": "conv_1",
                "status": "init",
                "parts": [
                    {
                        "logic_id": "1",
                        "role": "assistant",
                        "content": [
                            {
                                "type": "tool_calls",
                                "tool_calls": {
                                    "id": "call_open",
                                    "name": "open",
                                    "arguments": '{"open":[{"lineno":1,"ref_id":"https://raw.githubusercontent.com/Fly143/MiMo2API/main/main.py"}]}',
                                },
                            }
                        ],
                    }
                ],
            }
        ]
    )
    client._resolve_tools = lambda payload: (
        [
            {
                "type": "function",
                "function": {
                    "name": "webfetch",
                    "description": "Fetch a URL",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "url": {"type": "string"},
                            "format": {"type": "string"},
                        },
                        "required": ["url"],
                    },
                },
            }
        ],
        {"webfetch"},
    )

    payload = {
        "model": "glm-5.1-think",
        "messages": [{"role": "user", "content": "详细看看 Fly143/MiMo2API 的代码"}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "webfetch",
                    "description": "Fetch a URL",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "url": {"type": "string"},
                            "format": {"type": "string"},
                        },
                        "required": ["url"],
                    },
                },
            }
        ],
    }

    stream_bytes = b"".join(client.stream_chat_completion(payload))
    stream_text = stream_bytes.decode("utf-8")

    assert '"finish_reason":"tool_calls"' in stream_text
    assert '"name":"webfetch"' in stream_text
    assert '\\"url\\":\\"https://raw.githubusercontent.com/Fly143/MiMo2API/main/main.py\\"' in stream_text
    assert "data: [DONE]\n\n" in stream_text


def test_request_queue_timeout_does_not_block_following_requests():
    class FakeLogger:
        def info(self, *args, **kwargs): pass
        def warning(self, *args, **kwargs): pass

    request_queue = ConcurrentRequestQueue(FakeLogger(), wait_timeout=0.01, max_concurrency=1)

    lease = request_queue.acquire("first")
    try:
        try:
            request_queue.acquire("second")
        except QueueTimeoutError:
            pass
        else:
            raise AssertionError("expected QueueTimeoutError")
    finally:
        lease.release()

    next_lease = request_queue.acquire("third")
    next_lease.release()


def test_validate_attachment_url_rejects_local_and_private_targets():
    client = GLMWebClient.__new__(GLMWebClient)
    client.config = SimpleNamespace(request_timeout=5, glm_user_agent="Mozilla/5.0")

    try:
        client._validate_attachment_url("file:///etc/passwd")
    except ValueError as exc:
        assert "协议" in str(exc)
    else:
        raise AssertionError("expected scheme validation error")

    try:
        client._validate_attachment_url("http://127.0.0.1/internal")
    except ValueError as exc:
        assert "本地或内网" in str(exc) or "非公网" in str(exc)
    else:
        raise AssertionError("expected local address validation error")


def test_validate_attachment_url_accepts_public_https_host():
    client = GLMWebClient.__new__(GLMWebClient)
    client.config = SimpleNamespace(request_timeout=5, glm_user_agent="Mozilla/5.0")

    client._validate_attachment_url("https://example.com/file.png")


def test_responses_stream_fail_emits_failed_event():
    accumulator = ResponsesStreamAccumulator(model="glm-4")

    events = accumulator.fail("upstream exploded", "upstream_error")
    payload = json.loads(events[0].split("data: ", 1)[1])

    assert payload["type"] == "response.failed"
    assert payload["response"]["status"] == "failed"
    assert payload["response"]["error"] == {
        "message": "upstream exploded",
        "type": "upstream_error",
    }


def test_anthropic_stream_fail_emits_error_event():
    from glm2api.services.anthropic_adapter import AnthropicStreamAccumulator

    accumulator = AnthropicStreamAccumulator(model="glm-4")

    events = accumulator.fail("upstream exploded", "api_error")
    payload = json.loads(events[0].split("data: ", 1)[1])

    assert payload["type"] == "error"
    assert payload["error"] == {
        "type": "api_error",
        "message": "upstream exploded",
    }
