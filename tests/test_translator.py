import json

from glm2api.services.translator import (
    BLOCKED_NATIVE_TOOL_NAMES,
    GLMEventAccumulator,
    PREFERRED_URL_ARGUMENT_KEYS,
    PREFERRED_URL_TOOL_NAMES,
    ToolGuardClient,
    convert_messages,
    resolve_tool_calls_locally,
    sanitize_tool_call_payload,
    resolve_tool_calls_with_guard,
)
from types import SimpleNamespace


def test_convert_messages_injects_xml_tool_prompt_and_history():
    converted = convert_messages(
        messages=[
            {"role": "user", "content": "查天气"},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city":"上海"}',
                        }
                    }
                ],
            },
            {
                "role": "tool",
                "name": "get_weather",
                "tool_call_id": "call_1",
                "content": "晴",
            },
        ],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "查询天气",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ],
    )

    prompt = converted[0]["content"][0]["text"]

    assert "<|DSML|tool_calls>" in prompt
    assert "<|DSML|invoke name=\"get_weather\">" in prompt
    assert "<|DSML|tool_result call_id=\"call_1\" name=\"get_weather\">" in prompt
    assert "<ml_tool_calls>" not in prompt
    assert "# TOOL USE PROTOCOL" in prompt
    assert "Use the DSML format below exactly." in prompt
    assert "The server will parse this DSML block back into standard OpenAI tool_calls." in prompt
    assert "<|DSML|parameter name=\"actual_parameter_name\"><![CDATA[value]]></|DSML|parameter>" in prompt
    assert "Each argument must be a <|DSML|parameter name=\"...\"> child of the invoke." in prompt
    assert "Parameter names are case-sensitive and must exactly match the schema." in prompt
    assert "never change it to `filepath`, `file_path`, or `FilePath`." in prompt
    assert "# BLOCKED TOOLS" not in prompt
    assert "Ignore any tool names that are not listed below" in prompt


def test_accumulator_build_response_maps_xml_to_openai_tool_calls():
    accumulator = GLMEventAccumulator(model="glm-test", allowed_tool_names={"get_weather"})
    accumulator.consume_event(
        {
            "conversation_id": "conv_1",
            "parts": [
                {
                    "logic_id": "1",
                    "content": [
                        {
                            "type": "text",
                            "text": "<|DSML|tool_calls><|DSML|invoke name=\"get_weather\">"
                            "<|DSML|parameter name=\"city\">上海</|DSML|parameter>"
                            "</|DSML|invoke></|DSML|tool_calls>",
                        }
                    ],
                }
            ],
        }
    )

    response = accumulator.build_response()
    message = response["choices"][0]["message"]

    assert response["choices"][0]["finish_reason"] == "tool_calls"
    assert message["content"] is None
    assert message["tool_calls"][0]["function"]["name"] == "get_weather"
    assert message["tool_calls"][0]["function"]["arguments"] == '{"city":"上海"}'


def test_accumulator_streaming_tool_call_emits_assistant_role_before_tool_delta():
    accumulator = GLMEventAccumulator(model="glm-test", allowed_tool_names={"write"})
    chunks, status = accumulator.consume_event(
        {
            "conversation_id": "conv_1",
            "status": "finish",
            "parts": [
                {
                    "logic_id": "1",
                    "content": [
                        {
                            "type": "text",
                            "text": "<|DSML|tool_calls><|DSML|invoke name=\"write\">"
                            "<|DSML|parameter name=\"filePath\">test.txt</|DSML|parameter>"
                            "<|DSML|parameter name=\"content\"></|DSML|parameter>"
                            "</|DSML|invoke></|DSML|tool_calls>",
                        }
                    ],
                }
            ],
        }
    )

    final_chunks = accumulator.finalize(status)

    assert chunks == []
    assert '"delta":{"role":"assistant"}' in final_chunks[0]
    assert '"tool_calls"' in final_chunks[1]
    assert '"finish_reason":"tool_calls"' in final_chunks[2]
    assert '"choices":[]' in final_chunks[3]
    assert '"usage"' in final_chunks[3]


def test_accumulator_streaming_extracts_tool_call_from_reasoning_fallback():
    accumulator = GLMEventAccumulator(model="glm-test", allowed_tool_names={"write"})
    chunks, status = accumulator.consume_event(
        {
            "conversation_id": "conv_1",
            "status": "finish",
            "parts": [
                {
                    "logic_id": "1",
                    "content": [
                        {
                            "type": "think",
                            "think": "I should call the tool.\n"
                            "<|DSML|tool_calls><|DSML|invoke name=\"write\">"
                            "<|DSML|parameter name=\"filePath\">test.txt</|DSML|parameter>"
                            "<|DSML|parameter name=\"content\"></|DSML|parameter>"
                            "</|DSML|invoke></|DSML|tool_calls>",
                        }
                    ],
                }
            ],
        }
    )

    final_chunks = accumulator.finalize(status)

    assert len(chunks) == 1
    assert '"reasoning_content":"I should call the tool.' in chunks[0]
    assert '"delta":{"role":"assistant"}' in final_chunks[0]
    assert '"tool_calls"' in final_chunks[1]
    assert '\\"filePath\\":\\"test.txt\\"' in final_chunks[1]
    assert '"finish_reason":"tool_calls"' in final_chunks[2]
    assert '"choices":[]' in final_chunks[3]


def test_accumulator_streaming_emits_reasoning_content_by_default():
    accumulator = GLMEventAccumulator(model="glm-test")
    chunks, status = accumulator.consume_event(
        {
            "conversation_id": "conv_1",
            "status": "finish",
            "parts": [
                {
                    "logic_id": "1",
                    "content": [
                        {"type": "think", "think": "internal reasoning"},
                        {"type": "text", "text": "你好"},
                    ],
                }
            ],
        }
    )

    final_chunks = accumulator.finalize(status)

    assert len(chunks) == 2
    assert '"reasoning_content":"internal reasoning"' in chunks[0]
    assert '"content":"你好"' in chunks[1]
    assert '"role":"assistant"' in chunks[1]
    assert '"finish_reason":"stop"' in final_chunks[0]
    assert '"choices":[]' in final_chunks[1]
    assert '"usage"' in final_chunks[1]


def test_accumulator_streaming_can_emit_reasoning_content_when_enabled():
    accumulator = GLMEventAccumulator(model="glm-test", emit_reasoning_content_in_stream=True)
    chunks, _ = accumulator.consume_event(
        {
            "conversation_id": "conv_1",
            "parts": [
                {
                    "logic_id": "1",
                    "content": [
                        {"type": "think", "think": "internal reasoning"},
                    ],
                }
            ],
        }
    )

    assert chunks
    assert '"reasoning_content":"internal reasoning"' in chunks[0]


def test_accumulator_build_response_extracts_tool_call_from_reasoning_fallback():
    accumulator = GLMEventAccumulator(model="glm-test", allowed_tool_names={"write"})
    accumulator.consume_event(
        {
            "conversation_id": "conv_1",
            "parts": [
                {
                    "logic_id": "1",
                    "content": [
                        {
                            "type": "think",
                            "think": "<|DSML|tool_calls><|DSML|invoke name=\"write\">"
                            "<|DSML|parameter name=\"filePath\">test.txt</|DSML|parameter>"
                            "<|DSML|parameter name=\"content\"></|DSML|parameter>"
                            "</|DSML|invoke></|DSML|tool_calls>",
                        }
                    ],
                }
            ],
        }
    )

    response = accumulator.build_response()
    message = response["choices"][0]["message"]

    assert response["choices"][0]["finish_reason"] == "tool_calls"
    assert message["content"] is None
    assert message["tool_calls"][0]["function"]["name"] == "write"
    assert message["tool_calls"][0]["function"]["arguments"] == '{"filePath":"test.txt","content":""}'


def test_sanitize_shell_command_argument_from_json_string():
    cleaned = sanitize_tool_call_payload(
        "shell",
        {
            "command": '["powershell.exe","-Command","Get-ChildItem -Force"]',
            "workdir": "E:\\Projects\\2api\\glm2api",
        },
    )

    assert cleaned == {
        "command": ["powershell.exe", "-Command", "Get-ChildItem -Force"],
        "workdir": "E:\\Projects\\2api\\glm2api",
    }


def test_sanitize_shell_command_argument_from_quoted_sequence():
    cleaned = sanitize_tool_call_payload(
        "shell",
        {
            "command": '"powershell.exe", "-Command", "Get-ChildItem -Force"',
        },
    )

    assert cleaned == {
        "command": ["powershell.exe", "-Command", "Get-ChildItem -Force"],
    }


def test_sanitize_shell_command_argument_from_plain_string():
    cleaned = sanitize_tool_call_payload(
        "shell",
        {
            "command": "Get-ChildItem",
        },
    )

    assert cleaned == {
        "command": ["powershell.exe", "-Command", "Get-ChildItem"],
    }


def test_sanitize_shell_command_argument_wraps_powershell_cmdlet_array():
    cleaned = sanitize_tool_call_payload(
        "shell",
        {
            "command": ["Get-ChildItem", "-Recurse", "-Filter", "*.txt"],
        },
    )

    assert cleaned == {
        "command": ["powershell.exe", "-Command", "Get-ChildItem -Recurse -Filter *.txt"],
    }


def test_sanitize_shell_command_argument_keeps_native_executable_array():
    cleaned = sanitize_tool_call_payload(
        "shell",
        {
            "command": ["git", "status", "--short"],
        },
    )

    assert cleaned == {
        "command": ["git", "status", "--short"],
    }


def test_accumulator_drops_tool_preamble_and_repairs_shell_command_array():
    accumulator = GLMEventAccumulator(model="glm-test", allowed_tool_names={"shell"})
    chunks, status = accumulator.consume_event(
        {
            "conversation_id": "conv_1",
            "status": "finish",
            "parts": [
                {
                    "logic_id": "1",
                    "content": [
                        {
                            "type": "text",
                            "text": "我将创建文件。\n\n"
                            '<|DSML|tool_calls><|DSML|invoke name="shell">'
                            '<|DSML|parameter name="command"><![CDATA[["powershell.exe", "-Command", "pwd"]]></|DSML|parameter>'
                            "</|DSML|invoke></|DSML|tool_calls>",
                        }
                    ],
                }
            ],
        }
    )

    final_chunks = accumulator.finalize(status)

    assert chunks == []
    assert "我将创建文件" not in "".join(final_chunks)
    assert '"tool_calls"' in final_chunks[1]
    assert '\\"command\\":[\\"powershell.exe\\",\\"-Command\\",\\"pwd\\"]' in final_chunks[1]
    assert '"finish_reason":"tool_calls"' in final_chunks[2]
    assert '"choices":[]' in final_chunks[3]


def test_accumulator_defers_visible_text_when_tools_available():
    accumulator = GLMEventAccumulator(model="glm-test", allowed_tool_names={"shell"})
    chunks, status = accumulator.consume_event(
        {
            "conversation_id": "conv_1",
            "status": "finish",
            "parts": [
                {
                    "logic_id": "1",
                    "content": [{"type": "text", "text": "你好"}],
                }
            ],
        }
    )

    final_chunks = accumulator.finalize(status)

    assert chunks == []
    assert '"content":"你好"' in final_chunks[0]
    assert '"finish_reason":"stop"' in final_chunks[1]
    assert '"choices":[]' in final_chunks[2]


def test_accumulator_reports_unavailable_dsml_tool_instead_of_empty_response():
    accumulator = GLMEventAccumulator(model="glm-test", allowed_tool_names={"shell"})
    chunks, status = accumulator.consume_event(
        {
            "conversation_id": "conv_1",
            "status": "finish",
            "parts": [
                {
                    "logic_id": "1",
                    "content": [
                        {
                            "type": "text",
                            "text": '<|DSML|tool_calls><|DSML|invoke name="search">'
                            '<|DSML|parameter name="search_query"><![CDATA[{"q":"阿房宫赋","recency":365}]></|DSML|parameter>'
                            "</|DSML|invoke></|DSML|tool_calls>",
                        }
                    ],
                }
            ],
        }
    )

    final_chunks = accumulator.finalize(status)

    assert chunks == []
    assert "未声明工具" in final_chunks[0]
    assert "`search`" in final_chunks[0]
    assert '"finish_reason":"stop"' in final_chunks[1]
    assert '"choices":[]' in final_chunks[2]


def test_accumulator_build_response_reports_unavailable_dsml_tool():
    accumulator = GLMEventAccumulator(model="glm-test", allowed_tool_names={"shell"})
    accumulator.consume_event(
        {
            "conversation_id": "conv_1",
            "parts": [
                {
                    "logic_id": "1",
                    "content": [
                        {
                            "type": "text",
                            "text": '<|DSML|tool_calls><|DSML|invoke name="search">'
                            '<|DSML|parameter name="search_query"><![CDATA[{"q":"阿房宫赋","recency":365}]]></|DSML|parameter>'
                            "</|DSML|invoke></|DSML|tool_calls>",
                        }
                    ],
                }
            ],
        }
    )

    response = accumulator.build_response()
    message = response["choices"][0]["message"]

    assert response["choices"][0]["finish_reason"] == "stop"
    assert "未声明工具" in message["content"]
    assert "`search`" in message["content"]


def test_convert_messages_respects_tool_choice_none_and_specific():
    none_converted = convert_messages(
        messages=[{"role": "user", "content": "直接回答"}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "查询天气",
                    "parameters": {"type": "object"},
                },
            }
        ],
        tool_choice="none",
    )
    none_prompt = none_converted[0]["content"][0]["text"]
    assert "# TOOL SCHEMAS" not in none_prompt

    specific_converted = convert_messages(
        messages=[{"role": "user", "content": "查天气"}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "查询天气",
                    "parameters": {"type": "object"},
                },
            }
        ],
        tool_choice={"type": "function", "function": {"name": "get_weather"}},
    )
    specific_prompt = specific_converted[0]["content"][0]["text"]
    assert "You must call exactly `get_weather` before giving a final answer." in specific_prompt


def test_convert_messages_filters_native_url_tools_and_reinforces_tool_awareness():
    converted = convert_messages(
        messages=[{"role": "user", "content": "打开 https://example.com"}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "open_url",
                    "description": "Open URL",
                    "parameters": {"type": "object"},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "mcp__CherryFetch__fetchJson",
                    "description": "Fetch JSON",
                    "parameters": {"type": "object"},
                },
            },
        ],
        blocked_tool_names=BLOCKED_NATIVE_TOOL_NAMES,
    )

    prompt = converted[0]["content"][0]["text"]

    assert "Tool: open_url" not in prompt
    assert "Server-side native tools" not in prompt
    assert "Tool: mcp__CherryFetch__fetchJson" in prompt
    assert "You do not have hidden browser, web, or URL-opening tools." in prompt
    assert "Never call native tools such as `open_url`" in prompt
    assert "Do not output hidden reasoning, chain-of-thought, or labels such as `Thinking:`." in prompt
    assert "Do not narrate tool selection, failed tool attempts, retries, fallback plans, or tool status banners." in prompt
    assert "Never output tool-call display text such as `⚙ tool_name [...]`" in prompt


def test_convert_messages_drops_blocked_tool_call_history():
    converted = convert_messages(
        messages=[
            {"role": "user", "content": "打开 https://example.com"},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_bad",
                        "function": {
                            "name": "open_url",
                            "arguments": '{"url":"https://example.com"}',
                        },
                    }
                ],
            },
        ],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "mcp__CherryFetch__fetchJson",
                    "description": "Fetch JSON",
                    "parameters": {"type": "object"},
                },
            }
        ],
    )

    prompt = converted[0]["content"][0]["text"]

    assert "name=\"open_url\"" not in prompt
    assert "Tool: mcp__CherryFetch__fetchJson" in prompt


def test_convert_messages_repairs_cherry_fetch_url_and_skips_invalid_tool_error_history():
    converted = convert_messages(
        messages=[
            {
                "role": "user",
                "content": "使用工具访问 https://opendata.baidu.com/api.php?query=1.1.1.1&co=&resource_id=6006&oe=utf8",
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_bad",
                        "function": {
                            "name": "mcp__CherryFetch__fetchJson",
                            "arguments": '{"param_name":"url"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_bad",
                "content": "{\"isError\":true,\"content\":[{\"type\":\"text\",\"text\":\"Invalid input: expected string, received undefined\"}]}",
            },
        ],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "mcp__CherryFetch__fetchJson",
                    "description": "Fetch a JSON file from a URL",
                    "parameters": {
                        "type": "object",
                        "properties": {"url": {"type": "string"}},
                        "required": ["url"],
                    },
                },
            }
        ],
    )

    prompt = converted[0]["content"][0]["text"]

    assert (
        "<|DSML|parameter name=\"url\"><![CDATA[https://opendata.baidu.com/api.php?query=1.1.1.1&co=&resource_id=6006&oe=utf8]]></|DSML|parameter>"
        in prompt
    )
    assert "expected string, received undefined" not in prompt


def test_accumulator_repairs_param_name_only_tool_call_with_fallback_url():
    accumulator = GLMEventAccumulator(
        model="glm-test",
        allowed_tool_names={"mcp__CherryFetch__fetchJson"},
        fallback_tool_url="https://opendata.baidu.com/api.php?query=1.1.1.1&co=&resource_id=6006&oe=utf8",
    )
    accumulator.consume_event(
        {
            "conversation_id": "conv_1",
            "parts": [
                {
                    "logic_id": "1",
                    "content": [
                        {
                            "type": "text",
                            "text": "<ml_tool_calls><ml_tool_call><ml_tool_name>mcp__CherryFetch__fetchJson</ml_tool_name>"
                            "<ml_parameters><param_name><![CDATA[url]]></param_name></ml_parameters>"
                            "</ml_tool_call></ml_tool_calls>",
                        }
                    ],
                }
            ],
        }
    )

    response = accumulator.build_response()
    message = response["choices"][0]["message"]

    assert response["choices"][0]["finish_reason"] == "tool_calls"
    assert message["content"] is None
    assert message["tool_calls"][0]["function"]["name"] == "mcp__CherryFetch__fetchJson"
    assert (
        message["tool_calls"][0]["function"]["arguments"]
        == '{"url":"https://opendata.baidu.com/api.php?query=1.1.1.1&co=&resource_id=6006&oe=utf8"}'
    )


def test_accumulator_ignores_unallowed_native_tool_call_blocks():
    accumulator = GLMEventAccumulator(
        model="glm-test",
        tool_definitions=[
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "查询天气",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ],
        allowed_tool_names={"get_weather"},
    )
    accumulator.consume_event(
        {
            "conversation_id": "conv_1",
            "parts": [
                {
                    "logic_id": "1",
                    "content": [
                        {
                            "type": "tool_calls",
                            "tool_calls": {
                                "id": "call_open_url",
                                "name": "open_url",
                                "arguments": '{"url":"https://example.com"}',
                            },
                        }
                    ],
                }
            ],
        }
    )

    response = accumulator.build_response()
    message = response["choices"][0]["message"]

    assert response["choices"][0]["finish_reason"] == "stop"
    assert "tool_calls" not in message


def test_accumulator_keeps_markdown_block_separators_between_parts():
    accumulator = GLMEventAccumulator(model="glm-test")

    first_chunks, _ = accumulator.consume_event(
        {
            "conversation_id": "conv_1",
            "parts": [
                {
                    "logic_id": "1",
                    "content": [
                        {"type": "text", "text": "## 查询结果：IP 地址 `1.1.1.1` 的归属地信息"},
                    ],
                }
            ],
        }
    )
    second_chunks, _ = accumulator.consume_event(
        {
            "conversation_id": "conv_1",
            "parts": [
                {
                    "logic_id": "2",
                    "content": [
                        {"type": "text", "text": "| 字段 | 值 |\n|---|---|\n| 查询 IP | `1.1.1.1` |"},
                    ],
                }
            ],
        }
    )

    assert first_chunks
    assert second_chunks[0].find("\\n\\n") != -1

    response = accumulator.build_response()
    assert response["choices"][0]["message"]["content"] == (
        "## 查询结果：IP 地址 `1.1.1.1` 的归属地信息\n\n"
        "| 字段 | 值 |\n|---|---|\n| 查询 IP | `1.1.1.1` |"
    )


def test_resolve_tool_calls_with_guard_rejects_missing_required_params_without_guard():
    tool_calls = [
        {
            "id": "call_1",
            "type": "function",
            "function": {
                "name": "get_weather",
                "arguments": "{}",
            },
        }
    ]

    resolved = resolve_tool_calls_with_guard(
        raw_text="call weather tool",
        candidate_tool_calls=tool_calls,
        allowed_tool_names={"get_weather"},
        fallback_url=None,
        tool_schema_map={
            "get_weather": {
                "description": "查询天气",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            }
        },
        config=None,
        logger=None,
    )

    assert resolved == []


def test_resolve_tool_calls_locally_rewrites_blocked_open_to_webfetch():
    tool_calls = [
        {
            "id": "call_open",
            "type": "function",
            "function": {
                "name": "open",
                "arguments": '{"open":[{"lineno":1,"ref_id":"https://raw.githubusercontent.com/Fly143/MiMo2API/main/main.py"}]}',
            },
        }
    ]

    resolved = resolve_tool_calls_locally(
        candidate_tool_calls=tool_calls,
        allowed_tool_names={"webfetch"},
        fallback_url=None,
        tool_schema_map={
            "webfetch": {
                "description": "Fetch a URL",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": {"type": "string"},
                        "format": {"type": "string"},
                    },
                    "required": ["url"],
                },
            }
        },
    )

    assert len(resolved) == 1
    assert resolved[0]["function"]["name"] == "webfetch"
    assert resolved[0]["function"]["arguments"] == '{"url":"https://raw.githubusercontent.com/Fly143/MiMo2API/main/main.py","format":"text"}'


def test_accumulator_build_response_uses_tool_guard_repair(monkeypatch):
    def fake_review(self, raw_text, candidate_tool_calls, allowed_tool_names, tool_schema_map):
        return {
            "decision": "repair",
            "tool_calls": [
                {
                    "id": "call_fixed",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city":"上海"}',
                    },
                }
            ],
            "reason": "fixed missing city",
        }

    monkeypatch.setattr("glm2api.services.translator.ToolGuardClient.review", fake_review)

    accumulator = GLMEventAccumulator(
        model="glm-test",
        config=SimpleNamespace(
            tool_guard_enabled=True,
            tool_guard_base_url="https://superapi.buzz/v1",
            tool_guard_api_key="test",
            tool_guard_model="gpt-5.4-mini",
            tool_guard_timeout=20,
        ),
        tool_definitions=[
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "查询天气",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ],
        allowed_tool_names={"get_weather"},
    )
    accumulator.consume_event(
        {
            "conversation_id": "conv_1",
            "parts": [
                {
                    "logic_id": "1",
                    "content": [
                        {
                            "type": "text",
                            "text": '<|DSML|tool_calls><|DSML|invoke name="get_weather"></|DSML|invoke></|DSML|tool_calls>',
                        }
                    ],
                }
            ],
        }
    )

    response = accumulator.build_response()
    message = response["choices"][0]["message"]

    assert response["choices"][0]["finish_reason"] == "tool_calls"
    assert message["tool_calls"][0]["function"]["name"] == "get_weather"
    assert message["tool_calls"][0]["function"]["arguments"] == '{"city":"上海"}'


def test_accumulator_rewrites_blocked_native_tool_via_guard(monkeypatch):
    def fake_review(self, raw_text, candidate_tool_calls, allowed_tool_names, tool_schema_map):
        assert candidate_tool_calls[0]["function"]["name"] == "mcp__CherryFetch__fetchJson"
        return {
            "decision": "repair",
            "tool_calls": [
                {
                    "id": "call_fixed",
                    "type": "function",
                    "function": {
                        "name": "mcp__CherryFetch__fetchJson",
                        "arguments": '{"url":"https://github.com/XxxXTeam/kimi2api/blob/main/main.py"}',
                    },
                }
            ],
            "reason": "rewrite blocked native tool to allowed fetch tool",
        }

    monkeypatch.setattr("glm2api.services.translator.ToolGuardClient.review", fake_review)

    accumulator = GLMEventAccumulator(
        model="glm-test",
        config=SimpleNamespace(
            tool_guard_enabled=True,
            tool_guard_base_url="https://superapi.buzz/v1",
            tool_guard_api_key="test",
            tool_guard_model="gpt-5.4-mini",
            tool_guard_timeout=20,
        ),
        tool_definitions=[
            {
                "type": "function",
                "function": {
                    "name": "mcp__CherryFetch__fetchJson",
                    "description": "Fetch a JSON file from a URL",
                    "parameters": {
                        "type": "object",
                        "properties": {"url": {"type": "string"}},
                        "required": ["url"],
                    },
                },
            }
        ],
        allowed_tool_names={"mcp__CherryFetch__fetchJson"},
    )
    accumulator.consume_event(
        {
            "conversation_id": "conv_1",
            "status": "finish",
            "parts": [
                {
                    "logic_id": "1",
                    "content": [
                        {
                            "type": "tool_calls",
                            "tool_calls": {
                                "id": "call_open",
                                "name": "open",
                                "arguments": '{"open":[{"lineno":1,"ref_id":"https://github.com/XxxXTeam/kimi2api/blob/main/main.py"}]}',
                            },
                        }
                    ],
                }
            ],
        }
    )

    response = accumulator.build_response()
    message = response["choices"][0]["message"]

    assert response["choices"][0]["finish_reason"] == "tool_calls"
    assert message["tool_calls"][0]["function"]["name"] == "mcp__CherryFetch__fetchJson"
    assert (
        message["tool_calls"][0]["function"]["arguments"]
        == '{"url":"https://github.com/XxxXTeam/kimi2api/blob/main/main.py"}'
    )


def test_resolve_tool_calls_with_guard_keeps_valid_local_rewrite_on_reject(monkeypatch):
    def fake_review(self, raw_text, candidate_tool_calls, allowed_tool_names, tool_schema_map):
        return {
            "decision": "reject",
            "tool_calls": [],
            "reason": "model refused despite valid local rewrite",
        }

    monkeypatch.setattr("glm2api.services.translator.ToolGuardClient.review", fake_review)

    resolved = resolve_tool_calls_with_guard(
        raw_text="让我获取源文件",
        candidate_tool_calls=[
            {
                "id": "call_open",
                "type": "function",
                "function": {
                    "name": "open",
                    "arguments": '{"open":[{"lineno":1,"ref_id":"https://raw.githubusercontent.com/Fly143/MiMo2API/main/app/config.py"}]}',
                },
            }
        ],
        allowed_tool_names={"webfetch"},
        fallback_url=None,
        tool_schema_map={
            "webfetch": {
                "description": "Fetch a URL",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": {"type": "string"},
                        "format": {"type": "string"},
                    },
                    "required": ["url"],
                },
            }
        },
        config=SimpleNamespace(
            tool_guard_enabled=True,
            tool_guard_base_url="https://superapi.buzz/v1",
            tool_guard_api_key="test",
            tool_guard_model="gpt-5.4-mini",
            tool_guard_timeout=20,
        ),
        logger=None,
    )

    assert len(resolved) == 1
    assert resolved[0]["function"]["name"] == "webfetch"
    assert resolved[0]["function"]["arguments"] == (
        '{"url":"https://raw.githubusercontent.com/Fly143/MiMo2API/main/app/config.py","format":"text"}'
    )


def test_accumulator_build_response_rewrites_blocked_native_tool_locally():
    accumulator = GLMEventAccumulator(
        model="glm-test",
        tool_definitions=[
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
        allowed_tool_names={"webfetch"},
    )
    accumulator.consume_event(
        {
            "conversation_id": "conv_1",
            "parts": [
                {
                    "logic_id": "1",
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
    )

    response = accumulator.build_response()
    message = response["choices"][0]["message"]

    assert response["choices"][0]["finish_reason"] == "tool_calls"
    assert message["tool_calls"][0]["function"]["name"] == "webfetch"
    assert message["tool_calls"][0]["function"]["arguments"] == (
        '{"url":"https://raw.githubusercontent.com/Fly143/MiMo2API/main/main.py","format":"text"}'
    )


def test_accumulator_reports_pending_client_tool_calls_for_blocked_open():
    accumulator = GLMEventAccumulator(
        model="glm-test",
        tool_definitions=[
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
        allowed_tool_names={"webfetch"},
    )
    accumulator.consume_event(
        {
            "conversation_id": "conv_1",
            "status": "init",
            "parts": [
                {
                    "logic_id": "1",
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
    )

    assert accumulator.has_pending_client_tool_calls() is True


def test_resolve_tool_calls_locally_rewrites_execute_sandbox_code_to_webfetch():
    tool_calls = [
        {
            "id": "call_exec",
            "type": "function",
            "function": {
                "name": "execute_sandbox_code",
                "arguments": '{"code":"base = \\"https://raw.githubusercontent.com/Fly143/MiMo2API/main/\\"\\nfiles = [\\"app/routes.py\\"]"}',
            },
        }
    ]

    resolved = resolve_tool_calls_locally(
        candidate_tool_calls=tool_calls,
        allowed_tool_names={"webfetch"},
        fallback_url=None,
        tool_schema_map={
            "webfetch": {
                "description": "Fetch a URL",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": {"type": "string"},
                        "format": {"type": "string"},
                    },
                    "required": ["url"],
                },
            }
        },
    )

    assert len(resolved) == 1
    assert resolved[0]["function"]["name"] == "webfetch"
    assert resolved[0]["function"]["arguments"] == (
        '{"url":"https://raw.githubusercontent.com/Fly143/MiMo2API/main/app/routes.py","format":"text"}'
    )


def test_accumulator_reports_unavailable_blocked_native_tool_instead_of_looping():
    accumulator = GLMEventAccumulator(model="glm-test", allowed_tool_names={"webfetch"})
    accumulator.consume_event(
        {
            "conversation_id": "conv_1",
            "status": "init",
            "parts": [
                {
                    "logic_id": "1",
                    "content": [
                        {
                            "type": "tool_calls",
                            "tool_calls": {
                                "id": "call_exec",
                                "name": "execute_sandbox_code",
                                "arguments": '{"code":"1"}',
                            },
                        }
                    ],
                }
            ],
        }
    )

    assert accumulator.has_pending_client_tool_calls() is True
    final_chunks = accumulator.finalize(status="tool_calls")

    assert "未声明工具" in final_chunks[0]
    assert "`execute_sandbox_code`" in final_chunks[0]
    assert '"finish_reason":"stop"' in final_chunks[1]


def test_tool_guard_request_includes_native_tool_repair_hints(monkeypatch):
    captured: dict[str, object] = {}

    class DummyResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def read(self):
            return b'{"choices":[{"message":{"content":"{\\"decision\\":\\"reject\\",\\"tool_calls\\":[],\\"reason\\":\\"test\\"}"}}]}'

    def fake_urlopen(request, timeout):
        captured["body"] = request.data.decode("utf-8")
        return DummyResponse()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    client = ToolGuardClient(
        config=SimpleNamespace(
            tool_guard_enabled=True,
            tool_guard_base_url="https://superapi.buzz/v1",
            tool_guard_api_key="test",
            tool_guard_model="gpt-5.4-mini",
            tool_guard_timeout=20,
        ),
        logger=None,
    )

    client.review(
        raw_text="fetch this file",
        candidate_tool_calls=[],
        allowed_tool_names={"webfetch"},
        tool_schema_map={"webfetch": {"description": "Fetch a URL", "parameters": {"type": "object"}}},
    )

    request_body = json.loads(captured["body"])
    payload = json.loads(request_body["messages"][1]["content"])

    assert payload["blocked_native_tool_names"] == sorted(BLOCKED_NATIVE_TOOL_NAMES)
    assert payload["preferred_url_tool_names"] == list(PREFERRED_URL_TOOL_NAMES)
    assert payload["preferred_url_argument_keys"] == list(PREFERRED_URL_ARGUMENT_KEYS)
