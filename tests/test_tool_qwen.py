from portia.core.tools.qwen import QwenFormatter
from portia.schemas import ChatMessage, FunctionDef, ToolDef


def _tools():
    return [
        ToolDef(
            function=FunctionDef(
                name="get_weather",
                description="look up weather",
                parameters={"type": "object", "properties": {"city": {"type": "string"}}},
            )
        )
    ]


def test_render_injects_system_prompt_when_absent():
    f = QwenFormatter()
    msgs = f.render([ChatMessage(role="user", content="hi")], _tools())
    assert msgs[0].role == "system"
    assert "<tools>" in (msgs[0].content or "")
    assert "get_weather" in (msgs[0].content or "")


def test_render_merges_into_existing_system():
    f = QwenFormatter()
    msgs = f.render(
        [ChatMessage(role="system", content="be nice"), ChatMessage(role="user", content="hi")],
        _tools(),
    )
    assert msgs[0].role == "system"
    assert "be nice" in (msgs[0].content or "")
    assert "<tools>" in (msgs[0].content or "")


def test_parse_extracts_tool_call():
    f = QwenFormatter()
    raw = (
        'ok\n<tool_call>\n{"name": "get_weather", "arguments": {"city": "Boise"}}\n'
        "</tool_call>"
    )
    out = f.parse(raw)
    assert out.content == "ok"
    assert len(out.tool_calls) == 1
    tc = out.tool_calls[0]
    assert tc.function.name == "get_weather"
    assert '"city": "Boise"' in tc.function.arguments
    assert out.finish_reason == "tool_calls"


def test_parse_plain_text():
    f = QwenFormatter()
    out = f.parse("just a reply")
    assert out.tool_calls == []
    assert out.content == "just a reply"
    assert out.finish_reason == "stop"


def test_parse_handles_multiple_calls():
    f = QwenFormatter()
    raw = (
        '<tool_call>{"name":"a","arguments":{}}</tool_call>'
        '<tool_call>{"name":"b","arguments":{"x":1}}</tool_call>'
    )
    out = f.parse(raw)
    assert [tc.function.name for tc in out.tool_calls] == ["a", "b"]
