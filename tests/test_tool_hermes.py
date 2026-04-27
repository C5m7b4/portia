from portia.core.tools.hermes import HermesFormatter
from portia.schemas import ChatMessage, FunctionDef, ToolDef


def test_hermes_parse():
    f = HermesFormatter()
    raw = '<tool_call>{"arguments": {"q": "hi"}, "name": "search"}</tool_call>'
    out = f.parse(raw)
    assert len(out.tool_calls) == 1
    assert out.tool_calls[0].function.name == "search"


def test_hermes_render_adds_tools():
    f = HermesFormatter()
    tools = [ToolDef(function=FunctionDef(name="x", parameters={}))]
    msgs = f.render([ChatMessage(role="user", content="hi")], tools)
    assert msgs[0].role == "system"
    assert "function-calling" in (msgs[0].content or "")
