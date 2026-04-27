from portia.core.tools.llama31 import Llama31Formatter


def test_llama31_parse_python_tag():
    f = Llama31Formatter()
    raw = '<|python_tag|>{"name": "get_time", "parameters": {"tz": "UTC"}}'
    out = f.parse(raw)
    assert len(out.tool_calls) == 1
    assert out.tool_calls[0].function.name == "get_time"


def test_llama31_parse_plain():
    f = Llama31Formatter()
    out = f.parse("just text")
    assert out.tool_calls == []
    assert out.content == "just text"
