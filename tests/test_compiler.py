"""Compiler tests: determinism, prefix/suffix split, volatile detection."""
from cachekeeper.compiler import PromptCompiler, canonical_tool_json


def test_canonical_tool_json_is_order_independent():
    a = [{"name": "search", "description": "find things", "params": {"q": "query"}}]
    b = [{"params": {"q": "query"}, "description": "find things", "name": "search"}]
    # same content, different dict insertion order -> identical bytes
    assert canonical_tool_json(a) == canonical_tool_json(b)


def test_prefix_is_stable_across_different_queries():
    compiler = PromptCompiler(
        system="You are a helpful assistant.",
        tools=[{"name": "calc", "description": "do math"}],
    )
    p1 = compiler.compile(query="what is 2+2?")
    p2 = compiler.compile(query="what is the capital of France?")
    # the stable prefix must be byte-identical regardless of the query
    assert p1.prefix_text == p2.prefix_text
    assert p1.prefix_bytes == p2.prefix_bytes


def test_query_goes_into_suffix_not_prefix():
    compiler = PromptCompiler(system="sys")
    compiled = compiler.compile(query="my secret question")
    assert "my secret question" not in compiled.prefix_text
    suffix_text = " ".join(m["content"] for m in compiled.suffix_messages)
    assert "my secret question" in suffix_text


def test_volatile_field_in_system_is_warned():
    compiler = PromptCompiler(system="You are an agent. The current timestamp is 12345.")
    compiled = compiler.compile(query="hi")
    assert any("timestamp" in w for w in compiled.warnings)


def test_volatile_field_in_suffix_is_fine():
    compiler = PromptCompiler(system="You are an agent.")
    compiled = compiler.compile(query="hi", volatile={"timestamp": "12345", "request_id": "abc"})
    # no warning: volatile data is in the suffix where it belongs
    assert compiled.warnings == []
    assert "12345" not in compiled.prefix_text


def test_tools_render_deterministically_into_prefix():
    tools = [{"b": 2, "a": 1}]
    c1 = PromptCompiler(system="s", tools=tools).compile(query="x")
    c2 = PromptCompiler(system="s", tools=[{"a": 1, "b": 2}]).compile(query="y")
    assert c1.prefix_text == c2.prefix_text
