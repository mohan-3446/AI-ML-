from airemedy.llm import Gemini, Mock, _prompt_text


def test_mock_plan_is_non_mutating() -> None:
    plan = Mock().generate_plan({"file": "sample.py"})
    assert plan.unified_diff == ""
    assert [action.tool for action in plan.actions] == ["read_file", "run_tests"]


def test_prompt_text_renders_json_schema() -> None:
    text = _prompt_text({
        "title": "Syntax error",
        "description": "Invalid syntax",
        "file": "temp.py",
        "snippet": "bad line",
        "fix_hint": "Fix syntax",
        "repository_context": "source",
    })
    assert '{"summary":"string"' in text
    assert "temp.py" in text


def test_gemini_requires_key() -> None:
    try:
        Gemini("", "http://localhost", "model").generate_plan({})
    except RuntimeError as error:
        assert "GEMINI_API_KEY" in str(error)
    else:
        raise AssertionError("missing Gemini key should fail")
