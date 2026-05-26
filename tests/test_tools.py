"""Tests for built-in tools."""

from hiz_agent.tools.builtin import build_default_registry, calculator, get_current_time


def test_calculator_basic() -> None:
    """Calculator should evaluate simple expressions."""
    assert calculator("123 * 456") == "56088"


def test_calculator_rejects_unsafe_expression() -> None:
    """Calculator should reject non-arithmetic expressions."""
    try:
        calculator("__import__('os').system('echo hi')")
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_get_current_time_returns_iso_string() -> None:
    """Current time tool should return an ISO timestamp."""
    result = get_current_time()
    assert "T" in result


def test_default_registry_has_core_tools() -> None:
    """Default registry should expose planned built-in tools."""
    registry = build_default_registry()
    names = {tool.name for tool in registry.list_tools()}
    assert {"calculator", "get_current_time", "read_file", "web_fetch"}.issubset(names)
