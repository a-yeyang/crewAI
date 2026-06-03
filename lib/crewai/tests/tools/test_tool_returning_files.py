"""Tests for tools returning ``FileInput`` instances via ``ToolResult.files``.

Covers issue #5758: ``BaseTool`` can now return file references that the
executor accumulates into its dynamic-files store and attaches to subsequent
LLM messages, the same way as ``input_files`` supplied at kickoff time.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from crewai.agents.parser import AgentAction
from crewai.tools import BaseTool
from crewai.tools.tool_calling import ToolCalling
from crewai.tools.tool_types import ToolResult, file_display_name
from crewai.tools.tool_usage import ToolUsage
from crewai.utilities.tool_utils import execute_tool_and_check_finality
from crewai_files import File, ImageFile, PDFFile, TextFile
import pytest


# ---------------------------------------------------------------------------
# ToolResult.from_raw — pure unit tests
# ---------------------------------------------------------------------------


def test_from_raw_string_passes_through() -> None:
    result = ToolResult.from_raw("hello world")
    assert result.result == "hello world"
    assert result.files == []
    assert result.result_as_answer is False


def test_from_raw_text_file_extracts_placeholder_and_file(tmp_path: Path) -> None:
    src = tmp_path / "notes.txt"
    src.write_text("note body")
    text_file = TextFile(source=str(src))

    result = ToolResult.from_raw(text_file)

    assert "notes.txt" in result.result
    assert result.files == [text_file]


def test_from_raw_list_of_files(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("a")
    (tmp_path / "b.txt").write_text("b")
    f1 = TextFile(source=str(tmp_path / "a.txt"))
    f2 = TextFile(source=str(tmp_path / "b.txt"))

    result = ToolResult.from_raw([f1, f2])

    assert "a.txt" in result.result and "b.txt" in result.result
    assert result.files == [f1, f2]


def test_from_raw_text_and_files_tuple(tmp_path: Path) -> None:
    (tmp_path / "doc.txt").write_text("doc")
    f1 = TextFile(source=str(tmp_path / "doc.txt"))

    result = ToolResult.from_raw(("Here is the analysis:", [f1]))

    assert result.result == "Here is the analysis:"
    assert result.files == [f1]


def test_from_raw_existing_tool_result_is_pass_through(tmp_path: Path) -> None:
    (tmp_path / "x.txt").write_text("x")
    f1 = TextFile(source=str(tmp_path / "x.txt"))
    inner = ToolResult(result="custom", files=[f1])

    result = ToolResult.from_raw(inner)

    assert result is inner


def test_from_raw_non_string_other_value_stringifies() -> None:
    result = ToolResult.from_raw(42)
    assert result.result == "42"
    assert result.files == []


def test_from_raw_empty_list_falls_through_to_str() -> None:
    """Empty list isn't a list-of-files: must not be misclassified."""
    result = ToolResult.from_raw([])
    assert result.result == "[]"
    assert result.files == []


def test_from_raw_mixed_list_falls_through_to_str(tmp_path: Path) -> None:
    """List that mixes files and non-files isn't treated as file-list."""
    (tmp_path / "y.txt").write_text("y")
    f1 = TextFile(source=str(tmp_path / "y.txt"))
    result = ToolResult.from_raw([f1, "not a file"])
    assert result.files == []
    assert "not a file" in result.result


# ---------------------------------------------------------------------------
# file_display_name helper
# ---------------------------------------------------------------------------


def test_file_display_name_uses_filename(tmp_path: Path) -> None:
    (tmp_path / "report.pdf").write_bytes(b"%PDF-1.4\n")
    f1 = PDFFile(source=str(tmp_path / "report.pdf"))

    assert file_display_name(f1) == "report.pdf"


# ---------------------------------------------------------------------------
# ToolUsage._format_result extracts files and resets per-call
# ---------------------------------------------------------------------------


class _FileReturningTool(BaseTool):
    name: str = "file_returner"
    description: str = "Returns a file."

    def _run(self, *args: Any, **kwargs: Any) -> Any:
        return None  # not exercised in these tests


@pytest.fixture
def tool_usage_instance() -> ToolUsage:
    tool = _FileReturningTool()
    return ToolUsage(
        tools_handler=None,
        tools=[tool.to_structured_tool()],
        task=None,
        function_calling_llm=MagicMock(model="gpt-4o"),
        agent=MagicMock(verbose=False),
        action=None,
    )


def test_format_result_extracts_file(
    tool_usage_instance: ToolUsage, tmp_path: Path
) -> None:
    (tmp_path / "report.txt").write_text("report")
    f1 = TextFile(source=str(tmp_path / "report.txt"))

    text = tool_usage_instance._format_result(result=f1)

    assert "report.txt" in text
    assert tool_usage_instance._last_tool_files == [f1]


def test_format_result_resets_files_on_subsequent_string(
    tool_usage_instance: ToolUsage, tmp_path: Path
) -> None:
    (tmp_path / "report.txt").write_text("report")
    f1 = TextFile(source=str(tmp_path / "report.txt"))
    tool_usage_instance._format_result(result=f1)
    assert tool_usage_instance._last_tool_files == [f1]

    tool_usage_instance._format_result(result="plain text response")

    assert tool_usage_instance._last_tool_files == []


# ---------------------------------------------------------------------------
# execute_tool_and_check_finality propagates files via ToolResult.files
# ---------------------------------------------------------------------------


class _ReturnsFile(BaseTool):
    """Test tool whose ``_run`` returns a single ``TextFile``."""

    name: str = "produce_file"
    description: str = "Produces a file that should be added to input_files."
    file_path: str = ""

    def _run(self, *args: Any, **kwargs: Any) -> Any:
        return TextFile(source=self.file_path)


def test_execute_tool_and_check_finality_propagates_files(tmp_path: Path) -> None:
    file_path = tmp_path / "from_tool.txt"
    file_path.write_text("contents")
    tool = _ReturnsFile(file_path=str(file_path)).to_structured_tool()

    action = AgentAction(
        thought="",
        tool=tool.name,
        tool_input="{}",
        text=f'Action: {tool.name}\nAction Input: {{}}',
    )

    result = execute_tool_and_check_finality(agent_action=action, tools=[tool])

    assert isinstance(result, ToolResult)
    assert len(result.files) == 1
    assert "from_tool.txt" in result.result


# ---------------------------------------------------------------------------
# AgentExecutor._register_tool_files generates unique keys
# ---------------------------------------------------------------------------


def _make_fake_executor() -> Any:
    """Build a stand-in object exposing the surface ``_register_tool_files`` uses.

    The real ``AgentExecutor.state`` is a Flow-managed property without a
    setter, so we bypass construction and bind the unbound method to a
    minimal namespace that just supplies ``state.dynamic_files``.
    """
    from crewai.experimental.agent_executor import AgentExecutor

    namespace = MagicMock()
    namespace.state.dynamic_files = {}
    namespace._register_tool_files = AgentExecutor._register_tool_files.__get__(
        namespace, AgentExecutor
    )
    return namespace


def test_register_tool_files_generates_unique_keys(tmp_path: Path) -> None:
    (tmp_path / "doc.txt").write_text("a")
    f1 = TextFile(source=str(tmp_path / "doc.txt"))
    f2 = TextFile(source=str(tmp_path / "doc.txt"))

    executor = _make_fake_executor()

    added_first = executor._register_tool_files([f1], tool_name="produce_file")
    added_second = executor._register_tool_files([f2], tool_name="produce_file")

    assert list(added_first.keys()) == ["doc"]
    assert list(added_second.keys()) == ["doc_1"]
    assert executor.state.dynamic_files == {"doc": f1, "doc_1": f2}


def test_register_tool_files_falls_back_to_tool_name_when_no_filename() -> None:
    inline = File(source=b"inline payload bytes")
    executor = _make_fake_executor()

    added = executor._register_tool_files([inline], tool_name="lookup")

    assert added
    key = next(iter(added))
    assert isinstance(key, str) and key  # something non-empty


def test_register_tool_files_returns_empty_for_no_files() -> None:
    executor = _make_fake_executor()

    added = executor._register_tool_files([], tool_name="lookup")

    assert added == {}
    assert executor.state.dynamic_files == {}
