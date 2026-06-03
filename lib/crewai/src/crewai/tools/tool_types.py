from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from crewai_files import FileInput


try:
    from crewai_files import BaseFile as _BaseFile

    _HAS_CREWAI_FILES = True
except ImportError:
    _BaseFile = None  # type: ignore[assignment,misc]
    _HAS_CREWAI_FILES = False


def _is_file_input(value: Any) -> bool:
    """Return ``True`` if ``value`` is a ``crewai_files`` file-like instance."""
    if not _HAS_CREWAI_FILES or _BaseFile is None:
        return False
    return isinstance(value, _BaseFile)


def file_display_name(file: Any) -> str:
    """Best-effort human-readable name for a file, used as a placeholder
    when the tool surfaces a file but no separate text body.
    """
    source = getattr(file, "_file_source", None)
    name = getattr(source, "filename", None) if source is not None else None
    if isinstance(name, str) and name:
        return name
    return type(file).__name__


@dataclass
class ToolResult:
    """Result of tool execution.

    Attributes:
        result: Textual result of the tool, used as the LLM observation.
        result_as_answer: Whether the result should be treated as the agent's
            final answer.
        files: Files the tool wants to surface back to the agent. These are
            accumulated by the executor and attached to subsequent LLM calls
            as if they had been supplied via ``input_files``. ``Any`` is used
            for the element type to keep ``crewai_files`` as a soft dependency;
            at runtime each element is expected to be a ``crewai_files.FileInput``.
    """

    result: str
    result_as_answer: bool = False
    files: list[FileInput] = field(default_factory=list)

    @classmethod
    def from_raw(
        cls, raw: Any, *, result_as_answer: bool = False
    ) -> ToolResult:
        """Normalize an arbitrary tool return value into a ``ToolResult``.

        Tools may return:

        * ``str`` (legacy) — used verbatim as the observation, no files.
        * A ``crewai_files`` file (``TextFile``, ``PDFFile``, ``ImageFile``,
          ``AudioFile``, ``VideoFile``, ``File``) — surfaced as both a textual
          placeholder ``"<File attached: name>"`` and an attached file.
        * ``list``/``tuple`` of files — each element surfaced; placeholder text
          lists them comma-separated.
        * ``(text, files)`` 2-tuple where ``text`` is a string and ``files`` is
          an iterable of files — text is used as the observation, files attached.
        * ``ToolResult`` — returned as-is (``result_as_answer`` arg is ignored
          since the tool author already expressed intent).
        * Anything else — coerced to ``str(raw)``, no files.

        Returning files only works when the optional ``crewai_files`` extra is
        installed; otherwise file-like values fall through to ``str(raw)``.
        """
        if isinstance(raw, cls):
            return raw

        if _is_file_input(raw):
            placeholder = f"<File attached: {file_display_name(raw)}>"
            return cls(result=placeholder, result_as_answer=result_as_answer, files=[raw])

        if isinstance(raw, (list, tuple)) and raw and all(_is_file_input(f) for f in raw):
            names = ", ".join(file_display_name(f) for f in raw)
            placeholder = f"<Files attached: {names}>"
            return cls(
                result=placeholder,
                result_as_answer=result_as_answer,
                files=list(raw),
            )

        if (
            isinstance(raw, tuple)
            and len(raw) == 2
            and isinstance(raw[0], str)
            and isinstance(raw[1], (list, tuple))
            and all(_is_file_input(f) for f in raw[1])
        ):
            text, files = raw
            return cls(
                result=text,
                result_as_answer=result_as_answer,
                files=list(files),
            )

        if isinstance(raw, str):
            return cls(result=raw, result_as_answer=result_as_answer)

        return cls(result=str(raw), result_as_answer=result_as_answer)
