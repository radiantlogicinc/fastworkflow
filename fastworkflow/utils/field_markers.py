"""The DSPy field markers a model can write into a free-text output, and the one rule that removes them.

DSPy separates the fields of a model's reply with markers such as ``[[ ## completed ## ]]``. A model (a weak one in
particular) sometimes writes a marker inside a field's text; the parsed field then carries it, and where that text is
stored or shown again (the conversation summary, the plan, a sub-task, the answer) the marker travels with it. Every
reader of a free-text model output removes them with ``strip_field_markers`` (bd fix-i438.6). No request or value holds
one, so removing them never changes meaning.
"""
from __future__ import annotations

import re
from typing import Any

#: A DSPy field marker (``[[ ## completed ## ]]``, ``[[ ## next_steps ## ]]``) with the spaces or tabs before it.
FIELD_MARKER = re.compile(r"[ \t]*\[\[\s*##\s*[A-Za-z0-9_ ]*?\s*##\s*\]\]")


def strip_field_markers(text: Any) -> str:
    """*text* (``None`` reads as "") without any DSPy field marker. Lines and the rest of the text are kept as written;
    the caller trims what it needs."""
    value = "" if text is None else str(text)
    return FIELD_MARKER.sub("", value) if "[[" in value else value
