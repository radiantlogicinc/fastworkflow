"""Small helpers that word a command's answer: a counted noun, a counted list of names, and an answer laid out as
Markdown bullets.

Public as ``fastworkflow.count``, ``fastworkflow.count_and_names_read`` and ``fastworkflow.bulleted_answer``.

This module imports nothing from the rest of fastworkflow.
"""
from __future__ import annotations

import re
from typing import Any, Iterable, Mapping, Optional

from pydantic import BaseModel


def count(number: Any, noun: str, plural: Optional[str] = None) -> str:
    """"1 login", "2 logins" ("2 people" with ``plural="people"``)."""
    return f"{number} " + (noun if number == 1 else plural or noun + "s")


def count_and_names_read(names: Any, total: Any, noun: str, same: Optional[tuple] = None,
                         plural: Optional[str] = None) -> str:
    """"N <noun>s (a, b)", "none (0 <noun>s)", with "K of N shown" when fewer were read.
    *same* is ``("<what>", items)`` of a list already stated in full: when *names* holds
    exactly those items, all N shown, it is "N <noun>s (the same <what>)"."""
    if same and len(names) == total > 1 and sorted(names) == sorted(same[1]):
        return f"{count(total, noun, plural)} (the same {same[0]})"
    if not names:
        return f"none ({count(total, noun, plural)})" if not total else (
            f"{count(total, noun, plural)}, none of them read")
    shown = f"; {len(names)} of {total} shown" if len(names) < total else ""
    return f"{count(total, noun, plural)} ({', '.join(names)}{shown})"


#: The fewest items of a comma run that ``bulleted_answer`` writes as sub-bullets.
MIN_BULLETED_ITEMS = 4
#: An item with a second value after it in brackets (``Emma [b2]``, ``Emma (b2)``).
_TAGGED_ITEM_RE = re.compile(r"(.+) (?:\[([^\[\]]+)\]|\(([^()]+)\))")


def _output_texts(value: Any, texts: set[str]) -> set[str]:
    """Every text value in *value* (a model, mapping, list or text), stripped, added to *texts*."""
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    if isinstance(value, Mapping):
        value = list(value.values())
    if isinstance(value, (list, tuple)):
        for item in value:
            _output_texts(item, texts)
    elif isinstance(value, str) and value.strip():
        texts.add(value.strip())
    return texts


def _is_output_value(piece: str, texts: set[str]) -> bool:
    """Whether *piece* is exactly one output text, or one followed by another in brackets."""
    tagged = _TAGGED_ITEM_RE.fullmatch(piece)
    return piece in texts or bool(
        tagged and tagged[1] in texts and (tagged[2] or tagged[3]) in texts)


def _first_value(candidates: Iterable[str], texts: set[str]) -> Optional[str]:
    """The first of *candidates* that is an output value (``_is_output_value``), if any."""
    return next((text for text in candidates if _is_output_value(text, texts)), None)


def _list_runs(line: str, texts: set[str]) -> tuple[list[tuple[str, list[str]]], str]:
    """*line*'s comma runs of ``MIN_BULLETED_ITEMS`` output values or more
    (``_is_output_value``), as (text before the run, items), and the text after the last
    run. The first item may follow ``(``, ``": "`` or a comma (the shortest value there);
    the last may come before ``)``, ``.``, ``;`` or a comma (the longest)."""
    pieces = line.split(", ")
    for i, piece in enumerate(pieces):
        first = _first_value([piece[m.end():] for m in re.finditer(r"\(|: ", piece)][::-1]
                             + [piece], texts)
        if first is None:
            continue
        n = i + 1                       # the first piece after the whole values
        while n < len(pieces) and _is_output_value(pieces[n], texts):
            n += 1
        items, after = [first, *pieces[i + 1:n]], (pieces[n] if n < len(pieces) else "")
        last = _first_value([after[:m.start()] for m in re.finditer(r"[).;]", after)][::-1], texts)
        items += [last] if last else []
        if len(items) >= MIN_BULLETED_ITEMS:
            head = ", ".join(pieces[:i] + [piece[:len(piece) - len(first)]])
            runs, tail = _list_runs(line[len(head) + len(", ".join(items)):], texts)
            return [(head, items), *runs], tail
    return [], line


def bulleted_answer(answer: str, outputs: Mapping[str, Any]) -> str:
    """A code-written answer in Markdown, for a person to read.

    Each line becomes a bullet when there are several. Inside a line, a comma run of
    ``MIN_BULLETED_ITEMS`` items or more becomes sub-bullets, in order, only when EVERY
    item is exactly a text value of *outputs* (or one with another in brackets after it,
    ``Emma [b2]``); the text before the run stays on the line, ending in ``:``, and text
    after it goes on below. Only the brackets, colon, commas or full stop around a run are
    dropped; any other line is left as it is.
    """
    texts = _output_texts(outputs, set())
    lines = [line for line in answer.splitlines() if line.strip()]
    pad, bullet = ("  ", "- ") if len(lines) > 1 else ("", "")
    out: list[str] = []
    for line in lines:
        runs, tail = _list_runs(line, texts)
        if not runs or not runs[0][0].strip(" ,;"):    # no run, or no text before the first
            out.append(bullet + line)
            continue
        for n, (head, items) in enumerate(runs):
            head = head.lstrip(" ),.;").rstrip(" (:,;")
            if n:
                out.append("")
            if head:
                out.append((bullet if n == 0 else pad) + head + ":")
            out.extend(f"{pad}- {item}" for item in items)
        tail = tail.lstrip(" ),.;")
        if re.search(r"\w", tail):
            out += ["", pad + tail]
    return "\n".join(out)


#: A line that is only the name a DSPy field marker left (``completed``, ``final_answer``, ``reasoning``).
_BARE_MARKER_RE = re.compile(r"^[\[\]#\s:]*(?:completed|final_answer|reasoning)[\[\]#\s:]*$",
                             re.IGNORECASE | re.MULTILINE)
#: A short line that echoes a prompt template's placeholder (``Input was: {final_answer}``).
_PLACEHOLDER_LINE_RE = re.compile(r"^[^\n{}]{0,40}\{[a-z][a-z0-9_]*\}[ \t.]*$", re.MULTILINE)


def clean_answer(text: Any) -> str:
    """*text* without what is never part of an answer, and trimmed: DSPy field markers (``[[ ## completed ## ]]``), a
    line that is only the name a marker left (``completed``) and a short line that echoes a template placeholder
    (``Input was: {final_answer}``)."""
    from fastworkflow.utils.field_markers import strip_field_markers

    cleaned = strip_field_markers(text)
    cleaned = _BARE_MARKER_RE.sub("", cleaned)
    cleaned = _PLACEHOLDER_LINE_RE.sub("", cleaned)
    lines = [line.rstrip() for line in cleaned.strip().splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
