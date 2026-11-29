"""Planning command previews: every planning command of a workflow rendered to markdown, generated from its code.

``fastworkflow command preview <workflow_folder> [--out <dir>] [--check]`` loads the
workflow's planning commands with the planning command loader (``workflow_agent.every_planning_command`` /
``load_planning_command_map``) and writes one ``<out>/<planning command>.md`` per planning command. The default
``<out>`` is ``docs/planning_command_previews`` next to the workflow folder
(``<workflow_folder>/../docs/planning_command_previews``, see ``default_out_dir``). With
``--check`` nothing is written: the command exits non-zero when a preview in ``<out>``
differs from a fresh render, is missing, or is an extra ``.md`` file no planning command renders, and
when a phase output field's ``from_command_output`` names a command or field the workflow lacks.
Beside the previews it writes (and checks the same way) the workflow's object model,
``<out>/_object_models/<workflow>.md`` (``object_model_view``).

A preview, in the order of the planning command-file layout (``docs/planning_command_file_layout.md``):

1. the planning command's name, its description (the ``Signature`` docstring) and its kind (flat
   steps, or phases);
2. its inputs: name, type, default, the sample value the preview renders with, the
   ``classifier_confirms`` / ``classifier_decides`` and ``copied_from_command_text`` /
   ``record_named_in_command_text`` columns and the description, then the classifier meanings
   (the ``classifier_confirms`` dict);
3. its ``plain_utterances``;
4. for a phased planning command (``plan()``): when ``plan()`` returns phases at all (when some inputs
   make the call run flat), then the phases, each with its output model, when it runs and
   how it fans out (``over``, ``item``, ``max_items``, ``until``, ``bind``, ``noun``), and the
   facts each output model holds with their ``"from"`` sources. A cell that differs by
   input (the output model, a callable ``when``, the fan-out) gives each value with the
   inputs that give it ("when kind = crate: ..."); an ``optional`` phase's "runs" cell ends
   "; optional (its failure does not stop the job)", with the inputs it is optional for
   when not all;
5. its steps for the sample inputs: for a phased planning command phase by phase, for a flat planning command
   the ``steps()`` list. Each different render the inputs give is shown once (see
   ``variants``). An answer-only phase (``planning_phases.is_answer_only``, read with the
   workflow's command names as a run reads them: ``phase_command_names``) ends with who
   writes its answer (``answer_mode``), decided by the runtime's own wording rules
   (``planning_phases.answer_by_code``, ``answer_step_kind``): "Answer: written by code, word
   for word (steps 1-2 verbatim; step 3 dropped as a guard)." or "Answer: written by the
   model (step 2 needs judgement)." A phase that runs commands gets no such line: its
   answer is the agent's. Steps (a phase's, or a flat planning command's, which runs as one phase)
   on a paged command that write no paging value are followed by how many pages each
   reads (``pages_line``), by the runtime's own rule (``planning_phases.step_paging``, which
   ``CodeSteps`` pages by): "Pages: step 2 reads up to 20 pages, then the agent reads on;
   steps 4 and 5 read page 1 only." A step whose note asks for the full list
   (``FULL_LIST_PHRASES``) reads every page code reads, up to ``planning_phases.CODE_MAX_PAGES``,
   then the agent reads on; any other note, or none, page 1 only.
   A run's own additions (the planner's ``steps_after``, extra
   command steps) are not part of the preview, so they may change the mode at run time.

Sample inputs come from the ``Input`` model (``sample_value``): a str takes its default,
else its first ``examples`` value, else a placeholder ``<name>``; a bool is false; an int
its default (else its first example, else 1), raised or lowered into its ``ge``/``le``
bounds; an enum its default, else its first value. The inputs that may change the plan are
the bools, the enums, the optional strs whose default is empty (given as the sample, or
left empty) and the ints (the sample, and the first of its examples, 0 and 3 that differs
and is in bounds). Every combination of them is rendered (past ``MAX_GRID``, the sample
inputs and each one or two changes of them, as for the planning command template:
``planning_commands.input_grid``); an input whose values never change the rendered steps is
left at its sample value.
The combinations of the rest are grouped by the render they give, and each render is
titled by the fewest inputs that tell its combinations from the others
(``describe_inputs``: "when compare = true", "unless kind = kit"). The "runs" cell is
written the same way, so it names the input that decides a phase, not every combination.
Past ``MAX_VARIANTS`` renders, only those a pairwise cover of the inputs reaches, and one
of each other phase layout, are rendered; the phases table still reads them all. A
combination the planning command's ``Input`` validators refuse or change is listed,
not rendered (no planning command call ever reaches ``steps()`` with it).

In a phased planning command, a phase's ``steps_fn`` is called with placeholder outputs of the
earlier phases (``placeholder_output``): each fact reads as where it comes from, so a
step built from the first uid ``find`` found reads ``<find.item_uids[0]>``. A list fact
holds one placeholder item; an int fact is 1 and a float ``PLACEHOLDER_NUMBER`` (999999) in
arithmetic, and each prints as its placeholder (a number the code converts with ``int()``
or ``float()`` reads 999999); a bool is false. A str placeholder is never cut by
``split``/``partition``, so ``label.split("_")[0]`` keeps the whole placeholder. Facts
that are one value at run time get one placeholder (``_linked_values``): a uid fact
(source field ``*_uid``) is the first entry of an earlier list of those uids
(``*_uids``), so code that looks it up there finds it. A fan-out phase is rendered per
item: over a list of items, each item; over an earlier phase's list, its first and its
second entry (that list's model holds two placeholder items), and the item's output takes
the item as its uid and the list's parallel entries (its label). The phase's output
reaches later phases as a list of one placeholder per item rendered (``<items[0].uid>``).
Code that branches on facts is therefore rendered along one path, so a phase whose
``steps_fn`` reads earlier outputs is marked (``PLACEHOLDER_NOTE``). When ``steps_fn``
fails on the placeholders, the phase is rendered with no earlier outputs (as
``concatenated_steps`` does) and the preview says so. For inputs ``plan()`` returns no
phases for (``None`` or ``[]``), the flat ``steps()`` are rendered and the preview says the
call runs flat.

A callable ``when`` or ``until`` is shown by its source (``condition_text``): a lambda's
own text, read from the planning command file with ``inspect``, on one line, with the closure
variables, ``input.<field>`` reads and parameter defaults it uses written as their values
when short and plain; else the function's name.

The output is byte-stable: no time, no absolute path, inputs and phases in declaration
order, combinations in a fixed order.
"""
from __future__ import annotations

import ast
import dataclasses
import inspect
import itertools
import json
import os
import re
import types
import typing
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Mapping, Optional, Union, get_args, get_origin

from pydantic import BaseModel

from fastworkflow.core import object_model_view
from fastworkflow.core.command_context_model import CommandContextModelValidationError
from fastworkflow.planning import planning_commands
from fastworkflow.planning.planning_commands import MAX_GRID, input_grid  # noqa: F401 - MAX_GRID bounds input_grid
from fastworkflow.planning.planning_phases import (output_members, over_path_problem, over_path_reads_property,
                                          placeholder_member)
from fastworkflow.utils import python_utils

#: The first line of every preview; ``write_previews`` only removes ``.md`` files that carry it.
MARKER = "<!-- Generated by `fastworkflow command preview` from {source}. Do not edit: regenerate. -->"
#: Every different render of the plan-changing inputs is shown up to this many; past it,
#: those a pairwise cover of the inputs reaches and one of each other phase layout.
MAX_VARIANTS = 16


class PreviewError(ValueError):
    """A workflow whose planning commands cannot be previewed (no ``_commands`` folder, a planning command not loaded)."""


# ---------------------------------------------------------------- placeholders

#: The value a float fact of an earlier phase has in arithmetic: obviously not a real
#: value, so a number the code converts (``int(score)``, ``float(level)``, which drop the
#: placeholder text) reads 999999 and is told apart from a real one (``PLACEHOLDER_NOTE``).
PLACEHOLDER_NUMBER = 999999.0


class _PlaceholderStr(str):
    """A str fact of an earlier phase (or a sample input): its placeholder text, split as one
    word. ``split``, ``rsplit``, ``partition`` and ``rpartition`` never cut it, so a planning command
    that takes the part of a name before ``"_"`` keeps the whole placeholder."""

    def split(self, sep=None, maxsplit=-1):
        return [self]

    def rsplit(self, sep=None, maxsplit=-1):
        return [self]

    def partition(self, sep):
        return (self, "", "")

    def rpartition(self, sep):
        return ("", "", self)


class _PlaceholderInt(int):
    """An int fact of an earlier phase: 1 in arithmetic (a list fact holds one item, or the
    few a fan-out shows), its placeholder when printed."""

    def __new__(cls, text: str):
        obj = super().__new__(cls, 1)
        obj._text = text
        return obj

    def __str__(self) -> str:
        return self._text

    __repr__ = __str__

    def __format__(self, spec: str) -> str:
        return self._text


class _PlaceholderFloat(float):
    """A float fact of an earlier phase: ``PLACEHOLDER_NUMBER`` in arithmetic, its
    placeholder when printed."""

    def __new__(cls, text: str):
        obj = super().__new__(cls, PLACEHOLDER_NUMBER)
        obj._text = text
        return obj

    def __str__(self) -> str:
        return self._text

    __repr__ = __str__

    def __format__(self, spec: str) -> str:
        return self._text


def _is_list_type(annotation: Any) -> bool:
    origin = get_origin(annotation)
    if origin in (Union, types.UnionType):
        inner = [a for a in get_args(annotation) if a is not type(None)]
        return bool(inner) and _is_list_type(inner[0])
    if origin is typing.Annotated:
        return _is_list_type(get_args(annotation)[0])
    return origin in (list, tuple, set, frozenset) or (
        inspect.isclass(origin) and origin.__module__ == "collections.abc"
        and origin.__name__ in ("Sequence", "Iterable", "Collection"))


def _placeholder(annotation: Any, path: str, width: int = 1) -> Any:
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin in (Union, types.UnionType):
        inner = [a for a in args if a is not type(None)]
        return _placeholder(inner[0], path, width) if inner else None
    if origin is typing.Annotated:
        return _placeholder(args[0], path, width)
    if origin is Literal:
        return args[0] if args else None
    if _is_list_type(annotation):
        items = [_placeholder(args[0] if args else str, f"{path}[{i}]", width) for i in range(width)]
        return tuple(items) if origin is tuple else items
    if origin is dict:
        return {}
    if annotation is bool:
        return False
    if annotation is int:
        return _PlaceholderInt(f"<{path}>")
    if annotation is float:
        return _PlaceholderFloat(f"<{path}>")
    if inspect.isclass(annotation) and issubclass(annotation, BaseModel):
        # the width reaches a nested model's lists too: a property over one (``unit.identity_uids``
        # reads ``unit.list_identities.identity_uids``) must give a fan-out its later items
        return placeholder_output(annotation, path, width)
    return _PlaceholderStr(f"<{path}>")


def placeholder_output(model: type[BaseModel], prefix: str, width: int = 1,
                       values: Optional[dict] = None) -> BaseModel:
    """*model* with every field a placeholder naming it: ``<prefix.field>``.

    A list field holds *width* placeholder items (``<prefix.field[0]>``, ...). *values*
    gives some fields a value instead (a fact that is the same as an earlier one, see
    ``_linked_values``). Built with ``model_construct`` (no validation), so the model's own
    methods work on it.
    """
    values = values or {}
    return model.model_construct(**{
        name: values[name] if name in values else _placeholder(info.annotation, f"{prefix}.{name}", width)
        for name, info in model.model_fields.items()})


def _sources(model: type[BaseModel]) -> dict[str, str]:
    """``{fact: source field}`` of *model*'s facts (``"from": "<command>.<field>"``)."""
    from fastworkflow.observation_offloading.facts import fact_sources

    return {s.field: s.source_field for s in fact_sources(model)}


def _is_uid(source_field: str) -> bool:
    return source_field == "uid" or source_field.endswith("_uid")


def _linked_values(model: type[BaseModel], earlier: list[tuple[str, Any]], phase=None,
                   item: Any = None, index: int = 0) -> dict:
    """The facts of *model* that are the same value as an earlier phase's, so placeholder
    facts stay consistent: a uid matched against an earlier list is found in it.

    - A fan-out item's output (*phase* fans out over ``<source>.<list>``, this is item
      *index*, *item*): a fact named like the item, or one whose source field is the
      singular of the iterated list's (``identity_uid`` for ``identity_uids``), is the item;
      any other str fact whose source field is the singular of a list of the same source
      model (``label`` for ``labels``) is that list's entry *index*.
    - Any other uid fact (source field ``uid`` or ``*_uid``) is the first entry of the
      latest earlier list fact whose source field is its plural (``group_uid`` and
      ``group_uids``).
    """
    sources = _sources(model)
    out: dict[str, Any] = {}
    iterated = None
    if phase is not None and getattr(phase, "over_reference", None) and isinstance(item, str):
        name, list_field = phase.over_reference
        source = dict(earlier).get(name)
        source = source[0] if isinstance(source, list) and source else source
        if isinstance(source, BaseModel):
            iterated = (source, list_field)
    for field_name, info in model.model_fields.items():
        if _is_list_type(info.annotation):
            continue
        source_field = sources.get(field_name, "")
        if phase is not None and isinstance(item, str) and field_name == phase.item:
            out[field_name] = item
            continue
        if iterated is not None:
            source, list_field = iterated
            listed = _sources(type(source))
            if source_field and listed.get(list_field) == source_field + "s":
                out[field_name] = item
                continue
            sibling = next((f for f, s in listed.items() if source_field and s == source_field + "s"
                            and isinstance(getattr(source, f, None), list)
                            and len(getattr(source, f)) > index), None)
            if sibling is not None:
                out[field_name] = getattr(source, sibling)[index]
                continue
        if not _is_uid(source_field):
            continue
        # the entry of this item for a fan-out's item, else the first
        at = index if phase is not None and phase.fans_out else 0
        for _, value in reversed(earlier):
            found = None
            for one in (value if isinstance(value, list) else [value]):
                if not isinstance(one, BaseModel):
                    continue
                hit = next((f for f, s in _sources(type(one)).items() if s == source_field + "s"
                            and isinstance(getattr(one, f, None), list)), None)
                if hit is not None:
                    listed = getattr(one, hit)
                    found = listed[at] if len(listed) > at else _MISSING
                    break
            if found is _MISSING:
                break
            if found is not None:
                out[field_name] = found
                break
    return out


# ---------------------------------------------------------------- markdown helpers

def _code(text: str) -> str:
    """*text* as one markdown code span."""
    text = " ".join(str(text).split())
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * (longest + 1)
    pad = " " if text.startswith("`") or text.endswith("`") else ""
    return f"{fence}{pad}{text}{pad}{fence}"


def _text(text: Any, cell: bool = False) -> str:
    """*text* as markdown prose, on one line: ``<`` escaped, and ``|`` in a table cell."""
    out = " ".join(str(text).split()).replace("<", "\\<")
    return out.replace("|", "\\|") if cell else out


def _type_text(annotation: Any) -> str:
    # a class by its plain name, as a typed field's type is written (no module: a namespace never shows)
    return python_utils.type_text(annotation)


def _describe(value: Any) -> str:
    if inspect.isclass(value):
        return value.__name__
    if callable(value):
        return getattr(value, "__qualname__", type(value).__name__)
    return repr(value)


def _lambda_node(fn: Any, hint: str = "") -> Optional[tuple[str, ast.Lambda]]:
    """``(file text, node)`` of lambda *fn* in its file, or None when it cannot be told apart.

    Lambdas on *fn*'s first line with *fn*'s parameter names are the candidates; with
    several, those given as the keyword *hint* (``when=``, ``until=``) are preferred.
    """
    code = getattr(fn, "__code__", None)
    if code is None:
        return None
    lines, _ = inspect.findsource(fn)
    text = "".join(lines)
    tree = ast.parse(text)
    params = list(code.co_varnames[:code.co_argcount + code.co_kwonlyargcount])
    keyed = {id(node.value) for node in ast.walk(tree)
             if isinstance(node, ast.keyword) and node.arg == hint}
    found = [node for node in ast.walk(tree)
             if isinstance(node, ast.Lambda) and node.lineno == code.co_firstlineno
             and [a.arg for a in node.args.args + node.args.kwonlyargs] == params]
    if len(found) > 1 and hint:
        found = [node for node in found if id(node) in keyed] or found
    texts = {ast.get_source_segment(text, node) for node in found}
    texts.discard(None)
    return (text, found[0]) if len(texts) == 1 else None


#: The longest value ``condition_text`` writes in place of a name.
_MAX_VALUE_TEXT = 60


def _simple(value: Any) -> bool:
    """A value short and plain enough to write into a condition's source."""
    if value is None or isinstance(value, (bool, int, float)):
        return True
    if isinstance(value, str):
        return len(value) <= _MAX_VALUE_TEXT
    if isinstance(value, (tuple, list, frozenset, set)):
        return len(value) <= 6 and all(_simple(v) and not isinstance(v, (tuple, list, set, frozenset))
                                       for v in value)
    return False


def _value_text(value: Any) -> str:
    if isinstance(value, str):
        return repr(str(value))
    if isinstance(value, (set, frozenset)):
        return repr(sorted(value, key=repr))
    if isinstance(value, tuple):
        return repr(tuple(_plain(v) for v in value))
    if isinstance(value, list):
        return repr([_plain(v) for v in value])
    return repr(value)


def _plain(value: Any) -> Any:
    return str(value) if isinstance(value, str) else value


_MISSING = object()


def _free_value(fn: Any, name: str) -> Any:
    """The value the free name *name* of *fn* has: a closure cell, else a global."""
    code = fn.__code__
    if name in code.co_freevars and fn.__closure__:
        try:
            return fn.__closure__[code.co_freevars.index(name)].cell_contents
        except ValueError:   # an empty cell
            return _MISSING
    return getattr(fn, "__globals__", {}).get(name, _MISSING)


def _byte_offsets(text: str) -> list[int]:
    """The UTF-8 byte offset of each line's start in *text* (ast columns are in bytes)."""
    out, at = [], 0
    for line in text.splitlines(keepends=True):
        out.append(at)
        at += len(line.encode("utf-8"))
    return out


def _bound_source(fn: Any, text: str, node: ast.Lambda) -> str:
    """The lambda's source with its free names (and the defaults of its parameters)
    written as the values they are bound to, where the value is short and plain: a
    closure ``name`` reads ``'Ann'``, ``input.kind`` reads ``'kit'``."""
    starts = _byte_offsets(text)
    data = text.encode("utf-8")

    def offset(line: int, col: int) -> int:
        return starts[line - 1] + col

    begin, end = offset(node.lineno, node.col_offset), offset(node.end_lineno, node.end_col_offset)
    params = {a.arg for a in node.args.args + node.args.kwonlyargs + node.args.posonlyargs}
    if node.args.vararg:
        params.add(node.args.vararg.arg)
    if node.args.kwarg:
        params.add(node.args.kwarg.arg)
    local = set(params)
    for inner in ast.walk(node.body):
        if isinstance(inner, ast.comprehension):
            local |= {n.id for n in ast.walk(inner.target) if isinstance(n, ast.Name)}
        elif isinstance(inner, ast.Lambda):
            local |= {a.arg for a in inner.args.args + inner.args.kwonlyargs}
        elif isinstance(inner, ast.NamedExpr):
            local.add(inner.target.id)
    edits: list[tuple[int, int, str]] = []

    def chain(expr: ast.AST) -> Optional[tuple[str, list[str]]]:
        attrs: list[str] = []
        while isinstance(expr, ast.Attribute):
            attrs.insert(0, expr.attr)
            expr = expr.value
        return (expr.id, attrs) if isinstance(expr, ast.Name) else None

    def visit(expr: ast.AST) -> None:
        if isinstance(expr, (ast.Attribute, ast.Name)) and isinstance(getattr(expr, "ctx", None), ast.Load):
            found = chain(expr)
            if found is not None and found[0] not in local:
                value = _free_value(fn, found[0])
                for attr in found[1]:
                    if value is _MISSING:
                        break
                    value = getattr(value, attr, _MISSING)
                if value is not _MISSING and not callable(value) and _simple(value):
                    edits.append((offset(expr.lineno, expr.col_offset),
                                  offset(expr.end_lineno, expr.end_col_offset), _value_text(value)))
                    return
        for child in ast.iter_child_nodes(expr):
            visit(child)

    visit(node.body)
    positional = node.args.posonlyargs + node.args.args
    defaults = list(zip(positional[len(positional) - len(node.args.defaults):], node.args.defaults,
                        fn.__defaults__ or ()))
    kw_values = fn.__kwdefaults__ or {}
    defaults += [(a, d, kw_values.get(a.arg)) for a, d in zip(node.args.kwonlyargs, node.args.kw_defaults)
                 if d is not None]
    for _, expr, value in defaults:
        if not isinstance(expr, ast.Constant) and _simple(value):
            edits.append((offset(expr.lineno, expr.col_offset),
                          offset(expr.end_lineno, expr.end_col_offset), _value_text(value)))
    out = data[begin:end]
    for start, stop, new in sorted(edits, reverse=True):
        out = out[:start - begin] + new.encode("utf-8") + out[stop - begin:]
    return out.decode("utf-8")


def _one_line(source: str) -> str:
    """*source* on one line: each line's spaces collapsed, lines joined by one space, but
    none after an opening bracket or before a closing one."""
    out = ""
    for line in source.splitlines():
        part = " ".join(line.split())
        if not part:
            continue
        if out and not out.endswith(("(", "[", "{")) and not part.startswith((")", "]", "}")):
            out += " "
        out += part
    return out


def condition_text(fn: Any, hint: str = "") -> str:
    """A phase condition (a callable ``when`` or ``until``) as the preview shows it.

    A lambda: its source (``lambda find: bool(find.item_uids)``), on one line, read from
    the planning command file, with each free name it reads (a closure variable, ``input.<field>``, a
    global) and each parameter default written as the value it is bound to when that value
    is short and plain (``find.pick('Ann')`` for ``find.pick(name)``); a function: its
    name. A lambda whose source cannot be read (or told apart from another on its line)
    falls back to its name, ``<lambda>``.
    """
    only_when = getattr(fn, "only_when", None)
    if callable(only_when):   # a PlanGenerator phase: the tests its template call made
        return " and ".join(only_when())
    name = getattr(fn, "__name__", None) or type(fn).__name__
    if name == "<lambda>":
        try:
            found = _lambda_node(fn, hint)
            source = _bound_source(fn, *found) if found else None
        except (OSError, TypeError, SyntaxError, ValueError, IndexError):
            source = None
        if source:
            return _one_line(source)
    return name


# ---------------------------------------------------------------- inputs

@dataclass(frozen=True)
class _Axis:
    """One input that may change the plan, and the values it is rendered with (sample first)."""

    name: str
    values: tuple
    labels: tuple[str, ...]


def _field_info(command, name: str):
    model = getattr(command, "input_model", None)
    return model.model_fields.get(name) if model is not None else None


def _examples(command, name: str) -> list:
    info = _field_info(command, name)
    return list(getattr(info, "examples", None) or []) if info is not None else []


def _int_bounds(command, name: str) -> tuple[Optional[int], Optional[int]]:
    """The smallest and largest value the int field allows (``ge``/``gt``/``le``/``lt``)."""
    low = high = None
    info = _field_info(command, name)
    for item in getattr(info, "metadata", None) or []:
        for attr, shift, is_low in (("ge", 0, True), ("gt", 1, True), ("le", 0, False), ("lt", -1, False)):
            bound = getattr(item, attr, None)
            if isinstance(bound, (int, float)) and not isinstance(bound, bool):
                value = int(bound) + shift
                if is_low:
                    low = value if low is None else max(low, value)
                else:
                    high = value if high is None else min(high, value)
    return low, high


def _allowed(value: int, bounds: tuple[Optional[int], Optional[int]]) -> bool:
    low, high = bounds
    return (low is None or value >= low) and (high is None or value <= high)


def sample_value(command, p) -> Any:
    """The value parameter *p* of planning command *command* is previewed with (see the module doc).

    A type with no small fixed set of values (design 11.5) gets one sample value, in this order: its
    first ``examples`` value (a float that reads as a number; a list[str] as a list, or one text as a
    one-element list); else the default of an optional parameter that has a non-empty one (as a str
    and an int take); else the type's placeholder: 1.0 for a float (its ``ge``/``le`` bounds are not
    read), ``["<name>"]`` for a list[str].
    """
    examples = _examples(command, p.name)
    if p.type == "str":
        if not p.required and p.default:
            return p.default
        return str(examples[0]) if examples else _PlaceholderStr(f"<{p.name}>")
    if p.type == "bool":
        return False
    if p.type == "int":
        bounds = _int_bounds(command, p.name)
        if not p.required and p.default is not None:
            value = p.default
        else:
            value = int(examples[0]) if examples else 1
        if not _allowed(value, bounds):
            low, high = bounds
            value = low if low is not None and value < low else high
        return value
    if p.type == "float":
        try:
            return float(examples[0])
        except (IndexError, TypeError, ValueError):
            pass
        return p.default if not p.required and p.default is not None else 1.0
    if p.type == "list[str]":
        if examples:
            first = examples[0]
            return [str(item) for item in first] if isinstance(first, (list, tuple)) else [str(first)]
        return list(p.default) if not p.required and p.default else [f"<{p.name}>"]
    if p.default is not None:
        return p.default
    return str(examples[0]) if examples and examples[0] in p.values else p.values[0]


#: An int input is tried with its sample and the first of these it allows that differs:
#: its examples, then 0, then 3 (a typical small number).
_INT_TRIES = (0, 3)


def _axes(command) -> list[_Axis]:
    out = []
    for p in command.params:
        sample = sample_value(command, p)
        if p.type == "bool":
            out.append(_Axis(p.name, (False, True), ("false", "true")))
        elif p.type == "enum":
            values = (sample,) + tuple(v for v in p.values if v != sample)
            out.append(_Axis(p.name, values, values))
        elif p.type == "str" and not p.required and p.default == "":
            given = sample or _PlaceholderStr(f"<{p.name}>")
            out.append(_Axis(p.name, (given, ""), ("given", "empty")))
        elif p.type == "int" and sample is not None:
            bounds = _int_bounds(command, p.name)
            tries = [int(e) for e in _examples(command, p.name)
                     if isinstance(e, (int, float, str)) and str(e).lstrip("-").isdigit()]
            other = next((v for v in [*tries, *_INT_TRIES] if v != sample and _allowed(v, bounds)), None)
            if other is not None:
                out.append(_Axis(p.name, (sample, other), (str(sample), str(other))))
    return out


def _sample_args(command) -> dict:
    return {p.name: sample_value(command, p) for p in command.params}


# ---------------------------------------------------------------- one render

@dataclass
class _PhaseRender:
    name: str
    reads: list[str]
    output: Optional[type]
    steps: list[str]
    settings: list[str] = field(default_factory=list)
    note: str = ""
    #: A callable ``when``, as ``condition_text`` shows it ("" for a bool ``when``).
    condition: str = ""
    #: How the phase fans out, for the phases table ("" when it does not).
    fan_out: str = ""
    #: Its failure does not stop the job (``Phase(optional=True)``).
    optional: bool = False
    #: Its steps were rendered with placeholder facts of earlier phases.
    placeholders: bool = False
    #: A fan-out phase: ``(heading, steps)`` per item rendered (None: not a fan-out).
    items: Optional[list[tuple[str, list[str]]]] = None

    def key(self) -> tuple:
        from fastworkflow.planning.typed_phase_facts import union_members

        if self.output is None:
            out_key = ""
        elif union_members(self.output) is not None:
            out_key = repr(self.output)
        elif inspect.isclass(self.output):
            out_key = self.output.__name__
        else:
            out_key = str(self.output)
        return (self.name, tuple(self.reads), out_key,
                tuple(self.steps), tuple(self.settings), self.note, self.condition, self.fan_out,
                self.optional, self.placeholders,
                None if self.items is None else tuple((h, tuple(s)) for h, s in self.items))


@dataclass
class _Render:
    """The steps of one combination of inputs: flat steps, or phases (with those left out)."""

    steps: list[str] = field(default_factory=list)
    phases: list[_PhaseRender] = field(default_factory=list)
    left_out: list[str] = field(default_factory=list)
    error: str = ""
    #: ``plan()`` returned no phases for these inputs: the call runs flat, from ``steps()``.
    flat: bool = False
    #: The answer ``__result__`` writes, as its text with placeholder facts (``result_answer``);
    #: None when the planning command has no ``__result__`` or the call runs flat.
    answer: Optional[str] = None
    #: Rendered with the Input validator skipped: why (``VALIDATOR_SKIPPED``); empty when it ran.
    validator_note: str = ""

    def key(self) -> tuple:
        return (tuple(self.steps), self.error, tuple(self.left_out), self.flat,
                tuple(p.key() for p in self.phases), self.answer, self.validator_note)


_PHASE_FIELDS = ("name", "steps_fn", "output", "when", "optional")
#: Phase settings that hold a condition, shown by its source.
_CONDITION_FIELDS = ("until",)


def _setting_text(name: str, value: Any) -> str:
    if name in _CONDITION_FIELDS and callable(value):
        return condition_text(value, name)
    if isinstance(value, tuple):
        return repr([_plain(v) for v in value])
    return _describe(_plain(value))


def _settings(phase) -> list[str]:
    """The phase's other settings (fields a later ``Phase`` may add), when not their default.

    A callable ``when`` is listed too, by its source (``condition_text``).
    """
    out = []
    if not dataclasses.is_dataclass(phase):
        return out
    cond = condition_text(phase.when, "when") if callable(getattr(phase, "when", None)) else ""
    if cond:
        out.append(f"when={cond}")
    for f in dataclasses.fields(phase):
        if f.name in _PHASE_FIELDS:
            continue
        value = getattr(phase, f.name)
        default = f.default if f.default is not dataclasses.MISSING else (
            f.default_factory() if f.default_factory is not dataclasses.MISSING else dataclasses.MISSING)
        if value != default:
            out.append(f"{f.name}={_setting_text(f.name, value)}")
    return out


def _fan_out_text(phase) -> str:
    """How *phase* fans out, for the phases table: "" when it does not."""
    over = getattr(phase, "over", None)
    if over is None:
        return ""
    source = over if isinstance(over, str) else repr([_plain(v) for v in over])
    parts = [f"per item of {_code(source)} as {_code(getattr(phase, 'item', 'item'))}"]
    if getattr(phase, "noun", None):
        parts[0] += f" ({phase.noun})"
    if getattr(phase, "max_items", None):
        parts.append(f"at most {phase.max_items}")
    if getattr(phase, "until", None) is not None:
        parts.append(f"until {_code(condition_text(phase.until, 'until'))}")
    if getattr(phase, "bind", True) is False:
        parts.append("not bound to a record")
    return "; ".join(parts)


#: How many items of a fan-out over an earlier phase's list the preview renders: the first,
#: and one later item (its steps may differ, e.g. by going back up first).
FAN_OUT_SHOWN = 2


def _fan_out_items(phase, outputs: dict) -> tuple[list[Any], list[str]]:
    """The items a fan-out phase is rendered for, and the heading of each."""
    from fastworkflow.planning.planning_phases import fan_out_items

    items, total = fan_out_items(phase, outputs)
    shown = f"`{phase.item}` = "
    if phase.over_reference is None:
        return items, [f"For item {i} of {len(items)}, {shown}{_code(v)}:" for i, v in enumerate(items, 1)]
    items = items[:FAN_OUT_SHOWN]
    heads = [f"For the first item, {shown}{_code(items[0])}:"] if items else []
    heads += [f"For each later item (shown for the second), {shown}{_code(v)}:" for v in items[1:]]
    return items, heads


def _model_to_command(command) -> Mapping[type, str]:
    """``{Signature.Output | Signature.Input: qualified command name}`` of the workflow *command* is in."""
    from fastworkflow.planning import planning_commands

    folder = _workflow_root_from_path(command.path) if getattr(command, "path", None) else ""
    if not folder:
        return {}
    try:
        return planning_commands.resolve_field_sources(folder).model_to_command
    except Exception:  # noqa: BLE001 - the names are shown as the classes are named
        return {}


def _members_note(phase, annotations: Mapping[str, Any], model_to_command: Mapping[type, str]) -> str:
    """A note that a fan-out's field is a field of some union members only, naming which have it."""
    if not phase.over_reference:
        return ""
    source, field_name = phase.over_reference
    members = output_members(annotations.get(source))
    if len(members) < 2:
        return ""
    path = field_name.split(".")
    have = [_phase_output_label(m, model_to_command) for m in members if over_path_problem(m, path) is None]
    where = (f"a field of {' | '.join(have)} only" if have else "a field of none of the members")
    return f" `{field_name}` is {where}."


def _ran_member(phase, lines: list[str], model_to_command: Mapping[type, str]) -> Any:
    """The member of a union output whose command *lines* (the phase's steps) run, or None:
    a step's first word is a command's name (``find_member query=...``)."""
    members = output_members(phase.output)
    if len(members) < 2:
        return None
    by_name = {model_to_command[m].rsplit("/", 1)[-1]: m for m in members if m in model_to_command}
    for line in lines:
        head = line.split(" ", 1)[0]
        if head in by_name:
            return by_name[head]
    return None


def _over_is_computed(phase, outputs: Mapping[str, Any]) -> bool:
    """Whether a fan-out's ``over=`` path reads a property of an earlier phase's output: its items are
    computed, so they are shown on the placeholder facts or decided at run time."""
    if not phase.over_reference:
        return False
    source, path = phase.over_reference
    found = outputs.get(source)
    models = found if isinstance(found, list) else [found]
    return any(over_path_reads_property(type(m), path.split(".")) for m in models if m is not None)


def _render_phases(command, args: dict) -> _Render:
    from fastworkflow.planning import planning_commands
    from fastworkflow.planning.planning_phases import (Phase, PhaseError, active_phases, is_flat_plan,
                                           phase_steps, placeholder_steps)

    try:
        raw = command.plan_fn(planning_commands.input_instance(command, args))
        if is_flat_plan(raw):
            # No phases for these inputs: the call runs flat, from steps().
            try:
                return _Render(steps=planning_commands.expand(command, args), flat=True)
            except planning_commands.PlanningCommandCallError as error:
                return _Render(error=str(error), flat=True)
        phases = active_phases(raw, f"plan() of {command.name}")
    except Exception as error:  # noqa: BLE001 - workflow code; shown in the preview
        return _Render(error=f"plan() failed: {type(error).__name__}: {error}")
    render = _Render(left_out=[p.name for p in raw if isinstance(p, Phase) and not p.when])
    # A list a later phase fans out over holds FAN_OUT_SHOWN placeholder items (so does every
    # list of its model, which the item's steps may read by index).
    fanned = {p.over_reference[0] for p in phases if p.fans_out and p.over_reference}
    read_fields = {p.over_reference[0]: p.over_reference[1] for p in phases if p.fans_out and p.over_reference}
    model_to_command = _model_to_command(command)
    annotations = {p.name: p.output for p in phases}
    outputs: dict[str, Any] = {}
    earlier: list[tuple[str, Any]] = []
    for phase in phases:
        try:
            names = list(inspect.signature(phase.steps_fn).parameters)
        except (TypeError, ValueError):
            names = []
        note = ""
        items = heads = None
        if phase.fans_out:
            try:
                items, heads = _fan_out_items(phase, outputs)
                if not items and _over_is_computed(phase, outputs):
                    items, heads = None, None
                    note = f"Items {DECIDED_AT_RUN_TIME} (the property gives none on the placeholder facts)."
            except PhaseError as error:
                items, heads = None, None
                note = f"Items not rendered: {error}." + _members_note(phase, annotations, model_to_command)
            except Exception as error:  # noqa: BLE001 - a property that raises on the placeholder facts
                if not _over_is_computed(phase, outputs):
                    raise
                items, heads = None, None
                note = (f"Items {DECIDED_AT_RUN_TIME} ({type(error).__name__} while the template was built, "
                        "with every fact unknown).")
        try:
            if items is not None:
                per_item = [phase_steps(phase, outputs, item) for item in items]
                lines = [line for steps in per_item for line in steps]
            else:
                per_item, lines = None, phase_steps(phase, outputs)
                if not lines and callable(phase.when):
                    lines = placeholder_steps(phase)
                    note = ("With the sample facts it writes no steps (skipped when reached); "
                            "shown as the template has them.")
        except PhaseError as error:
            items = heads = per_item = None
            note = f"Rendered as the template has it: with placeholder facts, {error}."
            try:
                lines = placeholder_steps(phase)
            except PhaseError as inner:
                lines, note = [], str(inner)
        reads = [n for n in names if n in outputs]
        render.phases.append(_PhaseRender(
            name=phase.name, reads=reads, output=phase.output,
            steps=lines, settings=_settings(phase), note=note,
            condition=condition_text(phase.when, "when") if callable(phase.when) else "",
            fan_out=_fan_out_text(phase), optional=bool(getattr(phase, "optional", False)),
            placeholders=bool(reads) and not note,
            items=None if per_item is None else list(zip(heads, per_item))))
        pass_on_placeholders(phase, outputs, earlier, items,
                             FAN_OUT_SHOWN if phase.name in fanned else 1, read_fields.get(phase.name),
                             _ran_member(phase, lines, model_to_command))
    if command.uses_result and command.plan_cls is not None:
        render.answer = result_answer(command.plan_cls, planning_commands.input_instance(command, args),
                                      outputs, frozenset(p.name for p in raw if isinstance(p, Phase)),
                                      command_name=command.name, output_model=command.output_model)
    return render


#: The answer of a call whose ``__result__`` does not render with placeholder facts (3.17).
DECIDED_AT_RUN_TIME = "decided at run time"


def result_answer(plan_cls: type, input: Any, outputs: Mapping[str, Any], phase_names: frozenset, *,
                  command_name: str = "", output_model: Any = None) -> str:
    """The text ``__result__`` returns, run once with the placeholder facts *outputs* (3.7, 3.16).

    It runs as the template is built (``planning._template_self``, so its helpers read as
    placeholders). Text, or a ``CommandResponse``'s ``response``, is the answer. A ``__result__``
    that raises, returns ``ANSWER_BY_MODEL`` or builds an ``Output`` from placeholders has no text here: the
    answer is ``decided at run time``, with the reason. A return the runtime refuses is judged by the runtime's own
    rule (``planning_phases.judge_result``, the declared *output_model* included) and shown as the failure it is.
    """
    from fastworkflow.planning import ANSWER_BY_MODEL, _template_self
    from fastworkflow.planning.planning_phases import _result_fn_on_class, bound_result_arguments, judge_result

    result_fn = _result_fn_on_class(plan_cls)
    if result_fn is None:
        return ""
    try:
        kwargs = bound_result_arguments(result_fn, input, outputs, phase_names=phase_names)
        value = result_fn(_template_self(plan_cls()), **kwargs)
    except Exception as error:  # noqa: BLE001 - shown in the preview, as a phase that does not render
        return (f"{DECIDED_AT_RUN_TIME} ({type(error).__name__} while the template was built, "
                "with every fact unknown).")
    try:
        response = judge_result(value, command_name=command_name or plan_cls.__qualname__,
                                output_model=output_model)
    except TypeError as error:
        return f"{DECIDED_AT_RUN_TIME} (it fails the call at run time: {error})."
    if value is ANSWER_BY_MODEL:
        return f"{DECIDED_AT_RUN_TIME} (it returns ANSWER_BY_MODEL, so a model writes the answer)."
    if isinstance(value, BaseModel):
        return f"{DECIDED_AT_RUN_TIME} (it returns an Output, and the answer is that Output as JSON, written by code)."
    if not str(response.response or "").strip():
        return f"{DECIDED_AT_RUN_TIME} (it returns an empty answer text)."
    return response.response


def pass_on_placeholders(phase, outputs: dict, earlier: list, items: Optional[list] = None,
                         width: int = 1, read_field: Optional[str] = None, ran: Any = None) -> None:
    """Add *phase*'s placeholder output to *outputs* (and *earlier*), as a later phase reads
    it: a fan-out phase passes on the list of its items' outputs, one per item in *items*.
    A union output's placeholder is the member *ran* (the one its steps run), else the member
    that has *read_field* (a field a later phase fans out over), else the first member."""
    if phase.output is None:
        return
    model = ran if ran is not None else placeholder_member(phase.output, read_field)
    if phase.fans_out:
        shown = items if items is not None else [None]
        value = [placeholder_output(model, f"{phase.name}[{i}]", width,
                                    _linked_values(model, earlier, phase, item, i))
                 for i, item in enumerate(shown)]
    else:
        value = placeholder_output(model, phase.name, width,
                                   _linked_values(model, earlier))
    outputs[phase.name] = value
    earlier.append((phase.name, value))


def _render(command, args: dict) -> _Render:
    from fastworkflow.planning import planning_commands

    if command.plan_fn is not None:
        return _render_phases(command, args)
    try:
        return _Render(steps=planning_commands.expand(command, args))
    except planning_commands.PlanningCommandCallError as error:
        return _Render(error=str(error))


#: The note of a combination rendered with its Input validator skipped (``_validated``).
VALIDATOR_SKIPPED = ("The Input validator did not run here: it raised {raised} while the preview renders the plan, "
                     "where info.context[\"workflow\"] is None and command_text is empty, so these steps do not "
                     "show what it decides at run time (return self early when the workflow is None).")


def _validated(command, args: dict) -> tuple[bool, str]:
    """Whether a planning command call can reach ``steps()`` with *args*, and why not: the Input's
    validators (``check_input``) refuse or change them. The preview has no workflow: its validators get
    ``info.context["workflow"]`` None and an empty ``command_text``. A validator that raises there instead of refusing
    (it read the workflow) is skipped for *args*, which render with the note ``VALIDATOR_SKIPPED`` as the second
    value."""
    from fastworkflow.planning import planning_commands

    try:
        if planning_commands.check_input(command, args, "", None):
            return False, "a validator on Input changes it"
    except planning_commands.PlanningCommandCallError as error:
        if raised := getattr(error, "raised", None):
            return True, VALIDATOR_SKIPPED.format(raised=raised)
        return False, str(error)
    return True, ""


# ---------------------------------------------------------------- which inputs decide

def _pairwise(sizes: list[int], first: tuple) -> list[tuple]:
    """Combinations (index tuples) covering every pair of values of every two inputs,
    *first* first: a greedy cover, deterministic."""
    n = len(sizes)
    if n < 2:
        rest = [(i,) for i in range(sizes[0])] if n else []
        return [first] + [c for c in rest if c != first]
    uncovered = {(i, a, j, b) for i in range(n) for j in range(i + 1, n)
                 for a in range(sizes[i]) for b in range(sizes[j])}

    def cover(combo):
        for i in range(n):
            for j in range(i + 1, n):
                uncovered.discard((i, combo[i], j, combo[j]))

    out = [first]
    cover(first)
    while uncovered:
        i, a, j, b = min(uncovered)
        combo = list(first)
        combo[i], combo[j] = a, b
        for k in range(n):
            if k in (i, j):
                continue

            def gain(v):
                return sum((min(k, m), (v if k < m else combo[m]), max(k, m),
                            (combo[m] if k < m else v)) in uncovered for m in range(n) if m != k)
            combo[k] = max(range(sizes[k]), key=lambda v: (gain(v), -v))
        out.append(tuple(combo))
        cover(out[-1])
    return out


def _deciding(members: list[tuple], universe: list[tuple]) -> tuple[int, ...]:
    """The fewest inputs (indexes, in order) whose values tell *members* from the rest of
    *universe*."""
    inside = set(members)
    width = len(universe[0]) if universe else 0
    for size in range(width + 1):
        for chosen in itertools.combinations(range(width), size):
            seen: dict[tuple, bool] = {}
            if all(seen.setdefault(tuple(c[i] for i in chosen), c in inside) == (c in inside)
                   for c in universe):
                return chosen
    return tuple(range(width))


def _terms(members: list[tuple], universe: list[tuple], axes: list[_Axis]) -> list[str]:
    """*members* as alternatives over the inputs that decide them (``_deciding``)."""
    chosen = _deciding(members, universe)
    if not chosen:
        return []
    tuples = list(dict.fromkeys(tuple(c[i] for i in chosen) for c in members))
    terms: list[tuple[tuple, list]] = []   # (the values of all but the last input, last values)
    for values in tuples:
        head, last = values[:-1], values[-1]
        if terms and terms[-1][0] == head:
            terms[-1][1].append(last)
        else:
            terms.append((head, [last]))
    out = []
    for head, last in terms:
        parts = [f"{axes[i].name} = {axes[i].labels[v]}" for i, v in zip(chosen, head)]
        parts.append(f"{axes[chosen[-1]].name} = "
                     + " or ".join(axes[chosen[-1]].labels[v] for v in last))
        out.append(", ".join(parts))
    return out


def _weight(terms: list[str]) -> int:
    """How much a description says: its input values, each ``=`` and each ``or``."""
    return sum(term.count(" = ") + term.count(" or ") for term in terms)


def describe_inputs(members: list[tuple], universe: list[tuple], axes: list[_Axis]) -> str:
    """When the combinations *members* (of *universe*) happen, by the inputs that decide it.

    ``"always"`` when they are all of *universe*; else ``"when <terms>"`` or, when that
    names fewer values (``_weight``), ``"unless <terms>"``; terms are joined by ``"; or "``.
    """
    rest = [c for c in universe if c not in set(members)]
    if not rest:
        return "always"
    yes, no = _terms(members, universe, axes), _terms(rest, universe, axes)
    if _weight(no) < _weight(yes):
        return "unless " + "; or ".join(no)
    return "when " + "; or ".join(yes)


#: The title of the combinations the ``Input`` validators refuse, when they all
#: have one reason: every combination not rendered.
OTHER_COMBINATIONS = "every other combination"


@dataclass
class _Variant:
    #: When this render happens, by the inputs that decide it (``describe_inputs``).
    when: str
    render: Optional[_Render]
    refused: str = ""
    #: The combinations of the deciding inputs that give this render (index tuples).
    members: list = field(default_factory=list)
    axes: list = field(default_factory=list)
    #: Rendered in the plan section (past ``MAX_VARIANTS`` renders, not every one is).
    shown: bool = True

    def title(self) -> str:
        return "for every combination" if self.when == "always" else self.when


def _layout(render: _Render) -> tuple:
    """The shape of a render: flat, or its phases with their outputs and fan-outs."""
    from fastworkflow.planning.typed_phase_facts import union_members

    def _out_name(output: Any) -> str:
        if output is None:
            return ""
        if union_members(output) is not None:
            return repr(output)
        if inspect.isclass(output):
            return output.__name__
        return str(output)

    return (render.flat, bool(render.error),
            tuple((p.name, _out_name(p.output), p.fan_out) for p in render.phases))


def variants(command) -> tuple[list[_Variant], list[str]]:
    """The renders of planning command *command*: one per different render the inputs give.

    Returns ``(variants, changing)``: *changing* names the inputs whose value changes the
    render, in declaration order. The combinations of *changing* (the other inputs at their
    sample value) are each rendered, past ``MAX_GRID`` those ``input_grid`` tries, and
    grouped by render: each variant is one render, titled by the inputs that decide it
    (``describe_inputs``), the first the one of the sample inputs. Past ``MAX_VARIANTS``
    renders, only those a pairwise cover reaches and one of each other layout (``_layout``)
    are ``shown`` in the plan section; the phases table reads them all. A combination
    Input validator changes or refuses is a variant without a render, one per reason.
    """
    base = _sample_args(command)
    axes = _axes(command)
    cache: dict[tuple, tuple[Optional[_Render], str]] = {}

    def render_of(combo: tuple) -> tuple[Optional[_Render], str]:
        if combo not in cache:
            args = {**base, **{a.name: a.values[i] for a, i in zip(axes, combo)}}
            ok, why = _validated(command, args)
            if ok:
                render = _render(command, args)
                render.validator_note = why
                cache[combo] = (render, "")
            else:
                cache[combo] = (None, why)
        return cache[combo]

    def key_of(combo: tuple):
        render = render_of(combo)[0]
        return render.key() if render is not None else None

    sizes = [len(a.values) for a in axes]
    sample = tuple(0 for _ in axes)
    grid = input_grid(sizes, sample)
    on_grid = set(grid)
    # the base of the combinations: the sample inputs, or the first valid combination
    start = next((c for c in grid if key_of(c) is not None), sample)
    changing = []
    for k in range(len(axes)):
        if any(key_of(c) is not None and other in on_grid and key_of(other) is not None
               and key_of(other) != key_of(c)
               for c in grid for i in range(sizes[k])
               for other in [c[:k] + (i,) + c[k + 1:]] if i != c[k]):
            changing.append(k)
    shown_axes = [axes[k] for k in changing]
    shown_sizes = [sizes[k] for k in changing]

    def full(sub: tuple) -> tuple:
        combo = list(start)
        for k, i in zip(changing, sub):
            combo[k] = i
        return tuple(combo)

    first_sub = tuple(start[k] for k in changing)
    subs = input_grid(shown_sizes, first_sub)
    groups: dict[Any, list[tuple]] = {}
    refused: dict[str, list[tuple]] = {}
    for sub in subs:
        render, why = render_of(full(sub))
        if render is None:
            refused.setdefault(why, []).append(sub)
        else:
            groups.setdefault(render.key(), []).append(sub)
    shown = list(groups)
    if len(groups) > MAX_VARIANTS:
        # the renders a pairwise cover reaches, and one of each other phase layout
        reached = set(_pairwise(shown_sizes, first_sub))
        shown = [k for k, members in groups.items() if reached & set(members)]
        layouts = {_layout(render_of(full(groups[k][0]))[0]) for k in shown}
        for k, members in groups.items():
            layout = _layout(render_of(full(members[0]))[0])
            if layout not in layouts:
                layouts.add(layout)
                shown.append(k)
        shown = [k for k in groups if k in set(shown)]
    universe = [s for members in groups.values() for s in members]
    out = [_Variant(describe_inputs(members, universe, shown_axes), render_of(full(members[0]))[0],
                    members=members, axes=shown_axes, shown=k in shown)
           for k, members in groups.items()]
    for why, members in refused.items():
        when = (OTHER_COMBINATIONS if len(refused) == 1
                else describe_inputs(members, subs, shown_axes))
        out.append(_Variant(when, None, why, members=members, axes=shown_axes))
    return out, [a.name for a in shown_axes]


# ---------------------------------------------------------------- the preview

def _inputs_section(command) -> list[str]:
    lines = ["## Inputs", ""]
    if command is None:
        return lines + ["None: the steps are fixed.", ""]
    if not command.params:
        return lines + ["None: every call runs the same plan.", ""]
    lines += ["| input | type | default | sample | classifier_confirms / classifier_decides | "
              "copied_from_command_text / record_named_in_command_text | description |",
              "|---|---|---|---|---|---|---|"]
    notes = []
    for p in command.params:
        type_text = f"one of {', '.join(p.values)}" if p.type == "enum" else p.type
        if p.required:
            default = "required"
        elif p.type == "bool":
            default = "true" if p.default else "false"
        else:
            default = _code(json.dumps(list(p.default)) if p.type == "list[str]" else
                            json.dumps(p.default) if p.type == "str" else p.default)
        sample = sample_value(command, p)
        sample_text = ("false" if sample is False else
                       _code(json.dumps(sample)) if isinstance(sample, list) else
                       _code(sample) if sample != "" else '`""`')
        lines.append(f"| `{p.name}` | {_text(type_text, True)} | {default} | {sample_text.replace('|', chr(92) + '|')} "
                     f"| {'decides' if p.alone else 'yes' if p.verify else ''} | {_in_request_cell(p)} | {_text(p.desc, True)} |")
        if p.means:
            notes.append(f"- `{p.name}` means: " + "; ".join(f"{_code(v)}: {_text(t)}" for v, t in p.means) + ".")
        if p.in_request and not p.subject:   # the record named column says it (record_named_in_command_text)
            if p.type == "str":
                notes.append(f"- `{p.name}` must be written in the command text (`copied_from_command_text`).")
            else:
                notes.append(f"- `{p.name}` must be a number the command text writes (`copied_from_command_text`).")
    lines.append("")
    if notes:
        lines += notes + [""]
    return lines


def _in_request_cell(p) -> str:
    """The copied_from_command_text / record_named_in_command_text column of an input row: ``record named``
    for the record_named_in_command_text option, ``yes`` for copied_from_command_text, empty otherwise; the words
    it ignores at either end follow (``ignore``)."""
    cell = "record named" if p.subject else ("yes" if p.in_request else "")
    if p.ignore:
        cell = (f"{cell}; " if cell else "") + "ignore " + ", ".join(_code(w) for w in p.ignore)
    return cell


def _utterances_section(utterances) -> list[str]:
    lines = ["## Example requests", ""]
    if not utterances:
        return lines + ["None declared.", ""]
    return lines + [f"- {_text(u)}" for u in utterances] + [""]


def _numbered(steps: list[str]) -> list[str]:
    if not steps:
        return ["No steps."]
    return [f"{i}. {_code(s)}" for i, s in enumerate(steps, 1)]


def _step_numbers(numbers: list[int]) -> str:
    """``step 2``, ``steps 1-3``, ``steps 1, 3 and 5``: runs of consecutive numbers joined."""
    runs: list[list[int]] = []
    for n in numbers:
        if runs and n == runs[-1][-1] + 1:
            runs[-1].append(n)
        else:
            runs.append([n])
    parts = [part for r in runs
             for part in ([f"{r[0]}-{r[-1]}"] if len(r) > 2 else map(str, r))]
    text = parts[0] if len(parts) == 1 else f"{', '.join(parts[:-1])} and {parts[-1]}"
    return f"{'step' if len(numbers) == 1 else 'steps'} {text}"


def answer_mode(steps: list[str], last: bool = True) -> str:
    """Who writes the answer of an answer-only phase with *steps*, as one preview line.

    Read with the runtime's own rules (``planning_phases.answer_by_code`` and
    ``planning_phases.answer_step_kind`` on the numbered steps): code writes the answer word
    for word, dropping guard steps, or the model writes it, because a step needs
    judgement or no step is verbatim. A phase before the last made only of 'say that' lines
    writes no answer (3.16): its text reaches the answer only through ``__result__``.
    """
    from fastworkflow.planning.planning_commands import number
    from fastworkflow.planning.planning_phases import answer_by_code, answer_step_kind

    kinds: dict[str, list[int]] = {}
    for i, step in enumerate(steps, 1):
        kinds.setdefault(answer_step_kind(step), []).append(i)
    if answer_by_code(number(steps)):
        if not last:
            return ("Answer: none (a phase before the last writes no answer from 'say that' lines; "
                    "its text reaches the answer only through __result__).")
        why = f"{_step_numbers(kinds['verbatim'])} verbatim"
        if kinds.get("guard"):
            dropped = kinds["guard"]
            why += f"; {_step_numbers(dropped)} dropped as {'a guard' if len(dropped) == 1 else 'guards'}"
        return f"Answer: written by code, word for word ({why})."
    if kinds.get("judgement"):
        judged = kinds["judgement"]
        return (f"Answer: written by the model ({_step_numbers(judged)} "
                f"{'needs' if len(judged) == 1 else 'need'} judgement).")
    return "Answer: written by the model (no step is verbatim)."


def phase_command_names(workflow_folder: str) -> dict[str, Any]:
    """``commands`` / ``core_commands`` a phase's steps are read with, as a run reads them
    (``WorkflowExecutionContext._phase_command_names``): the workflow's routed commands and
    the framework's core commands (``workflow_agent.core_command_names``, read from the
    routing registry class, as ``fastworkflow.init`` has not run). An empty list when its
    routing cannot be read. ``parameters``: a command's parameters classes
    (``planning_phases.parameter_classes``, as ``CodeSteps`` reads them; none when the routing
    cannot be read), for the "Pages:" line (``pages_line``)."""
    import fastworkflow
    from fastworkflow.core.command_routing import RoutingRegistry

    def read(folder: str, contexts: Optional[tuple] = None) -> list[str]:
        try:
            routing = RoutingRegistry.get_definition(folder)
            if contexts is None:
                return list(routing.routing_definition_map)
            return sorted({name for context in contexts for name in routing.get_command_names(context)})
        except Exception:  # noqa: BLE001 - read the steps with what is known, as a run does
            return []

    def parameters(folder: str) -> Callable[[str], list]:
        from fastworkflow.planning.planning_phases import parameter_classes

        try:
            try:
                planning = planning_commands.resolve_field_sources(folder).planning_commands
            except Exception:  # noqa: BLE001 - read the steps with the routed commands alone
                planning = {}
            return parameter_classes(RoutingRegistry.get_definition(folder), planning)
        except Exception:  # noqa: BLE001 - no routing: no step reads as paged
            return lambda command: []

    folder = os.path.abspath(workflow_folder)
    return {"commands": read(folder),
            "core_commands": read(fastworkflow.get_internal_workflow_path("command_metadata_extraction"),
                                  ("IntentDetection", "ErrorCorrection")),
            "parameters": parameters(folder)}


def pages_line(steps: list[str], names: Optional[dict]) -> list[str]:
    """``["Pages: ...", ""]`` for a phase whose *steps* code runs on a paged command, read
    as a run reads them (``planning_phases.code_step_pages``, with *names* from
    ``phase_command_names``): "Pages: step 2 reads up to 20 pages, then the agent reads on;
    steps 4 and 5 read page 1 only." A step reads the later pages too, up to ``CODE_MAX_PAGES``
    (then the agent reads on, from the next page), when its note asks for the full list; else
    page 1 is all it reads. A step that writes a paging value reads that page and is not
    listed. Else nothing."""
    from fastworkflow.planning.planning_commands import number
    from fastworkflow.planning.planning_phases import code_max_pages, code_step_pages

    if not names or not steps or names.get("parameters") is None:
        return []
    every_page, page_one = code_step_pages(number(steps), names.get("commands", ()),
                                           names.get("core_commands", ()), names["parameters"])
    up_to = f"up to {code_max_pages()} pages, then the agent reads on"
    parts = [f"{_step_numbers(numbers)} {verb}" for numbers, verb in sorted((
        (every_page, f"reads {up_to}" if len(every_page) == 1 else f"read {up_to}"),
        (page_one, "reads page 1 only" if len(page_one) == 1 else "read page 1 only")))
        if numbers]
    return [f"Pages: {'; '.join(parts)}.", ""] if parts else []


def _answer_line(steps: list[str], names: Optional[dict], outputs: list, last: bool = True) -> list[str]:
    """``[answer_mode(steps), ""]`` when *steps* make an answer-only phase
    (``planning_phases.is_answer_only``, with *names* and the commands the facts of the plan's
    phase *outputs* come from, as a run reads them); else nothing."""
    from fastworkflow.observation_offloading.facts import fact_sources
    from fastworkflow.planning.planning_commands import number
    from fastworkflow.planning.planning_phases import is_answer_only

    if not names or not steps:
        return []
    commands = list(names.get("commands", ()))
    for output in outputs:
        for model in output_members(output):
            try:
                commands += [source.command for source in fact_sources(model)]
            except Exception:  # noqa: BLE001 - a bad "from" is reported by --check
                pass
    if not is_answer_only(number(steps), commands, names.get("core_commands", ())):
        return []
    return [answer_mode(steps, last), ""]


def _phase_order(found: list[_Variant]) -> list[str]:
    order: list[str] = []
    for variant in found:
        if variant.render is None:
            continue
        at = 0
        for phase in variant.render.phases:
            if phase.name in order:
                at = order.index(phase.name) + 1
            else:
                order.insert(at, phase.name)
                at += 1
    return order


def _with_phase(name: str, found: list[_Variant]) -> list[tuple[_Variant, _PhaseRender]]:
    """``(variant, phase)`` for each render that has phase *name*, in render order."""
    return [(v, p) for v in found if v.render is not None for p in v.render.phases if p.name == name]


def _universe(found: list[_Variant]) -> list[tuple]:
    """The combinations whose render has phases (the phases table describes within them)."""
    return [m for v in found if v.render is not None and v.render.phases for m in v.members]


def _axes_of(found: list[_Variant]) -> list[_Axis]:
    return next((v.axes for v in found), [])


def _by_value(name: str, found: list[_Variant], value) -> list[tuple[str, str]]:
    """``(text, when)`` for each different ``value(phase)`` of phase *name* across the
    renders that have it, *when* telling (among those renders) which inputs give it."""
    pairs = _with_phase(name, found)
    within = [m for v, _ in pairs for m in v.members]
    texts: dict[str, list[tuple]] = {}
    for variant, phase in pairs:
        texts.setdefault(value(phase), []).extend(variant.members)
    if len(texts) == 1:
        return [(text, "always") for text in texts]
    return [(text, describe_inputs(members, within, _axes_of(found))) for text, members in texts.items()]


def _runs_when(name: str, found: list[_Variant]) -> str:
    """The phases table's "runs" cell: the inputs the phase runs for, and its callable ``when``."""
    present = [m for v, _ in _with_phase(name, found) for m in v.members]
    when = describe_inputs(present, _universe(found), _axes_of(found))
    text = ("always" if when == "always"
            else _text(f"only {when}" if when.startswith("when ") else when, True))
    optional = _optional_text(name, found)
    conditions = _by_value(name, found, lambda p: p.condition)
    shown = [(c, w) for c, w in conditions if c]
    if not shown:
        return text + optional
    if len(conditions) == 1:
        cond = _code(shown[0][0]).replace("|", "\\|")
    else:
        cond = " or ".join(_code(c).replace("|", "\\|") + f" ({_text(w, True)})" for c, w in shown)
        cond += "".join(f"; no condition {_text(w, True)}" for c, w in conditions if not c)
    return (f"only when {cond}" if text == "always"
            else f"{text}, and then only when {cond}") + optional


def _optional_text(name: str, found: list[_Variant]) -> str:
    """"; optional" (with the inputs it is optional for, when not all) for a phase whose
    failure does not stop the job; "" for a required phase."""
    pairs = _by_value(name, found, lambda p: p.optional)
    optional = [w for value, w in pairs if value]
    if not optional:
        return ""
    if len(pairs) == 1:
        return "; optional (its failure does not stop the job)"
    return f"; optional (its failure does not stop the job) {_text(optional[0], True)}"


def _cell_alternatives(pairs: list[tuple[str, str]]) -> str:
    """Different texts of one cell, each with the inputs that give it, one per line."""
    if len(pairs) == 1:
        return pairs[0][0]
    return "<br>".join(f"{_text(when, True)}: {text}" for text, when in pairs)


def _phase_output_label(output: Any, model_to_command: Mapping[type, str]) -> str:
    if output is None:
        return "none"
    from fastworkflow.planning import typed_phase_facts as tpf

    if tpf.union_members(output) is not None or output in model_to_command:
        return tpf.preview_output_type(output, model_to_command)
    if inspect.isclass(output):
        return f"`{output.__name__}`"
    return _code(str(output))


def _output_cell(name: str, found: list[_Variant], model_to_command: Mapping[type, str]) -> str:
    pairs = _by_value(
        name, found, lambda p: _phase_output_label(p.output, model_to_command),
    )
    # a union's members are separated by "|", which a table cell must escape
    return _cell_alternatives([(text.replace("|", "\\|"), when) for text, when in pairs])


def _fan_out_cell(name: str, found: list[_Variant]) -> str:
    pairs = [(t.replace("|", "\\|") if t else "no", w)
             for t, w in _by_value(name, found, lambda p: p.fan_out)]
    return _cell_alternatives(pairs)


def _workflow_root_from_path(path: str) -> str:
    folder = os.path.abspath(os.path.dirname(path))
    while folder and os.path.basename(folder) != "_commands":
        folder = os.path.dirname(folder)
    return os.path.dirname(folder) if folder else ""


def _facts_lines(model: Any, model_to_command: Mapping[type, str]) -> list[str]:
    """The facts table of one phase output model: its typed facts, else its copy-edge fields
    with the command each is filled from."""
    from fastworkflow.planning import typed_phase_facts as tpf
    from fastworkflow.observation_offloading.facts import fact_sources

    if not inspect.isclass(model):
        return []
    if model in model_to_command:
        # A whole command Output (3.12): each of its fields is that command's.
        origin = f"`{model_to_command[model]}`'s `{model.__name__}`"
        lines = ["| fact | type | from |", "|---|---|---|"]
        for field_name, info in model.model_fields.items():
            lines.append(f"| `{field_name}` | {_code(_type_text(info.annotation)).replace('|', chr(92) + '|')} "
                         f"| {origin} |")
        return lines + [""]
    typed_rows = tpf.preview_fact_rows(model, model_to_command)
    if typed_rows:
        lines = ["| fact | type | from |", "|---|---|---|"]
        for field_name, type_text, origin in typed_rows:
            lines.append(f"| `{field_name}` | {_code(type_text).replace('|', chr(92) + '|')} | {origin} |")
        return lines + [""]
    lines: list[str] = []
    sources = {s.field: s for s in fact_sources(model)}
    lines += ["| fact | type | from |", "|---|---|---|"]
    for field_name, info in model.model_fields.items():
        source = sources.get(field_name)
        origin = (_code(f"{source.command}.{source.source_field}") if source
                  else "not filled from a command")
        lines.append(
            f"| `{field_name}` | {_code(_type_text(info.annotation)).replace('|', chr(92) + '|')} | {origin} |"
        )
    return lines + [""]


def _phases_section(found: list[_Variant], model_to_command: Mapping[type, str]) -> list[str]:
    from fastworkflow.planning import typed_phase_facts as tpf

    order = _phase_order(found)
    lines = ["## Phases", ""]
    every = [m for v in found if v.render is not None for m in v.members]
    phased = _universe(found)
    if len(phased) < len(every):
        when = describe_inputs(phased, every, _axes_of(found))
        lines += [_text(f"The call runs as phases only {when}" if when.startswith("when ")
                        else f"The call runs as phases {when}")
                  + "; for other inputs it runs flat, as one plan. The table is "
                  "about the phased calls.", ""]
    lines += ["| phase | output | runs | fans out |", "|---|---|---|---|"]
    for name in order:
        lines.append(f"| `{name}` | {_output_cell(name, found, model_to_command)} "
                     f"| {_runs_when(name, found)} | {_fan_out_cell(name, found)} |")
    lines += ["", "## Facts", "",
              "What each phase's output holds, filled in code from the commands the phase ran.",
              ""]
    shown = False
    described: dict[type, str] = {}
    for name in order:
        outputs = list(dict.fromkeys(p.output for _, p in _with_phase(name, found) if p.output))
        for output in outputs:
            shown = True
            heading = _phase_output_label(output, model_to_command)
            lines += [f"### `{name}` -> {heading}", ""]
            if output in described:
                lines += [f"The same model as `{described[output]}`.", ""]
                continue
            described[output] = name
            if tpf.union_members(output) is not None:
                # One variant per member: which one a run gives depends on its inputs.
                for member in output_members(output):
                    lines += [f"{_phase_output_label(member, model_to_command)}:", ""]
                    lines += _facts_lines(member, model_to_command)
                continue
            if inspect.isclass(output):
                doc = inspect.getdoc(output)
                if doc and output.__doc__:
                    lines += [_text(doc), ""]
            lines += _facts_lines(output, model_to_command)
    if not shown:
        lines += ["No phase passes facts on.", ""]
    return lines


#: The line a phase whose steps were built from placeholder facts gets.
PLACEHOLDER_NOTE = ("Steps below are rendered with placeholder facts: `<phase.fact>` stands "
                    "for that fact as read at run time, and 999999 (or 999,999) for a number "
                    "fact the code converted; values computed from facts (counts, comparisons, "
                    "matches) are not real.")
#: The line a render for inputs ``plan()`` returns no phases for gets.
FLAT_NOTE = "For these inputs the call runs flat: one phase that reads no facts, as one plan."
#: The line a fan-out phase over an empty list of items gets.
NO_ITEMS_NOTE = "No items: `over` is empty for these inputs, so the phase runs nothing."


def _render_lines(render: _Render, level: str, first: Optional[_Render] = None,
                  first_title: str = "", names: Optional[dict] = None) -> list[str]:
    """*render* as markdown. A phase the same as in *first* (the first plan shown) is one line.
    With *names* (``phase_command_names``), steps on a paged command are followed by how
    many pages they read (``pages_line``) and an answer-only phase's steps by who writes
    its answer (``answer_mode``)."""
    flat = [FLAT_NOTE, ""] if render.flat else []
    if render.error:
        return flat + [f"The steps cannot be rendered: {_text(render.error)}", ""]
    if not render.phases:
        # A call without phases runs as one phase, so code pages its steps the same way.
        return flat + _numbered(render.steps) + [""] + pages_line(render.steps, names)
    same = {p.key() for p in first.phases} if first is not None else set()
    outputs = [p.output for p in render.phases if p.output is not None]
    lines = []
    for index, phase in enumerate(render.phases, 1):
        lines += [f"{level} Phase {index}: `{phase.name}`", ""]
        if phase.key() in same:
            lines += [f"As in the plan {first_title}.", ""]
            continue
        output_note = ""
        if phase.output is not None:
            from fastworkflow.planning import typed_phase_facts as tpf

            if tpf.union_members(phase.output) is not None:
                output_note = "Output: one of the outputs listed under Facts."
            elif inspect.isclass(phase.output):
                output_note = f"Output: `{phase.output.__name__}`."
            else:
                output_note = f"Output: {phase.output!r}."
        about = [f"Reads: {', '.join(f'`{r}`' for r in phase.reads)}." if phase.reads else "Reads no earlier facts.",
                 output_note or "Output: none."]
        if phase.settings:
            about.append(f"Settings: {', '.join(_code(s) for s in phase.settings)}.")
        lines += [" ".join(about), ""]
        if phase.note:
            lines += [f"_{_text(phase.note)}_", ""]
        if phase.placeholders:
            lines += [f"_{PLACEHOLDER_NOTE}_", ""]
        if phase.items is None:
            lines += _numbered(phase.steps) + [""]
            lines += pages_line(phase.steps, names)
            lines += _answer_line(phase.steps, names, outputs, index == len(render.phases))
        elif not phase.items:
            lines += [NO_ITEMS_NOTE, ""]
        else:
            for head, steps in phase.items:
                lines += [head, ""]
                lines += _numbered(steps) + [""]
                lines += pages_line(steps, names)
                lines += _answer_line(steps, names, outputs, index == len(render.phases))
    if render.left_out:
        lines += [f"Left out (`when` is false): {', '.join(f'`{n}`' for n in render.left_out)}.", ""]
    return lines


def _steps_section(found: list[_Variant], changing: list[str], phased: bool,
                   command_names: Optional[dict] = None, inputs: bool = True) -> list[str]:
    title = "Plan" if phased else "Steps"
    lines = [f"## {title}", ""]
    rendered = [v for v in found if v.render is not None]
    shown = [v for v in rendered if v.shown]
    refused = [v for v in found if v.render is None]
    if not changing:
        lines += ["For the sample inputs; no input changes them." if inputs else
                  "One for every call: the planning command takes no inputs.", ""]
        if rendered:
            lines += _render_lines(rendered[0].render, "###", names=command_names)
    else:
        names = ", ".join(f"`{n}`" for n in changing)
        one, noun = ("plan", "plans") if phased else ("list of steps", "lists of steps")
        if len(shown) < len(rendered):
            lines += [f"The inputs that change them are {names}. They give {len(rendered)} "
                      f"different {noun}, too many to show each: shown are the {len(shown)} "
                      "that a pairwise cover of the inputs reaches (every two inputs' values "
                      "together at least once) or that have a phase layout no other shown one "
                      "has. Each is titled by the inputs that decide it." + (
                          " The phases table covers all of them." if phased else ""), ""]
        else:
            lines += [f"For the sample inputs, once for each different {one} the inputs "
                      f"that change them give: {names}. Each is titled by the inputs that "
                      "decide it.", ""]
        first = shown[0] if shown else None
        for variant in shown:
            lines += [f"### {title} {_text(variant.title())}", ""]
            lines += _render_lines(variant.render, "####",
                                   first.render if phased and variant is not first else None,
                                   _text(first.title()) if first else "", command_names)
    if notes := sorted({v.render.validator_note for v in rendered if v.render.validator_note}):
        lines += [*notes, ""]
    if refused:
        lines += ["Not rendered, as no planning command call reaches `steps()` with them "
                  "(an Input validator changes or refuses them):", ""]
        lines += [f"- {_text(variant.title()) or 'the sample inputs'}: {_text(variant.refused)}"
                  for variant in refused] + [""]
    return lines


def _answer_section(found: list[_Variant], changing: list[str]) -> list[str]:
    """``## Answer``: the text ``__result__`` writes, with every fact a placeholder (3.7), per
    input that changes it (shown renders only, as the steps); nothing for a command without it."""
    rendered = [v for v in found if v.render is not None and v.render.answer is not None]
    if not rendered:
        return []
    lines = ["## Answer", ""]
    if not changing:
        lines += [f"Written by `__result__`: {_text(rendered[0].render.answer)}", ""]
        return lines
    for variant in [v for v in rendered if v.shown]:
        lines += [f"### Answer {_text(variant.title())}", "",
                  f"Written by `__result__`: {_text(variant.render.answer)}", ""]
    return lines


def _calls_lines(callees: list[str], depth: int) -> list[str]:
    """The ``Calls:`` and ``Depth:`` lines of a planning command (3.7): its callees, and the
    longest chain of planning commands below it, counted from it (``planning_commands.call_depth``)."""
    calls = f"Calls: {', '.join(f'`{name}`' for name in callees)}." if callees else "Calls: none."
    return [calls, f"Depth: {depth} (lower bound; open steps name no command)", ""]


def render_preview(name: str, description: str, steps: tuple, command,
                   utterances: tuple, source: str, names: Optional[dict] = None,
                   calls: Optional[tuple[list[str], int]] = None) -> str:
    """The markdown preview of one planning command (see the module doc). *source* is the planning command file's
    path relative to the workflow folder (``_commands/<name>.py``); *names* the command names
    a phase's steps are read with (``phase_command_names``), to show who writes an
    answer-only phase's answer (none given: not shown). *calls* is the planning command's ``(callees,
    depth)`` (``Calls:`` and ``Depth:``), none given: not shown."""
    phased = command is not None and command.plan_fn is not None
    lines = [MARKER.format(source=source), "", f"# {name}", "", _text(description), "",
             f"Source: `{source}`.", ""]
    if calls is not None:
        lines += _calls_lines(*calls)
    lines += _inputs_section(command)
    lines += _utterances_section(utterances)
    if command is None:
        lines += ["## Steps", ""] + _numbered(list(steps)) + [""]
    else:
        found, changing = variants(command)
        if phased:
            wf = _workflow_root_from_path(command.path)
            resolution = (planning_commands.resolve_field_sources(wf).model_to_command
                          if wf else {})
            lines += _phases_section(found, resolution)
        lines += _steps_section(found, changing, phased, names, bool(command.params))
        lines += _answer_section(found, changing)
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- a workflow's previews

def default_out_dir(workflow_folder: str) -> str:
    """``docs/planning_command_previews`` next to the workflow folder: ``<workflow_folder>/../docs/planning_command_previews``."""
    return os.path.join(os.path.dirname(os.path.abspath(workflow_folder)), "docs", "planning_command_previews")


def render_previews(workflow_folder: str) -> dict[str, str]:
    """``{"<planning command>.md": preview}`` for every planning command of the workflow, by planning command name (a
    context planning command is ``"<Context>/<name>.md"``, written to ``<out>/<Context>/<name>.md``).

    Raises PreviewError when the workflow has no ``_commands`` folder or a planning command file could
    not be loaded (the loader logs and skips one that does not import or is malformed),
    giving each such file's error.
    """
    from fastworkflow.agent import workflow_agent
    from fastworkflow.core.command_directory import check_no_planning_commands_folder

    folder = os.path.abspath(workflow_folder)
    try:
        check_no_planning_commands_folder(folder)
    except ValueError as error:   # a retired _skills folder: reported as the preview's error
        raise PreviewError(str(error)) from error
    root = os.path.join(folder, "_commands")
    if not os.path.isdir(root):
        raise PreviewError(f"{workflow_folder} has no _commands folder")
    files = workflow_agent._planning_command_files(root)
    loaded = workflow_agent.every_planning_command(folder)
    # A planning command with fixed steps is previewed as its steps, with no inputs and no plan, as before.
    commands = {name: command for name, command in workflow_agent.load_planning_command_map(folder).items()
                if not planning_commands.fixed_steps(command)}
    utterances = workflow_agent.planning_command_utterances(folder)
    names = {name for name, _, _ in loaded}
    errors = [_load_error(name, path, folder) for name, path in files if name not in names]
    if errors:
        raise PreviewError("planning command file(s) not loaded:\n" + "\n".join(f"  {e}" for e in errors))
    command_names = phase_command_names(folder) if any(
        c.plan_fn is not None for c in commands.values()) else None
    resolution = planning_commands.resolve_field_sources(folder)
    calls = {name: (sorted(resolution.callees.get(name, ())), planning_commands.call_depth(name, resolution))
             for name in names}
    return {f"{name}.md": render_preview(name, description, steps, commands.get(name),
                                         utterances.get(name, ()), f"_commands/{name}.py",
                                         command_names, calls.get(name))
            for name, description, steps in sorted(loaded)}


def _load_error(name: str, path: str, folder: str) -> str:
    """Why the planning command file at *path* does not load: ``<name>: <error>``."""
    from fastworkflow.planning import planning_commands
    from fastworkflow.agent import workflow_agent

    try:
        loaded = workflow_agent._read_planning_command_file(name, path, folder)
    except Exception as error:  # noqa: BLE001 - reported, not raised
        return f"{name}: {type(error).__name__}: {error}"
    # Every problem found in the file is why the command is not loaded (one rule, bd fix-ftdl.2).
    problems = (planning_commands.resolve_field_sources(folder).errors_for(name)
                + workflow_agent.step_command_problems(loaded.command, folder))
    if problems:
        return f"{name}: " + "; ".join(problems)
    return f"{name}: skipped by the loader (see the log)"


class LoadProblem(str):
    """One line of ``load_problems``: the text, and whether it stops the workflow.

    ``workflow_wide`` True: a mistake in something the whole workflow shares (``context_inheritance_model.json``, a
    context class file, ``startup_action.json``, ``_workflow.py``, a retired ``_skills`` folder, the runtime problem of
    no agent model and no Jev key): the workflow does not run (``fastworkflow run_cli`` exits 1, the server refuses to
    start, ``train`` stops). False: one command's own mistake: that command does not load and the rest of the
    workflow runs (``run`` prints it, the server logs it, ``train`` still stops). A ``str``, so a caller that only
    prints or compares the lines reads them as before."""

    workflow_wide: bool

    def __new__(cls, text: str, *, workflow_wide: bool) -> "LoadProblem":
        problem = super().__new__(cls, text)
        problem.workflow_wide = workflow_wide
        return problem


def _workflow_wide(lines: list[str]) -> list[LoadProblem]:
    return [LoadProblem(line, workflow_wide=True) for line in lines]


def _of_one_command(lines: list[str]) -> list[LoadProblem]:
    return [LoadProblem(line, workflow_wide=False) for line in lines]


def load_problems(workflow_folder: str, *, runtime: bool = False) -> list[LoadProblem]:
    """The workflow's load problems, one line each. Empty when everything loads. One function for the places a
    developer looks: ``fastworkflow run_cli`` prints them before its first prompt, ``fastworkflow train`` stops on them
    before training, the FastAPI server logs them at startup, and ``command preview --check`` fails on them.

    Two classes of mistake, one effect each (bd fix-ftdl.2). A mistake inside ONE command file (it does not parse
    or import, defines both generator classes, or any check of its classes, fields, phases, steps or declarations
    fails) is ``<command>: <file>: <message>``: that command does not load and the rest of the workflow does. A
    mistake in something the workflow shares (``context_inheritance_model.json``, a context class file
    ``_<Context>.py``, ``startup_action.json``, ``_workflow.py``, a retired ``_skills`` folder, an underscore file of
    ``_commands/`` that is none of these: helpers live in ``_commands/_shared/``) is one line that names the file: the
    workflow does not load. Each line says which it is (``LoadProblem.workflow_wide``).

    ``runtime=True`` (a process that serves turns, called after ``fastworkflow.init`` so the env files are loaded) adds
    the no-agent-mode startup problem (``no_agent_mode.runtime_problems``: neither ``LLM_AGENT`` nor ``JEV_API_KEY``).
    ``fastworkflow train`` never asks for it: training does not need the agent.
    """
    if runtime:
        # The problems only a process that serves turns has (no agent model and no Jev key); training does not.
        from fastworkflow.core import no_agent_mode

        return load_problems(workflow_folder) + _workflow_wide(no_agent_mode.runtime_problems())
    from fastworkflow.agent import workflow_agent
    from fastworkflow.core.command_directory import check_no_planning_commands_folder, helper_file_problems

    folder = os.path.abspath(workflow_folder)
    try:
        check_no_planning_commands_folder(folder)
    except ValueError as error:
        return _workflow_wide([str(error)])
    root = os.path.join(folder, "_commands")
    if not os.path.isdir(root):
        return []
    try:
        loaded = {name for name, _, _ in workflow_agent.every_planning_command(folder)}
    except Exception as error:  # noqa: BLE001 - a file the command directory cannot parse fails the whole load
        return _workflow_wide([f"the workflow's commands do not load: {type(error).__name__}: {error}"])
    planning = [_load_error(name, path, folder) for name, path in workflow_agent._planning_command_files(root)
                if name not in loaded]
    definition, definition_lines = _definition_problems(folder, planning)
    split = _workflow_wide(helper_file_problems(folder) + workflow_agent.split_file_problems(folder))
    if definition is None:
        return _of_one_command(planning) + _workflow_wide(definition_lines) + split
    try:   # the planning commands' steps are checked against these; unread, nothing could be checked
        if loaded:
            workflow_agent.command_signatures(folder)
    except Exception as error:  # noqa: BLE001 - a problem line, never a raise
        split = split + _workflow_wide([f"the workflow's command signatures cannot be read, so the steps of its "
                                        f"planning commands cannot be checked: {type(error).__name__}: {error}"])
    planning_names = {line.split(": ", 1)[0] for line in planning}
    unread = [f"{name}: {error}" for name, error in sorted(definition.command_directory.load_errors.items())
              if name not in planning_names]
    return (_of_one_command(planning + unread + _execution_load_problems(definition))
            + _workflow_wide(_context_load_problems(definition) + _startup_problems(folder, definition)) + split)


def _startup_problems(folder: str, definition: Any) -> list[str]:
    """The workflow's ``startup_action.json`` when it cannot start the workflow: it does not parse, names no command
    of the workflow, or names a command that does not load. Nothing when the folder has no such file."""
    import fastworkflow
    from fastworkflow.core.command_directory import command_load_errors

    try:
        action = fastworkflow.workflow_startup_action(folder)
    except ValueError as error:
        return [str(error)]
    if action is None:
        return []
    name = action.command_name
    directory = definition.command_directory
    if name in directory.load_errors or (name in directory.map_command_2_metadata
                                         and command_load_errors(directory, name)):
        return [f"startup_action.json: its command {name!r} does not load (see its own problem), so the workflow "
                "has no startup"]
    if name not in directory.map_command_2_metadata:
        return [f"startup_action.json: command_name {name!r} is no command of this workflow; name the command "
                "that starts it, by its file name in _commands/ (such as \"startup\" for _commands/startup.py)"]
    return []


def missing_startup_action_problem(workflow_folder: str) -> Optional[str]:
    """Why the workflow cannot start, when a process resolved no startup action at all (no ``--startup_action``, no
    ``--startup_command`` and no ``startup_action.json``) and the workflow has a command with no ``Signature``: such a
    command runs only as an action (``CommandDirectory.runs_only_as_action``), so nothing would ever run it and the
    workflow would stand on no record. None when it has no such command. Not a ``load_problems`` line: a server
    session may still pass its own startup action."""
    from fastworkflow.core.command_routing import RoutingRegistry

    directory = RoutingRegistry.get_definition(os.path.abspath(workflow_folder)).command_directory
    core = set(directory.core_command_names)
    names = sorted(name for name in directory.get_execution_commands()
                   if name not in core and directory.runs_only_as_action(name))
    if not names:
        return None
    return (f"{', '.join(names)} has no Signature, so it runs only as the workflow's startup action, and nothing "
            f"names it: write startup_action.json in the workflow folder holding {{\"command_name\": \"{names[0]}\"}}, "
            "or pass --startup_action")


_PY_FILE = re.compile(r"([^\s'\"]+\.py)")
#: A line that opens with the file it is about (a context class file, the removed inheritance file).
_LEADING_FILE = re.compile(r"([^\s'\"]+\.(?:py|json)): ")


def _definition_problems(folder: str, planning: list[str]) -> tuple[Any, list[str]]:
    """The workflow's routing definition, or None with its load error as problem lines. Building the
    definition imports every command file and checks the retired declarations, so a file that does not
    import or a retired spelling fails it. Such a failure is reported here rather than raised, and a file
    the planning problems already name is left out, so ``load_problems`` lists it once."""
    from fastworkflow.core.command_routing import RoutingRegistry

    try:
        return RoutingRegistry.get_definition(folder), []
    except Exception as error:  # noqa: BLE001 - a problem line, never a raise: run, train and the server print it
        kind = type(error).__name__
        lines = []
        for text in str(error).strip().splitlines() or [""]:
            match = _LEADING_FILE.match(text) or _PY_FILE.search(text)
            if match is None:
                lines.append(f"the workflow's commands do not load: {kind}: {text}")
                continue
            file_name = match.group(1)
            label = os.path.relpath(file_name, folder) if os.path.isabs(file_name) else file_name
            if any(os.path.basename(label) in line for line in planning):
                continue
            rest = text[len(file_name) + 2:] if text.startswith(file_name + ": ") else text
            lines.append(f"{label}: {kind}: {rest}")
        return None, lines


def _context_load_problems(definition: Any) -> list[str]:
    """Each context callback class that does not load, as its load error: a removed ``instance_label``
    classmethod, or a ``command_context_object`` parameter (``command_context_model.context_class_problems``), and a
    state hook whose partner is missing (``serialization_hooks.hook_pair_problems``)."""
    import fastworkflow
    from fastworkflow.session import serialization_hooks

    problems = []
    for name, metadata in sorted(definition.command_directory.map_context_2_metadata.items()):
        try:
            context_class = definition.context_model.get_context_class(name, fastworkflow.ModuleType.CONTEXT_CLASS)
        except Exception as error:  # noqa: BLE001 - the load error is what the developer needs to see
            problems.append(f"{name}: {error}")
            continue
        if context_class is None:
            # The file exists (a context folder with no callback file is not registered) but its class is not named
            # Context, so every callback of the context was silently ignored (bd fix-qjne.16).
            problems.append(
                f"{name}: {metadata.context_module_path} is the context class file of {name} but defines no class "
                f"{metadata.context_class}; write the callbacks (get_parent, get_displayname, ...) as methods of a "
                f"class named exactly {metadata.context_class}")
            continue
        # a state hook whose partner is missing could never be used (bd fix-ftdl.7.17)
        problems += [f"{name}: {problem}" for problem in serialization_hooks.hook_pair_problems(context_class)]
    return problems


def _execution_load_problems(definition: Any) -> list[str]:
    """Each execution command that does not load, as its load error: every problem found in its file
    (``command_directory.command_load_errors``) and the checks of its Signature's Input (the removed
    ``validate_extracted_parameters``, a retired ``db_lookup``)."""
    import fastworkflow

    problems = []
    for name, metadata in sorted(definition.command_directory.map_command_2_metadata.items()):
        if metadata.is_planning or metadata.framework:
            continue
        try:
            definition.get_command_class(name, fastworkflow.ModuleType.INPUT_FOR_PARAM_EXTRACTION_CLASS)
        except Exception as error:  # noqa: BLE001 - the load error is what the developer needs to see
            problems.append(f"{name}: {error}")
    return problems


def _present_previews(out_dir: str) -> list[str]:
    """The ``.md`` previews present in *out_dir* (``<name>.md`` at the root and
    ``<Context>/<name>.md`` one subfolder down, with ``/`` on every OS)."""
    if not os.path.isdir(out_dir):
        return []
    out = []
    for entry in sorted(os.listdir(out_dir)):
        if entry.startswith(("_", ".")):
            continue
        path = os.path.join(out_dir, entry)
        if os.path.isdir(path):
            for sub in sorted(os.listdir(path)):
                if sub.startswith(("_", ".")):
                    continue
                sub_path = os.path.join(path, sub)
                if os.path.isfile(sub_path) and sub.endswith(".md"):
                    out.append(f"{entry}/{sub}")
        elif entry.endswith(".md"):
            out.append(entry)
    return sorted(out)


def _workflow_context_folders(workflow_folder: str) -> set[str]:
    """The context folders of the workflow's ``_commands`` (``_commands/<Context>/``)."""
    root = os.path.join(os.path.abspath(workflow_folder), "_commands")
    if not os.path.isdir(root):
        return set()
    return {entry for entry in os.listdir(root)
            if not entry.startswith(("_", ".")) and os.path.isdir(os.path.join(root, entry))}


def check_previews(workflow_folder: str, out_dir: Optional[str] = None) -> list[str]:
    """The problems of the previews in *out_dir* (``<out>/<name>.md`` and
    ``<out>/<Context>/<name>.md``) against a fresh render; empty when current.

    A problem is a preview that differs, one that is missing, an extra ``.md`` file, or a
    ``from_`` / facts-field error reported by ``planning_commands.resolve_field_sources`` across
    the workflow's execution and planning commands.

    An extra file is one this workflow would own: a file in a ``<Context>/`` folder of a context
    the workflow has (its folder under ``_commands/``, or a context of a rendered preview), or a
    root-level file when the workflow renders root-level previews. Files in other folders belong
    to another workflow that shares *out_dir* and are ignored.
    """
    from fastworkflow.planning import planning_commands
    from fastworkflow.agent import workflow_agent

    out_dir = out_dir or default_out_dir(workflow_folder)
    fresh = render_previews(workflow_folder)
    present = _present_previews(out_dir)
    problems = []
    for name, text in fresh.items():
        path = os.path.join(out_dir, *name.split("/"))
        if name not in present:
            problems.append(f"missing: {name}")
            continue
        with open(path, encoding="utf-8", newline="") as handle:
            if handle.read() != text:
                problems.append(f"stale: {name}")
    contexts = _workflow_context_folders(workflow_folder) | {n.split("/")[0] for n in fresh if "/" in n}
    renders_at_root = any("/" not in n for n in fresh)
    for name in present:
        if name in fresh:
            continue
        if ("/" in name and name.split("/")[0] in contexts) or ("/" not in name and renders_at_root):
            problems.append(f"extra: {name}")
    folder = os.path.abspath(workflow_folder)
    for err in planning_commands.resolve_field_sources(folder).errors:
        formatted = err.format()
        if formatted not in problems:
            problems.append(formatted)
    # The workflow's object model (bd fix-qjne.37.2), checked like a preview; declarations that do not read are a
    # load problem (load_problems), not a preview's
    try:
        problems += object_model_view.check_object_model(workflow_folder, out_dir)
    except CommandContextModelValidationError:
        pass
    return problems


def write_previews(workflow_folder: str, out_dir: Optional[str] = None) -> dict[str, list[str]]:
    """Write every planning command's preview to *out_dir* (``<out>/<name>.md`` and
    ``<out>/<Context>/<name>.md``); remove generated previews no planning command renders, and any
    context subfolder left empty.

    Returns ``{"written": [...], "unchanged": [...], "removed": [...], "kept": [...]}``
    (file names). An extra ``.md`` file without the generated marker is kept, not removed.
    """
    out_dir = out_dir or default_out_dir(workflow_folder)
    fresh = render_previews(workflow_folder)
    os.makedirs(out_dir, exist_ok=True)
    result: dict[str, list[str]] = {"written": [], "unchanged": [], "removed": [], "kept": []}
    # The workflow's object model (bd fix-qjne.37.2), beside the previews in <out>/_object_models/
    try:
        object_model_view.write_object_model(workflow_folder, out_dir)
    except CommandContextModelValidationError:
        pass   # declarations that do not read are a load problem (load_problems)
    for name, text in fresh.items():
        path = os.path.join(out_dir, *name.split("/"))
        if os.path.exists(path):
            with open(path, encoding="utf-8", newline="") as handle:
                if handle.read() == text:
                    result["unchanged"].append(name)
                    continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
        result["written"].append(name)
    for name in _present_previews(out_dir):
        if name in fresh:
            continue
        path = os.path.join(out_dir, *name.split("/"))
        with open(path, encoding="utf-8", errors="replace") as handle:
            generated = handle.readline().startswith("<!-- Generated by `fastworkflow command preview`")
        if generated:
            os.remove(path)
            result["removed"].append(name)
            parent = os.path.dirname(path)
            if parent != out_dir and os.path.isdir(parent) and not os.listdir(parent):
                os.rmdir(parent)
        else:
            result["kept"].append(name)
    return result


def check_hand_typed_warnings(workflow_folder: str) -> list[str]:
    """The hand-typed step warnings (3.13) across the loaded planning commands of *workflow_folder*."""
    from fastworkflow.planning import planning_commands
    from fastworkflow.agent import workflow_agent
    from fastworkflow.observation_offloading.facts import workflow_signatures

    folder = os.path.abspath(workflow_folder)
    try:
        signatures = workflow_signatures(folder)
    except Exception:  # noqa: BLE001 - without signatures no command is known
        return []
    root = os.path.join(folder, "_commands")
    loaded_names = {name for name, _, _ in workflow_agent.every_planning_command(folder)}
    warnings: list[str] = []
    for name, path in workflow_agent._planning_command_files(root):
        if name not in loaded_names:
            continue
        planning_command_file = workflow_agent._load_planning_command_file(name, path, folder)
        if planning_command_file is None:
            continue
        for w in planning_commands.check_hand_typed_steps(planning_command_file, signatures):
            if w not in warnings:
                warnings.append(w)
    return warnings


def check_note_condition_warnings(workflow_folder: str) -> list[str]:
    """The note-condition step warnings (3.13) across loaded planning commands of *workflow_folder*."""
    from fastworkflow.planning import planning_commands
    from fastworkflow.agent import workflow_agent
    from fastworkflow.observation_offloading.facts import workflow_signatures

    folder = os.path.abspath(workflow_folder)
    try:
        signatures = workflow_signatures(folder)
    except Exception:  # noqa: BLE001 - without signatures no command is known
        return []
    root = os.path.join(folder, "_commands")
    loaded_names = {name for name, _, _ in workflow_agent.every_planning_command(folder)}
    warnings: list[str] = []
    for name, path in workflow_agent._planning_command_files(root):
        if name not in loaded_names:
            continue
        planning_command_file = workflow_agent._load_planning_command_file(name, path, folder)
        if planning_command_file is None:
            continue
        for w in planning_commands.check_note_condition_steps(planning_command_file, signatures):
            if w not in warnings:
                warnings.append(w)
    return warnings


def check_kind_list_warnings(workflow_folder: str) -> list[str]:
    """Warnings (not failures) for a ``str`` input field, of a planning or execution command, whose
    description lists two or more kind words: the kind-selector detection of
    ``workflow_vocabulary.description_kind_options``. A fixed set of kinds is a ``Literal``. Nothing here
    changes extraction or the vocabulary."""
    from fastworkflow.core.command_directory import CommandDirectory
    from fastworkflow.parameters import workflow_vocabulary as wv

    folder = os.path.abspath(workflow_folder)
    try:
        kinds = wv.kind_words_of(wv.gather_metadata(folder))
        directory = CommandDirectory.load(folder)
    except Exception:  # noqa: BLE001 - without the command metadata there is nothing to check
        return []
    core = set(directory.core_command_names)
    warnings: list[str] = []
    for name in sorted(directory.map_command_2_metadata):
        if name in core:
            continue
        for field, (annotation, description) in wv._input_fields(directory, name).items():
            if annotation is not str:
                continue
            listed = wv.description_kind_options(description, kinds)
            if listed:
                warnings.append(
                    f"warning: {name} input {field!r} is a str field whose description lists kind words "
                    f"({', '.join(sorted(listed))}); if that set is fixed, type it as a Literal of those "
                    "words, so the planner and the screens see the choices")
    return warnings


def check_ungrouped_list_notices(workflow_folder: str) -> list[str]:
    """Notices (not warnings, not failures) for a command whose ``Signature.Output`` has two or more visible
    list-of-scalar fields in no ``table`` group: the page draws them as separate lists. Printed by
    ``command preview --check`` only; nothing is read from a field's name and nothing at run time changes."""
    from fastworkflow.planning import planning_commands
    from fastworkflow.observation_offloading.facts import workflow_signatures

    try:
        signatures = workflow_signatures(os.path.abspath(workflow_folder))
    except Exception:  # noqa: BLE001 - without signatures no command is known
        return []
    notices: list[str] = []
    for name, signature in sorted(signatures.items()):
        output_cls = getattr(signature, "Output", None)
        if not (isinstance(output_cls, type) and hasattr(output_cls, "model_fields")):
            continue
        try:
            notices.extend(planning_commands.ungrouped_list_notices(output_cls, name))
        except Exception:  # noqa: BLE001 - a notice never fails the check
            continue
    return notices


def check_matcher_example_notices(workflow_folder: str) -> list[str]:
    """Notices (never failures) for a command with more ``plain_utterances`` than the matcher shows.

    The remote matcher lists the first ``workflow_agent.MATCHER_EXAMPLES`` of each candidate's utterances;
    the rest still train the local model. Printed by ``command preview --check`` only."""
    from fastworkflow.observation_offloading.facts import workflow_signatures
    from fastworkflow.agent.workflow_agent import MATCHER_EXAMPLES

    try:
        signatures = workflow_signatures(os.path.abspath(workflow_folder))
    except Exception:  # noqa: BLE001 - without signatures no command is known
        return []
    notices: list[str] = []
    for name, signature in sorted(signatures.items()):
        try:
            count = len(getattr(signature, "plain_utterances", None) or ())
        except Exception:  # noqa: BLE001 - a notice never fails the check
            continue
        if count > MATCHER_EXAMPLES:
            notices.append(
                f"notice: {name} has {count} plain_utterances; the matcher shows the first "
                f"{MATCHER_EXAMPLES} of {count}. Examples {MATCHER_EXAMPLES + 1}+ train the local model "
                "but the remote matcher does not see them, so the order of the first "
                f"{MATCHER_EXAMPLES} decides how this command is matched.")
    return notices


def preview_main(args) -> int:
    """``fastworkflow command preview``: write the previews, or with ``--check`` compare them."""
    from fastworkflow.planning import planning_commands

    out_dir = args.out or default_out_dir(args.workflow_folder)
    if args.check:
        try:
            problems = check_previews(args.workflow_folder, out_dir)
        except PreviewError as error:   # no _commands folder, or a planning command file that does not load
            print(f"planning command previews in {out_dir} cannot be checked: {error}")
            return 1
        # Past check_previews, every planning command file loads, so these are the execution, context and
        # routing load problems (a retired declaration, a command file that does not import).
        command_problems = load_problems(args.workflow_folder)
        if command_problems:
            print("command files that do not load (fastworkflow run_cli, train and the server stop on them):")
            for problem in command_problems:
                print(f"  {problem}")
        for warning in check_hand_typed_warnings(args.workflow_folder):
            print(warning)
        for warning in check_note_condition_warnings(args.workflow_folder):
            print(warning)
        for warning in check_kind_list_warnings(args.workflow_folder):
            print(warning)
        for notice in check_ungrouped_list_notices(args.workflow_folder):
            print(notice)
        for notice in check_matcher_example_notices(args.workflow_folder):
            print(notice)
        if command_problems:
            return 1
        if problems:
            print(f"planning command previews in {out_dir} are not current "
                  f"(run: fastworkflow command preview {args.workflow_folder}"
                  f"{' --out ' + args.out if args.out else ''}), or a planning command's fact source is not found or its template reads as not run:")
            for problem in problems:
                print(f"  {problem}")
            return 1
        print(f"planning command previews in {out_dir} are current")
        return 0
    result = write_previews(args.workflow_folder, out_dir)
    print(f"{out_dir}: {len(result['written'])} written, {len(result['unchanged'])} unchanged, "
          f"{len(result['removed'])} removed")
    print(f"  object model: {object_model_view.object_model_path(args.workflow_folder, out_dir)}")
    for name in result["kept"]:
        print(f"  kept {name}: not a generated preview (--check reports it as extra)")
    return 0


__all__ = [
    "MARKER",
    "MAX_VARIANTS",
    "PLACEHOLDER_NUMBER",
    "PreviewError",
    "answer_mode",
    "check_hand_typed_warnings",
    "check_kind_list_warnings",
    "check_note_condition_warnings",
    "check_previews",
    "check_matcher_example_notices",
    "check_ungrouped_list_notices",
    "condition_text",
    "default_out_dir",
    "describe_inputs",
    "pages_line",
    "phase_command_names",
    "placeholder_output",
    "preview_main",
    "render_preview",
    "render_previews",
    "sample_value",
    "variants",
    "write_previews",
]
