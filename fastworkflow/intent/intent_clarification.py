"""Intent clarification: how a reply to "which of these is meant?" is read, and the question that asks it.

ONE reader (``read``, reached as ``intent_loop.read``) for a reply that picks one of a list of named options, on the plan
path and on the deterministic (CME) path alike (bd fix-o1lg S7): the command of a part whose decision was an ambiguity,
a command for a part that matched none, or the full command list of a request nothing matched. The question
is ONE function (``command_choice_question``). Both are code only: no model is called, so the same reply always reads the
same way and a client that is itself an agent can rely on the forms the question names.

What the CME used to match for itself is options of this reader: a reply whose first word names a candidate returns the
pick (the rest of the reply is kept in ``Reading.rest`` and read by neither path: a reply answers its question and
nothing else, so the command's parameter text is the request that was asked about, ``intent_loop.answer``), the plain utterances of ``abort``, ``you_misunderstood`` and ``what_can_i_do`` are *aliases* (abort, none
of these, list the commands), a number picks, and a fuzzy tie is unclear (never the first of the tied).
"""
from __future__ import annotations

import re
from typing import Any, Iterable, Mapping, Optional

from fastworkflow.core import no_agent_mode
from fastworkflow.utils import display_names
from fastworkflow.utils.fuzzy_match import normalize_text, normalized_levenshtein_distance

from typing import NamedTuple

PICK = "pick"
NONE = "none"
ABORT = "abort"
UNCLEAR = "unclear"
#: A reply that asks for the list of commands (an alias, see ``read``): the CME runs ``what_can_i_do``.
LIST = "list"

#: The largest normalised edit distance at which a reply is taken as a misspelt name: the bound the CME uses for a
#: typed command name (``intent_detection._FUZZY_PREMATCH_MAX_DISTANCE``; a test holds the two equal). It is repeated
#: here because importing the CME module loads the model stack, which a reader of plain text must not need.
FUZZY_MAX_DISTANCE = 0.3

#: The reply the question names for "none of these fits".
NONE_REPLY = "none"
_NONE_WORDS = frozenset({
    "none", "none of these", "none of them", "none of the above", "no", "n", "neither", "something else",
    "nothing", "other", "another one"})

QUESTION_KIND_COMMAND_CHOICE = "command_choice"
COMMAND_CHOICE_ARTIFACT = "command_choice"
#: Opens a question asked again after a reply that could not be read.
RETRY = "That did not name one of them. "


class Reading(NamedTuple):
    """How a reply read: ``kind`` (``pick``, ``none``, ``abort``, ``list`` or ``unclear``), the picked ``name``, and for
    a pick made by the reply's first word the ``rest`` of the reply (else "")."""

    kind: str
    name: Optional[str] = None
    rest: str = ""


def _leaf(name: str) -> str:
    return str(name).rpartition("/")[2]


def _humanised(name: str) -> str:
    """*name* as a person writes it: lower case, underscores and the context separator as spaces."""
    return " ".join(str(name).lower().replace("_", " ").replace("/", " ").split())


def _only(names: Iterable[str]) -> Optional[str]:
    """The one name of *names*, or None when there is none or more than one."""
    unique = list(dict.fromkeys(names))
    return unique[0] if len(unique) == 1 else None


#: A reply that ends with one pair of parentheses: what is before them and what is inside.
_TRAILING_PARENS = re.compile(r"^(?P<head>.*?)\s*\((?P<inner>[^()]*)\)\s*$", re.DOTALL)


def _spoken_as(head: str, name: str) -> bool:
    """Whether *head* is *name* as the question shows it: empty (the parentheses alone name it), its leaf or name
    humanised (``open book``), or itself in one of the parenthesised forms naming *name*."""
    head = head.strip().strip("`'\"").strip()
    if not head:
        return True
    spoken = _humanised(head)
    if spoken in (_humanised(_leaf(name)), _humanised(name), _humanised(display_names.display_name(name))):
        return True
    return _as_shown(head, [name]) == name


def _as_shown(text: str, names: list[str]) -> Optional[str]:
    """The candidate a reply names in a form the question shows (bd fix-3ybn), "" when it uses that form and names
    none or disagrees with itself (unclear), None when it is not that form. The forms: the name as shown then the
    qualified name in parentheses (``Open book (Library/open_book)``, or the parentheses alone), and the leaf as shown
    then its context in parentheses (``set properties (TodoList)``). Code only: a name, never a guess."""
    match = _TRAILING_PARENS.match(text.strip().rstrip(".!").strip())
    if match is None:
        return None
    head, inner = match.group("head"), match.group("inner").strip().strip("`'\"").strip()
    named = _only(name for name in names if name.lower() == inner.lower().lstrip("/"))
    if named is not None:
        return named if _spoken_as(head, named) else ""
    if "/" in inner or not head.strip():
        return None
    in_context = [name for name in names if name.rpartition("/")[0].lower() == inner.lower()]
    if not in_context:
        return None
    spoken = _humanised(head)
    picked = _only(name for name in in_context if spoken in (_humanised(_leaf(name)),
                                                            _humanised(display_names.display_name(name))))
    return picked or ""


def misspelt(text: str, keys: Iterable[str]) -> tuple[list[str], Optional[float]]:
    """The *keys* (command names, leaves) that *text* is a misspelling of: the WHOLE text against each WHOLE key, without
    regard to case, spaces, underscores or ``@`` (``fuzzy_match.normalize_text``), by normalised edit distance within
    ``FUZZY_MAX_DISTANCE``. Returns every key at the smallest distance and that distance, or ``([], None)``.

    THE test of "this is a misspelt command name", for a request (``intent_loop._by_name``) and for a reply to the
    which-command question (``read``). A prefix is not a misspelling: ``a`` or ``add`` is not ``add_note``, and nor is a
    sentence that begins with a name. Several keys at the smallest distance are for the caller to read as a tie."""
    typed = normalize_text(text)
    if not typed:
        return [], None
    scored = [(normalized_levenshtein_distance(typed, normalize_text(key), max_normalized=FUZZY_MAX_DISTANCE), key)
              for key in dict.fromkeys(str(key) for key in keys)]
    best = min((distance for distance, _ in scored), default=None)
    if best is None or best > FUZZY_MAX_DISTANCE:
        return [], None
    return [key for distance, key in scored if abs(distance - best) <= 1e-12], best


def read(reply: str, candidates: Iterable[str], *, numbered: Optional[int] = None,
         aliases: Optional[Mapping[str, str]] = None) -> Reading:
    """How a reply to "which of *candidates* is meant?" reads. *candidates* are the names in the order the question
    listed them. THE reader, for every which-command question on either path.

    Read in this order, the first that applies:

    - the exact name or its leaf (the part after the last ``/``), without regard to case, with or without a leading
      ``/`` and surrounding quotes or backticks;
    - the humanised name (``book by title`` for ``Library/book_by_title``);
    - an *alias*: *aliases* maps a phrase (lower case) to ``abort``, ``none`` or ``list`` (the CME gives the plain
      utterances of ``abort``, ``you_misunderstood`` and ``what_can_i_do``); a candidate's name wins over an alias. An
      alias is a fixed phrase: it matches the WHOLE reply (case and trailing ``.`` or ``!`` ignored), never a reply that
      only begins like it or a misspelling of it;
    - a 1-based number of a listed option (*numbered*: how many of the candidates the question numbered; all of them
      when not given). A number outside the list is unclear;
    - cancel and its synonyms (``no_agent_mode.declines``): abort;
    - a yes (``no_agent_mode.is_yes``) when the question offered exactly one candidate (it is then a confirmation):
      that candidate;
    - ``none``, ``no``, ``neither``, ``something else`` and the like: none of these;
    - a first word that is a candidate's name, the rest of the reply kept in ``Reading.rest`` (``find_book 5``);
    - a misspelt name (``misspelt``: the whole reply against each whole name and leaf, the test the intent loop uses
      for a typed command name). Two that match equally well are unclear: the reader never guesses between them.

    A leaf that two candidates share (the same command name in two contexts) picks neither; the full name does.
    """
    names = [str(name) for name in candidates if str(name)]
    text = str(reply or "").strip().strip("`'\"").strip()
    word = no_agent_mode._bare(text).lstrip("/")
    if not word:
        return Reading(UNCLEAR)

    exact = _only(name for name in names if word in (name.lower(), _leaf(name).lower()))
    if exact is not None:
        return Reading(PICK, exact)
    if any(word in (name.lower(), _leaf(name).lower()) for name in names):
        return Reading(UNCLEAR)   # a leaf two candidates share
    spoken = _humanised(word)
    humanised = [name for name in names if spoken in (_humanised(name), _humanised(_leaf(name)))]
    if humanised:
        picked = _only(humanised)
        return Reading(PICK, picked) if picked is not None else Reading(UNCLEAR)
    if (shown := _as_shown(text, names)) is not None:
        return Reading(PICK, shown) if shown else Reading(UNCLEAR)
    aliases ={no_agent_mode._bare(key): value for key, value in (aliases or {}).items()}
    if word in aliases:
        return Reading(aliases[word])

    number = word.lstrip("#").rstrip(".)")
    if number.isdigit():
        index, listed = int(number), len(names) if numbered is None else min(int(numbered), len(names))
        return Reading(PICK, names[index - 1]) if 1 <= index <= listed else Reading(UNCLEAR)

    if no_agent_mode.declines(text):
        return Reading(ABORT)
    if len(names) == 1 and no_agent_mode.is_yes(text):
        return Reading(PICK, names[0])
    if word in _NONE_WORDS and names:
        # "none of these" answers a question that listed candidates: with no candidates (the CME's check of a reply to a
        # parameter question, which passes only aliases) a bare no or none is a value for the parameter reader, not
        # "you misunderstood".
        return Reading(NONE)

    parts = text.split(None, 1)
    if len(parts) == 2:
        first = no_agent_mode._bare(parts[0]).lstrip("/")
        by_first = _only(name for name in names if first in (name.lower(), _leaf(name).lower()))
        if by_first is not None:
            return Reading(PICK, by_first, parts[1].strip())

    # The leaf and the full name are both offered, as a person may type either; two names that tie are unclear.
    by_key: dict[str, list[str]] = {}
    for name in names:
        for key in (name, _leaf(name)):
            by_key.setdefault(key, []).append(name)
    matched, _ = misspelt(word, by_key)
    picked = _only(name for key in matched for name in by_key[key])
    return Reading(PICK, picked) if picked is not None else Reading(UNCLEAR)


# ---- the which-command question, one text for every path ------------------------------------------------------------

def command_choice_question(request: str, choices: list[dict[str, Any]], *, sub_task: Optional[int] = None,
                         listed: Optional[int] = None, retry: str = "", ambiguous: bool = False,
                         misunderstood: bool = False, for_agent: bool = False, listing_hint: bool = False) -> str:
    """The plain, self-sufficient question: which command should run this request. *choices* are
    ``no_agent_mode.available_commands`` entries (the closest first) for a part no command matched, or, with
    *ambiguous*, the candidates of a request more than one command fits, or, with
    *misunderstood*, every command of the current context (nothing fitted); the first *listed* are numbered with their
    descriptions and the count of the rest is said. *retry* opens a question asked again.

    One candidate is not a list: it is a confirmation of that one command, answered by its name, ``yes`` or cancel.
    A person reads each command as ``utils.display_names`` names it, with the raw name in parentheses (bd fix-dxhw).
    *for_agent* is the wording an agent reads (raw names; it updates its command; the page never shows it); *listing_hint* adds
    that ``what can i do`` lists every command (the deterministic path, where the reply is read)."""
    listed = len(choices) if listed is None else min(listed, len(choices))
    subject = f"part {sub_task}" if sub_task is not None else "this request"
    lines = [f"{index}. {_choice_label(str(plan['name']), for_agent)}"
             + (f": {plan['description']}" if plan.get("description") else "")
             for index, plan in enumerate(choices[:listed], 1)]
    more = len(choices) - listed
    if more > 0:
        lines.append(f"and {more} more; the name of any command available here can be given.")
    shown = {name for name in (str(plan["name"]).rpartition("/")[2] for plan in choices)}
    if ambiguous and len(choices) == 1:
        leaf = next(iter(shown))
        name = str(choices[0]["name"])
        body = (f"Did you mean the command '{leaf}'?" if for_agent
                else f"Did you mean the command {_quoted_with_raw(name)}?")
        tail = f" Reply with its name ({leaf}) to run it, 'yes', or {no_agent_mode.DECLINE_REPLY}."
        return f"{retry}{body}{tail}" + ("" if for_agent else f" {no_agent_mode.ANSWER_ONLY_NOTE}")
    if misunderstood:
        opening = (f"I couldn't determine which available command matches {subject}: {request!r}. "
                   "If one of these applies, say which:\n")
    elif ambiguous:
        opening = (f"More than one command fits {subject}: {request!r}. "
                   + ("Choose the correct command name from these possible options and update your command:\n"
                      if for_agent else "Which one is meant?\n"))
    else:
        opening = f"No command matched {subject}: {request!r}. Which one should run it?\n"
    closing = (f"\nReply with a name or number, '{NONE_REPLY}' if none of these fits, or {no_agent_mode.DECLINE_REPLY}."
               + (" 'what can i do' lists every command." if listing_hint else "")
               + ("" if for_agent else f" {no_agent_mode.ANSWER_ONLY_NOTE}"))
    return f"{retry}{opening}" + "\n".join(lines) + closing


def _quoted_with_raw(name: str) -> str:
    """The command of "Did you mean the command ...?" for a person: its display name in quotes, then the raw name in
    parentheses (``'open book' (Library/open_book)``), left out when it is identical to the shown text
    (``display_names.with_raw``'s rule: ``'list'``)."""
    shown = display_names.display_name(name)
    return f"'{shown}'{display_names.raw_suffix(name, shown)}"


def _choice_label(name: str, for_agent: bool) -> str:
    """How a choice is named on its line: the raw name for an agent; for a person the name as a person reads it, then
    the raw name in parentheses, which a reply may still give (bd fix-dxhw): ``Open book (Library/open_book)``; the raw
    name is left out only when it is identical to the shown text (``display_names.with_raw``, the one rule)."""
    if for_agent:
        return name
    return display_names.with_raw(name, display_names.capitalised(display_names.display_name(name)))


def command_choice_payload(record: dict[str, Any]) -> dict[str, Any]:
    """The pending prompt's data (artifact ``command_choice``, ``question_kind`` "command_choice"): the same shape on every
    path. ``ambiguous`` says the choices are the candidates of a request more than one command fits (not a list of
    plans for a part none matched); ``misunderstood`` that nothing fitted and they are every command."""
    return {
        "request": record.get("request") or "",
        "sub_task": record.get("sub_task"),
        "choices": [{"name": plan["name"], "description": plan.get("description") or "",
                     "closest": bool(plan.get("closest"))} for plan in record.get("choices") or []],
        "none_reply": NONE_REPLY,
        "decline": no_agent_mode.DECLINE_REPLY,
        "ambiguous": bool(record.get("ambiguous")),
        "misunderstood": bool(record.get("misunderstood")),
    }
