"""The command sequence that reaches a context the caller is not in.

The agent tool refuses a command name that belongs to some other context. Naming
that context is not enough: ``go_up`` and ``reset_context`` only climb, and the
command the caller just attempted often lives *down* from here (``find_item``
is reached from global by ``open_item_explorer``). This module turns the declarations
the workflow already made into that sequence, and names the parameters a step
cannot fill in.

Nothing here navigates. A misnamed command must not move the workflow.
"""
from __future__ import annotations

import heapq
import logging
from dataclasses import dataclass

from typing import Iterable, Iterator

import fastworkflow
from fastworkflow.core.command_context_model import CommandContextModel
from fastworkflow.core.command_declarations import declared_descend
from fastworkflow.core.command_routing import RoutingRegistry
from fastworkflow.core.entry_declarations import declared_occupiable

logger = logging.getLogger(__name__)

#: ``go_up`` is tried before ``reset_context`` when both cost the same, because
#: ``go_up`` is the move that lands on the live parent. ``reset_context`` still
#: wins when it is shorter (two climbs versus one reset).
_KIND_ORDER = {"ascend": 0, "descend": 1, "reset": 2}


def display_context_name(context: str) -> str:
    return "global" if context == "*" else context


@dataclass(frozen=True)
class DescendEdge:
    """One command that enters ``target`` when run from ``source``."""

    source: str
    command: str
    target: str
    needs: tuple[str, ...] = ()


@dataclass(frozen=True)
class NavStep:
    """One command on a path, and why it may not be runnable as written."""

    command: str
    enters: str
    needs: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Move:
    command: str
    target: str
    needs: tuple[str, ...]
    kind: str


_CURRENT = object()


def live_chain(workflow, record: object = _CURRENT) -> Iterator[tuple[object, str]]:
    """THE climb (bd fix-ftdl.3): ``(record, context name)`` for *record* (default: the current position) and each
    record that encloses it, nearest first, up to and including the root. Every lookup path reads it.

    Lazy: ``workflow.get_parent`` is asked for the next record only when the reader needs it. The root and a repeat are
    both found by identity: the chain ends at the root record (``is workflow.root``), and a parent already on the chain
    ends it, so a nested record of the same class as an enclosing one keeps the rest of the chain. A parent of None
    ends it early: the lookup goes straight to the global commands. In a workflow with a root, a record that is not the
    root whose context has no ``get_parent`` raises ``MissingGetParentError`` from ``Workflow.get_parent``, naming the
    context, the file and the method; no reader catches it. A record of None is the global scope and has no chain.
    """
    if record is _CURRENT:
        record = workflow._current_command_context
    root = workflow.root
    seen: set[int] = set()
    while record is not None and id(record) not in seen:
        seen.add(id(record))
        yield record, fastworkflow.Workflow.get_command_context_name(record)
        if record is root:
            return
        record = workflow.get_parent(record)


def live_context_chain(workflow) -> tuple[str, ...]:
    """The contexts ``go_up`` will actually visit, current first, global last: the names of ``live_chain``, each once.

    The hierarchy file lists every parent a context *may* have. ``go_up`` follows
    the object in hand, which has one parent. A path that climbed a parent the
    live object does not have would send the caller the wrong way.
    """
    names = tuple(dict.fromkeys(name for _, name in live_chain(workflow)))
    return (*names, "*") if names[-1:] != ("*",) else names


def live_route_chain(workflow) -> tuple[str, ...]:
    """The context name of each record ``go_up`` visits, current first, global last: ``live_chain`` with no dedupe.

    A record nested in a record of its own context appears once per record (``("Member", "Member", "Library",
    "*")``), so a route plan counts one ``go_up`` per record. ``plan_navigation`` reads it; ``live_context_chain``
    keeps the names once each for the readers that want contexts, not positions.
    """
    names = tuple(name for _, name in live_chain(workflow))
    return (*names, "*") if names[-1:] != ("*",) else names


def lookup_scopes(workflow_folderpath: str, context_names: Iterable[str]) -> tuple[str, ...]:
    """The planning command scopes of the lookup path (3.9) that visits *context_names*, in order.

    Each context is followed by its bases in ``CommandContextModel`` order, transitively; a scope
    already on the path is skipped; ``""`` (the root) ends it. Without a readable model the
    bases are none. ``workflow_agent.planning_scopes`` reads the path here.
    """
    base_contexts: dict[str, tuple[str, ...]] = {}
    if workflow_folderpath:
        try:
            base_contexts = CommandContextModel.load_base_contexts(workflow_folderpath)
        except Exception as error:  # noqa: BLE001 - carry on without bases
            logger.warning(f"planning_scopes: could not load CommandContextModel for {workflow_folderpath}: "
                           f"{type(error).__name__}: {error}")
    scopes: list[str] = []
    seen: set[str] = set()

    def add_with_bases(ctx_name: str) -> None:
        if not ctx_name or ctx_name == "*":
            return
        if ctx_name not in seen:
            seen.add(ctx_name)
            scopes.append(ctx_name)
        for base in base_contexts.get(ctx_name, ()):
            if base and base != "*" and base not in seen:
                seen.add(base)
                scopes.append(base)

    for name in context_names:
        add_with_bases(name)
    scopes.append("")
    return tuple(scopes)


@dataclass(frozen=True)
class LookupScope:
    """One scope of the exact-name path (design 3.9): a context, and the record a command there runs on.

    ``record`` is the object the command runs on: the current object for its own context and
    bases, the enclosing record for that record's context and bases, and the root object for
    the global scope ``*``.
    """

    context_name: str
    record: object | None


def exact_name_scopes(workflow) -> tuple[LookupScope, ...]:
    """The scopes an exact command name is looked up in, nearest first (design 3.9, "The path").

    The current object's context, then its bases (``CommandContextModel.ordered_base_contexts``,
    transitively), then each record on the LIVE chain (``workflow.get_parent``) with its bases, up to
    and including the root object, then the global scope ``*``. A scope already on the path is
    skipped, and ``*`` listed as a base is the global scope at the end. The records are ``live_chain``'s.
    With no current object there is only the global scope.
    """
    folder = getattr(workflow, "folderpath", None)
    root = workflow.root
    records = [(name, record) for record, name in live_chain(workflow)]

    model = None
    if folder and records:
        try:
            model = fastworkflow.RoutingRegistry.get_definition(folder).context_model
        except Exception:  # noqa: BLE001 - without a model the scopes are the contexts alone
            logger.debug("exact-name lookup: no context model for %s", folder, exc_info=True)

    scopes: list[LookupScope] = []
    seen: set[str] = set()

    def add(context_name: str, record: object) -> None:
        if context_name and context_name != "*" and context_name not in seen:
            seen.add(context_name)
            scopes.append(LookupScope(context_name, record))

    for context_name, record in records:
        add(context_name, record)
        if model is not None:
            for base in model.ordered_base_contexts(context_name):
                add(base, record)
    scopes.append(LookupScope("*", root))
    return tuple(scopes)


def scope_command_names(workflow_folderpath: str, context_name: str) -> tuple[str, ...]:
    """The qualified command names a scope offers to a name a user or an agent writes: its commands, inherited ones
    and planning commands. A command with no ``Signature`` (a startup command) runs only as an action, so no name
    reaches it (``CommandDirectory.runs_only_as_action``)."""
    crd = fastworkflow.RoutingRegistry.get_definition(workflow_folderpath)
    return tuple(sorted(name for name in {*crd.get_command_names(context_name),
                                          *crd.get_planning_command_names(context_name)}
                        if not crd.command_directory.runs_only_as_action(name)))


def token_names_command(token: str, name: str) -> bool:
    """Whether a typed command token names *name*: a qualified token must match the whole name."""
    return token.lower() == (name if "/" in token else name.split("/")[-1]).lower()


def command_on_path(workflow, token: str) -> tuple[LookupScope, tuple[str, ...]] | None:
    """The nearest scope on the exact-name path that has a command the token names, with those names.

    The names are the matching qualified names within that one scope: one, unless the token is
    ambiguous there. The caller answers a framework core command name first (it is always in the
    current scope); this lookup does not know the core set. None when no scope names the token.
    """
    folder = getattr(workflow, "folderpath", None)
    if not token or not isinstance(folder, str) or not folder:
        return None
    for scope in exact_name_scopes(workflow):
        names = scope_command_names(folder, scope.context_name)
        hits = tuple(name for name in names if token_names_command(token, name))
        if hits:
            return scope, hits
    return None


#: A node of the route graph: ``(context name, climb position)``. A position of -1 is the context by name (where a
#: descend lands); a context that is on the live chain once is that same node, so a chain with no repeat plans as it
#: always did. A context the chain holds more than once has one node per record (its index on the chain) and a name node.
_Node = tuple[str, int]


def _route_graph(
    current: str,
    live_chain: tuple[str, ...],
    edges: tuple[DescendEdge, ...] | list[DescendEdge],
) -> tuple[dict[_Node, list[tuple[_Node, _Move]]], dict[str, list[_Node]], _Node]:
    """The moves from each node (with the node each lands on), the climb nodes of each name (nearest first), and the
    start node."""
    if not live_chain or live_chain[0] != current:
        live_chain = (current, "*") if current != "*" else ("*",)

    repeated = {name for name in live_chain if live_chain.count(name) > 1}
    positions = [(name, index if name in repeated else -1) for index, name in enumerate(live_chain)]
    climbs: dict[str, list[_Node]] = {}
    for node in positions:
        climbs.setdefault(node[0], []).append(node)

    graph: dict[_Node, list[tuple[_Node, _Move]]] = {}

    def add(source: _Node, target: _Node, move: _Move) -> None:
        graph.setdefault(source, []).append((target, move))

    for here, parent in zip(positions, positions[1:]):
        add(here, parent, _Move("go_up", parent[0], (), "ascend"))

    nodes: set[_Node] = set(positions)
    for edge in edges:
        nodes.add((edge.source, -1))
        nodes.add((edge.target, -1))
        if edge.source == edge.target:
            continue
        move = _Move(edge.command, edge.target, edge.needs, "descend")
        # every climb position of a context offers its descend edges, and so does the context by name
        for source in {(edge.source, -1), *climbs.get(edge.source, ())}:
            nodes.add(source)
            add(source, (edge.target, -1), move)
    global_node: _Node = ("*", -1)
    for node in nodes:
        if node[0] != "*":
            add(node, global_node, _Move("reset_context", "*", (), "reset"))

    for source in graph:
        graph[source].sort(key=lambda pair: (
            len(pair[1].needs),
            _KIND_ORDER[pair[1].kind],
            pair[1].command,
        ))
    return graph, climbs, positions[0]


def plan_navigation(
    current: str,
    targets: list[str],
    live_chain: tuple[str, ...],
    edges: tuple[DescendEdge, ...] | list[DescendEdge],
) -> dict[str, tuple[NavStep, ...] | None]:
    """Shortest command sequence from ``current`` to each target.

    *live_chain* is the context name of each record ``go_up`` visits, current first (``live_route_chain``). A context
    on it more than once (a record nested in a record of its own context) is one climb position per record, each
    offering the context's descend edges, so the route counts one ``go_up`` per record. A target name is reached at
    the cheapest of its climb positions (nearest first) or where a descend lands.

    Cost is the number of commands, then the number of parameters those commands
    cannot fill in, then the number of ``reset_context`` steps. An empty tuple
    means the caller is already there. ``None`` means nothing declared reaches it.
    """
    graph, climbs, start = _route_graph(current, live_chain, edges)

    best: dict[_Node, tuple[int, int, int]] = {start: (0, 0, 0)}
    prev: dict[_Node, tuple[_Node, _Move] | None] = {start: None}
    heap: list[tuple[int, int, int, _Node]] = [(0, 0, 0, start)]
    while heap:
        steps, caveats, resets, node = heapq.heappop(heap)
        if (steps, caveats, resets) != best.get(node):
            continue
        for target_node, move in graph.get(node, ()):
            cand = (
                steps + 1,
                caveats + len(move.needs),
                resets + (1 if move.kind == "reset" else 0),
            )
            if target_node not in best or cand < best[target_node]:
                best[target_node] = cand
                prev[target_node] = (node, move)
                heapq.heappush(heap, (*cand, target_node))

    planned: dict[str, tuple[NavStep, ...] | None] = {}
    for target in targets:
        reached = [node for node in (*climbs.get(target, ()), (target, -1)) if node in best]
        if not reached:
            planned[target] = None
            continue
        node = min(reached, key=lambda candidate: best[candidate])   # min keeps the first of equals: nearest first
        steps_rev: list[NavStep] = []
        while prev[node] is not None:
            source, move = prev[node]
            steps_rev.append(NavStep(move.command, move.target, move.needs))
            node = source
        steps_rev.reverse()
        planned[target] = tuple(steps_rev)
    return planned


def navigation_steps_to_context(workflow, current: str, target: str) -> str | None:
    """The command sequence to reach *target* from *current*, or None if undeclared.

    Returns an empty string when *current* is already *target*. Returns ``None``
    when no path exists.
    """
    if current == target:
        return ""
    try:
        chain = live_route_chain(workflow)
        edges = collect_descend_edges(workflow.folderpath)
        path = plan_navigation(current, [target], chain, edges).get(target)
    except Exception:
        logger.debug("navigation steps not computed", exc_info=True)
        return None
    if path is None:
        return None
    if not path:
        return ""
    return ", then ".join(_format_step(step) for step in path)


def render_unavailable_command(
    token: str,
    current: str,
    homes: list[str],
    paths: dict[str, tuple[NavStep, ...] | None],
    edges: tuple[DescendEdge, ...] | list[DescendEdge] = (),
) -> str:
    """The refusal the agent tool raises.

    When ``token`` is a command that enters some context, and a command of the
    current context enters that same context, that command is named first. The
    caller wanted the context, not the command: climbing out to run ``token``
    from its home is the long way round, and a weak model told only "go_up"
    tends to loop.
    """
    current_label = display_context_name(current)
    home_labels = ", ".join(repr(display_context_name(home)) for home in homes)
    text = (
        f"Command {token!r} is not available in the current context "
        f"{current_label!r}. It is available in: {home_labels}."
    )
    sentences = _in_context_entries(token, current, edges)
    alternative = bool(sentences)
    for home in homes:
        label = display_context_name(home)
        path = paths.get(home)
        if path is None:
            sentences.append(
                f"No declared navigation path from {current_label!r} to {label!r}."
            )
        elif not path:
            sentences.append(
                f"{label!r} is the current context. Retry {token!r}."
            )
        else:
            rendered = ", then ".join(_format_step(step) for step in path)
            lead = "Otherwise, from here" if alternative else "From here"
            sentences.append(
                f"{lead} to {label!r}: {rendered}. Then retry {token!r}."
            )
    return text + " " + " ".join(sentences)


def _command_tail(command: str) -> str:
    return command.split("/")[-1].lower()


def _in_context_entries(
    token: str,
    current: str,
    edges: tuple[DescendEdge, ...] | list[DescendEdge],
) -> list[str]:
    """One sentence per context ``token`` enters that a command here also enters."""
    wanted = _command_tail(token.lstrip("/"))
    targets = sorted({
        edge.target for edge in edges
        if _command_tail(edge.command) == wanted and edge.target != current
    })
    current_label = display_context_name(current)
    sentences = []
    for target in targets:
        local = sorted(
            (edge for edge in edges
             if edge.source == current and edge.target == target
             and _command_tail(edge.command) != wanted),
            key=lambda edge: (len(edge.needs), edge.command),
        )
        if not local:
            continue
        label = display_context_name(target)
        runs = " or ".join(_format_entry(edge) for edge in local)
        sentence = (
            f"To open {label!r} from here, run {runs} instead of {token!r}; "
            f"that is how you enter {label!r} from {current_label!r}."
        )
        sentences.append(sentence)
    return sentences


def _format_entry(edge: DescendEdge) -> str:
    """``command name=<name> ...`` with every value the edge needs."""
    return edge.command + "".join(f" {name}=<{name}>" for name in edge.needs)


def unavailable_command_message(
    workflow, token: str, current: str, homes: list[str],
) -> str:
    """Path from ``workflow``'s current context to each context that has ``token``."""
    edges: tuple[DescendEdge, ...] = ()
    try:
        chain = live_route_chain(workflow)
        edges = collect_descend_edges(workflow.folderpath)
        paths = plan_navigation(current, homes, chain, edges)
    except Exception:
        logger.debug("navigation path not computed", exc_info=True)
        paths = {home: None for home in homes}
    return render_unavailable_command(token, current, homes, paths, edges)


def home_contexts(workflow, token: str) -> list[str]:
    """The most specific contexts that define the command ``token`` (short or qualified).

    Planning commands count as commands here, as they do for the agent: a planning
    command is refused from a context it is not runnable in, and named by the same
    refusal. A context another home context inherits from is a base, not somewhere to
    navigate to, so only the most specific ones are named.
    """
    app = fastworkflow.RoutingRegistry.get_definition(workflow.folderpath)
    wanted = token.lower()
    homes = {context for context, names in app.contexts.items()
             if any(wanted == (name if "/" in token else name.split("/")[-1]).lower()
                    for name in (*names, *app.get_planning_command_names(context)))}
    inherited = set().union(*(app.context_model.inherited_base_contexts(c) for c in homes))
    return sorted(homes - inherited)


def code_path(workflow, command: str) -> list[str] | None:
    """The moves code makes to reach a home of ``command``, or None when it must not.

    The same planner as the refusal text (``unavailable_command_message``). Only
    one shortest path, to one home, whose moves need no value (``go_up``,
    ``reset_context``, an opener with no parameters): anything else is the agent's.
    """
    try:
        current = workflow._current_command_context_name
        homes = home_contexts(workflow, command)
        paths = plan_navigation(current, homes, live_route_chain(workflow),
                                collect_descend_edges(workflow.folderpath))
    except Exception:
        logger.debug("code path not computed", exc_info=True)
        return None
    found = [path for path in paths.values() if path]
    shortest = [path for path in found if len(path) == min(map(len, found))] if found else []
    if len(shortest) != 1 or any(step.needs for step in shortest[0]):
        return None
    return [step.command.split("/")[-1] for step in shortest[0]]


def enters_current_context(workflow, token: str, current: str) -> bool:
    """Whether ``token`` is a command that enters ``current``, the context the agent is in."""
    try:
        edges = collect_descend_edges(workflow.folderpath)
    except Exception:
        logger.debug("descend edges unread", exc_info=True)
        return False
    return any(edge.target == current
               and edge.command.split("/")[-1].lower() == token.lower()
               for edge in edges)


#: How the refusal for entering the context the agent is in begins: nothing ran.
ALREADY_IN_CONTEXT = "You are already in context"


def render_already_in_context(token: str, current: str, workflow) -> str:
    """The refusal for a command that enters the context the agent is already in.

    Told only "not available here, go_up", a weak model goes up and enters the
    same context again, over and over. Say it is already there, and what it can
    run there instead.
    """
    from fastworkflow.core.context_identity import context_clause_for

    label = display_context_name(current)
    instance = context_clause_for(workflow).partition(" ")[2]
    try:
        names = RoutingRegistry.get_definition(workflow.folderpath).get_command_names(current)
        commands = sorted({name.split("/")[-1] for name in names} - {"wildcard"})
    except Exception:
        logger.debug("commands of %r unread", current, exc_info=True)
        commands = []
    text = f"{ALREADY_IN_CONTEXT} {label!r}" + (f" ({instance})" if instance else "")
    text += f": {token!r} is how you enter it."
    if commands:
        text += f" To work on it, run one of its commands: {', '.join(commands)}."
    text += f" To open a different one, go_up first, then retry {token!r}."
    return text


def collect_descend_edges(workflow_folderpath: str) -> tuple[DescendEdge, ...]:
    """The navigation edges, declared by ``@descends_to`` on each command and nothing else.

    Every edge is unconditional: a ``@descends_to`` command enters its context whenever it runs. The
    parameters the command needs to run come from its required ``Input`` fields (``needs``), as
    ``_required_parameters`` reads them (design 3.15). A context
    class's ``enter_command`` is no longer read; it is a load error (``entry_declarations``).
    """
    try:
        routing = RoutingRegistry.get_definition(workflow_folderpath)
        contexts: dict[str, list[str]] = dict(routing.contexts)
    except Exception:
        logger.debug("routing definition unread", exc_info=True)
        return ()

    effects, occupiable = _navigation_effects(workflow_folderpath)
    raw: dict[tuple[str, str, str], _RawEdge] = {}

    for command_key, effect in effects.items():
        sources = _contexts_for_command_key(command_key, contexts)
        for target in effect.declared_targets():
            if not _enterable(target, occupiable):
                continue
            for source in sources:
                if source == target:
                    continue
                shown = _shown_command(source, command_key, contexts)
                _put(raw, _RawEdge(source, shown, command_key, target))

    schema: dict[str, tuple[str, ...] | None] = {}
    edges: dict[tuple[str, str, str], DescendEdge] = {}
    for record in raw.values():
        if record.routing_name not in schema:
            schema[record.routing_name] = _required_parameters(routing, record.routing_name)
        key = (record.source, record.command, record.target)
        edges[key] = DescendEdge(
            record.source, record.command, record.target, tuple(schema[record.routing_name] or ()))
    return tuple(edges.values())


def entering_commands(workflow_folderpath: str, context_name: str) -> list[str]:
    """The commands that enter *context_name*, as a hint shows them: the name, then the values it needs.

    Read from the descend edges, so a command's parameters are the ones its ``Input`` declares
    (``get_todo_list <id>``). Empty when no command declares that it enters the context.
    """
    try:
        edges = collect_descend_edges(workflow_folderpath)
    except Exception:
        logger.debug("entering commands unread for %r", context_name, exc_info=True)
        return []
    shown = {
        " ".join([edge.command, *(f"<{name}>" for name in edge.needs)])
        for edge in edges
        if edge.target == context_name
    }
    return sorted(shown)


def context_entry_commands(workflow_folderpath: str) -> frozenset[str]:
    """The commands that only enter a context: each declares ``@descends_to`` a context other than the ones it runs in
    (the command of a descend edge, ``collect_descend_edges``) and takes no required input (``_required_parameters``
    read the signature and found none). Such a command does nothing about what a request asks except move the workflow,
    so a request is never routed to one by meaning (``resolution.part_intent`` leaves them out of the remote decision
    model's options). A command that moves within its own context (to another record of the same class) enters no
    context and is not one. A command whose signature cannot be read is not counted. The framework's own navigation
    commands are core commands, left out elsewhere."""
    effects, _ = _navigation_effects(workflow_folderpath)
    if not effects:
        return frozenset()
    routing = RoutingRegistry.get_definition(workflow_folderpath)
    contexts: dict[str, list[str]] = dict(routing.contexts)
    return frozenset(name for name, effect in effects.items()
                     if _required_parameters(routing, name) == ()
                     and any(target not in _contexts_for_command_key(name, contexts)
                             for target in effect.declared_targets()))


@dataclass(frozen=True)
class _RawEdge:
    source: str
    command: str
    routing_name: str
    target: str


def _put(raw: dict[tuple[str, str, str], _RawEdge], record: _RawEdge) -> None:
    key = (record.source, record.command, record.target)
    existing = raw.get(key)
    if existing is None:
        raw[key] = record
        return
    raw[key] = _RawEdge(
        record.source,
        record.command,
        existing.routing_name or record.routing_name,
        record.target,
    )


@dataclass(frozen=True)
class _DeclaredDescend:
    """A command's ``@descends_to`` declaration."""

    target: str

    def declared_targets(self) -> tuple[str, ...]:
        return (self.target,)


def _declared_descend(routing, command_name: str) -> _DeclaredDescend | None:
    """The ``@descends_to`` a command declares on its response-generator class, or None.

    The class is read through the same routing lookup as the other command
    facts. The command always descends.
    """
    try:
        module = routing.get_command_class(
            command_name, fastworkflow.ModuleType.RESPONSE_GENERATION_INFERENCE)
    except Exception:
        logger.debug("descend declaration unread for %r", command_name, exc_info=True)
        return None
    declared = declared_descend(module)
    if declared is None:
        return None
    return _DeclaredDescend(declared)


def _navigation_effects(workflow_folderpath: str):
    """The ``@descends_to`` commands and the ``occupiable`` contexts of a workflow.

    Both are read from the workflow's own classes: ``occupiable`` on a context's
    callback class, ``@descends_to`` on a command's response-generator class. A
    context or command that declares nothing is absent from the result.
    """
    effects: dict = {}
    occupiable: dict = {}
    try:
        routing = RoutingRegistry.get_definition(workflow_folderpath)
    except Exception:
        logger.debug("routing definition unread", exc_info=True)
        return effects, occupiable
    for context_name, names in routing.contexts.items():
        declared = declared_occupiable(workflow_folderpath, context_name)
        if declared is not None:
            occupiable[context_name] = declared
        for name in names:
            descend = _declared_descend(routing, name)
            if descend is not None:
                effects[name] = descend
    return effects, occupiable


def _enterable(context_name: str, occupiable: dict[str, bool | None]) -> bool:
    """A context declared ``occupiable = False`` is a mixin, not a place."""
    return occupiable.get(context_name) is not False


def _contexts_for_command_key(
    command_key: str, contexts: dict[str, list[str]],
) -> tuple[str, ...]:
    """Contexts whose command list contains this routing name."""
    return tuple(name for name, names in contexts.items() if command_key in names)


def _shown_command(
    source: str, routing_name: str, contexts: dict[str, list[str]],
) -> str:
    """Short name, unless this context has two commands with that tail."""
    short = routing_name.split("/")[-1]
    collisions = [
        name for name in contexts.get(source, ())
        if name.split("/")[-1] == short
    ]
    if len(collisions) <= 1:
        return short
    if routing_name in collisions:
        return routing_name
    return collisions[0]


def _required_parameters(routing, command_name: str) -> tuple[str, ...] | None:
    """Input fields with no default. ``None`` when the signature cannot be read.

    ``None`` keeps the declaration's placeholders. An empty tuple means the
    signature was read and the command can be invoked with no arguments, which
    is a different fact from not having looked.
    """
    try:
        model = routing.get_command_class(
            command_name, fastworkflow.ModuleType.COMMAND_PARAMETERS_CLASS)
    except Exception:
        logger.debug("parameters unread for %r", command_name, exc_info=True)
        return None
    fields = getattr(model, "model_fields", None)
    if not fields:
        return ()
    required = []
    for name, field in fields.items():
        is_required = getattr(field, "is_required", None)
        if callable(is_required) and is_required():
            required.append(name)
    return tuple(required)


def _format_step(step: NavStep) -> str:
    text = step.command
    if step.needs:
        text += "".join(f" <{name}>" for name in step.needs)
        text += " (" + "; ".join(f"needs {name}" for name in step.needs) + ")"
    return text
