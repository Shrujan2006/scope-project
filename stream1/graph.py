"""AST-based dependency graph with ``observed`` / ``inferred`` edge tags.

Nodes are module names (``pkg.mod``) and symbols (``pkg.mod.func``, ``pkg.mod.Class.method``).

Edge provenance:
    observed   read directly from the code: an ``import`` of a module in the repository, a call
               to a function defined in the same module, a call to a name brought in with an
               explicit ``from x import name``.
    inferred   a heuristic: an attribute call ``obj.meth()`` is linked to ``meth`` when exactly
               one other module defines a symbol with that name.

Only Python's ``ast`` and NetworkX are needed.
"""

from __future__ import annotations

import ast
from collections import Counter

import networkx as nx


def module_name(path: str) -> str:
    parts = path[:-3].split("/") if path.endswith(".py") else path.split("/")
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _defined_symbols(tree: ast.Module, mod: str) -> dict[str, str]:
    """Map local name -> fully qualified symbol for top-level functions, classes and methods."""
    symbols: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            symbols[node.name] = f"{mod}.{node.name}"
        elif isinstance(node, ast.ClassDef):
            symbols[node.name] = f"{mod}.{node.name}"
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    symbols[f"{node.name}.{item.name}"] = f"{mod}.{node.name}.{item.name}"
    return symbols


def build_dependency_graph(files: dict[str, str]) -> nx.DiGraph:
    """Build the graph from ``{relative path: source}``. Unparseable files are skipped."""
    graph = nx.DiGraph()
    trees: dict[str, ast.Module] = {}
    for path, source in files.items():
        try:
            trees[module_name(path)] = ast.parse(source)
        except SyntaxError:
            continue

    defined = {mod: _defined_symbols(tree, mod) for mod, tree in trees.items()}
    all_symbols = {full for table in defined.values() for full in table.values()}
    by_short: dict[str, list[tuple[str, str]]] = {}
    for mod, table in defined.items():
        for local, full in table.items():
            by_short.setdefault(local.split(".")[-1], []).append((mod, full))

    def add(src: str, dst: str, kind: str, provenance: str) -> None:
        if src != dst:
            graph.add_edge(src, dst, kind=kind, provenance=provenance)

    for mod, tree in trees.items():
        graph.add_node(mod, kind="module")
        for full in defined[mod].values():
            graph.add_node(full, kind="symbol")

        imported: dict[str, str] = {}  # local name -> repo symbol it was imported as
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in trees:
                        add(mod, alias.name, "import", "observed")
            elif isinstance(node, ast.ImportFrom) and node.module in trees:
                add(mod, node.module, "import", "observed")
                for alias in node.names:
                    target = f"{node.module}.{alias.name}"
                    if target in all_symbols:
                        imported[alias.asname or alias.name] = target

        for node in tree.body:
            callers: list[tuple[str, ast.AST]] = []
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                callers.append((f"{mod}.{node.name}", node))
            elif isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        callers.append((f"{mod}.{node.name}.{item.name}", item))
            for caller, body in callers:
                for call in (n for n in ast.walk(body) if isinstance(n, ast.Call)):
                    func = call.func
                    if isinstance(func, ast.Name):
                        if func.id in defined[mod]:
                            add(caller, defined[mod][func.id], "call", "observed")
                        elif func.id in imported:
                            add(caller, imported[func.id], "call", "observed")
                    elif isinstance(func, ast.Attribute):
                        others = [full for m, full in by_short.get(func.attr, []) if m != mod]
                        if len(others) == 1:
                            add(caller, others[0], "call", "inferred")
    return graph


def provenance_counts(graph: nx.DiGraph) -> dict[str, int]:
    counts = Counter(data["provenance"] for _, _, data in graph.edges(data=True))
    return {"observed": counts.get("observed", 0), "inferred": counts.get("inferred", 0)}


def affected_by(graph: nx.DiGraph, changed: list[str]) -> dict[str, str]:
    """Nodes that depend (directly or transitively) on a changed symbol, with provenance.

    A dependent is ``observed`` only if every edge on the path found is observed.
    """
    reverse = graph.reverse(copy=False)
    result: dict[str, str] = {}
    for start in changed:
        if start not in reverse:
            continue
        seen = {start: "observed"}
        frontier = [start]
        while frontier:
            node = frontier.pop()
            for nxt in reverse.successors(node):
                edge = graph.edges[nxt, node]["provenance"]
                prov = "observed" if seen[node] == "observed" and edge == "observed" else "inferred"
                if nxt not in seen or (seen[nxt] == "inferred" and prov == "observed"):
                    seen[nxt] = prov
                    frontier.append(nxt)
        for node, prov in seen.items():
            if node != start and result.get(node) != "observed":
                result[node] = prov
    return result
