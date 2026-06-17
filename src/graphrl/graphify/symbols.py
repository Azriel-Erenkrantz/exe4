"""Global symbol index used to resolve call/reference targets.

Python call resolution is undecidable in general (dynamic dispatch, monkey
patching). GRAPHIFY uses a pragmatic name-based index: exact ``self.method``
matches win, then same-module names, then any same-named definition. This is
the standard heuristic for lightweight static call graphs and is good enough to
expose the *architectural* coupling we optimise.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from graphrl.graphify.collector import CollectedModule


@dataclass(slots=True)
class SymbolIndex:
    """Lookup tables mapping names to node ids across the whole codebase."""

    by_name: dict[str, list[str]] = field(default_factory=dict)
    node_module: dict[str, str] = field(default_factory=dict)
    methods: dict[str, dict[str, str]] = field(default_factory=dict)
    module_local: dict[str, dict[str, str]] = field(default_factory=dict)
    modules: set[str] = field(default_factory=set)

    @classmethod
    def build(cls, collected: list[CollectedModule]) -> SymbolIndex:
        """Construct the index from every collected module."""
        index = cls()
        for module in collected:
            index.modules.add(module.module_name)
            index.module_local[module.module_name] = dict(module.local_defs)
            for node in module.nodes:
                index.node_module[node.id] = node.module
                if node.kind in ("function", "class"):
                    index.by_name.setdefault(node.name, []).append(node.id)
            for scope in module.scopes:
                if scope.class_name:
                    method = scope.node_id.rsplit(".", 1)[-1]
                    index.methods.setdefault(scope.class_name, {})[method] = scope.node_id
        return index

    def resolve(self, name: str, module: str, class_name: str | None, is_self: bool) -> str | None:
        """Best-effort resolution of a callee ``name`` to a node id.

        Priority: ``self.method`` in the same class → same-module definition →
        any same-named definition (deterministic by sorted id).
        """
        if is_self and class_name and name in self.methods.get(class_name, {}):
            return self.methods[class_name][name]
        local = self.module_local.get(module, {})
        if name in local:
            return local[name]
        candidates = self.by_name.get(name)
        if not candidates:
            return None
        same_module = sorted(c for c in candidates if self.node_module.get(c) == module)
        if same_module:
            return same_module[0]
        return sorted(candidates)[0]
