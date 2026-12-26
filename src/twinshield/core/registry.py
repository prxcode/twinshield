from __future__ import annotations

from importlib import import_module

# add the module of a new component here
MODULES = (
    "twinshield.sources.saved",
    "twinshield.sources.wildtrack",
    "twinshield.anonymizers.redact",
    "twinshield.probes.reid",
    "twinshield.probes.osnet",
    "twinshield.utility.motion",
    "twinshield.utility.detection",
)

_classes: dict[tuple[str, str], type] = {}


def register(kind: str, name: str):
    def add(cls: type) -> type:
        if (kind, name) in _classes:
            raise ValueError(f"{kind} '{name}' is already registered")
        _classes[kind, name] = cls
        return cls

    return add


def lookup(kind: str, name: str) -> type:
    for module in MODULES:
        import_module(module)
    if (kind, name) not in _classes:
        known = ", ".join(sorted(n for k, n in _classes if k == kind))
        raise ValueError(f"unknown {kind} '{name}', choose from: {known}")
    return _classes[kind, name]
