from __future__ import annotations

from importlib import import_module

# add new components here, a module is only imported when a config asks for it
COMPONENTS = {
    "source": {
        "saved": "twinshield.sources.saved:SavedSource",
        "wildtrack": "twinshield.sources.wildtrack:WildtrackSource",
    },
    "anonymizer": {
        "none": "twinshield.anonymizers.redact:NoOp",
        "blur": "twinshield.anonymizers.redact:Blur",
        "pixelate": "twinshield.anonymizers.redact:Pixelate",
        "solid": "twinshield.anonymizers.redact:Solid",
        "synthetic": "twinshield.anonymizers.synthetic:Synthetic",
    },
    "probe": {
        "color_reid": "twinshield.probes.reid:ColorReid",
        "osnet": "twinshield.probes.osnet:OsnetProbe",
        "trained_osnet": "twinshield.probes.trained:TrainedOsnet",
        "trajectory": "twinshield.probes.trajectory:Trajectory",
        "vlm": "twinshield.probes.vlm:VlmProbe",
    },
    "utility": {
        "motion": "twinshield.utility.motion:Motion",
        "detection": "twinshield.utility.detection:Detection",
        "coverage": "twinshield.utility.coverage:Coverage",
        "tracking": "twinshield.utility.tracking:Tracking",
    },
}


def lookup(kind: str, name: str) -> type:
    names = COMPONENTS[kind]
    if name not in names:
        raise ValueError(f"unknown {kind} '{name}', choose from: {', '.join(sorted(names))}")
    module, cls = names[name].split(":")
    try:
        return getattr(import_module(module), cls)
    except ModuleNotFoundError as error:
        if (error.name or "").startswith("twinshield"):
            raise
        raise ValueError(f"{kind} '{name}' needs the package {error.name}, see README") from error
