from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from twinshield.audit.jsonl import JsonlAudit
from twinshield.core.config import RunConfig, SourceConfig
from twinshield.core.interfaces import VideoSource
from twinshield.core.registry import lookup
from twinshield.core.types import AuditEvent, Metric
from twinshield.sources.saved import ClipWriter, SavedSource


def open_source(cfg: SourceConfig) -> VideoSource:
    return lookup("source", cfg.name)(cfg)


def run(cfg: RunConfig) -> Path:
    # build everything first so a typo in the config fails before any work is done
    raw = open_source(cfg.source)
    anonymizer = lookup("anonymizer", cfg.anonymizer.name)(cfg.anonymizer, cfg.seed)
    if any(p.attacker == "white_box" for p in cfg.probes):
        raise ValueError("the white_box attacker is not available yet")
    trained = any(p.attacker == "adaptive" for p in cfg.probes)
    if trained and cfg.source.split != "test":
        raise ValueError("trained attackers need split: test, so training video stays separate")
    evaluators = [(c, lookup("probe", c.name)(c, cfg.seed)) for c in cfg.probes]
    evaluators += [(c, lookup("utility", c.name)(c, cfg.seed)) for c in cfg.utility]

    run_id = f"{cfg.name}-{cfg.fingerprint()}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    run_dir = cfg.out_dir / run_id
    run_dir.mkdir(parents=True)
    audit = JsonlAudit(run_dir / "audit.jsonl")

    def log(kind: str, **fields) -> None:
        audit.log(AuditEvent(run_id=run_id, kind=kind, **fields))

    log("run_start", details={"config": cfg.fingerprint()})

    def hide_people(source: VideoSource, out: Path) -> VideoSource:
        writer = ClipWriter(out)
        anonymizer.prepare(source)
        for camera in source.cameras:
            if cfg.anonymizer.scope != "session":
                anonymizer.reset()
            for clip in source.clips(camera):
                where = {"camera_id": camera, "frame_ids": tuple(clip.frame_ids)}
                log("raw_read", **where)
                writer.add(anonymizer.anonymize(clip))
                log("anonymize", **where, details={"method": cfg.anonymizer.name})
        writer.close()
        return SavedSource(SourceConfig(name="saved", root=out, split="all"))

    anon = hide_people(raw, run_dir / "anon")
    if trained:
        raw_train = open_source(cfg.source.model_copy(update={"split": "train"}))
        anon_train = hide_people(raw_train, run_dir / "anon_train")

    anonymizer.close()

    metrics: list[Metric] = []
    per_person = {}
    for part, evaluator in evaluators:
        try:
            if part in cfg.probes and part.attacker == "adaptive":
                evaluator.fit(raw_train, anon_train)
            found = evaluator.evaluate(raw, anon)
        except Exception as error:
            note = f"{type(error).__name__}: {error}"
            found = [Metric(name=part.name, status="failed", higher_is_better=False, note=note)]
        metrics += found
        if getattr(evaluator, "per_person", None):
            per_person[part.name] = evaluator.per_person
        log("evaluate", details={"name": part.name, "status": [m.status for m in found]})
    log("run_end")

    results = {
        "run_id": run_id,
        # local folders are left out so results can be shared
        "config": cfg.model_dump(mode="json", exclude={"out_dir": True, "source": {"root"}}),
        "metrics": [m.model_dump(mode="json") for m in metrics],
        "audit_head": audit.head,
    }
    # has true person ids, so it is kept apart from the results
    (run_dir / "per_person.json").write_text(json.dumps(per_person), encoding="utf-8")
    (run_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return run_dir
