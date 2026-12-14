"""Read-only, time-scoped scene graphs from retained measurement events."""

import json
import math
import re
from importlib.resources import files
from itertools import combinations, groupby
from pathlib import Path
from time import time

from .episodes import Episodes
from .memory import EXCLUDED
from .tracking import Box

KINDS = (
    "appeared",
    "seen",
    "moved",
    "missing",
    "recovered",
    "track_lost",
    "reappeared",
    "long_return",
    "uncertain",
)


def relations(a: Box, b: Box) -> list[str]:
    """Image-plane relationships from a to b. Coordinates are half-open."""
    x, y, r, d = a
    u, v, s, t = b
    result = []
    if r <= u:
        result.append("left of")
    elif x >= s:
        result.append("right of")
    if d <= v:
        result.append("above")
    elif y >= t:
        result.append("below")
    if not result:
        if a != b and x >= u and r <= s and y >= v and d <= t:
            result.append("inside")
        elif a != b and u >= x and s <= r and v >= y and t <= d:
            result.append("contains")
        else:
            result.append("overlaps")
    return result


def graph(events: list[dict]) -> dict:
    if not events or len({(e["session"], e["source_s"], e["at_utc"]) for e in events}) != 1:
        raise ValueError("A scene must use exactly one memory update")
    first = events[0]
    nodes = [e for e in events if e["box"] is not None]
    edges = [
        dict(subject=a["object_id"], target=b["object_id"], relations=relations(a["box"], b["box"]))
        for a, b in combinations(nodes[:32], 2)
    ]
    return dict(
        session=first["session"],
        source_s=first["source_s"],
        at_utc=first["at_utc"],
        nodes=nodes,
        edges=edges,
        edges_limited=len(nodes) > 32,
        events=[e for e in events if e["box"] is None],
    )


def query(
    store: Episodes,
    *,
    label: str | None = None,
    object_id: int | None = None,
    session: str | None = None,
    at: float | None = None,
    kind: str | None = None,
    limit: int = 1,
    question: str | None = None,
) -> list[dict]:
    if not 1 <= limit <= 1000:
        raise ValueError("Use a scene limit of 1–1000 updates")
    if at is not None and (not session or not math.isfinite(at) or at < 0):
        raise ValueError("--at requires a session and a finite nonnegative source time")
    if question:
        match = re.fullmatch(
            r"where was (?:my |the )?([\w -]+?) last seen\??", question.strip(), re.I
        )
        if not match or label or object_id is not None or kind or limit != 1:
            raise ValueError(
                "Use a question like 'Where was my backpack last seen?' without other object filters"
            )
        label = match[1].strip()
    if kind and kind not in KINDS:
        raise ValueError("Unknown event kind")
    # Filter anchors before fetching the other co-measured objects. A shared
    # source timestamp alone cannot join different sessions or separate writes.
    predicate = [
        "o.expires>:now",
        "lower(trim(o.label)) NOT IN (" + ",".join(f":skip{i}" for i in range(len(EXCLUDED))) + ")",
    ]
    params: dict[str, object] = {f"skip{i}": s for i, s in enumerate(sorted(EXCLUDED))}
    params.update(now=time(), limit=limit)
    visible = " AND ".join(predicate)
    for name, value, condition in (
        ("label", label, "o.label=:label COLLATE NOCASE"),
        ("oid", object_id, "e.object_id=:oid"),
        ("session", session, "e.session=:session"),
        ("at", at, "e.source_s<=:at"),
        ("kind", kind, "e.kind=:kind"),
    ):
        if value is not None:
            predicate.append(condition)
            params[name] = value
    if not kind and (label or object_id is not None):
        predicate.append("e.box IS NOT NULL")
    sql = f"""WITH updates AS (
        SELECT e.session,e.source_s,e.at_utc,MAX(e.seq) AS latest FROM events e
        JOIN objects o ON o.id=e.object_id WHERE {" AND ".join(predicate)}
        GROUP BY e.session,e.source_s,e.at_utc ORDER BY latest DESC LIMIT :limit)
        SELECT e.*,o.label,u.latest FROM updates u JOIN events e
        USING(session,source_s,at_utc) JOIN objects o ON o.id=e.object_id
        WHERE {visible} ORDER BY u.latest DESC,e.seq LIMIT 10001"""
    raw = store.db.execute(sql, params).fetchall()
    if len(raw) > 10000:
        raise ValueError("Too many events for one export. Reduce --limit")
    snapshots = []
    for _, group in groupby(raw, key=lambda row: row["latest"]):
        events = []
        for row in group:
            item = dict(row)
            del item["latest"]
            item["box"] = json.loads(item["box"]) if item["box"] else None
            item["selected"] = (
                (label is None or item["label"].casefold() == label.casefold())
                and (object_id is None or item["object_id"] == object_id)
                and (kind is None or item["kind"] == kind)
            )
            events.append(item)
        snap = graph(events)
        if label or object_id is not None:
            for node in snap["nodes"]:
                if node["selected"]:
                    node["relative_to"] = [
                        dict(
                            id=b["object_id"],
                            label=b["label"],
                            relations=relations(node["box"], b["box"]),
                        )
                        for b in snap["nodes"][:32]
                        if b["object_id"] != node["object_id"]
                    ]
                    if question:
                        context = ", ".join(
                            f"{' and '.join(edge['relations'])} {edge['label']} #{edge['id']}"
                            for edge in node["relative_to"][:3]
                        )
                        position = f" ({context})" if context else ""
                        node["answer"] = (
                            f"{node['label']} #{node['object_id']} was last measured at "
                            f"{node['source_s']:.3f} s in this session, box {node['box']}{position}."
                        )
        snapshots.append(snap)
    return snapshots


def export(scenes: list[dict], path: Path) -> None:
    if path.suffix.lower() != ".html":
        raise ValueError("Choose a new .html file for the scene viewer")
    template = files("perceptloop").joinpath("scene.html").read_text(encoding="utf-8")
    payload = json.dumps(scenes, allow_nan=False).replace("<", r"\u003c")
    with path.open("x", encoding="utf-8") as f:
        f.write(template.replace("__SCENES__", payload))
