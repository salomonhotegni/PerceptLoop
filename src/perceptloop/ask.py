"""Free-form questions about one memory database, answered by a language model the user chooses.

Only a text extract of retained records leaves the machine: labels, IDs, times, boxes and
scores. Descriptors are never read. Provider SDKs are optional imports, and every provider
uses the caller's own credentials.
"""

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from itertools import combinations
from time import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from .core import EXCLUDED
from .episodes import Episodes
from .scene import relations

PROVIDERS = ("bedrock", "anthropic", "openai")
MODELS = {"bedrock": "global.amazon.ergo-1.0", "anthropic": "claude-opus-5-6"}
# Current Claude models that accept an explicit effort and server-side refusal fallbacks.
FALLBACKS = frozenset(
    (
        "claude-fable-5-2",
        "claude-fable-5-1",
        "claude-opus-5-6",
        "claude-opus-5-5",
        "claude-opus-5",
        "claude-sonnet-5-6",
        "claude-sonnet-5-5",
    )
)
OPENAI_URL = "https://api.openai.com/v1"
LOOPBACK = frozenset(("localhost", "127.0.0.1", "::1"))
MAX_TOKENS = 16000
TIMEOUT = 600
SAMPLES = 24
NODES = 16
OBJECTS = 1000

AWS_SETUP = (
    "No AWS credentials found. Configure them with 'aws configure' or 'aws sso login', "
    "choose a profile with --aws-profile or AWS_PROFILE, or put a Bedrock API key in "
    "AWS_BEARER_TOKEN_BEDROCK. To use another provider, pass --provider anthropic or openai."
)
ANTHROPIC_SETUP = "Run 'ant auth login' or set ANTHROPIC_API_KEY."

SYSTEM = """You answer questions about what a PerceptLoop camera session recorded. \
PerceptLoop detects and tracks objects in video and keeps a local memory of them. \
You get an extract of that memory, then a question.

Answer from the records only. If they do not contain the answer, say so. Name objects \
with their label and ID, like "cup #4". Give times as t, and add the clock time when the \
question asks for a time of day. Keep the answer short unless the question asks for a list \
or a timeline.

How to read the records:
- Times: t is seconds on a session's source clock (video time for a file, elapsed time \
for a camera). Each session restarts its clock. Clock times are when frames were \
processed, in local time.
- Boxes are [x1, y1, x2, y2] in image pixels from the top-left corner. Relations such as \
"left of" or "overlaps" compare rectangles in the image. They do not prove physical \
contact or distance.
- Events: appeared = a new object entered memory. moved = two consecutive measurements \
overlapped by less than half (IoU below 0.5). missing = two full-frame detections in a \
row did not find a tracked object. recovered = found again in the same place after \
missing. track_lost = tracking stopped, which does not prove the object left. \
reappeared = a new track was matched to a remembered object by color or, for a fixed \
camera, by place, a proposal that can be wrong. long_return = the same kind of tentative match after a long gap. \
uncertain = a new ID was given because the match was ambiguous.
- Status is the latest recorded state, not proof that the object is there now. Labels \
come from a detector and can be wrong. People are never recorded."""


@dataclass(frozen=True)
class Choice:
    provider: str
    model: str
    max_tokens: int | None = None
    region: str | None = None
    aws_profile: str | None = None
    base_url: str | None = None


@dataclass(frozen=True)
class Reply:
    text: str
    model: str
    input_tokens: int | None
    output_tokens: int | None
    stop_reason: str | None


def choose(
    provider: str | None = None,
    model: str | None = None,
    *,
    max_tokens: int | None = None,
    region: str | None = None,
    aws_profile: str | None = None,
    base_url: str | None = None,
    env: Mapping[str, str] = os.environ,
) -> Choice:
    """Resolve flags, then PERCEPTLOOP_* environment variables, then defaults."""
    name = (provider or env.get("PERCEPTLOOP_ASK_PROVIDER") or "bedrock").strip().lower()
    if name not in PROVIDERS:
        raise ValueError(f"Unknown provider {name!r}. Choose bedrock, anthropic or openai")
    model = model or env.get(f"PERCEPTLOOP_{name.upper()}_MODEL") or MODELS.get(name)
    if not model:
        raise ValueError(
            "The openai provider needs a model. Pass --model or set PERCEPTLOOP_OPENAI_MODEL"
        )
    if max_tokens is not None and not 1 <= max_tokens <= 131072:
        raise ValueError("Use --max-tokens from 1 to 131072")
    if name != "bedrock" and (region or aws_profile):
        raise ValueError("--region and --aws-profile apply only to the bedrock provider")
    if name != "openai":
        if base_url:
            raise ValueError("--base-url applies only to the openai provider")
        if name == "bedrock":
            # botocore reads only AWS_DEFAULT_REGION and profile config, so honor AWS_REGION too.
            region = region or env.get("AWS_REGION") or None
        return Choice(name, model, max_tokens or MAX_TOKENS, region, aws_profile)
    url = (base_url or env.get("PERCEPTLOOP_OPENAI_BASE_URL") or OPENAI_URL).rstrip("/")
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("Use an http or https base URL such as https://api.openai.com/v1")
    return Choice(name, model, max_tokens, base_url=url)


def _box(text: str | None) -> str:
    return "[" + ",".join(str(round(v)) for v in json.loads(text)) + "]" if text else ""


def records(
    store: Episodes, *, session: str | None = None, max_events: int = 1000, now: float | None = None
) -> tuple[str, dict[str, int]]:
    """Describe retained objects and notable events as text. Routine sightings are summarized."""
    if not 1 <= max_events <= 20000:
        raise ValueError("Use --max-events from 1 to 20000")
    now = time() if now is None else now
    skip = sorted(EXCLUDED)
    params: dict[str, object] = {f"skip{i}": s for i, s in enumerate(skip)}
    params.update(now=now, session=session)
    visible = (
        "o.expires>:now AND lower(trim(o.label)) NOT IN ("
        + ",".join(f":skip{i}" for i in range(len(skip)))
        + ")"
    )
    scoped = f"{visible} AND (:session IS NULL OR e.session=:session)"
    db = store.db
    objects = db.execute(
        f"""SELECT o.id,o.label,o.status,o.first_utc,o.last_utc,o.session,o.source_s,o.box,
        o.confidence,o.hits FROM objects o WHERE {visible} AND (:session IS NULL
        OR o.session=:session OR o.id IN (SELECT object_id FROM events WHERE session=:session))
        ORDER BY o.last_utc DESC,o.id DESC""",
        params,
    ).fetchall()
    if not objects:
        where = " in that session" if session else ". They may have expired"
        raise ValueError(f"No retained objects to ask about{where}")
    sessions = db.execute(
        f"""SELECT e.session,MIN(e.source_s) AS t0,MAX(e.source_s) AS t1,MIN(e.at_utc) AS u0,
        MAX(e.at_utc) AS u1 FROM events e JOIN objects o ON o.id=e.object_id WHERE {scoped}
        GROUP BY e.session ORDER BY u0""",
        params,
    ).fetchall()
    total = db.execute(
        f"""SELECT COUNT(*) FROM events e JOIN objects o ON o.id=e.object_id
        WHERE {scoped} AND e.kind<>'seen'""",
        params,
    ).fetchone()[0]
    events = db.execute(
        f"""SELECT e.object_id,o.label,e.session,e.source_s,e.at_utc,e.kind,e.box,e.confidence,
        e.similarity FROM events e JOIN objects o ON o.id=e.object_id
        WHERE {scoped} AND e.kind<>'seen' ORDER BY e.seq DESC LIMIT :limit""",
        params | {"limit": max_events},
    ).fetchall()[::-1]
    updates = db.execute(
        f"""SELECT e.session,e.source_s,e.at_utc,COUNT(*) AS n FROM events e
        JOIN objects o ON o.id=e.object_id WHERE {scoped} AND e.box IS NOT NULL
        GROUP BY e.session,e.source_s,e.at_utc ORDER BY MAX(e.seq)""",
        params,
    ).fetchall()

    alias = {row["session"]: f"S{i}" for i, row in enumerate(sessions, 1)}
    for row in objects:
        alias.setdefault(row["session"], f"S{len(alias) + 1}")
    stamps = [now, *(r["first_utc"] for r in objects), *(r["last_utc"] for r in objects)]
    stamps += [u for r in sessions for u in (r["u0"], r["u1"])]
    days = {datetime.fromtimestamp(u).date() for u in stamps}
    clock = "%H:%M:%S" if len(days) == 1 else "%Y-%m-%d %H:%M:%S"
    zone = datetime.fromtimestamp(now).astimezone().strftime("%z")

    def at(utc: float) -> str:
        return datetime.fromtimestamp(utc).strftime(clock)

    def when(sid: str, t: float, utc: float) -> str:
        prefix = f"{alias[sid]} " if len(alias) > 1 else ""
        return f"{prefix}t={t:.1f} s ({at(utc)})"

    def stamp(update: Any) -> str:
        return when(update["session"], update["source_s"], update["at_utc"])

    def members(update: Any) -> list[Any]:
        return db.execute(
            f"""SELECT e.object_id,o.label,e.box FROM events e JOIN objects o
            ON o.id=e.object_id WHERE {visible} AND e.box IS NOT NULL AND e.session=:sid
            AND e.source_s=:t AND e.at_utc=:u ORDER BY e.seq""",
            params | {"sid": update["session"], "t": update["source_s"], "u": update["at_utc"]},
        ).fetchall()

    lines = [
        "PerceptLoop memory extract",
        f"Extracted {datetime.fromtimestamp(now).strftime('%Y-%m-%d %H:%M:%S')} local time "
        f"(UTC{zone[:3]}:{zone[3:]}).",
        "",
        "Sessions (t restarts at each session):",
    ]
    for row in sessions:
        lines.append(
            f"{alias[row['session']]} = {row['session']}: t={row['t0']:.1f}-{row['t1']:.1f} s, "
            f"processed {datetime.fromtimestamp(row['u0']).strftime('%Y-%m-%d %H:%M:%S')}"
            f" to {at(row['u1'])}"
        )
    listed = {row["session"] for row in sessions}
    for sid, name in alias.items():
        if sid not in listed:
            lines.append(f"{name} = {sid}: {'not selected' if session else 'no retained events'}")

    shown = objects[:OBJECTS]
    lines += ["", f"Objects, most recently measured first ({len(objects)} retained):"]
    for row in shown:
        lines.append(
            f"{row['label']} #{row['id']}: status {row['status']}, {row['hits']} "
            f"detection{'' if row['hits'] == 1 else 's'}, "
            f"first seen {at(row['first_utc'])}, last measured "
            f"{when(row['session'], row['source_s'], row['last_utc'])} at {_box(row['box'])}, "
            f"confidence {row['confidence']:.2f}"
        )
    if len(objects) > len(shown):
        lines.append(f"({len(objects) - len(shown)} older objects omitted)")

    latest = next((u for u in reversed(updates) if u["n"] >= 2), None)
    if latest:
        nodes = members(latest)[:NODES]
        lines += [
            "",
            f"Latest update with several objects, {stamp(latest)}:",
            *(f"{n['label']} #{n['object_id']} at {_box(n['box'])}" for n in nodes),
            "Relations in that update (image rectangles):",
        ]
        for a, b in combinations(nodes, 2):
            joined = " and ".join(relations(json.loads(a["box"]), json.loads(b["box"])))
            lines.append(f"{a['label']} #{a['object_id']} {joined} {b['label']} #{b['object_id']}")
        if latest["n"] > NODES:
            lines.append(f"(only the first {NODES} objects of {latest['n']} are listed)")

    if updates:
        step = max(1, (len(updates) - 1) / (SAMPLES - 1))
        picks = sorted({min(round(i * step), len(updates) - 1) for i in range(SAMPLES)})
        lines += [
            "",
            "Objects measured at sampled updates (an object can be present without being "
            "measured):",
        ]
        for i in picks:
            names = ", ".join(f"{m['label']} #{m['object_id']}" for m in members(updates[i]))
            lines.append(f"{stamp(updates[i])}: {names}")

    omitted = total - len(events)
    lines += [
        "",
        f"Events, oldest first. Routine sightings are summarized above"
        f"{f'; {omitted} older events omitted' if omitted else ''}:",
    ]
    for e in events:
        detail = f" {'to' if e['kind'] == 'moved' else 'at'} {_box(e['box'])}" if e["box"] else ""
        if e["confidence"] is not None and e["box"]:
            detail += f", confidence {e['confidence']:.2f}"
        if e["similarity"] is not None:
            detail += f", similarity {e['similarity']:.2f}"
        lines.append(
            f"{when(e['session'], e['source_s'], e['at_utc'])} "
            f"{e['label']} #{e['object_id']} {e['kind']}{detail}"
        )
    if not events:
        lines.append("none")
    stats = dict(
        sessions=len(sessions),
        objects=len(shown),
        objects_omitted=len(objects) - len(shown),
        events=len(events),
        events_omitted=omitted,
    )
    return "\n".join(lines), stats


def message(question: str, extract: str) -> str:
    if not 1 <= len(question) <= 2000:
        raise ValueError("Ask a question of 1 to 2000 characters")
    return f"<records>\n{extract}\n</records>\n\nQuestion: {question}"


def ask(choice: Choice, system: str, user: str, *, env: Mapping[str, str] = os.environ) -> Reply:
    """Send one question to the chosen provider and return its answer."""
    if choice.provider == "bedrock":
        return _bedrock(choice, system, user)
    if choice.provider == "anthropic":
        return _anthropic(choice, system, user)
    return _openai(choice, system, user, env)


def _bedrock(choice: Choice, system: str, user: str) -> Reply:
    try:
        import boto3
        from botocore.config import Config
        from botocore.exceptions import (
            BotoCoreError,
            ClientError,
            NoCredentialsError,
            NoRegionError,
        )
    except ImportError as exc:
        raise ImportError(
            'The bedrock provider needs boto3: pip install "perceptloop[bedrock]"'
        ) from exc
    try:
        session = boto3.Session(profile_name=choice.aws_profile, region_name=choice.region)
        client = session.client(
            "bedrock-runtime",
            config=Config(read_timeout=TIMEOUT, retries={"mode": "standard", "max_attempts": 3}),
        )
        response = client.converse(
            modelId=choice.model,
            system=[{"text": system}],
            messages=[{"role": "user", "content": [{"text": user}]}],
            inferenceConfig={"maxTokens": choice.max_tokens},
        )
    except NoCredentialsError as exc:
        raise RuntimeError(AWS_SETUP) from exc
    except NoRegionError as exc:
        raise RuntimeError(
            "Choose an AWS Region with --region or AWS_REGION, for example us-east-1"
        ) from exc
    except ClientError as exc:
        error = exc.response.get("Error", {})
        raise RuntimeError(
            f"Bedrock refused the request: {error.get('Code')}: {error.get('Message')}"
        ) from exc
    except BotoCoreError as exc:
        raise RuntimeError(f"Bedrock request failed: {exc}") from exc
    content = response.get("output", {}).get("message", {}).get("content", [])
    # Reasoning arrives in separate reasoningContent blocks and is not part of the answer.
    text = "".join(block["text"] for block in content if "text" in block).strip()
    stop = response.get("stopReason")
    if not text:
        raise RuntimeError(f"Bedrock returned no answer (stop reason {stop})")
    usage = response.get("usage", {})
    # Converse reports prompt-cache reads and writes apart from uncached input tokens.
    keys = ("inputTokens", "cacheReadInputTokens", "cacheWriteInputTokens")
    sent = sum(usage.get(k) or 0 for k in keys) if "inputTokens" in usage else None
    return Reply(text, choice.model, sent, usage.get("outputTokens"), stop)


def _anthropic(choice: Choice, system: str, user: str) -> Reply:
    try:
        import anthropic
    except ImportError as exc:
        raise ImportError(
            'The anthropic provider needs the Anthropic SDK: pip install "perceptloop[anthropic]"'
        ) from exc
    client = anthropic.Anthropic(timeout=TIMEOUT)
    if client.api_key is None and client.auth_token is None and client.credentials is None:
        raise RuntimeError("No Anthropic credentials found. " + ANTHROPIC_SETUP)
    request: dict[str, Any] = dict(
        model=choice.model,
        max_tokens=choice.max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    try:
        if choice.model in FALLBACKS:
            response = client.beta.messages.create(
                **request,
                output_config={"effort": "medium"},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        else:
            response = client.messages.create(**request)
    except anthropic.AuthenticationError as exc:
        raise RuntimeError("Anthropic rejected the credentials. " + ANTHROPIC_SETUP) from exc
    except anthropic.NotFoundError as exc:
        raise RuntimeError(f"Anthropic does not offer the model {choice.model!r}") from exc
    except anthropic.RateLimitError as exc:
        raise RuntimeError("Anthropic rate limit reached after retries. Try again later") from exc
    except anthropic.APIStatusError as exc:
        raise RuntimeError(f"Anthropic API error {exc.status_code}: {exc.message}") from exc
    except anthropic.APIConnectionError as exc:
        raise RuntimeError(f"Could not reach the Anthropic API: {exc}") from exc
    if response.stop_reason == "refusal":
        raise RuntimeError("The model declined to answer this question")
    text = "".join(block.text for block in response.content if block.type == "text").strip()
    if not text:
        raise RuntimeError(f"Anthropic returned no answer (stop reason {response.stop_reason})")
    usage = response.usage
    return Reply(
        text, response.model, usage.input_tokens, usage.output_tokens, response.stop_reason
    )


def _detail(exc: HTTPError) -> str:
    raw = exc.read(4096).decode("utf-8", "replace")
    try:
        error = json.loads(raw).get("error")
        raw = error.get("message", raw) if isinstance(error, dict) else str(error or raw)
    except (ValueError, AttributeError):
        pass
    return " ".join(raw.split())[:300] or exc.reason


def _openai(choice: Choice, system: str, user: str, env: Mapping[str, str]) -> Reply:
    url = choice.base_url or OPENAI_URL
    parts = urlsplit(url)
    key = env.get("PERCEPTLOOP_OPENAI_API_KEY")
    if not key and parts.hostname == "api.openai.com":
        # Never forward an OpenAI key to a different host.
        key = env.get("OPENAI_API_KEY")
    if key and parts.scheme != "https" and parts.hostname not in LOOPBACK:
        raise ValueError("Refusing to send an API key over plain http to a remote host. Use https")
    body: dict[str, Any] = dict(
        model=choice.model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
    )
    if choice.max_tokens:
        body["max_tokens"] = choice.max_tokens
    headers = {"Content-Type": "application/json", "User-Agent": "perceptloop"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = Request(f"{url}/chat/completions", json.dumps(body).encode(), headers, method="POST")
    try:
        with urlopen(request, timeout=TIMEOUT) as response:
            data = json.loads(response.read())
    except HTTPError as exc:
        raise RuntimeError(f"{parts.hostname} returned HTTP {exc.code}: {_detail(exc)}") from exc
    except URLError as exc:
        raise RuntimeError(f"Could not reach {url}: {exc.reason}") from exc
    except TimeoutError as exc:
        raise RuntimeError(f"{parts.hostname} did not answer within {TIMEOUT} s") from exc
    except ValueError as exc:
        raise RuntimeError(f"{parts.hostname} did not return JSON") from exc
    first = (data.get("choices") or [{}])[0] if isinstance(data, dict) else {}
    content = (first.get("message") or {}).get("content") or ""
    if isinstance(content, list):
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    text = content.strip()
    stop = first.get("finish_reason")
    if not text:
        raise RuntimeError(f"{parts.hostname} returned no answer (finish reason {stop})")
    usage = data.get("usage") or {}
    return Reply(
        text,
        data.get("model") or choice.model,
        usage.get("prompt_tokens"),
        usage.get("completion_tokens"),
        stop,
    )
