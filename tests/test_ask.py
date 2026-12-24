import io
import json
import logging
import sys
import types
from contextlib import closing
from time import time
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest

import perceptloop.ask as asking
from perceptloop.ask import SYSTEM, Reply, ask, choose, message, records
from perceptloop.cli import main
from perceptloop.episodes import Episodes

A = "a" * 32
B = "b" * 32
NOW = 1_800_000_000.0
CUP, MOVED, LAPTOP = [10, 10, 50, 50], [100, 10, 140, 50], [200, 100, 400, 250]
ENV = (
    "PERCEPTLOOP_ASK_PROVIDER",
    "PERCEPTLOOP_BEDROCK_MODEL",
    "PERCEPTLOOP_ANTHROPIC_MODEL",
    "PERCEPTLOOP_OPENAI_MODEL",
    "PERCEPTLOOP_OPENAI_BASE_URL",
    "PERCEPTLOOP_OPENAI_API_KEY",
    "OPENAI_API_KEY",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ENV:
        monkeypatch.delenv(name, raising=False)


def build(path, now):
    """Two sessions: a cup that moves, goes missing and returns, a laptop and a remote."""
    store = Episodes(path, create=True)
    db = store.db

    def obj(oid, label, t, box, *, session=A, hits=3, expires=None):
        base = now - 100 if session == A else now - 20
        expiry = now + 3600 if expires is None else expires
        row = (oid, label, base, base + t, expiry, session, t, json.dumps(box), 0.9)
        db.execute(
            "INSERT INTO objects VALUES(?,?,?,?,?,?,?,?,?,?,?,'observed')",
            (*row, b"\0" * 256, hits),
        )

    def event(oid, t, kind, box=None, similarity=None, session=A):
        base = now - 100 if session == A else now - 20
        values = (json.dumps(box) if box else None, 0.9 if box else None, similarity)
        db.execute(
            "INSERT INTO events VALUES(NULL,?,?,?,?,?,?,?,?,?)",
            (oid, session, t, base + t, oid, kind, *values),
        )

    obj(1, "cup", 12.0, MOVED, hits=4)
    obj(2, "laptop", 5.0, LAPTOP, hits=2)
    obj(3, "person", 3.0, [0, 0, 5, 5])
    obj(4, "bottle", 3.0, [0, 0, 5, 5], expires=now - 1)
    obj(5, "remote", 0.5, [300, 300, 320, 310], session=B, hits=1)
    event(1, 1.0, "appeared", CUP)
    event(1, 2.0, "seen", CUP)
    event(2, 2.0, "appeared", LAPTOP)
    event(3, 3.0, "appeared", [0, 0, 5, 5])
    event(4, 3.0, "appeared", [0, 0, 5, 5])
    event(1, 5.0, "moved", MOVED)
    event(2, 5.0, "seen", LAPTOP)
    event(1, 8.0, "missing")
    event(1, 9.0, "track_lost")
    event(1, 12.0, "reappeared", MOVED, 0.95)
    event(5, 0.5, "appeared", [300, 300, 320, 310], session=B)
    db.commit()
    store.close()
    return path


@pytest.fixture
def memory_db(tmp_path):
    return build(tmp_path / "scene.sqlite", time())


def extract(path, **kwargs):
    with closing(Episodes(path, readonly=True)) as store:
        return records(store, now=NOW, **kwargs)


def test_records_describe_objects_relations_and_notable_events(tmp_path):
    text, stats = extract(build(tmp_path / "scene.sqlite", NOW))
    lines = text.splitlines()
    assert f"S1 = {A}: t=1.0-12.0 s" in text
    assert f"S2 = {B}: t=0.5-0.5 s" in text
    assert any(line.startswith("cup #1: status observed, 4 detections,") for line in lines)
    assert any(line.startswith("remote #5: status observed, 1 detection,") for line in lines)
    assert "Latest update with several objects, S1 t=5.0 s" in text
    assert "cup #1 left of and above laptop #2" in lines
    events = lines[lines.index(next(x for x in lines if x.startswith("Events, oldest first"))) :]
    assert [line.split(") ", 1)[1] for line in events[1:]] == [
        "cup #1 appeared at [10,10,50,50], confidence 0.90",
        "laptop #2 appeared at [200,100,400,250], confidence 0.90",
        "cup #1 moved to [100,10,140,50], confidence 0.90",
        "cup #1 missing",
        "cup #1 track_lost",
        "cup #1 reappeared at [100,10,140,50], confidence 0.90, similarity 0.95",
        "remote #5 appeared at [300,300,320,310], confidence 0.90",
    ]
    assert events[-1].startswith("S2 t=0.5 s (")
    assert "person" not in text and "bottle" not in text
    assert stats == dict(sessions=2, objects=3, objects_omitted=0, events=7, events_omitted=0)


def test_records_keep_recent_events_and_filter_sessions(tmp_path):
    path = build(tmp_path / "scene.sqlite", NOW)
    text, stats = extract(path, max_events=2)
    assert "5 older events omitted" in text
    assert text.splitlines()[-1].endswith(
        "remote #5 appeared at [300,300,320,310], confidence 0.90"
    )
    assert (stats["events"], stats["events_omitted"]) == (2, 5)
    text, stats = extract(path, session=B)
    assert "remote #5" in text and "cup #1" not in text and "S1 t=" not in text
    assert (stats["sessions"], stats["objects"], stats["events"]) == (1, 1, 1)
    with pytest.raises(ValueError, match="in that session"):
        extract(path, session="c" * 32)
    with pytest.raises(ValueError, match="max-events"):
        extract(path, max_events=0)


def test_records_refuse_an_empty_database(tmp_path):
    path = tmp_path / "empty.sqlite"
    Episodes(path, create=True).close()
    with pytest.raises(ValueError, match="No retained objects"):
        extract(path)


def test_message_wraps_records_and_bounds_the_question():
    assert message("Where is it?", "x") == "<records>\nx\n</records>\n\nQuestion: Where is it?"
    with pytest.raises(ValueError):
        message("", "x")
    with pytest.raises(ValueError):
        message("?" * 2001, "x")


def test_choose_flags_environment_and_defaults():
    assert choose(env={}) == asking.Choice("bedrock", "global.amazon.ergo-1.0", 16000)
    assert choose(env={"AWS_REGION": "eu-west-1"}).region == "eu-west-1"
    assert choose(region="us-east-1", env={"AWS_REGION": "eu-west-1"}).region == "us-east-1"
    assert choose(env={"PERCEPTLOOP_ASK_PROVIDER": "Anthropic"}).model == "claude-opus-5-6"
    profile = choose(model="us.amazon.ergo-1.0", region="us-west-2", aws_profile="dev", env={})
    assert (profile.model, profile.region, profile.aws_profile) == (
        "us.amazon.ergo-1.0",
        "us-west-2",
        "dev",
    )
    # A model set for one provider is never sent to another.
    assert choose("anthropic", env={"PERCEPTLOOP_BEDROCK_MODEL": "x"}).model == "claude-opus-5-6"
    local = choose(
        "openai",
        env={
            "PERCEPTLOOP_OPENAI_MODEL": "llama3.1",
            "PERCEPTLOOP_OPENAI_BASE_URL": "http://localhost:11434/v1/",
        },
    )
    assert local == asking.Choice("openai", "llama3.1", None, base_url="http://localhost:11434/v1")
    assert choose("openai", "gpt", env={}).base_url == "https://api.openai.com/v1"
    for kwargs, error in (
        (dict(env={"PERCEPTLOOP_ASK_PROVIDER": "nope"}), "Unknown provider"),
        (dict(provider="openai", env={}), "needs a model"),
        (dict(provider="anthropic", region="us-east-1", env={}), "bedrock provider"),
        (dict(base_url="https://x/v1", env={}), "openai provider"),
        (dict(provider="openai", model="m", base_url="ftp://x", env={}), "http or https"),
        (dict(max_tokens=0, env={}), "max-tokens"),
    ):
        with pytest.raises(ValueError, match=error):
            choose(**kwargs)


@pytest.fixture
def fake_aws(monkeypatch):
    calls = {}
    errors = types.ModuleType("botocore.exceptions")
    errors.BotoCoreError = type("BotoCoreError", (Exception,), {})
    errors.NoCredentialsError = type("NoCredentialsError", (errors.BotoCoreError,), {})
    errors.NoRegionError = type("NoRegionError", (errors.BotoCoreError,), {})

    class ClientError(Exception):
        def __init__(self, response):
            self.response = response

    class Client:
        def converse(self, **kwargs):
            calls["converse"] = kwargs
            if "raise" in calls:
                raise calls["raise"]
            return calls["response"]

    class Session:
        def __init__(self, **kwargs):
            calls["session"] = kwargs

        def client(self, name, config):
            calls["client"] = (name, config.kwargs)
            return Client()

    errors.ClientError = ClientError
    config = types.ModuleType("botocore.config")
    config.Config = lambda **kwargs: SimpleNamespace(kwargs=kwargs)
    boto3 = types.ModuleType("boto3")
    boto3.Session = Session
    modules = {"boto3": boto3, "botocore": types.ModuleType("botocore")}
    modules |= {"botocore.config": config, "botocore.exceptions": errors}
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    calls["errors"] = errors
    return calls


def converse_response(*blocks, stop="end_turn"):
    return {
        "output": {"message": {"role": "assistant", "content": list(blocks)}},
        "stopReason": stop,
        "usage": {"inputTokens": 120, "outputTokens": 30, "totalTokens": 150},
    }


def test_bedrock_sends_converse_to_ergo_and_skips_reasoning(fake_aws):
    fake_aws["response"] = converse_response(
        {"reasoningContent": {"reasoningText": {"text": "thinking", "signature": "s"}}},
        {"text": "Cup #1 moved at t=5.0 s."},
    )
    choice = choose(region="eu-west-1", aws_profile="lab", env={})
    assert ask(choice, SYSTEM, "records and question") == Reply(
        "Cup #1 moved at t=5.0 s.", "global.amazon.ergo-1.0", 120, 30, "end_turn"
    )
    assert fake_aws["session"] == dict(profile_name="lab", region_name="eu-west-1")
    assert fake_aws["client"][0] == "bedrock-runtime"
    assert fake_aws["client"][1]["read_timeout"] == 600
    assert fake_aws["converse"] == dict(
        modelId="global.amazon.ergo-1.0",
        system=[{"text": SYSTEM}],
        messages=[{"role": "user", "content": [{"text": "records and question"}]}],
        inferenceConfig={"maxTokens": 16000},
    )


def test_bedrock_counts_cached_input_tokens(fake_aws):
    response = converse_response({"text": "ok"})
    response["usage"] |= {
        "inputTokens": 4,
        "cacheReadInputTokens": 3600,
        "cacheWriteInputTokens": 0,
    }
    fake_aws["response"] = response
    assert ask(choose(env={}), SYSTEM, "q").input_tokens == 3604


def test_bedrock_explains_credentials_access_and_empty_answers(fake_aws):
    errors = fake_aws["errors"]
    for error, text in (
        (errors.NoCredentialsError(), "AWS_BEARER_TOKEN_BEDROCK"),
        (errors.NoRegionError(), "--region"),
        (
            errors.ClientError({"Error": {"Code": "AccessDeniedException", "Message": "no"}}),
            "AccessDeniedException: no",
        ),
    ):
        fake_aws["raise"] = error
        with pytest.raises(RuntimeError, match=text):
            ask(choose(env={}), SYSTEM, "q")
    del fake_aws["raise"]
    fake_aws["response"] = converse_response(stop="content_filtered")
    with pytest.raises(RuntimeError, match="no answer.*content_filtered"):
        ask(choose(env={}), SYSTEM, "q")


@pytest.mark.parametrize(
    ("provider", "extra"), [("bedrock", "bedrock"), ("anthropic", "anthropic")]
)
def test_missing_sdk_names_the_extra(monkeypatch, provider, extra):
    monkeypatch.setitem(sys.modules, "boto3" if provider == "bedrock" else "anthropic", None)
    with pytest.raises(ImportError, match=rf"perceptloop\[{extra}\]"):
        ask(choose(provider, env={}), SYSTEM, "q")


@pytest.fixture
def fake_anthropic(monkeypatch):
    calls = {}
    module = types.ModuleType("anthropic")

    class APIStatusError(Exception):
        def __init__(self, message, status_code):
            super().__init__(message)
            self.message, self.status_code = message, status_code

    module.APIStatusError = APIStatusError
    module.APIConnectionError = type("APIConnectionError", (Exception,), {})
    for name in ("AuthenticationError", "NotFoundError", "RateLimitError"):
        setattr(module, name, type(name, (APIStatusError,), {}))

    class Endpoint:
        def __init__(self, name):
            self.name = name

        def create(self, **kwargs):
            calls[self.name] = kwargs
            if "raise" in calls:
                raise calls["raise"]
            return calls["response"]

    class Anthropic:
        def __init__(self, **kwargs):
            calls["client"] = kwargs
            self.api_key = calls.get("api_key", "configured")
            self.auth_token = self.credentials = None
            self.messages = Endpoint("messages")
            self.beta = SimpleNamespace(messages=Endpoint("beta"))

    module.Anthropic = Anthropic
    monkeypatch.setitem(sys.modules, "anthropic", module)
    calls["module"] = module
    return calls


def claude_response(text, stop="end_turn", model="claude-opus-5-6"):
    content = [
        SimpleNamespace(type="thinking", thinking=""),
        SimpleNamespace(type="text", text=text),
    ]
    usage = SimpleNamespace(input_tokens=100, output_tokens=20)
    return SimpleNamespace(content=content, stop_reason=stop, model=model, usage=usage)


def test_anthropic_uses_opus_with_effort_and_refusal_fallback(fake_anthropic):
    fake_anthropic["response"] = claude_response("Cup #1 is back.")
    reply = ask(choose("anthropic", env={}), SYSTEM, "records and question")
    assert reply == Reply("Cup #1 is back.", "claude-opus-5-6", 100, 20, "end_turn")
    assert fake_anthropic["client"] == dict(timeout=600)
    assert fake_anthropic["beta"] == dict(
        model="claude-opus-5-6",
        max_tokens=16000,
        system=SYSTEM,
        messages=[{"role": "user", "content": "records and question"}],
        output_config={"effort": "medium"},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    assert "messages" not in fake_anthropic


def test_anthropic_sends_a_plain_request_for_other_models(fake_anthropic):
    fake_anthropic["response"] = claude_response("ok", model="claude-haiku-4-5")
    ask(choose("anthropic", "claude-haiku-4-5", max_tokens=2000, env={}), SYSTEM, "q")
    assert fake_anthropic["messages"] == dict(
        model="claude-haiku-4-5",
        max_tokens=2000,
        system=SYSTEM,
        messages=[{"role": "user", "content": "q"}],
    )
    assert "beta" not in fake_anthropic


def test_anthropic_explains_failures(fake_anthropic):
    module = fake_anthropic["module"]
    choice = choose("anthropic", env={})
    fake_anthropic["response"] = claude_response("", stop="refusal")
    with pytest.raises(RuntimeError, match="declined"):
        ask(choice, SYSTEM, "q")
    for error, text in (
        (module.AuthenticationError("bad key", 401), "rejected the credentials.*ant auth login"),
        (module.APIStatusError("overloaded", 529), "Anthropic API error 529: overloaded"),
        (module.APIConnectionError("down"), "Could not reach"),
    ):
        fake_anthropic["raise"] = error
        with pytest.raises(RuntimeError, match=text):
            ask(choice, SYSTEM, "q")
    fake_anthropic["api_key"] = None
    with pytest.raises(RuntimeError, match="No Anthropic credentials"):
        ask(choice, SYSTEM, "q")


class FakeResponse(io.BytesIO):
    def __init__(self, payload):
        super().__init__(json.dumps(payload).encode())


def openai_payload(text=" It moved. "):
    return {
        "model": "served-model",
        "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 50, "completion_tokens": 5},
    }


@pytest.fixture
def fake_urlopen(monkeypatch):
    seen = {}

    def urlopen(request, timeout):
        seen.update(
            url=request.full_url,
            headers=dict(request.header_items()),
            body=json.loads(request.data),
            timeout=timeout,
        )
        if "raise" in seen:
            raise seen["raise"]
        return FakeResponse(seen.get("payload", openai_payload()))

    monkeypatch.setattr(asking, "urlopen", urlopen)
    return seen


def test_openai_compatible_local_server_gets_no_foreign_key(fake_urlopen):
    choice = choose("openai", "llama3.1", base_url="http://localhost:11434/v1", env={})
    reply = ask(choice, "sys", "user", env={"OPENAI_API_KEY": "sk-not-for-localhost"})
    assert reply == Reply("It moved.", "served-model", 50, 5, "stop")
    assert fake_urlopen["url"] == "http://localhost:11434/v1/chat/completions"
    assert "Authorization" not in fake_urlopen["headers"]
    assert fake_urlopen["body"] == {
        "model": "llama3.1",
        "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "user"}],
    }


def test_openai_keys_and_token_limit(fake_urlopen):
    ask(choose("openai", "gpt", max_tokens=900, env={}), "s", "u", env={"OPENAI_API_KEY": "sk-1"})
    assert fake_urlopen["headers"]["Authorization"] == "Bearer sk-1"
    assert fake_urlopen["body"]["max_tokens"] == 900
    remote = choose("openai", "m", base_url="https://openrouter.ai/api/v1", env={})
    ask(remote, "s", "u", env={"OPENAI_API_KEY": "sk-1", "PERCEPTLOOP_OPENAI_API_KEY": "or-2"})
    assert fake_urlopen["headers"]["Authorization"] == "Bearer or-2"
    plain = choose("openai", "m", base_url="http://192.168.1.5:8000/v1", env={})
    with pytest.raises(ValueError, match="plain http"):
        ask(plain, "s", "u", env={"PERCEPTLOOP_OPENAI_API_KEY": "k"})


def test_openai_reports_http_errors_and_empty_answers(fake_urlopen):
    choice = choose("openai", "m", env={})
    body = io.BytesIO(b'{"error": {"message": "Incorrect API key provided"}}')
    fake_urlopen["raise"] = HTTPError("https://api.openai.com", 401, "Unauthorized", {}, body)
    with pytest.raises(RuntimeError, match="HTTP 401: Incorrect API key provided"):
        ask(choice, "s", "u", env={})
    del fake_urlopen["raise"]
    fake_urlopen["payload"] = {"choices": []}
    with pytest.raises(RuntimeError, match="no answer"):
        ask(choice, "s", "u", env={})


def test_cli_dry_run_prints_the_exact_request(memory_db, monkeypatch, capsys, caplog):
    caplog.set_level(logging.INFO)
    argv = ["perceptloop", "ask", "--db", str(memory_db), "--dry-run", "where  is", "the cup?"]
    monkeypatch.setattr(sys, "argv", argv)
    assert main() == 0
    out = capsys.readouterr().out
    assert out.startswith(f"--- system ---\n{SYSTEM}\n--- user ---\n<records>\n")
    assert out.endswith("</records>\n\nQuestion: where is the cup?\n")
    assert "nothing was sent to bedrock" in caplog.text
    monkeypatch.setattr(sys, "argv", sys.argv + ["--json"])
    assert main() == 0
    result = json.loads(capsys.readouterr().out)
    assert (result["provider"], result["model"], result["dry_run"]) == (
        "bedrock",
        "global.amazon.ergo-1.0",
        True,
    )
    assert result["records"]["events"] == 7 and result["system"] == SYSTEM


def test_cli_answers_with_the_chosen_provider(
    memory_db, fake_anthropic, monkeypatch, capsys, caplog
):
    caplog.set_level(logging.INFO)
    fake_anthropic["response"] = claude_response("Cup #1 is at [100,10,140,50].")
    monkeypatch.setenv("PERCEPTLOOP_ASK_PROVIDER", "anthropic")
    monkeypatch.setattr(sys, "argv", ["perceptloop", "ask", "--db", str(memory_db), "Where?"])
    assert main() == 0
    assert capsys.readouterr().out == "Cup #1 is at [100,10,140,50].\n"
    assert fake_anthropic["beta"]["messages"][0]["content"].endswith("Question: Where?")
    assert "anthropic claude-opus-5-6: 100 input and 20 output tokens" in caplog.text
    monkeypatch.setattr(sys, "argv", sys.argv + ["--json"])
    assert main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result["answer"] == "Cup #1 is at [100,10,140,50]."
    assert result["usage"] == dict(input_tokens=100, output_tokens=20)


def test_cli_reports_configuration_errors(memory_db, monkeypatch, caplog):
    argv = ["perceptloop", "ask", "--db", str(memory_db), "--provider", "openai", "Where?"]
    monkeypatch.setattr(sys, "argv", argv)
    assert main() == 1
    assert "needs a model" in caplog.text


def test_bedrock_request_matches_the_service_model(monkeypatch):
    boto3 = pytest.importorskip("boto3")
    from botocore.stub import Stubber

    session = boto3.Session(
        region_name="us-east-1", aws_access_key_id="test", aws_secret_access_key="test"
    )
    client = session.client("bedrock-runtime")
    stub = Stubber(client)
    response = converse_response(
        {"reasoningContent": {"reasoningText": {"text": "thinking", "signature": "s"}}},
        {"text": "Cup #1 moved."},
    )
    expected = dict(
        modelId="global.amazon.ergo-1.0",
        system=[{"text": "s"}],
        messages=[{"role": "user", "content": [{"text": "u"}]}],
        inferenceConfig={"maxTokens": 16000},
    )
    stub.add_response("converse", response | {"metrics": {"latencyMs": 5}}, expected)
    monkeypatch.setattr(boto3.Session, "client", lambda self, *args, **kwargs: client)
    with stub:
        assert ask(choose(env={}), "s", "u").text == "Cup #1 moved."
    stub.assert_no_pending_responses()


def test_anthropic_request_matches_the_sdk(monkeypatch):
    anthropic = pytest.importorskip("anthropic")
    httpx2 = pytest.importorskip("httpx2")
    seen = {}

    def handler(request):
        seen.update(url=str(request.url), headers=request.headers, body=json.loads(request.content))
        content = [
            {"type": "thinking", "thinking": "", "signature": "s"},
            {"type": "text", "text": "Cup #1 moved."},
        ]
        return httpx2.Response(
            200,
            json=dict(
                id="msg_1",
                type="message",
                role="assistant",
                model="claude-opus-5-6",
                content=content,
                stop_reason="end_turn",
                stop_sequence=None,
                usage=dict(input_tokens=10, output_tokens=3),
            ),
        )

    real = anthropic.Anthropic
    transport = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler))
    monkeypatch.setattr(
        anthropic, "Anthropic", lambda **kw: real(api_key="test", http_client=transport, **kw)
    )
    reply = ask(choose("anthropic", env={}), "s", "u")
    assert reply == Reply("Cup #1 moved.", "claude-opus-5-6", 10, 3, "end_turn")
    assert seen["url"].split("?")[0].endswith("/v1/messages")
    assert "server-side-fallback-2026-07-01" in seen["headers"]["anthropic-beta"]
    assert seen["body"]["fallbacks"] == "default"
    assert seen["body"]["output_config"] == {"effort": "medium"}
    assert seen["body"]["system"] == "s" and seen["body"]["max_tokens"] == 16000
