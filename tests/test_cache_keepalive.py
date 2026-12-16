"""While a command runs longer than the prompt cache lives, the cache is read again so the next call does not have to
write the whole context a second time."""
from __future__ import annotations

import json
import threading
import time

import pytest

from fake_providers import FakeAnthropic, text, tool_use
from fakes import FakeResponses, call, load_runtime, make_session, meta, say, transcript

PRICES = {"input": 1e-5, "cached_input": 1e-6, "cache_write": 1.25e-5, "output": 5e-5}


def claude(tmp_path, url, monkeypatch, **cfg):
    monkeypatch.setenv("FH_ANTHROPIC_KEY", "sk-ant-test")
    cfg = {"model": "claude-opus-5-5", "pricing_per_token": PRICES, "cache_keepalive_s": 0.3, **cfg}
    return make_session(tmp_path, url, provider="anthropic", api_key_env="FH_ANTHROPIC_KEY", **cfg)


def journal(h, kind):
    lines = (h / "log" / "journal.jsonl").read_text().splitlines()
    return [e for e in map(json.loads, lines) if e.get("kind") == kind]


def run(tmp_path, monkeypatch, script, **cfg):
    srv = FakeAnthropic(script)
    try:
        h = claude(tmp_path, srv.url, monkeypatch, **cfg)
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    return srv, h


def same_but_for_the_reply(body):
    return {k: v for k, v in body.items() if k not in ("max_tokens", "stream")}


def test_a_long_command_keeps_the_cache_warm_with_the_last_request_and_no_reply(tmp_path, monkeypatch):
    srv, h = run(tmp_path, monkeypatch, [[tool_use("bash", 1, command="sleep 1.4; echo ready")], [text("done")]])
    assert len(srv.requests) == 2 and len(srv.keepalives) >= 2            # the script was not consumed by keep-alives
    for ping in srv.keepalives:
        # tools, thinking, effort and messages exactly as cached: any difference would write the context again
        assert same_but_for_the_reply(ping) == same_but_for_the_reply(srv.requests[0])
        assert ping["max_tokens"] == 0 and not ping.get("stream")
    m, sent = meta(h), journal(h, "cache_keepalive")
    assert m["model_calls"] == 2 and m["cache_keepalives"] == len(srv.keepalives) == len(sent)
    assert all(e["ok"] and e["hit"] and e["cached_tokens"] == 995 and e["output_tokens"] == 0 for e in sent)
    each = 5 * 1e-5 + 995 * 1e-6
    assert m["cache_keepalive_cost_usd"] == pytest.approx(len(sent) * each, rel=1e-6)
    calls = 2 * (100 * 1e-5 + 850 * 1e-6 + 50 * 1.25e-5 + 40 * 5e-5)
    assert m["cost_usd"] == pytest.approx(calls + len(sent) * each, rel=1e-6)   # the model sees what it really costs
    assert m["cached_tokens"] == 2 * 850 + len(sent) * 995
    assert "ready" in json.dumps(transcript(h))


def test_no_keepalive_for_a_short_command_or_when_turned_off(tmp_path, monkeypatch):
    srv, h = run(tmp_path, monkeypatch, [[tool_use("bash", 1, command="echo quick")], [text("done")]])
    assert srv.keepalives == [] and "cache_keepalives" not in meta(h)
    srv, h = run(tmp_path / "off", monkeypatch, [[tool_use("bash", 1, command="sleep 0.8")], [text("done")]],
                 cache_keepalive_s=0)
    assert srv.keepalives == []


def test_a_prompt_too_short_to_be_cached_is_not_refreshed_and_not_counted_as_a_miss(tmp_path, monkeypatch):
    srv = FakeAnthropic([[tool_use("bash", 1, command="sleep 0.8")], [tool_use("bash", 2, command="sleep 0.8")],
                         [text("done")]],
                        usage={"input_tokens": 900, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0})

    srv.keepalive_usage["cache_read_input_tokens"] = 4000

    def grown(_body):                         # the second request is long enough: from here on there is a cache
        srv.usage = {"input_tokens": 100, "cache_creation_input_tokens": 4000, "cache_read_input_tokens": 0}
        return [tool_use("bash", 2, command="sleep 0.8")]
    srv.script[1] = grown
    try:
        h = claude(tmp_path, srv.url, monkeypatch)
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    sent = journal(h, "cache_keepalive")
    assert len(srv.keepalives) == len(sent) >= 1 and all(e["hit"] for e in sent)
    assert all(len(ping["messages"]) == len(srv.requests[1]["messages"]) for ping in srv.keepalives)   # none earlier


def test_a_provider_without_explicit_cache_lifetimes_is_left_alone(tmp_path):
    srv = FakeResponses([[call("bash", 1, command="sleep 0.8")], [say("done")]])
    try:
        h = make_session(tmp_path, srv.url + "/v1", cache_keepalive_s=0.2)
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    assert len(srv.requests) == 2 and not journal(h, "cache_keepalive")


def test_refusal_disables_refresh_without_generating_a_token(tmp_path, monkeypatch):
    srv = FakeAnthropic([[tool_use("bash", n, command="sleep 0.7")] for n in (1, 2)] + [[text("done")]])
    srv.refuse_empty = True
    try:
        h = claude(tmp_path, srv.url, monkeypatch)
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    assert [ping["max_tokens"] for ping in srv.keepalives] == [0]
    assert len(srv.requests) == 3 and all(r["max_tokens"] > 1 for r in srv.requests)
    assert journal(h, "cache_keepalive")[0]["status"] == 400


@pytest.mark.parametrize("read", [0, 510])
def test_a_miss_or_partial_rewrite_stops_refreshing(tmp_path, monkeypatch, read):
    srv = FakeAnthropic([[tool_use("bash", 1, command="sleep 1.6")], [text("done")]])
    srv.keepalive_usage = {"input_tokens": 0, "cache_creation_input_tokens": 1000 - read,
                           "cache_read_input_tokens": read}
    try:
        h = claude(tmp_path, srv.url, monkeypatch)
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    assert len(srv.keepalives) == 1
    assert not journal(h, "cache_keepalive")[0]["hit"]
    assert meta(h)["cache_keepalive_cost_usd"] == pytest.approx((1000 - read) * 1.25e-5 + read * 1e-6)


def test_stop_when_another_read_would_cost_more_than_the_savings(tmp_path, monkeypatch):
    # 900 cached tokens save $0.0018 on a write. One refresh costs $0.001045; a second would lose money.
    prices = {**PRICES, "cache_write": 3e-6}
    srv, h = run(tmp_path, monkeypatch, [[tool_use("bash", 1, command="sleep 1.1")], [text("done")]],
                 pricing_per_token=prices)
    assert len(srv.keepalives) == 1
    assert meta(h)["cache_keepalive_cost_usd"] == pytest.approx(0.001045)


def test_a_failed_keepalive_never_fails_the_command(tmp_path, monkeypatch):
    srv = FakeAnthropic([[tool_use("bash", 1, command="sleep 1.2; echo fine")], [text("done")]])
    srv.keepalive_error = (529, {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}})
    try:
        h = claude(tmp_path, srv.url, monkeypatch)
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    failed = journal(h, "cache_keepalive")
    assert len(srv.keepalives) == len(failed) == 1
    assert failed[0]["ok"] is False and failed[0]["status"] == 529
    assert "fine" in json.dumps(transcript(h)) and "cache_keepalives" not in meta(h)


def test_the_timeout_still_kills_a_command_that_is_being_kept_warm(tmp_path, monkeypatch):
    srv, h = run(tmp_path, monkeypatch, [[tool_use("bash", 1, command="sleep 30", timeout_s=1)], [text("done")]],
                 cache_keepalive_max=1)
    assert "[killed after 1s timeout]" in json.dumps(transcript(h))
    assert len(srv.keepalives) == 1                              # cache_keepalive_max


@pytest.mark.parametrize("age, expected", [(239.9, 1), (301, 0)])
def test_default_interval_counts_generation_time(tmp_path, monkeypatch, age, expected):
    srv = FakeAnthropic([[tool_use("bash", 1, command="sleep 0.6")], [text("done")]])
    try:
        monkeypatch.setenv("FH_ANTHROPIC_KEY", "sk-ant-test")
        h = make_session(tmp_path, srv.url, provider="anthropic", api_key_env="FH_ANTHROPIC_KEY",
                         model="claude-fable-5-2", pricing_per_token=None)
        a = load_runtime(h).Agent(h)

        def age_request(kind, data):
            if kind == "tool_start":
                a._cache_t0 -= age

        a.observer = age_request
        assert a.run() == 0
        assert a.cfg["cache_keepalive_s"] == 240
        assert len(srv.keepalives) == expected
    finally:
        srv.close()


@pytest.mark.parametrize("cfg", [{"model": "unknown-model", "pricing_per_token": None},
                                 {"max_cost_usd": 0.004}, {"max_cost_usd": 0.005}, {"cache_keepalive_max": 0}])
def test_no_refresh_when_price_unknown_or_limit_reached(tmp_path, monkeypatch, cfg):
    srv, h = run(tmp_path, monkeypatch, [[tool_use("bash", 1, command="sleep 0.7")], [text("done")]], **cfg)
    assert not srv.keepalives


def test_stop_refreshing_as_soon_as_cost_limit_reached(tmp_path, monkeypatch):
    srv, h = run(tmp_path, monkeypatch, [[tool_use("bash", 1, command="sleep 1.2")]], max_cost_usd=0.00552)
    assert len(srv.keepalives) == 1
    assert meta(h)["status"] == "stopped_max_cost"


@pytest.mark.parametrize("end", ["timeout", "cancel", "exit"])
def test_stalled_refresh_does_not_hold_up_command(tmp_path, monkeypatch, end):
    cmd = "sleep 0.7" if end == "exit" else "sleep 1.5; echo late"
    srv = FakeAnthropic([[tool_use("bash", 1, command=cmd, timeout_s=1)], [text("done")]])
    h = claude(tmp_path, srv.url, monkeypatch, cache_keepalive_s=0.15)
    mod = load_runtime(h)
    agent = mod.Agent(h)
    disconnected = threading.Event()

    def stall(handler, body):
        if end == "cancel":
            agent.cancel()
        handler.connection.settimeout(5)
        try:
            if not handler.connection.recv(1):
                disconnected.set()
        except ConnectionResetError:
            disconnected.set()
        except TimeoutError:
            pass

    srv.answer_keepalive = stall
    try:
        start = time.monotonic()
        if end == "cancel":
            with pytest.raises(mod.Cancelled):
                agent.run()
        else:
            assert agent.run() == 0
            expected = "killed after 1s timeout" if end == "timeout" else "exit 0"
            assert expected in json.dumps(transcript(h))
        assert time.monotonic() - start < 3
        assert len(srv.keepalives) == 1 and disconnected.wait(1)
    finally:
        srv.close()


def test_user_can_disable_keepalives_for_new_sessions(tmp_path, monkeypatch):
    from freehand import session

    monkeypatch.setenv("FREEHAND_HOME", str(tmp_path))
    settings = {"provider": "anthropic", "cache_keepalive_s": 0, "cache_keepalive_max": 3}
    (tmp_path / "config.json").write_text(json.dumps(settings))
    config = session.new_config(tmp_path, interactive=True)
    assert config["cache_keepalive_s"] == 0 and config["cache_keepalive_max"] == 3
