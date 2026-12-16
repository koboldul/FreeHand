"""Copilot is exercised offline: the SDK and its authenticated service are never contacted."""
from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS

import pytest

from freehand import cli, connections, copilot_bridge, session, ui
from freehand.runtime import auth, copilot, providers
from freehand.runtime.agent import Agent
from fakes import make_session, meta, transcript


@pytest.fixture(autouse=True)
def no_copilot_credentials(monkeypatch):
    for key in ("COPILOT_GITHUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN", "FREEHAND_COPILOT_PYTHON"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(copilot, "available", lambda: True)


def test_login_default_models_logout_without_copying_tokens(monkeypatch, capsys, isolated_home):
    seen = []

    def invoke(operation, *, notify=None, timeout=300, data=None):
        seen.append(operation)
        if operation == "login":
            assert data == {"allow_plaintext": True}
            notify({"login": {"url": "https://github.com/login/device", "code": "TEST-CODE"}})
        status = {"authenticated": operation != "logout", "login": "octocat"}
        copilot.remember(status)
        if operation == "models":
            return {"status": status, "models": [{"slug": "test-model", "name": "Test"}]}
        return status
    monkeypatch.setattr(copilot, "invoke", invoke)
    session.save_setting("model", "old-model")
    assert cli.main(["login", "copilot", "--default", "--no-browser", "--allow-plaintext"]) == 0
    assert "TEST-CODE" in capsys.readouterr().out
    assert session.read_settings()["provider"] == "copilot"
    assert session.read_settings()["connections"]["current"]["config"]["model"] == "old-model"
    assert session.credentials_problem({"provider": "copilot"}) is None
    assert auth.Store().api_keys() == {} and not (isolated_home / "auth.json").exists()
    assert cli.main(["models", "--provider", "copilot"]) == 0
    assert "test-model" in capsys.readouterr().out
    assert cli.main(["status"]) == 0
    assert "GitHub Copilot" in capsys.readouterr().out
    assert cli.main(["logout", "copilot"]) == 0
    assert not copilot.ready()
    assert seen == ["login", "models", "logout"]
    assert json.loads((isolated_home / "copilot-status.json").read_text()) == {
        "authenticated": False, "login": "octocat"}


def test_missing_sdk_or_auth_has_actionable_error(monkeypatch):
    assert "freehand login copilot" in session.credentials_problem({"provider": "copilot"})
    monkeypatch.setattr(copilot, "available", lambda: False)
    assert "Python 3.11+" in session.credentials_problem({"provider": "copilot"})
    with pytest.raises(copilot.CopilotError, match="Install Copilot"):
        copilot.Bridge().request("status")


def test_failed_login_does_not_change_default(monkeypatch, capsys):
    session.save_setting("provider", "anthropic")
    def fail(*args, **kwargs):
        raise copilot.CopilotError("Authorization expired.")
    monkeypatch.setattr(copilot, "invoke", fail)
    assert cli.main(["login", "copilot", "--default", "--no-browser", "--allow-plaintext"]) == 1
    assert session.read_settings()["provider"] == "anthropic"
    assert "Authorization expired" in capsys.readouterr().err


@pytest.mark.parametrize("terminal, answer, started", [
    (True, "y", True), (True, "", False), (True, "no", False), (True, EOFError, False), (False, "y", False)])
def test_cli_login_asks_before_any_device_code_is_issued(terminal, answer, started, monkeypatch, capsys,
                                                         isolated_home):
    # Issue #344: asking after GitHub's approval would throw that approval away on "no".
    calls = []
    def invoke(operation, *, notify=None, timeout=300, data=None):
        calls.append(data)
        return {"authenticated": True, "login": "octocat"}
    def reply(prompt):
        assert "[y/N]" in prompt
        if answer is EOFError:
            raise EOFError
        return answer
    monkeypatch.setattr(copilot, "invoke", invoke)
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: terminal, raising=False)
    monkeypatch.setattr("builtins.input", reply)
    assert cli.main(["login", "copilot", "--no-browser"]) == (0 if started else 1)
    out = capsys.readouterr()
    assert str(isolated_home / "copilot-sdk") in out.out and "keychain turned off" in out.out
    assert calls == ([{"allow_plaintext": True}] if started else [])
    assert ("--allow-plaintext" in out.err) == (not terminal)


def test_connection_and_model_discovery_use_copilot_not_http(monkeypatch, tmp_path):
    copilot.remember({"authenticated": True, "login": "octocat", "token": "must-not-be-saved"})
    assert "token" not in copilot.cached_status()
    p = next(p for p in connections.overview()["presets"] if p["id"] == "copilot")
    result = connections.mutate({"name": p["name"], "config": p["config"], "default": True})
    config = session.new_config(tmp_path, interactive=True)
    assert config["provider"] == "copilot" and config["model"] == "auto"
    assert connections.credential(config)["ready"]
    monkeypatch.setattr(copilot, "invoke", lambda operation: {"status": {"authenticated": True, "login": "octocat"},
                                                           "models": [{"slug": "claude-test", "name": "Claude"}]})
    assert ui.list_models(config) == ["claude-test"]
    assert connections.models({"id": result["id"]}, tmp_path)["models"] == ["claude-test"]


@pytest.mark.parametrize("extra", [{"auth": "none"}, {"auth": "chatgpt"}, {"auth": "api_key"},
                                  {"api_base": "https://example.com"}, {"request_extra": {"model": "bad"}},
                                  {"gateway": {"api_base": "https://example.com"}}])
def test_copilot_connections_reject_other_routes(extra):
    with pytest.raises(ValueError):
        connections.validate({"provider": "copilot", **extra})


def test_history_preserves_text_tools_images_and_edited_order():
    items = [{"role": "user", "content": [{"type": "text", "text": "look"},
             {"type": "image_url", "image_url": {"url": "data:image/png;base64,aW1hZ2U="}}]},
             {"role": "assistant", "content": "working", "tool_calls": [
                 {"id": "call1", "function": {"name": "bash", "arguments": '{"command":"pwd"}'}}]},
             {"role": "tool", "tool_call_id": "call1", "content": "edited result"},
             {"role": "user", "content": "[harness] unchanged"}]
    original = copy.deepcopy(items)
    events = copilot_bridge.history(items)
    assert items == original
    assert [e["type"] for e in events] == ["user.message", "assistant.message", "tool.execution_start",
                                            "tool.execution_complete", "user.message"]
    assert events[0]["data"]["attachments"][0]["data"] == "aW1hZ2U="
    assert events[1]["data"]["toolRequests"][0]["arguments"] == {"command": "pwd"}
    assert events[3]["data"]["result"]["content"] == "edited result"
    assert copilot_bridge.history(items[-1:])[0]["data"]["content"] == "[harness] unchanged"


def test_unsupported_image_url_is_not_silently_discarded():
    with pytest.raises(copilot.CopilotError, match="inline data URLs"):
        copilot_bridge.history([{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]}])


def test_stream_accumulates_tool_calls_and_usage_without_executing_them():
    async def run():
        emitted = []
        turn = copilot_bridge.Turn(emitted.append)
        turn.event({"type": "assistant.message", "data": {"content": "old imported answer"}})
        assert not turn.messages
        turn.event({"type": "assistant.turn_start"})
        turn.event({"type": "assistant.usage", "data": {"inputTokens": 12, "outputTokens": 3,
                                                         "cacheReadTokens": 4}})
        turn.event({"type": "assistant.reasoning_delta", "data": {"deltaContent": "thinking"}})
        turn.event({"type": "assistant.message_delta", "data": {"deltaContent": "hello"}})
        turn.event({"type": "assistant.message", "data": {"content": "hello", "chunkIndex": 0, "chunkCount": 2}})
        assert not turn.done.is_set()
        turn.event({"type": "assistant.message", "data": {"content": " world", "chunkIndex": 1, "chunkCount": 2,
                   "toolRequests": [{"toolCallId": "c", "name": "bash", "arguments": {"command": "pwd"}}]}})
        assert turn.done.is_set()
        result = turn.result("test-model")
        assert result["output"]["content"] == "hello world"
        assert json.loads(result["output"]["tool_calls"][0]["function"]["arguments"])["command"] == "pwd"
        assert result["usage"]["input_tokens_details"]["cached_tokens"] == 4
        assert emitted[-1]["event"] == "response.completed"
        assert emitted[-2]["event"] == "response.output_item.done"
    asyncio.run(run())


@pytest.mark.parametrize("error_type", ["service", "max_tool_turns"])
@pytest.mark.parametrize("response_state", ["absent", "missing_usage", "partial_chunk"])
def test_service_errors_are_sanitized(error_type, response_state):
    async def run():
        turn = copilot_bridge.Turn(lambda msg: None)
        if response_state != "absent":
            turn.event({"type": "assistant.turn_start"})
            if response_state == "partial_chunk":
                turn.event({"type": "assistant.usage", "data": {"inputTokens": 2, "outputTokens": 1}})
            turn.event({"type": "assistant.message", "data": {"content": "unfinished",
                       "chunkIndex": 0, "chunkCount": 2 if response_state == "partial_chunk" else 1}})
        turn.event({"type": "session.error", "data": {"message": "Bearer do-not-print", "statusCode": 403,
                   "errorType": error_type}})
        with pytest.raises(copilot.CopilotError) as err:
            turn.result("test")
        assert err.value.status == 403 and "do-not-print" not in str(err.value)
    asyncio.run(run())


class Wire:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

    @classmethod
    def from_dict(cls, data):
        return data


@pytest.mark.parametrize("error_at", ["send", "policy"])
@pytest.mark.parametrize("terminal_error", [None, "max_tool_turns", "service"])
@pytest.mark.parametrize("supports_reasoning", [None, False, True])
def test_sdk_session_is_disposable_one_turn_and_declaration_only(monkeypatch, supports_reasoning,
                                                               terminal_error, error_at):
    monkeypatch.setitem(sys.modules, "copilot.tools", NS(Tool=Wire))
    async def run():
        imported, created, cleanup = [], [], []
        policy_calls = 0
        def finish(where):
            if terminal_error is not None and error_at == where:
                callback[0]({"type": "session.error", "data": {"errorType": terminal_error,
                             "message": "do-not-print"}})
        async def import_history(data):
            imported.append(data)
        async def send(data):
            assert data.messages == [] and data.max_tool_turns == 1
            callback[0]({"type": "assistant.turn_start"})
            callback[0]({"type": "assistant.message", "data": {"content": "", "toolRequests": [
                {"toolCallId": "c", "name": "bash", "arguments": {"command": "pwd"}}]}})
            callback[0]({"type": "assistant.usage", "data": {"inputTokens": 2, "outputTokens": 1}})
            finish("send")
        async def abort():
            cleanup.append("abort")
        async def delete(sid):
            cleanup.append(sid)
        callback = []
        def on(handler):
            callback.append(handler)
            return lambda: cleanup.append("unsubscribe")
        async def policy():
            nonlocal policy_calls
            policy_calls += 1
            if policy_calls == 2:
                finish("policy")
            return {"failClosed": False, "managedKeys": [], "bypassPermissionsDisabled": False}
        async def models():
            supports = None if supports_reasoning is None else NS(reasoning_effort=supports_reasoning)
            return [NS(id="test", capabilities=NS(supports=supports))]
        async def create(**kwargs):
            created.append(kwargs)
            return NS(session_id="disposable", on=on, abort=abort,
                      rpc=NS(history=NS(import_conversation=import_history), send_messages=send,
                             managed_settings=NS(get=policy)))
        request = {"prompt": "unchanged prompt", "model": "test", "effort": "low",
                   "items": [{"role": "user", "content": "hello"}],
                   "tools": [{"name": "bash", "description": "unchanged description",
                              "parameters": {"type": "object"}}]}
        async def invoke():
            return await copilot_bridge.call(NS(create_session=create, delete_session=delete, list_models=models),
                NS(SessionHistoryImportConversationRequest=Wire, SendMessagesRequest=Wire), request, lambda msg: None)
        if terminal_error == "service":
            with pytest.raises(copilot.CopilotError):
                await invoke()
        else:
            result = await invoke()
            assert result["output"]["tool_calls"][0]["id"] == "c"
        params = created[0]
        assert params.get("inference") == ({"reasoning_effort": "low"} if supports_reasoning else None)
        assert params["system_message"] == {"mode": "replace", "content": request["prompt"]}
        assert params["tools"]["available_tools"] == ["custom:bash"]
        tool = params["tools"]["definitions"][0]
        assert tool.handler is None and tool.description == "unchanged description"
        assert params["execution"]["max_tool_turns"] == 1
        assert params["execution"]["autopilot"]["continuation_enabled"] is False
        assert params["state"]["infinite_sessions"]["enabled"] is False
        assert not params["enable_config_discovery"] and params["github"]["fetch_managed_settings"]
        assert cleanup == ["unsubscribe", "abort", "disposable"]
        assert imported[0]["events"][0]["data"]["content"] == "hello"
    asyncio.run(run())


def test_provider_real_freehand_loop_executes_bash_and_sees_edited_transcript(tmp_path, monkeypatch):
    sent = []
    class Bridge:
        def request(self, operation, data, **kwargs):
            sent.append(copy.deepcopy(data))
            assert operation == "call" and data["tools"][0]["name"] == "bash"
            if len(sent) == 1:
                output = {"role": "assistant", "content": "", "tool_calls": [{"id": "one", "type": "function",
                    "function": {"name": "bash", "arguments": json.dumps({"command": "echo done > result.txt",
                                                                          "description": "Write result"})}}]}
            else:
                assert any(i.get("role") == "tool" and "exit 0" in i["content"] for i in data["items"])
                output = {"role": "assistant", "content": "done"}
            return {"output": output, "usage": {"input_tokens": 30, "output_tokens": 4}, "status": "completed"}
    monkeypatch.setattr(copilot, "Bridge", Bridge)
    h = make_session(tmp_path, providers.Copilot.api_base, provider="copilot", model="test")
    agent = Agent(h)
    assert agent.run() == 0
    assert (tmp_path / "work" / "result.txt").read_text() == "done\n"
    assert meta(h)["bash_calls"] == 1 and meta(h)["model_calls"] == 2
    assert agent.meta["auth"] == "copilot"
    assert transcript(h)[-2]["content"] == "done" or any(i.get("content") == "done" for i in transcript(h))
    assert sent[0]["prompt"] == sent[1]["prompt"]


def test_copilot_transcripts_convert_to_other_providers():
    items = [{"role": "user", "content": "hello"}]
    for target in (providers.CHAT, providers.RESPONSES, providers.ANTHROPIC):
        converted = providers.convert(items, providers.COPILOT, target)
        assert providers.convert(converted, target, providers.COPILOT) == items


def fake_process(monkeypatch, script):
    real = subprocess.Popen
    seen = []
    def start(args, **kwargs):
        seen.append(kwargs["env"])
        return real([sys.executable, "-u", "-c", script], **kwargs)
    monkeypatch.setattr(copilot.subprocess, "Popen", start)
    return seen


def test_adapter_protocol_reuses_process_and_scrubs_byok_environment(monkeypatch):
    monkeypatch.setenv("COPILOT_PROVIDER_API_KEY", "not-for-copilot")
    seen = fake_process(monkeypatch, 'import sys,json\nfor line in sys.stdin:\n'
                        ' print(json.dumps({"result": {"authenticated": True, "login": "octocat"}}), flush=True)')
    bridge = copilot.Bridge()
    try:
        assert bridge.request("status")["login"] == "octocat"
        pid = bridge.process.pid
        assert bridge.request("status")["authenticated"]
        assert bridge.process.pid == pid and len(seen) == 1
        assert "COPILOT_PROVIDER_API_KEY" not in seen[0]
    finally:
        process = bridge.process
        bridge.close()
    assert process.poll() is not None


def test_adapter_timeout_cancels_child_and_does_not_log_stderr(monkeypatch):
    fake_process(monkeypatch, 'import sys,time\nprint("sensitive diagnostics",file=sys.stderr)\ntime.sleep(30)')
    bridge = copilot.Bridge()
    with pytest.raises(copilot.CopilotError, match="timed out"):
        bridge.request("status", timeout=0.1)
    assert bridge.process is None


def test_adapter_cancellation_kills_child(monkeypatch):
    fake_process(monkeypatch, 'import time\ntime.sleep(30)')
    bridge = copilot.Bridge()
    def cancel():
        raise KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        bridge.request("status", check=cancel)
    assert bridge.process is None


def test_runtime_module_imports_on_python39_syntax():
    import ast
    ast.parse(Path(copilot.__file__).read_text(), feature_version=(3, 9))


def test_web_device_login_exposes_only_verification_fields(monkeypatch, tmp_path):
    from test_server import Client
    from repl_driver import wait_until
    started = []
    def invoke(operation, *, notify=None, timeout=300, data=None):
        if operation == "login":
            started.append(data)
            notify({"login": {"url": "https://github.com/login/device", "code": "TEST-CODE"}})
        status = {"authenticated": operation != "logout", "login": "octocat"}
        copilot.remember(status)
        return status
    monkeypatch.setattr(copilot, "invoke", invoke)
    client = Client(tmp_path / "project")
    try:
        # Without agreement nothing starts: the page is told where the sign-in would be kept and asks first.
        for body in ({"service": "copilot"}, {"service": "copilot", "allow_plaintext": "true"}):
            code, result = client.request("/api/login", body)
            assert code == 200 and result["signin"]["consent"] == str(copilot.storage())
            assert result["signin"]["code"] is None and not started and not client.hub.signin
        code, result = client.request("/api/login", {"service": "copilot", "allow_plaintext": True})
        assert code == 200 and result["signin"]["code"] == "TEST-CODE" and started == [{"allow_plaintext": True}]
        wait_until(lambda: client.hub.signin.get("done"), what="Copilot sign-in")
        settings = client.request("/api/settings")[1]
        row = next(r for r in settings["credentials"] if r["id"] == "copilot")
        assert row["present"] and row["detail"] == "octocat"
        assert client.request("/api/provider", {"service": "copilot"})[0] == 200
        assert session.read_settings()["provider"] == "copilot"
        assert client.request("/api/logout", {"service": "copilot"})[0] == 200
        assert not copilot.ready()
    finally:
        client.close()


def test_large_transcript_write_is_cancellable(monkeypatch):
    fake_process(monkeypatch, 'import time\ntime.sleep(30)')
    bridge = copilot.Bridge()
    with pytest.raises(copilot.CopilotError, match="timed out"):
        bridge.request("call", {"items": ["x" * 2_000_000]}, timeout=0.1)
    assert bridge.process is None


def test_authentication_change_restarts_existing_sdk_process(monkeypatch):
    fake_process(monkeypatch, 'import sys,json\nfor line in sys.stdin:\n'
                 ' print(json.dumps({"result": {"authenticated": True}}), flush=True)')
    bridge = copilot.Bridge()
    try:
        bridge.request("status")
        previous = bridge.process
        copilot.remember({"authenticated": True, "login": "another-user"})
        bridge.request("status")
        assert bridge.process.pid != previous.pid
        assert previous.poll() is not None
    finally:
        bridge.close()


def test_refusal_does_not_execute_tool_calls():
    async def run():
        turn = copilot_bridge.Turn(lambda msg: None)
        turn.event({"type": "assistant.turn_start"})
        turn.event({"type": "assistant.usage", "data": {"contentFilterTriggered": True}})
        turn.event({"type": "assistant.message", "data": {"content": "", "toolRequests": [
            {"toolCallId": "c", "name": "bash", "arguments": {"command": "pwd"}}]}})
        result = turn.result("test")
        assert result["refusal"] == {"type": "content_filter"} and result["output"] == {}
    asyncio.run(run())


def device_login(steps, allow_plaintext):
    """Run the adapter's login against a scripted runtime: *steps* are what successive advances return."""
    calls, emitted, pending = [], [], list(steps)
    def step(data):
        return NS(to_dict=lambda: data)
    async def begin(request):
        calls.append(("begin", request.host))
        return NS(flow_id="flow", step=step({"kind": "device-code", "verificationUri":
                  "https://github.com/login/device", "userCode": "TEST-CODE"}))
    async def advance(request):
        calls.append(("advance", request.flow_id, request.allow_plaintext))
        if isinstance(pending[0], Exception):
            raise pending.pop(0)
        return step(pending.pop(0))
    async def cancel(request):
        calls.append(("cancel", request.flow_id))
    async def connection():
        return "connection"
    async def status():
        return NS(is_authenticated=True, login="octocat")
    def internal(conn):
        assert conn == "connection"
        return NS(account=NS(device_code_login=NS(_begin=begin, _advance=advance, _cancel=cancel)))
    sdk = NS(AccountDeviceCodeLoginBeginRequest=Wire, AccountDeviceCodeLoginAdvanceRequest=Wire,
             AccountDeviceCodeLoginRequest=Wire)
    client = NS(_started_client=connection, get_auth_status=status)
    try:
        return asyncio.run(copilot_bridge.login(client, sdk, internal, emitted.append, allow_plaintext)), calls, emitted
    except Exception as exc:
        return exc, calls, emitted


CONSENT = {"kind": "completed", "result": {"status": "needs-plaintext-consent"}}
DONE = {"kind": "completed", "result": {"status": "completed"}}


def test_sdk_device_login_stores_the_sign_in_only_after_consent(isolated_home):
    # Issue #344: mode="empty" turns the runtime's keychain off, so every device login ends in this question.
    result, calls, emitted = device_login([CONSENT, DONE], True)
    assert result == {"authenticated": True, "login": "octocat"}
    assert emitted == [{"login": {"url": "https://github.com/login/device", "code": "TEST-CODE"}}]
    # A finished flow is not cancelled: the real runtime has closed it and fails that request.
    assert calls == [("begin", "https://github.com"), ("advance", "flow", None), ("advance", "flow", True)]
    # A runtime that can store the sign-in securely is never told to use a file.
    assert device_login([DONE], True)[1] == [("begin", "https://github.com"), ("advance", "flow", None)]


def test_sdk_device_login_without_consent_says_what_is_missing(isolated_home):
    error, calls, _ = device_login([CONSENT, DONE], False)
    assert isinstance(error, copilot.CopilotError)
    assert str(copilot.storage()) in str(error) and "keychain turned off" in str(error)
    assert "Check your system keychain" not in str(error)
    assert calls == [("begin", "https://github.com"), ("advance", "flow", None), ("cancel", "flow")]
    # The runtime asking again after an answer must not loop.
    error, calls, _ = device_login([CONSENT, CONSENT, DONE], True)
    assert isinstance(error, copilot.CopilotError) and [c[2] for c in calls if c[0] == "advance"] == [None, True]


@pytest.mark.parametrize("ending, words", [
    ({"kind": "error"}, "failed or expired"),
    ({"kind": "completed", "result": {"status": "declined"}}, "declined"),
    ({"kind": "completed", "result": {"status": "needs-account-selection"}}, "several GitHub accounts"),
    ({"kind": "input-required"}, "cannot answer")])
def test_sdk_device_login_never_makes_other_decisions(ending, words, isolated_home):
    error, calls, _ = device_login([ending, DONE], True)
    assert isinstance(error, copilot.CopilotError) and words in str(error)
    assert calls == [("begin", "https://github.com"), ("advance", "flow", None), ("cancel", "flow")]


def test_sdk_device_login_names_an_expired_code_without_repeating_the_runtime(isolated_home):
    # Seen with the real runtime: an expired code fails the advance request instead of returning an error step.
    expired = RuntimeError("Request account.deviceCodeLogin.advance failed: Device code expired before authorization "
                           "completed secret-detail")
    error, calls, _ = device_login([expired], True)
    assert isinstance(error, copilot.CopilotError) and "device code expired" in str(error)
    assert "secret-detail" not in str(error) and error.__cause__ is None
    assert calls == [("begin", "https://github.com"), ("advance", "flow", None), ("cancel", "flow")]
    # Anything else stays the adapter's general failure, and a failure while saving is not called an expiry.
    for steps in ([RuntimeError("connection reset secret-detail")], [CONSENT, RuntimeError("expired secret-detail")]):
        error, calls, _ = device_login(steps, True)
        assert isinstance(error, RuntimeError) and calls[-1] == ("cancel", "flow")


def test_login_request_carries_the_storage_decision_to_the_adapter_process(monkeypatch, isolated_home):
    fake_process(monkeypatch, 'import sys,json\nfor line in sys.stdin:\n request = json.loads(line)\n'
                 ' print(json.dumps({"result": {"authenticated": True, "login": json.dumps(request)}}), flush=True)')
    received = json.loads(copilot.invoke("login", data={"allow_plaintext": True})["login"])
    assert received == {"operation": "login", "allow_plaintext": True} and copilot_bridge.storage_decision(received)
    assert json.loads(copilot.invoke("login")["login"]) == {"operation": "login"}


def test_adapter_passes_the_storage_decision_only_when_it_is_true():
    assert copilot_bridge.storage_decision({"operation": "login", "allow_plaintext": True}) is True
    for other in ({}, {"allow_plaintext": "yes"}, {"allow_plaintext": 1}, {"allow_plaintext": False}):
        assert copilot_bridge.storage_decision(other) is False


def test_invalid_copilot_settings_never_start_the_adapter(monkeypatch, tmp_path):
    def unexpected():
        pytest.fail("must reject custom routing before starting the SDK")
    monkeypatch.setattr(copilot, "Bridge", unexpected)
    agent = NS(cfg={"provider": "copilot", "api_base": "https://example.com"})
    with pytest.raises(providers.HTTPStatusError) as err:
        providers.Copilot().send(agent, None, "copilot")
    assert "official SDK" in err.value.body


def test_tui_copilot_login_is_offered_without_changing_other_choices(monkeypatch):
    picked, asked, said = [], [], []
    agent = NS(cfg={"provider": "copilot"})
    answers = [4, 0, 4, 1, 4, None]
    def choose(title, rows, **kwargs):
        if "sign-in in a file" in title:
            asked.append(kwargs["subtitle"])
            assert [r[0] for r in rows] == ["Continue", "Cancel"]
        else:
            assert rows[0][0] == "Continue with ChatGPT" and "Copilot" in rows[4][0]
        return answers.pop(0)
    fake = NS(agent=agent, select=choose, adopt_credentials=lambda: True, say=lambda *args: said.append(args[0]))
    monkeypatch.setattr(cli, "login_copilot", lambda args: picked.append((args.default, args.allow_plaintext)))
    assert ui.Interactive.login(fake)
    assert picked == [(True, True)] and asked == [copilot.storage_notice()]
    # Cancel, or Escape, starts nothing: no device code for a sign-in that would not be kept.
    for _ in range(2):
        ui.Interactive.login(fake)
    assert picked == [(True, True)] and len(asked) == 3 and all("nothing was saved" in s for s in said[-2:])


@pytest.fixture
def unrestricted_managed_policy():
    return {"failClosed": False, "managedKeys": ["model", "permissions"],
            "settings": {"model": "auto", "permissions": {}},
            "permissionsContext": {"failClosed": False, "permissions": {
                "_defaultAskActive": False, "_mcpDefaultAskActive": False, "_customToolDefaultAskActive": False}}}


@pytest.mark.parametrize("managed", [[], ["model"], ["permissions"], ["model", "permissions"]])
def test_sdk_defaults_and_empty_managed_permissions_are_supported(managed, unrestricted_managed_policy):
    snapshot = unrestricted_managed_policy
    snapshot["managedKeys"] = managed
    snapshot["settings"] = {key: snapshot["settings"][key] for key in managed}
    if "permissions" not in managed:
        snapshot["permissionsContext"] = {"failClosed": False}
    copilot_bridge.check_policy(snapshot)


@pytest.mark.parametrize("permissions", [
    {"deny": ["Shell(git push *)"]}, {"ask": ["Shell(*)"]}, {"allow": []}, {"limitTo": []},
    {"disableBypassPermissionsMode": "disable"}, {"defaultMode": "manual"}, {"futureRule": False},
    None, False, []])
def test_nonempty_or_malformed_permission_policies_fail_closed(permissions, unrestricted_managed_policy):
    snapshot = unrestricted_managed_policy
    snapshot["settings"]["permissions"] = permissions
    with pytest.raises(copilot.CopilotError) as err:
        copilot_bridge.check_policy(snapshot)
    assert err.value.status == 403


@pytest.mark.parametrize("managed, permissions", [
    (["model", "permissions"], {"deny": ["Shell(*)"]}),
    (["model", "permissions"], {"_limitToLists": []}),
    (["model", "permissions"], {"_defaultAskActive": True}),
    (["model", "permissions"], {"_mcpDefaultAskActive": True}),
    (["model", "permissions"], {"_customToolDefaultAskActive": True}),
    (["model", "permissions"], {"_defaultAskActive": 0}),
    (["model", "permissions"], {"futureRule": False}),
    (["model", "permissions"], None),
    (["model"], {"deny": ["Shell(*)"]}),
    ([], {"deny": ["Shell(*)"]})])
def test_retained_permission_restrictions_fail_closed(managed, permissions, unrestricted_managed_policy):
    snapshot = unrestricted_managed_policy
    snapshot["managedKeys"] = managed
    snapshot["settings"] = {key: snapshot["settings"][key] for key in managed}
    snapshot["permissionsContext"]["permissions"] = permissions
    with pytest.raises(copilot.CopilotError, match="unsupported managed settings"):
        copilot_bridge.check_policy(snapshot)


@pytest.mark.parametrize("override", [
    {"permissionsContext": None},
    {"permissionsContext": {"failClosed": False}},
    {"permissionsContext": {"failClosed": 0, "permissions": {}}},
    {"permissionsContext": {"failClosed": False, "permissions": {}, "futureRule": False}},
    {"permissionsAllowIntersected": True}, {"permissionsAllowIntersected": 0},
    {"bypassPermissionsDisabled": True}, {"sandboxEnabledByUndeterminedPolicy": True},
    {"policyHelperFailure": {}}, {"failClosed": 0}, {"managedKeys": "model"}, {"managedKeys": []},
    {"settings": {"model": None, "permissions": {}}},
    {"settings": {"model": "auto", "permissions": {}, "sandbox": {}}}])
def test_empty_permissions_do_not_hide_unsupported_policy(override, unrestricted_managed_policy):
    snapshot = unrestricted_managed_policy
    snapshot.update(override)
    with pytest.raises(copilot.CopilotError, match="unsupported managed settings"):
        copilot_bridge.check_policy(snapshot)


@pytest.mark.parametrize("snapshot", [None, {}, {"failClosed": True},
    {"failClosed": False, "managedKeys": ["permissions"]},
    {"failClosed": False, "managedKeys": ["sandbox"]},
    {"failClosed": False, "managedKeys": ["model"]},
    {"failClosed": False, "managedKeys": [], "bypassPermissionsDisabled": True}])
def test_organization_controls_fail_closed(snapshot):
    with pytest.raises(copilot.CopilotError, match="managed settings"):
        copilot_bridge.check_policy(snapshot)


@pytest.mark.parametrize("limit_first", [False, True])
def test_policy_change_during_inference_does_not_release_tool_calls(limit_first, unrestricted_managed_policy):
    async def run():
        turn = copilot_bridge.Turn(lambda msg: None)
        turn.event({"type": "session.managed_settings_resolved", "data": unrestricted_managed_policy})
        assert not turn.done.is_set()
        turn.event({"type": "assistant.turn_start"})
        turn.event({"type": "assistant.message", "data": {"toolRequests": [
            {"toolCallId": "c", "name": "bash", "arguments": {"command": "pwd"}}]}})
        turn.event({"type": "assistant.usage", "data": {"inputTokens": 2, "outputTokens": 1}})
        if limit_first:
            turn.event({"type": "session.error", "data": {"errorType": "max_tool_turns"}})
        restricted = copy.deepcopy(unrestricted_managed_policy)
        restricted["settings"]["permissions"] = {"deny": ["Shell(*)"]}
        restricted["permissionsContext"]["permissions"]["deny"] = ["Shell(*)"]
        turn.event({"type": "session.managed_settings_resolved", "data": restricted})
        if not limit_first:
            turn.event({"type": "session.error", "data": {"errorType": "max_tool_turns"}})
        assert turn.done.is_set()
        with pytest.raises(copilot.CopilotError, match="managed settings"):
            turn.result("test")
    asyncio.run(run())


def test_adding_api_key_does_not_replace_copilot_default(monkeypatch, isolated_home):
    copilot.remember({"authenticated": True, "login": "octocat"})
    session.set_default_provider("copilot")
    _, other_default = cli.save_key("OpenAI", "openai-responses", "OPENAI_API_KEY", "fixture-only")
    assert other_default and session.read_settings()["provider"] == "copilot"


def test_idle_adapter_releases_native_runtime_memory(monkeypatch):
    from repl_driver import wait_until
    monkeypatch.setattr(copilot, "IDLE_SECONDS", 0.05)
    fake_process(monkeypatch, 'import sys,json\nfor line in sys.stdin:\n'
                 ' print(json.dumps({"result": {"authenticated": True}}), flush=True)')
    bridge = copilot.Bridge()
    try:
        bridge.request("status")
        process = bridge.process
        wait_until(lambda: process.poll() is not None, timeout=2, what="idle SDK process to stop")
        assert bridge.process is None
    finally:
        bridge.close()


@pytest.mark.parametrize("configured, expected", [(1048576, 200000), (None, 200000), (80000, 80000), ("80000", 80000)])
def test_active_window_reaches_the_model_and_survives_resume(tmp_path, monkeypatch, configured, expected):
    seen = []

    class Bridge:
        def request(self, operation, data, **kwargs):
            seen.append(copy.deepcopy(data["items"]))
            turn = copilot_bridge.Turn(lambda msg: None)
            if len(seen) == 1:
                turn.event({"type": "session.usage_info", "data": {"tokenLimit": 200000, "currentTokens": 171329}})
            turn.event({"type": "assistant.turn_start"})
            turn.event({"type": "session.usage_info", "agentId": "other", "data": {"tokenLimit": 256}})
            turn.event({"type": "session.usage_info", "data": {"tokenLimit": True}})
            turn.event({"type": "assistant.usage", "data": {"inputTokens": 171329, "outputTokens": 3}})
            turn.event({"type": "assistant.message", "data": {"content": "ok"}})
            return turn.result(data["model"])

    monkeypatch.setattr(copilot, "Bridge", Bridge)
    h = make_session(tmp_path, providers.Copilot.api_base, provider="copilot", model="test", context_window=configured)
    initial = (h / "config.json").read_bytes()
    first = Agent(h)
    first.start()
    assert first.submit("first")[0] == "replied"
    second = Agent(h)
    assert second.start() and second.cfg["context_window"] == expected
    assert second.submit("next")[0] == "replied"
    assert any(f"context 171,329 / {expected:,} tokens" in item.get("content", "") for item in seen[1])
    assert second.cfg["context_window"] == expected
    assert (h / "config.json").read_bytes() == initial
    (h / "config.json").write_text(json.dumps({**json.loads(initial), "model": "another", "context_window": 500000}))
    third = Agent(h)
    assert third.start() and third.cfg["context_window"] == 500000


def test_copilot_can_report_a_larger_window_on_a_later_turn(tmp_path, monkeypatch):
    limits = iter([128000, 272000])

    class Bridge:
        def request(self, operation, data, **kwargs):
            return {"output": {"role": "assistant", "content": "ok"}, "usage": {"input_tokens": 30},
                    "status": "completed", "_provider_context_window": next(limits)}

    monkeypatch.setattr(copilot, "Bridge", Bridge)
    h = make_session(tmp_path, providers.Copilot.api_base, provider="copilot", model="test", context_window=1048576)
    agent = Agent(h)
    agent.start()
    for limit in (128000, 272000):
        assert agent.submit("test")[0] == "replied"
        assert agent.cfg["context_window"] == limit


def test_window_tracks_imported_history_instead_of_disposable_summary(tmp_path, monkeypatch):
    class Bridge:
        def request(self, operation, data, **kwargs):
            return {"output": {"role": "assistant", "content": "ok"}, "usage": {"input_tokens": 6230},
                    "status": "completed", "_provider_context_window": 200000, "_provider_context_tokens": 198000}

    monkeypatch.setattr(copilot, "Bridge", Bridge)
    h = make_session(tmp_path, providers.Copilot.api_base, provider="copilot", model="test", context_window=1048576)
    agent = Agent(h)
    assert agent.run() == 0
    assert "context 198,000 / 200,000 tokens" in agent.status_line()
    assert agent.meta["input_tokens"] == 6230


def test_auto_uses_the_active_window_instead_of_an_unrelated_catalog_default(tmp_path, monkeypatch):
    monkeypatch.setattr(session, "context_window", lambda slug: 32000)
    d = session.create(tmp_path, interactive=True, overrides={"provider": "copilot", "model": "auto"})
    agent = Agent(d)
    agent.start()
    agent.meta["copilot_window"] = {"model": "auto", "limit": 200000}
    agent.provider.apply_window(agent)
    assert agent.cfg["context_window"] == 200000


def test_auto_keeps_explicit_limit_and_other_providers_keep_the_catalog(monkeypatch):
    monkeypatch.setattr(session, "context_window", lambda slug: 32000)
    cfg = {"provider": providers.COPILOT, "model_defaults": {"context_window": 4096}}
    assert session.model_changes(cfg, "auto")["context_window"] == 4096
    assert session.model_changes({"provider": providers.CHAT}, "auto")["context_window"] == 32000
    assert session.model_changes({"provider": providers.COPILOT}, "auto")["context_window"] is None


@pytest.mark.parametrize("value", [None, 0, -1, True, "200000"])
def test_unusable_sdk_window_is_not_a_measurement(value):
    turn = copilot_bridge.Turn(lambda msg: None)
    turn.event({"type": "session.usage_info", "data": {"tokenLimit": value}})
    turn.event({"type": "assistant.turn_start"})
    turn.event({"type": "assistant.usage", "data": {"contentFilterTriggered": True}})
    assert "_provider_context_window" not in turn.result("test")


def test_copilot_status_includes_new_tool_output_without_billing_it(tmp_path, monkeypatch):
    seen = []

    class Bridge:
        def request(self, operation, data, **kwargs):
            seen.append(copy.deepcopy(data["items"]))
            output = {"role": "assistant", "content": "ok"}
            if len(seen) == 1:
                output = {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "one", "type": "function", "function": {"name": "bash",
                     "arguments": json.dumps({"command": "printf '%04000d' 1"})}}]}
            return {"output": output, "usage": {"input_tokens": 30}, "status": "completed",
                    "_provider_context_window": 200000, "_provider_context_tokens": 150000}

    monkeypatch.setattr(copilot, "Bridge", Bridge)
    h = make_session(tmp_path, providers.Copilot.api_base, provider="copilot", model="test")
    agent = Agent(h)
    assert agent.run() == 0
    status = seen[1][-1]["content"]
    assert "context 151," in status and "/ 200,000 tokens" in status
    assert agent.meta["input_tokens"] == 60
