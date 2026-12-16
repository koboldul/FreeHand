"""Opt-in native SDK contract test. Requires a pre-downloaded runtime; all inference stays on loopback."""
from __future__ import annotations

import asyncio
import os
import subprocess
import sys

import pytest

from fake_providers import FakeChat
from freehand import copilot_bridge


DEVICE_CODE_API = """
import importlib.util, sys
if importlib.util.find_spec("copilot") is None:
    sys.exit(77)
from copilot import CopilotClient
import copilot.rpc as sdk
from copilot._generated.rpc import _InternalServerRpc
assert callable(CopilotClient._started_client)
api = _InternalServerRpc(None).account.device_code_login
assert all(callable(getattr(api, name)) for name in ("_begin", "_advance", "_cancel"))
assert sdk.AccountDeviceCodeLoginAdvanceRequest(flow_id="f", allow_plaintext=True).to_dict() == {
    "flowId": "f", "allowPlaintext": True}
assert sdk.AccountDeviceCodeLoginBeginRequest(host="https://github.com").to_dict() == {"host": "https://github.com"}
assert sdk.AccountDeviceCodeLoginRequest(flow_id="f").to_dict() == {"flowId": "f"}
"""


def test_pinned_sdk_still_has_the_device_code_api_the_adapter_uses(tmp_path):
    # Sign-in passes the storage decision through an API the SDK keeps private (issue #344); a version bump that
    # moves it must fail here, not at somebody's sign-in. Needs the SDK but no runtime. It runs in its own
    # interpreter because other tests put src/freehand/runtime on sys.path, where `copilot` is Freehand's module.
    done = subprocess.run([sys.executable, "-I", "-c", DEVICE_CODE_API], cwd=tmp_path, capture_output=True, text=True,
                          timeout=120)
    if done.returncode == 77:
        pytest.skip("The optional Copilot SDK is not installed")
    assert done.returncode == 0, done.stderr[-2000:]


@pytest.mark.parametrize("empty_managed_permissions", [False, True])
def test_native_sdk_preserves_prompt_tools_history_and_one_call_per_turn(tmp_path, monkeypatch,
                                                                       empty_managed_permissions):
    runtime = os.environ.get("FREEHAND_TEST_COPILOT_RUNTIME")
    if not runtime:
        pytest.skip("Set FREEHAND_TEST_COPILOT_RUNTIME to a pre-downloaded Copilot runtime bundle")
    for key in list(os.environ):
        if key.startswith(("COPILOT_", "GITHUB_", "GH_", "OPENAI_", "ANTHROPIC_")):
            monkeypatch.delenv(key)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("COPILOT_CLI_EXTRACT_DIR", runtime)
    sdk_module = pytest.importorskip("copilot")
    from copilot import rpc
    from copilot._cli_download import get_cached_cli_path
    assert get_cached_cli_path(), "Download the pinned SDK runtime before running this offline test"
    srv = FakeChat([{"content": "Searching.", "tool_calls": [("bash", {"command": "pwd"})]}, {"content": "done"}])
    original_options = copilot_bridge.options
    def options():
        params = original_options()
        params["github"] = {"capi": {"enabled": False}, "fetch_managed_settings": False}
        if empty_managed_permissions:
            params["policy"] = {"managed_settings": sdk_module.ManagedSettings(
                permissions=sdk_module.ManagedSettingsPermissions())}
        params["inference"] = {"default_provider": "offline", "providers": [
            {"name": "offline", "type": "openai", "base_url": srv.url + "/v1", "wire_api": "completions"}]}
        params["working_directory"] = str(tmp_path)
        return params
    monkeypatch.setattr(copilot_bridge, "options", options)
    async def run():
        client = sdk_module.CopilotClient(mode="empty", github={"use_logged_in_user": False},
            runtime=sdk_module.RuntimeConnection.for_inprocess(base_directory=str(tmp_path / "runtime")))
        try:
            params = original_options()
            params.update(github={"fetch_managed_settings": False}, tools={"available_tools": []})
            if empty_managed_permissions:
                params["policy"] = {"managed_settings": sdk_module.ManagedSettings(
                    permissions=sdk_module.ManagedSettingsPermissions())}
            params["execution"]["max_tool_turns"] = 0
            signin = await asyncio.wait_for(client.create_session(**params), 15)
            assert callable(signin.rpc.accounts.login.begin)
            if empty_managed_permissions:
                snapshot = await signin.rpc.managed_settings.get()
                assert "permissions" in snapshot.managed_keys
                assert snapshot.settings["permissions"] == {}
                copilot_bridge.check_policy(snapshot)
            await client.delete_session(signin.session_id)
            request = {"model": "offline-model", "prompt": "Exact Freehand prompt.",
                       "items": [{"role": "user", "content": "Please inspect."}],
                       "tools": [{"name": "bash", "description": "Exact tool description.",
                                  "parameters": {"type": "object", "properties": {"command": {"type": "string"}},
                                                 "required": ["command"]}}]}
            output = await asyncio.wait_for(copilot_bridge.call(client, rpc, request, lambda m: None), 30)
            assert len(srv.requests) == 1
            assert output["_provider_context_window"] > output["_provider_context_tokens"] > 0
            assert srv.requests[0]["messages"] == [
                {"role": "system", "content": request["prompt"]}, *request["items"]]
            assert srv.requests[0]["tools"] == [{"type": "function", "function": request["tools"][0]}]
            request["items"].extend([output["output"], {"role": "tool", "tool_call_id": "call_0_0",
                                                       "content": "Edited tool result from Freehand"}])
            output = await asyncio.wait_for(copilot_bridge.call(client, rpc, request, lambda m: None), 30)
            assert len(srv.requests) == 2
            assert output["output"] == {"role": "assistant", "content": "done"}
            assert srv.requests[1]["messages"][-1] == request["items"][-1]
            assert output["usage"]["input_tokens_details"]["cached_tokens"] == 800
        finally:
            await client.stop()
    try:
        asyncio.run(run())
    finally:
        srv.close()
