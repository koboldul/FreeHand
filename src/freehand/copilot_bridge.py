"""One-turn adapter for the official Copilot SDK, isolated from the Python 3.9 agent runtime.

No tools execute here. Each request imports Freehand's current transcript into a fresh SDK session; the SDK's
pending tool calls are returned to Freehand, then the disposable session is aborted and deleted.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import sys
from typing import Any, Callable

from freehand.runtime import auth
from freehand.runtime.copilot import CopilotError, INSTALL, storage


def history(items: list[dict]) -> list[dict]:
    events = []
    for index, item in enumerate(items):
        role, content = item.get("role"), item.get("content") or ""
        attachments = []
        if isinstance(content, list):
            text = []
            for part in content:
                if part.get("type") == "text":
                    text.append(part.get("text", ""))
                elif part.get("type") == "image_url":
                    url = (part.get("image_url") or {}).get("url", "")
                    if not url.startswith("data:") or ";base64," not in url:
                        raise CopilotError("Copilot image inputs must be inline data URLs, not remote URLs or paths.")
                    head, data = url.split(";base64,", 1)
                    attachments.append({"type": "blob", "mimeType": head[5:], "data": data,
                                        "displayName": "image"})
                else:
                    raise CopilotError("Unsupported Copilot message content; use text or inline images.")
            content = "".join(text)
        if role == "user":
            events.append({"type": "user.message", "data": {"content": content, "attachments": attachments}})
        elif role == "assistant":
            calls = [{"toolCallId": c["id"], "name": c["function"]["name"],
                      "arguments": json.loads(c["function"].get("arguments") or "{}")}
                     for c in item.get("tool_calls") or []]
            events.append({"type": "assistant.message", "data": {"messageId": f"freehand-{index}",
                           "content": content, "toolRequests": calls}})
            events.extend({"type": "tool.execution_start", "data": {"toolCallId": c["toolCallId"],
                           "toolName": c["name"], "arguments": c["arguments"]}} for c in calls)
        elif role == "tool":
            events.append({"type": "tool.execution_complete", "data": {"toolCallId": item["tool_call_id"],
                           "success": True, "result": {"content": content}}})
        else:
            raise CopilotError("Unsupported Copilot transcript role; expected user, assistant or tool.")
    return events


def _unrestricted_permissions(context: Any, *, require_permissions: bool) -> bool:
    if (not isinstance(context, dict) or context.get("failClosed") is not False
            or context.keys() - {"failClosed", "permissions"}):
        return False
    flags = {"_defaultAskActive", "_mcpDefaultAskActive", "_customToolDefaultAskActive"}
    permissions = context.get("permissions")
    if permissions is None:
        return not require_permissions
    return (isinstance(permissions, dict)
            and all(key in flags and value is False for key, value in permissions.items()))


def _supported_policy(data: dict) -> bool:
    managed = data.get("managedKeys", [])
    if not isinstance(managed, list) or any(key not in ("model", "permissions") for key in managed):
        return False
    context = data.get("permissionsContext")
    # Flattened settings can omit intersected allowlists; the retained context must also be unrestricted.
    if context is not None and not _unrestricted_permissions(context, require_permissions="permissions" in managed):
        return False
    settings = data.get("settings")
    if not managed:
        return settings is None or (isinstance(settings, dict) and not settings)
    if not isinstance(settings, dict) or set(settings) != set(managed):
        return False
    if "model" in settings and not isinstance(settings["model"], str):
        return False
    return ("permissions" not in settings
            or (isinstance(settings["permissions"], dict) and not settings["permissions"] and context is not None))


def check_policy(snapshot: Any) -> None:
    data = snapshot if isinstance(snapshot, dict) else snapshot.to_dict() if snapshot is not None else None
    flags = ("bypassPermissionsDisabled", "sandboxEnabledByUndeterminedPolicy", "permissionsAllowIntersected")
    if (not isinstance(data, dict) or data.get("failClosed") is not False
            or any(data.get(key) is not None and data[key] is not False for key in flags)
            or data.get("policyHelperFailure") is not None or not _supported_policy(data)):
        raise CopilotError("This Copilot connection has unsupported managed settings or unresolved policy. "
                           "Freehand's external tool loop cannot enforce those controls; use an approved "
                           "Copilot client instead.", 403)


class Turn:
    def __init__(self, emit: Callable[[dict], Any]):
        self.emit = emit
        self.done = asyncio.Event()
        self.messages: list[dict] = []
        self.usage: dict | None = None
        self.window: int | None = None
        self.context: int | None = None
        self.error: CopilotError | None = None
        self.finish = ""
        self.refusal = False
        self.reasoning = False
        self.active = False
        self.complete = False

    def event(self, event: Any) -> None:
        event = event if isinstance(event, dict) else event.to_dict()
        kind, data = event.get("type"), event.get("data") or {}
        if event.get("agentId") or data.get("agentId"):
            return
        if kind == "session.usage_info":
            # This event can precede turn_start. Ignore invalid samples, not a previously valid limit.
            limit = data.get("tokenLimit")
            if type(limit) is int and limit > 0:
                self.window = min(self.window, limit) if self.window else limit
        if kind == "assistant.turn_start":
            self.active = True
        if kind == "session.managed_settings_resolved":
            try:
                check_policy(data)
            except CopilotError as exc:
                self.error = exc
                self.done.set()
        if not self.active and kind != "session.error":
            return
        if kind == "assistant.message_delta":
            self.emit({"event": "response.output_text.delta", "data": {"delta": data.get("deltaContent", "")}})
        elif kind == "assistant.reasoning_delta":
            if not self.reasoning:
                self.emit({"event": "response.reasoning_summary_part.added", "data": {}})
                self.reasoning = True
            self.emit({"event": "response.reasoning_summary_text.delta",
                       "data": {"delta": data.get("deltaContent", "")}})
        elif kind == "assistant.message":
            self.messages.append(data)
        elif kind == "assistant.usage":
            self.usage = {"input_tokens": data.get("inputTokens") or 0,
                          "output_tokens": data.get("outputTokens") or 0,
                          "input_tokens_details": {"cached_tokens": data.get("cacheReadTokens") or 0,
                                                   "cache_write_tokens": data.get("cacheWriteTokens") or 0}}
            self.finish = data.get("finishReason") or ""
            self.refusal = bool(data.get("contentFilterTriggered")) or self.finish == "content_filter"
        elif kind == "session.error":
            # The deliberate one-turn SDK limit is the handoff to Freehand, not a failed model response.
            if data.get("errorType") == "max_tool_turns" and self.complete:
                return
            status = data.get("statusCode") or 400
            # Service exceptions can contain headers, URLs or tokens. Only a fixed explanation crosses the pipe.
            self.error = CopilotError("Copilot could not complete the request. Check the selected model, "
                                      "subscription, organization policies and network.", status)
            self.done.set()
        elif kind == "session.idle":
            self.done.set()
        if self.messages and self.usage is not None:
            last = self.messages[-1]
            if (last.get("chunkIndex") or 0) + 1 >= (last.get("chunkCount") or 1):
                self.complete = True
                self.done.set()

    def result(self, model: str) -> dict:
        if self.error:
            raise self.error
        extra = {}
        if self.window is not None:
            extra["_provider_context_window"] = self.window
        if self.context is not None:
            extra["_provider_context_tokens"] = self.context
        if self.refusal:
            return {"output": {}, "usage": self.usage or {}, "status": "completed", "model": model,
                    "refusal": {"type": "content_filter"}, **extra}
        if not self.messages:
            raise CopilotError("Copilot ended the request without an assistant response.")
        calls, seen = [], set()
        for message in self.messages:
            for call in message.get("toolRequests") or []:
                if call["toolCallId"] not in seen:
                    seen.add(call["toolCallId"])
                    calls.append({"id": call["toolCallId"], "type": "function", "function": {
                        "name": call["name"], "arguments": json.dumps(call.get("arguments") or {})}})
        output = {"role": "assistant", "content": "".join(m.get("content") or "" for m in self.messages)}
        if calls:
            output["tool_calls"] = calls
        if self.reasoning:
            self.emit({"event": "response.reasoning_summary_part.done", "data": {}})
        self.emit({"event": "response.output_item.done", "data": {}})
        self.emit({"event": "response.completed", "data": {}})
        return {"output": output, "usage": self.usage or {}, "model": model,
                "status": "incomplete" if self.finish in ("length", "max_tokens") else "completed",
                "incomplete_details": {"reason": "max_output_tokens"} if self.finish in ("length", "max_tokens")
                else None, **extra}


def options() -> dict:
    # Disable all ambient instruction/tool discovery: the existing Freehand prompt and tool schemas are authoritative.
    return {"enable_config_discovery": False, "instructions": {"skip_custom_instructions": True},
            "hooks": {"enable_repository_hooks": False, "enable_host_hooks": False},
            "state": {"infinite_sessions": {"enabled": False}, "memory": {"enabled": False},
                      "enable_cross_session_store": False, "skip_embedding_retrieval": True},
            "skills": {"enabled": False}, "execution": {"max_tool_turns": 1,
            "autopilot": {"continuation_enabled": False, "max_continues": 0}},
            "github": {"fetch_managed_settings": True}, "events": {"streaming": True}}


async def call(client: Any, sdk: Any, request: dict, emit: Callable[[dict], Any]) -> dict:
    from copilot.tools import Tool
    turn = Turn(emit)
    params = options()
    params.update(model=request["model"], system_message={"mode": "replace", "content": request["prompt"]},
                  tools={"definitions": [Tool(name=t["name"], description=t["description"],
                         parameters=t["parameters"], handler=None, defer="never", overrides_built_in_tool=True)
                         for t in request["tools"]],
                         "available_tools": [f"custom:{t['name']}" for t in request["tools"]]})
    if request.get("effort"):
        model = next((m for m in await client.list_models() if m.id == request["model"]), None)
        supports = model.capabilities.supports if model is not None else None
        if supports is not None and supports.reasoning_effort:
            params.setdefault("inference", {})["reasoning_effort"] = request["effort"]
    session = await client.create_session(**params)
    unsubscribe = session.on(turn.event)
    try:
        check_policy(await session.rpc.managed_settings.get())
        imported = sdk.SessionHistoryImportConversationRequest.from_dict({"events": history(request["items"])})
        await session.rpc.history.import_conversation(imported)
        # Only the imported history reflects what Freehand will send again. Usage after SDK compaction
        # describes a shorter, disposable conversation. This experimental RPC may not be available.
        with contextlib.suppress(Exception):
            info = (await session.rpc.metadata.get_context_attribution(timeout=1)).context_attribution
            if info and type(info.prompt_token_limit) is int and info.prompt_token_limit > 0:
                turn.window = info.prompt_token_limit
                if type(info.total_tokens) is int and info.total_tokens > 0:
                    turn.context = info.total_tokens
        await session.rpc.send_messages(sdk.SendMessagesRequest(messages=[], max_tool_turns=1))
        await turn.done.wait()
        check_policy(await session.rpc.managed_settings.get())
        return turn.result(request["model"])
    finally:
        unsubscribe()
        # A declaration-only tool has no handler. Abort it rather than submitting a made-up tool result.
        with contextlib.suppress(Exception):
            await asyncio.wait_for(session.abort(), 5)
        with contextlib.suppress(Exception):
            await asyncio.wait_for(client.delete_session(session.session_id), 5)


async def status(client: Any) -> dict:
    info = await client.get_auth_status()
    return {"authenticated": info.is_authenticated, "login": info.login or ""}


def storage_decision(request: dict) -> bool:
    # Only an explicit true is consent to a credential file; anything else leaves the sign-in unsaved.
    return request.get("allow_plaintext") is True


async def login(client: Any, sdk: Any, internal: Any, emit: Callable[[dict], Any],
                allow_plaintext: bool = False) -> dict:
    # mode="empty" turns the runtime's keychain off, so a device login always ends by asking whether the sign-in may
    # be kept in a file. The session-scoped login API has no field for that answer; this server-scoped one does.
    # *internal* is its entry point, which the SDK does not export: the pinned version is checked by a test.
    api = internal(await client._started_client()).account.device_code_login
    flow, answered = None, False
    try:
        flow = await api._begin(sdk.AccountDeviceCodeLoginBeginRequest(host="https://github.com"))
        step = flow.step
        while True:
            data = step.to_dict()
            kind, outcome = data.get("kind"), (data.get("result") or {}).get("status")
            if kind == "completed" and outcome == "completed":
                flow = None                     # the runtime has closed it; cancelling now is a failed request
                return await status(client)
            decision = None
            if outcome == "needs-plaintext-consent":
                if not allow_plaintext or answered:
                    raise CopilotError(
                        "GitHub authorized the sign-in, but it was not saved. Freehand runs the Copilot runtime with "
                        f"its system keychain turned off, so the sign-in can only be kept in a file under {storage()}"
                        ", and that needs your agreement. Run `freehand login copilot` and agree, or use a supported "
                        "environment token; see docs/copilot.md.")
                decision = answered = True
            elif kind == "device-code":
                if str(data.get("verificationUri") or "").rstrip("/") != "https://github.com/login/device":
                    raise CopilotError("Copilot returned an unexpected GitHub verification address.")
                emit({"login": {"url": data["verificationUri"], "code": data["userCode"]}})
            elif kind != "awaiting":
                if kind == "error":
                    raise CopilotError("GitHub authorization failed or expired. Run `freehand login copilot` again.")
                if outcome == "declined":
                    raise CopilotError("The GitHub sign-in was declined; nothing was saved.")
                if outcome == "needs-account-selection":
                    raise CopilotError("Copilot found several GitHub accounts and Freehand cannot choose between "
                                       "them. Use a supported environment token instead; see docs/copilot.md.")
                raise CopilotError("Copilot sign-in stopped at a step Freehand cannot answer. Use a supported "
                                   "environment token instead; see docs/copilot.md.")
            try:
                step = await api._advance(sdk.AccountDeviceCodeLoginAdvanceRequest(flow_id=flow.flow_id,
                                                                                  allow_plaintext=decision))
            except Exception as exc:
                # The runtime reports an expired code by failing the request, not with an error step. Its text
                # only selects the message here; it is never shown, because it may carry service details.
                if decision is None and "expired" in str(exc).lower():
                    raise CopilotError("The GitHub device code expired before it was authorized. "
                                       "Run `freehand login copilot` again.") from None
                raise
    finally:
        if flow:
            with contextlib.suppress(Exception):
                await api._cancel(sdk.AccountDeviceCodeLoginRequest(flow_id=flow.flow_id))


async def serve(emit: Callable[[dict], Any]) -> None:
    try:
        from copilot import CopilotClient, RuntimeConnection
        import copilot.rpc as sdk
        from copilot._generated.rpc import _InternalServerRpc
    except (ImportError, SyntaxError):
        emit({"error": INSTALL})
        return
    client = CopilotClient(mode="empty", runtime=RuntimeConnection.for_inprocess(
        base_directory=str(auth.home() / "copilot-sdk")))
    try:
        while line := await asyncio.to_thread(sys.stdin.readline):
            try:
                request = json.loads(line)
                operation = request["operation"]
                if operation == "login":
                    result = await login(client, sdk, _InternalServerRpc, emit, storage_decision(request))
                elif operation == "logout":
                    await client.start()
                    await client.rpc.account.logout_current()
                    result = await status(client)
                elif operation == "status":
                    result = await status(client)
                else:
                    info = await status(client)
                    if not info["authenticated"]:
                        raise CopilotError("Not signed in with GitHub Copilot. Run `freehand login copilot`.", 401)
                    if operation == "models":
                        result = {"status": info, "models": [{"slug": m.id, "name": m.name}
                                                             for m in await client.list_models()]}
                    elif operation == "call":
                        result = await call(client, sdk, request, emit)
                    else:
                        raise CopilotError("Unknown Copilot adapter operation.")
                emit({"result": result})
            except CopilotError as exc:
                emit({"error": str(exc), "status": exc.status})
            except Exception:
                emit({"error": "The Copilot SDK could not complete this operation. Check its runtime installation, "
                      "sign-in, model access and network; see docs/copilot.md.", "status": 400})
    finally:
        await client.stop()


def main() -> None:
    output = sys.stdout
    # SDK diagnostics must not share the protocol stream, and may contain service-provided sensitive details.
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
        def emit(message: dict) -> None:
            output.write(json.dumps(message) + "\n")
            output.flush()
        asyncio.run(serve(emit))


if __name__ == "__main__":
    main()
