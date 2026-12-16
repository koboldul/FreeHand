# GitHub Copilot (experimental)

Freehand can use your GitHub Copilot subscription through the **official Copilot SDK**. It does not imitate an IDE,
copy another application's OAuth client ID, or call undocumented Copilot inference endpoints directly.

This integration uses the SDK's single-turn and history-import APIs. They are experimental, so the SDK is pinned to
`microsoft-copilot-sdk==2.0.6`. Upgrade that pin only after running the native contract test described below.

## Install and sign in

The optional adapter requires **Python 3.11 or newer**. The normal Freehand runtime remains standard-library-only
and Python 3.9-compatible; the SDK runs in a separate process.

From this checkout:

```bash
uv sync --extra dev --extra copilot
uv run freehand login copilot --default
uv run freehand models --provider copilot
uv run freehand --provider copilot
```

For an installed release that includes this feature:

```bash
uv tool install --python 3.12 'freehand-ai[copilot]'
freehand login copilot --default
```

First use downloads the SDK's pinned native runtime. To download it ahead of time, run
`uv run --extra copilot python -m copilot download-runtime --in-process` from this checkout.

The login command first asks whether the GitHub sign-in may be kept in a file under `$FREEHAND_HOME/copilot-sdk`:
Freehand runs the official runtime with its system keychain turned off, so there is nowhere else for it to go (see
"Credentials and usage"). Nothing is requested from GitHub until you agree; `--allow-plaintext` agrees in advance and
is required when the command is not run from a terminal. It then shows a GitHub verification URL and a one-time device
code. Authorize the sign-in in your browser; `--no-browser` prints the URL without opening it.

`--default` changes the connection for **new** conversations only. Without that flag, select it with
`--provider copilot`. The default model is Copilot's `auto`; `--model MODEL_ID`
selects a specific model from `freehand models --provider copilot`.
Reasoning effort is sent only to models whose Copilot capabilities support it; Auto uses its own routing defaults.

In the terminal, `/login` also offers GitHub Copilot. In the browser or desktop interface, open **Models → Add
connection → GitHub Copilot**. Both ask the same storage question before a device code is shown, and the device code
stays visible until sign-in finishes. The backend running that
interface must have the optional SDK installed; installing it into a different Python environment is not enough.

For a separate adapter environment, `FREEHAND_COPILOT_PYTHON` can name its Python executable. That environment must
contain both this version of Freehand and the pinned Copilot SDK.

## Credentials and usage

- The official runtime performs OAuth and manages credentials. Its state directory is `$FREEHAND_HOME/copilot-sdk`
  (normally `~/.freehand/copilot-sdk`). Freehand does not extract OAuth or Copilot access tokens, put them in
  `auth.json`, or include them in model request traces.
- Freehand starts that runtime in the SDK's isolated mode, which turns the runtime's system keychain off on every
  platform so that a sign-in made here is not shared with other Copilot applications. A device-code sign-in is
  therefore kept in a file inside the state directory, not in the keychain, and only after you agree to that at
  sign-in. If you decline, nothing is saved; a supported environment token (below) needs no stored sign-in.
- `copilot-status.json` contains only the last observed login name and an authenticated flag for the UI. The runtime
  checks the actual credentials when used; a cached flag is not an entitlement or quota check.
- The SDK also supports `COPILOT_GITHUB_TOKEN`, `GH_TOKEN`, and `GITHUB_TOKEN`, with the SDK's authentication priority.
  A random GitHub token is not sufficient: use a supported OAuth token or an appropriately permissioned fine-grained
  token. Freehand's API-key saving commands are not used for this connection.
- `freehand logout copilot` removes the active runtime-managed sign-in. It does not revoke the OAuth grant on GitHub
  or remove environment/GitHub CLI credentials. Revoke authorization in GitHub **Settings → Applications → Authorized
  OAuth Apps** if needed.
- Copilot subscription allowances, AI Credits, budgets, model permissions, and organization policies still apply.
  Subscription access is **not unlimited free API access**. Local Freehand cost estimates are not your Copilot bill.

## What runs where

Freehand remains responsible for bash execution, the transcript, and advancing to the next model call. For each call:

1. The adapter opens an empty SDK session with Freehand's existing system prompt and tool definitions.
2. It imports the current transcript, including edits and previous tool results, without executing imported tools.
3. It requests one model turn. Tools are declaration-only: there are no SDK tool handlers or permission approvals.
4. It returns the response and tool calls to Freehand, then aborts and deletes the temporary SDK session.

SDK built-in tool discovery, repository hooks/instructions, memory, skills, infinite sessions, and autonomous
continuations are disabled. Managed-policy fetching remains enabled. SDK-managed model defaults and empty managed
permission policies are supported. An empty permission policy is accepted only when both the effective settings
and the SDK's retained, composed permission context contain no restrictions. Nonempty permission policies, other
managed settings, and unresolved policy still stop the connection rather than bypassing required approvals or
sandboxing. Freehand does not add approval prompts or change its bash executor for this connection.
Streaming text, reasoning summaries, usage, cancellation, and inline images are supported. Images must use inline
data URLs, not remote URLs or paths.

The adapter preserves visible conversation and tool history, not provider-private opaque reasoning state. Copilot
history uses the same editable message shape as Freehand's Chat Completions provider. The SDK's request serializer
still belongs to the official runtime; this is not a promise of byte-identical requests across different backends.

Custom `api_base`, gateways, alternative `auth` modes, `request_extra`, and `max_output_tokens` are not supported.
BYOK/proxy environment overrides are removed from the adapter process rather than silently changing the connection.
If you need a provider's raw API controls, use Freehand's existing direct providers instead.

## Context limits

The model catalog may advertise a larger window than the active Copilot tier. Freehand uses the SDK's reported
prompt limit, respecting smaller configured windows. It remembers the last measurement for the same model on
resume and updates it when the SDK reports a new one. It does not change subscription tiers or saved settings.

When available, the context count comes from the history imported into the SDK, before the runtime can summarize
it. The model's status line also estimates newly returned tool output. These measurements do not count as billed
usage. Disabling infinite sessions does not guarantee a single inference request: the Copilot runtime can still
summarize long histories internally, and the same history can be summarized again on a later turn.

## Verification

The normal tests are offline and do not call Copilot:

```bash
uv run pytest -q tests/test_copilot.py tests/test_web_copilot.py
```

An additional test runs the real pinned SDK and native runtime against a local fake Chat Completions server. It
checks that the prompt and tools are unchanged, imported tool results reach the next request, and this short
history takes one request per Freehand turn. It uses an isolated home, removes service credentials, and disables
GitHub inference. Download the runtime **before** the test; set the variable to its version-specific bundle
directory:

```bash
FREEHAND_TEST_COPILOT_RUNTIME=/path/to/copilot-sdk/cli/1.0.119 \
  uv run --extra copilot pytest -q tests/test_copilot_sdk_contract.py
```

The same file checks, without the runtime, that the pinned SDK still has the device-code sign-in API the adapter
uses. That API is not part of the SDK's public interface, so run this file whenever the pin changes.

This does not validate your subscription's access or complete a real OAuth sign-in. After authorizing your own
account, `freehand check --provider copilot --model MODEL_ID` is an explicit live check and consumes Copilot usage.

Official references: [SDK](https://github.com/github/copilot-sdk),
[OAuth setup](https://docs.github.com/en/copilot/how-tos/copilot-sdk/setup/github-oauth),
[agent loop](https://github.com/github/copilot-sdk/blob/main/docs/features/agent-loop.md),
[pricing](https://docs.github.com/en/copilot/reference/copilot-billing/models-and-pricing).
