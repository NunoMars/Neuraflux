# Neuraflux Local Assistant — read-only lab

A deliberately small first step towards a native Windows assistant, not a general computer-control or always-on agent. No cloud API, background service, OS commands, file modifications, external messages, or agent-selected tool execution. No new dependencies.

## Use from source

From the repository with Python 3.15 and `backend` on PYTHONPATH:

```powershell
$env:PYTHONPATH = "backend"
python -m inference_engine.local_agent --workspace C:\MyProject --allow-read search notes
python -m inference_engine.local_agent --workspace C:\MyProject --allow-read read docs/notes.md
python -m inference_engine.local_agent --workspace C:\MyProject --allow-read summarize --file docs/notes.md --question "Summarize this document" --port 8765 --allow-local-model
```

The last command requires an existing **desktop-private** engine, not merely a bearer-only public-compatible server. Use the actual private session port; a token is requested interactively unless NEURAFLUX_AGENT_TOKEN is provided. Production UI should use the existing private engine session in memory, not expose the port/token to users. Only the exact selected files are sent in the single loopback summarization call; model output is displayed as text, never parsed as actions.

## Limits and safety

- Explicit non-root project folder selection plus permission on every operation.
- Filename-only search: 2,000 visited entries, depth 6, 100 results, 2-second cooperative scan budget (not a hard timeout for a blocked filesystem).
- Limited regular UTF-8 text files only; 16 KB per file, 1–3 exact selected files for summarization and 7 KB combined prompt cap. Hidden files, known sensitive basenames, Windows device names, hardlinks, symlinks, junctions/reparse points, traversal and network UNC paths excluded.
- File handle's real path checked before reading on Windows and Linux; file identity and metadata rechecked. Directory enumeration uses checked paths and is not an OS-level isolation sandbox; do not use adversarial or concurrently mutable directories. No claim that all secrets are discoverable or that a model can resist prompt injection; use fixture/plain project files and inspect explicit selection.
- Model calls are loopback-only, authenticated using existing private session HMAC; no proxy or redirect. No file contents or summary persisted by this module; the host application should offer private/ephemeral session policy and clearly explain any opt-in history.
- Max output 128 tokens; engine may reject a prompt that exceeds its loaded context. Existing text tokenizer compatibility still applies.

## Native Studio preview

- Click **Local assistant (preview)** on the left sidebar. A separate modal window shows the explicit folder scope and supports filename search, multi-selection of one to three exact files, optional single-file preview and a question.
- Confirm the exact relative filenames before the model call. No automatic document search or model-selected tools. The selected files are freshly read on confirmation; only relative names and selected text are sent to the already-running authenticated private loopback session.
- The model token context is enforced by the engine before inference; output budget is automatically capped to the loaded context and reduced for large file-backed models. The worker does not send a cache_session or call the chat transcript/journal path. Failure messages exclude raw model/transport errors and source contents.
- While analysis runs, the main chat, history operations, model controls and additional assistant calls are blocked. Results are routed to the original assistant request and model session only; stale events are ignored. Closing/stopping the engine discards the result. The preview is ephemeral; it is not saved even when normal chat history is enabled.
- Any future write/OS action requires a separate capability implementation, a preview of the specific effect and explicit human confirmation. Remain read-only by default.
## Evidence

Run `python -m unittest inference_engine.test_local_agent -v`. The prototype tests policy, explicit consent, actual Windows opened-handle read, CLI entry point, and mocked local-model request. Real NTFS hardlink/junction tests skip when sandbox restrictions prevent creating fixture links; policy branches are separately tested using synthetic attributes. Native Tk tests also exercise folder selection, exact filenames, preview, confirmation refusal, authenticated request payload, busy isolation, stale-event refusal, unavailable model, binary rejection, zipapp module presence and no journal persistence even with history enabled. No inference benchmark or live model test was performed.
