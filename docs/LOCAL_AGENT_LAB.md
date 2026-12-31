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

## Native UI next

1. Add "Assistant local" navigation, folder picker and scope badge. No implicit home directory scan.
2. Provide filename search, clear list of candidate files, a preview, checkbox list and one explicit "Read selected files and analyse locally" confirmation. No complex engine parameters.
3. Reuse the current authenticated desktop session on a worker thread and show answer as non-executable text, with sources and model-context failure state. No model-selected files, hidden browsing, shell or external communications.
4. Any future write/OS action requires a separate capability implementation, a preview of the specific effect and explicit human confirmation. Remain read-only by default.

## Evidence

Run `python -m unittest inference_engine.test_local_agent -v`. The prototype tests policy, explicit consent, actual Windows opened-handle read, CLI entry point, and mocked local-model request. Real NTFS hardlink/junction tests skip when sandbox restrictions prevent creating fixture links; policy branches are separately tested using synthetic attributes. No inference benchmark or live model test was performed.
