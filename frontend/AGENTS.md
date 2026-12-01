<!-- LOVABLE:BEGIN -->
> [!IMPORTANT]
> This project is connected to [Lovable](https://lovable.dev). Avoid rewriting
> published git history — force pushing, or rebasing/amending/squashing commits
> that are already pushed — as it rewrites history on Lovable's side and the
> user will likely lose their project history.
>
> Commits you push to the connected branch sync back to Lovable and show up in
> the editor, so keep the branch in a working state.

## What Lovable manages

Rules outside this block are the project's own. Change the pieces below in
Lovable, not by hand. With the [Lovable MCP](https://mcp.lovable.dev)
connected, `send_message` asks Lovable to do it; otherwise ask the user to
use the editor.

- **Database.** Do not add or edit `supabase/migrations/` or `drizzle/`.
  Ask Lovable to change the schema.
- **Generated files.** Do not edit a file whose header says it is automatically
  generated.
- **AI gateway.** Keep model calls on Lovable's gateway, and keep
  `LOVABLE_API_KEY` out of browser code.
- **Connectors.** Lovable provides native connectors. `list_connectors` shows
  which are enabled; `add_connector` only returns the dashboard link. When a
  connector is enabled, calls go through the connector gateway and need
  `LOVABLE_API_KEY`. When Lovable does not provide one, users can bring their
  own key and store it in Secrets.
- **Secrets.** Lovable manages them. Do not put secret values in the repo.
<!-- LOVABLE:END -->

## Quantum Voice
- Browser FastAPI calls live in src/lib/audio-api.ts, using VITE_API_BASE_URL (default http://127.0.0.1:8000), Contract 1.1 enhancement plus parallel audio/metrics retrieval, and one abort signal for the full operation. Why: keep the external backend contract in one place without a server proxy.
- Convert every API-bound recording or sample in src/lib/audio-upload.ts to 8 kHz mono 16-bit PCM WAV; retain the original buffer for playback and DSP fallback. Why: the backend accepts only that format.
- Own cleaned-audio object URLs in the recording screen and revoke them on replacement, reset, and unmount; the waveform player consumes that same URL. Why: playback and downloads share the returned artifact without leaking resources.
- When the backend is unreachable, the app falls back to the in-browser filter in src/lib/audio-dsp.ts so the demo always produces audio. Preset samples are synthesized in the browser, so no audio files ship with the app.
- Keep recording validation in src/lib/audio-upload.ts and the independent instant preview in its own component; shared playback preserves the playhead when preview versions switch, without selecting a main recording.
