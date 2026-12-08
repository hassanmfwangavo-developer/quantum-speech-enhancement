import { createFileRoute } from "@tanstack/react-router";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { AudioWaveform, Check, CloudUpload, Download, FileAudio, Loader2, RotateCcw, Wand2, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { InstantDemoPreview } from "@/components/InstantDemoPreview";
import { WaveformPlayer, getAudioCtx } from "@/components/WaveformPlayer";
import { BackendError, checkBackendHealth, fetchReadyModels, MODEL_MENU, UNCONFIRMED_MODELS, convertOnBackend, enhanceAudio, transcribeAudio, type AsrLanguage, type Transcript, defaultWetFor, isAudioModel, DEFAULT_MODEL, type AudioModel } from "@/lib/audio-api";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { PRESETS, type PresetId, synthPreset, demoDenoise, encodeWav } from "@/lib/audio-dsp";
import { AUDIO_ACCEPT, acceptsAudioFile, decodeAnyAudio, toBackendWav } from "@/lib/audio-upload";

export const Route = createFileRoute("/")({
  head: () => ({
    meta: [
      { title: "Quantum Voice — AI Call Noise Removal" },
      { name: "description", content: "Remove background noise from 8kHz Swahili & English phone calls in seconds." },
      { property: "og:title", content: "Quantum Voice — AI Call Noise Removal" },
      { property: "og:description", content: "Crystal-clear phone calls in seconds." },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: Index,
});


type AudioState = { buf: AudioBuffer; blob: Blob };

export function Index() {
  const inputRef = useRef<HTMLInputElement>(null);
  const selectionRef = useRef(0);
  const dragDepth = useRef(0);
  const runRef = useRef<AbortController | null>(null);
  const hasRunRef = useRef(false);
  const [preset, setPreset] = useState<PresetId | null>(null);
  const [fileName, setFileName] = useState<string | null>(null);
  const [noisy, setNoisy] = useState<AudioState | null>(null);
  const [clean, setClean] = useState<AudioState | null>(null);
  const [cleanUrl, setCleanUrl] = useState<string | null>(null);
  const [model, setModel] = useState<AudioModel>(DEFAULT_MODEL);
  const [wet, setWet] = useState(defaultWetFor(DEFAULT_MODEL));
  const [connected, setConnected] = useState<boolean | null>(null);
  // Only models the backend says are ready are offered (unavailable ones would silently fall back).
  const [available, setAvailable] = useState<readonly AudioModel[]>(UNCONFIRMED_MODELS);
  const [throughput, setThroughput] = useState<number | null>(null);
  const [latency, setLatency] = useState<number | null>(null);
  const [mode, setMode] = useState<"backend" | "demo" | null>(null);
  const [busy, setBusy] = useState(false);
  const [ran, setRan] = useState(false);
  const [loading, setLoading] = useState(false);
  const [drag, setDrag] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // Real transcripts only: local offline Whisper on the backend, same model and settings for both versions.
  const [asr, setAsr] = useState<AsrState>({ status: "idle" });
  const [asrLanguage, setAsrLanguage] = useState<AsrLanguage>("auto");

  useEffect(() => {
    let active = true;
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 3000);
    void checkBackendHealth(controller.signal).then(async (healthy) => {
      if (active && !hasRunRef.current) setConnected(healthy);
      if (!healthy) return;
      const ready = await fetchReadyModels(controller.signal);
      if (!active || !ready || ready.length === 0) return;
      setAvailable(ready);
      setModel((current) => {
        if (ready.includes(current)) return current;
        const next = MODEL_MENU.find((m) => ready.includes(m.id))!.id;
        setWet(defaultWetFor(next));
        return next;
      });
    });
    return () => { active = false; clearTimeout(timer); controller.abort(); runRef.current?.abort(); };
  }, []);
  useEffect(() => () => { if (cleanUrl) URL.revokeObjectURL(cleanUrl); }, [cleanUrl]);

  function clearResult() {
    setClean(null); setCleanUrl(null); setThroughput(null); setAsr({ status: "idle" });
  }

  async function loadFile(f: File) {
    setError(null);
    if (!acceptsAudioFile(f)) { setError("That doesn't look like an audio file. Choose a call recording (WAV, MP3, M4A, AMR, OGG, FLAC, …)."); return; }
    if (f.size > 50 * 1024 * 1024) { setError("File is larger than 50MB."); return; }
    const selection = ++selectionRef.current;
    setLoading(true); setRan(false); setNoisy(null); clearResult(); setPreset(null); setFileName(f.name); setMode(null); setLatency(null);
    try {
      const { buffer: buf } = await decodeAnyAudio(f, getAudioCtx(), convertOnBackend);
      if (selection !== selectionRef.current) return;
      setNoisy({ buf, blob: f }); setClean(null); setPreset(null); setFileName(f.name); setMode(null);
    } catch (e) { if (selection === selectionRef.current) { setFileName(null); setError(`We couldn't read that audio file${e instanceof Error && e.message ? `: ${e.message}` : "."}`); } }
    finally { if (selection === selectionRef.current) setLoading(false); }
  }

  function loadPreset(id: PresetId) {
    ++selectionRef.current; setLoading(false); setLatency(null); setRan(false); clearResult();
    const buf = synthPreset(getAudioCtx(), id);
    setNoisy({ buf, blob: encodeWav(buf) }); setClean(null); setPreset(id); setFileName(null); setError(null); setMode(null);
  }

  function removeAudio() {
    runRef.current?.abort(); runRef.current = null;
    ++selectionRef.current; setBusy(false); setLoading(false); setRan(false); setNoisy(null); clearResult(); setPreset(null); setFileName(null); setMode(null); setLatency(null); setError(null);
  }

  async function cleanNow() {
    if (!noisy || busy || loading) return;
    hasRunRef.current = true;
    const controller = new AbortController();
    runRef.current = controller;
    const selection = selectionRef.current;
    const current = () => !controller.signal.aborted && selection === selectionRef.current;
    setBusy(true); setRan(true); setError(null); clearResult(); setMode(null); setLatency(null);
    try {
      const source = noisy;
      try {
        const wav = await toBackendWav(source.buf);
        if (!current()) return;
        const r = await enhanceAudio(wav, { model, wet, signal: controller.signal, durationSeconds: source.buf.duration });
        const buf = await getAudioCtx().decodeAudioData(await r.blob.arrayBuffer());
        if (!current()) return;
        setClean({ buf, blob: r.blob }); setCleanUrl(URL.createObjectURL(r.blob)); setLatency(r.latencyMs); setMode("backend"); setConnected(true); setThroughput(r.throughputX);
      } catch (e) {
        if (!current()) return;
        if (e instanceof BackendError) {
          // The backend is up but refused this clip: say why instead of pretending it is offline.
          const long = /duration|exceeds/i.test(e.message);
          setRan(false);
          setError(long
            ? `This recording is ${Math.round(source.buf.duration)} s long, more than the backend accepts. Trim it or raise QUANTUM_MAX_SECONDS on the backend.`
            : `The backend couldn't clean this recording: ${e.message}`);
          return;
        }
        if (e instanceof DOMException && e.name === "AbortError") {
          // our own Cancel was handled by current(); this is the request deadline
          setRan(false); setError("Cleaning took too long and was stopped. Try a shorter recording."); return;
        }
        setConnected(false);
        const t0 = performance.now();
        const buf = await demoDenoise(source.buf);
        if (!current()) return;
        const blob = encodeWav(buf);
        setClean({ buf, blob }); setCleanUrl(URL.createObjectURL(blob)); setLatency(Math.max(1, Math.round(performance.now() - t0))); setMode("demo");
      }
    } catch {
      if (current()) setError("We couldn't clean this audio. Please try another recording.");
    } finally { if (runRef.current === controller) { runRef.current = null; setBusy(false); } }
  }

  async function transcribeBoth() {
    if (!noisy || !clean || mode !== "backend" || asr.status === "running") return;
    const selection = selectionRef.current;
    setAsr({ status: "running" });
    try {
      // the same 8 kHz WAV the enhancer received, and the enhancer's own output
      const before = await transcribeAudio(await toBackendWav(noisy.buf), asrLanguage);
      if (selection !== selectionRef.current) return;
      setAsr({ status: "running", before });
      const after = await transcribeAudio(clean.blob, asrLanguage);
      if (selection === selectionRef.current) setAsr({ status: "done", before, after });
    } catch (e) {
      if (selection === selectionRef.current) setAsr({ status: "error", error: e instanceof Error ? e.message : "Transcription failed" });
    }
  }

  return (
    <div className="dot-grid min-h-screen bg-surface text-on-surface">
      {/* Partner banner (NBS-style): event logo left, title centred, company logo right */}
      <header className="border-b border-studio-border/80 bg-white">
        <div className="mx-auto grid max-w-6xl grid-cols-[auto_1fr_auto] items-center gap-3 px-4 py-3 sm:gap-6 sm:px-6 sm:py-4">
          <img src="/brand/indabax-dark.png" alt="Deep Learning IndabaX" width={298} height={131} className="h-10 w-auto sm:h-16" />
          <div className="min-w-0 text-center">
            <p className="text-[9px] font-semibold uppercase tracking-[0.12em] text-on-surface-variant sm:text-xs sm:tracking-[0.14em]">IndabaX 2026<span className="hidden sm:inline"> · Tanzania · Challenge Track</span></p>
            <p className="mt-0.5 text-[17px] font-bold leading-tight tracking-[-0.01em] text-primary-container sm:mt-1 sm:text-[28px]">Quantum Voice</p>
            <p className="hidden text-sm font-semibold text-on-surface sm:block">Real-Time Telephone Speech Enhancement</p>
          </div>
          <img src="/brand/quantum-intelligence.png" alt="Quantum Intelligence" width={183} height={66} className="h-8 w-auto sm:h-12" />
        </div>
      </header>
      <div className="sticky top-0 z-20 border-b border-studio-border/80 bg-surface/85 backdrop-blur-xl">
        <div className="mx-auto flex h-10 max-w-6xl items-center justify-between gap-2 px-4 sm:px-6">
          <span className="flex min-w-0 items-center gap-1.5 truncate text-[11px] font-semibold text-on-surface-variant sm:text-xs">
            <AudioWaveform className="size-3.5 shrink-0 text-primary-container" /> Offline · CPU only<span className="hidden sm:inline"> · 8 kHz telephone audio</span>
          </span>
          <span role="status" className="flex shrink-0 items-center gap-1.5 rounded-full border border-studio-border bg-card whitespace-nowrap px-2 py-1 text-[8px] font-semibold text-emerald-ink shadow-sm sm:gap-2 sm:px-3 sm:text-[11px] sm:tracking-wide">
            <span className="size-1.5 rounded-full bg-emerald shadow-[0_0_0_3px_var(--emerald-soft)]" />
            {connected === null ? "CONNECTING…" : connected ? `FASTAPI CPU • ${latency !== null && mode === "backend" ? `${latency}MS` : "READY"}` : "BROWSER DSP • DEMO MODE"}
          </span>
        </div>
      </div>

      <main className="relative mx-auto max-w-6xl px-4 pb-12 pt-5 sm:px-6 sm:pb-16 sm:pt-7">
        <section aria-label="Upload and clean" className="mx-auto max-w-[720px]">
          <div className="text-center">
            <span className="inline-flex rounded-full bg-primary-fixed px-3 py-1 text-[10px] font-bold tracking-[0.16em] text-primary">
              8KHZ TELECOM SPEECH ENHANCEMENT
            </span>
            <h1 className="mt-2.5 text-[22px] font-bold leading-tight sm:mt-3 sm:text-[28px] sm:leading-[1.2] tracking-[-0.02em]">Crystal-Clear Phone Calls in Seconds</h1>
            <p className="mt-2 text-sm text-on-surface-variant sm:mt-3">Remove background noise from Swahili &amp; English calls.</p>
          </div>

          <div className="mt-5 sm:mt-7">
            <div className="relative">
            <Button variant="ghost"
              type="button"
              aria-label="Upload a call recording in any audio format"
              disabled={busy}
              onClick={() => inputRef.current?.click()}
              onDragEnter={(e) => { e.preventDefault(); dragDepth.current++; setDrag(true); }}
              onDragOver={(e) => { e.preventDefault(); e.dataTransfer.dropEffect = "copy"; setDrag(true); }}
              onDragLeave={() => { dragDepth.current = Math.max(0, dragDepth.current - 1); if (!dragDepth.current) setDrag(false); }}
              onDrop={(e) => { e.preventDefault(); dragDepth.current = 0; setDrag(false); const f = e.dataTransfer.files[0]; if (f && !busy) void loadFile(f); }}
              className={`flex h-auto min-h-[100px] w-full justify-start gap-3 whitespace-normal rounded-2xl border-dashed backdrop-blur-sm border-upload-border [border-width:1.5px] px-3 py-4 text-left transition-all duration-200 hover:border-primary-container hover:bg-upload-tint sm:h-[100px] sm:gap-4 sm:px-6 sm:py-2 ${drag ? "border-primary-container bg-upload-tint" : "bg-card/70"} ${noisy || loading ? "pr-14 sm:pr-16" : ""}`}
            >
              <span className="grid size-10 shrink-0 place-items-center rounded-xl border border-studio-border bg-card shadow-sm sm:size-12">
                <CloudUpload className="size-5 text-primary-container" />
              </span>
              <span className="min-w-0 flex-1">
                {fileName || preset ? <span className="inline-flex max-w-full items-center gap-1.5 rounded-md border border-studio-border bg-card px-2 py-1 text-[13px] font-semibold"><FileAudio className="size-3.5 shrink-0 text-primary-container" /><span className="truncate">{fileName ?? `${preset ? PRESETS[preset].label : "Sample"}.wav`}</span></span> : <span className="block text-[13px] font-semibold leading-snug sm:text-[15px]">Drop your call recording here, or browse</span>}
                <span className="mt-1 block text-xs text-on-surface-variant">{loading ? "Loading recording…" : "Any audio format • Any sample rate • Up to 50MB"}</span>
              </span>
              {!noisy && !loading && <span className="hidden shrink-0 rounded-lg border border-studio-border bg-card px-3.5 py-2 text-xs font-semibold text-on-surface shadow-sm sm:block">Browse files</span>}
            </Button>
            {(noisy || loading) && <Button variant="ghost" size="icon" title="Remove recording" aria-label="Remove recording" onClick={removeAudio} className="absolute right-1.5 top-1/2 size-11 -translate-y-1/2 text-on-surface-variant sm:right-3"><X className="size-4" /></Button>}
            </div>
            <input ref={inputRef} type="file" accept={AUDIO_ACCEPT} disabled={busy} className="hidden" onChange={(e) => { const f = e.target.files?.[0]; if (f) void loadFile(f); e.target.value = ""; }} />
            {error && <p role="alert" className="mt-2 text-center text-xs font-medium text-noisy">{error}</p>}

            <div className="mt-4 flex flex-wrap items-center justify-center gap-2 sm:gap-2.5">
              <span className="w-full text-center text-xs sm:mr-1 sm:w-auto sm:text-[13px] font-medium text-on-surface-variant">Or try a sample:</span>
              {(Object.keys(PRESETS) as PresetId[]).map((id) => (
                <Button variant="ghost" key={id} disabled={busy} onClick={() => loadPreset(id)} aria-pressed={preset === id}
                  className={`flex h-10 items-center gap-1.5 rounded-full bg-primary-container px-3.5 py-2 text-xs sm:h-auto sm:text-[13px] font-semibold text-primary-foreground shadow-sm transition-all duration-200 hover:bg-primary hover:text-primary-foreground [&_svg]:size-3.5 ${preset === id ? "ring-2 ring-offset-2 ring-primary-container" : ""}`}>
                  {preset === id && <Check className="size-3.5" />}
                  {PRESETS[id].label}
                </Button>
              ))}
            </div>

            <div className="mt-4 flex flex-wrap items-center justify-center gap-x-5 gap-y-2 text-xs text-on-surface-variant">
              <div className="flex items-center gap-2">
                <label id="model-label">Model</label>
                <Select value={model} disabled={busy} onValueChange={(value) => { if (isAudioModel(value)) { setModel(value); setWet(defaultWetFor(value)); } }}>
                  <SelectTrigger aria-labelledby="model-label" className="h-8 w-[190px] border-studio-border bg-card/70 text-xs"><SelectValue /></SelectTrigger>
                  <SelectContent>{MODEL_MENU.filter((m) => available.includes(m.id)).map((m) => <SelectItem key={m.id} value={m.id}>{m.label}</SelectItem>)}</SelectContent>
                </Select>
              </div>
              <label className="flex items-center gap-2">Wetness
                <input aria-label="Wetness" type="range" min="0" max="1" step="0.05" value={wet} disabled={busy} onChange={(event) => setWet(Number(event.target.value))} className="h-8 w-20 cursor-pointer accent-primary-container disabled:cursor-not-allowed" />
                <span className="w-8 tabular-nums">{Math.round(wet * 100)}%</span>
              </label>
            </div>
            <Button onClick={() => void cleanNow()} disabled={!noisy || busy || loading}
              className="mt-4 mb-2 flex h-12 w-full items-center justify-center gap-2 rounded-lg bg-primary-container text-base sm:mb-0 sm:h-[46px] sm:text-[15px] font-semibold text-primary-foreground shadow-cta transition-all duration-200 hover:-translate-y-px hover:shadow-cta-hover active:translate-y-0 disabled:pointer-events-auto disabled:cursor-not-allowed disabled:translate-y-0 disabled:bg-disabled-action disabled:text-disabled-label disabled:opacity-100 disabled:shadow-none">
              {busy ? <Loader2 className="size-4 animate-spin" /> : <Wand2 className="size-4" />}
              {busy ? "Enhancing your call…" : "Clean Audio Now"}
            </Button>
            {mode && (
              <p className="mt-2.5 text-center text-[11px] text-on-surface-variant">
                {mode === "backend" ? `FastAPI CPU • ${latency}ms${throughput !== null ? ` • ${throughput.toFixed(1)}× real-time` : ""}` : "Browser DSP • Demo mode"}
              </p>
            )}
          </div>
        </section>

        {!(ran && noisy) && <InstantDemoPreview />}

        {ran && noisy && (
          <>
          <div className="comparison-reveal mx-auto mt-6 flex max-w-5xl items-center justify-between gap-3">
            <h2 className="text-sm font-semibold text-on-surface">Before vs. After</h2>
            <Button variant="outline" size="sm" onClick={removeAudio} className="h-8 gap-1.5 rounded-lg border-studio-border bg-card text-xs font-semibold text-on-surface-variant"><RotateCcw className="size-3.5" />{busy ? "Cancel / Clear" : "Reset / Clear"}</Button>
          </div>
          {mode === "backend" && clean && !preset && (
            <div className="comparison-reveal mx-auto mt-3 flex max-w-5xl flex-wrap items-center gap-x-3 gap-y-2 text-xs text-on-surface-variant">
              <span className="font-semibold text-on-surface">Transcripts</span>
              <label className="flex items-center gap-1.5">Language
                <select aria-label="Transcript language" value={asrLanguage} disabled={asr.status === "running"} onChange={(e) => { setAsrLanguage(e.target.value as AsrLanguage); setAsr({ status: "idle" }); }}
                  className="h-8 rounded-md border border-studio-border bg-card/70 px-2 text-xs">
                  <option value="auto">Auto (Swahili / English)</option><option value="sw">Swahili</option><option value="en">English</option>
                </select>
              </label>
              <Button variant="outline" size="sm" onClick={() => void transcribeBoth()} disabled={asr.status === "running"} className="h-8 rounded-lg border-studio-border bg-card text-xs font-semibold">
                {asr.status === "running" ? "Transcribing…" : asr.status === "done" ? "Transcribe again" : "Transcribe before & after"}
              </Button>
              <span>Local Whisper on this computer, same model and settings for both. Nothing is stored.</span>
            </div>
          )}
          <section key={mode ?? "ready"} aria-label="Before and after audio comparison" className="comparison-reveal mx-auto mt-3 grid max-w-5xl grid-cols-1 gap-3 sm:gap-5 md:grid-cols-2">
            <div className="rounded-2xl border border-studio-border bg-card/85 p-4 shadow-sm sm:p-6 backdrop-blur">
              <CardHead dot="bg-noisy" title="Original Noisy Audio" badge="BEFORE" badgeCls="bg-noisy-soft text-noisy" />
              <div className="mt-5 rounded-xl border border-studio-border/70 bg-card p-4"><WaveformPlayer buffer={noisy.buf} tone="noisy" label="original audio" /></div>
              <TranscriptBox which="before" asr={asr} preset={preset !== null} mode={mode} cleaned={!!clean} />
            </div>
            <div className="rounded-2xl border border-primary-container/15 bg-card p-4 shadow-studio sm:p-6">
              <CardHead dot="bg-primary-container" title="Cleaned AI Audio" badge={clean ? `AFTER${latency !== null ? ` • ${latency}MS` : ""}` : "CLEANING…"} badgeCls="bg-emerald-soft text-emerald-ink" />
              <div className="mt-5 rounded-xl border border-studio-border/70 bg-surface-container-low/45 p-4"><WaveformPlayer buffer={clean?.buf ?? null} sourceUrl={cleanUrl} tone="clean" label="cleaned audio" /></div>
              <TranscriptBox which="after" asr={asr} preset={preset !== null} mode={mode} cleaned={!!clean} />
              <Button variant="outline" asChild
                className="mt-4 flex h-11 w-full items-center justify-center gap-2 rounded-lg border sm:h-10 border-studio-border bg-card text-sm font-semibold text-primary shadow-sm transition hover:border-primary-container/30 hover:bg-primary-fixed/50 disabled:opacity-45">
                <a href={cleanUrl ?? undefined} download={`${(fileName ?? preset ?? "call").replace(/\.[a-z0-9]+$/i, "")}-clean.wav`} role="button" aria-disabled={!cleanUrl} tabIndex={cleanUrl ? 0 : -1} onClick={(event) => { if (!cleanUrl) event.preventDefault(); }} className={!cleanUrl ? "pointer-events-none opacity-45" : ""}>
                <Download className="size-4" /> Download Clean .WAV
                </a>
              </Button>
            </div>
          </section>
          </>
        )}
      </main>
    </div>
  );
}

function CardHead({ dot, title, badge, badgeCls }: { dot: string; title: string; badge: string; badgeCls: string }) {
  return (
    <div className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-3">
      <h2 className="flex min-w-0 items-center gap-2.5 text-lg font-semibold tracking-[-0.015em]"><span className={`size-2 shrink-0 rounded-full ${dot}`} /><span className="truncate">{title}</span></h2>
      <span className={`rounded-full px-2.5 py-1 text-[10px] font-bold tracking-[0.12em] ${badgeCls}`}>{badge}</span>
    </div>
  );
}

type AsrState = { status: "idle" | "running" | "done" | "error"; before?: Transcript; after?: Transcript; error?: string };

/** Shows only real ASR output, or says why there is none. Never placeholder text. */
function TranscriptBox({ which, asr, preset, mode, cleaned }: { which: "before" | "after"; asr: AsrState; preset: boolean; mode: "backend" | "demo" | null; cleaned: boolean }) {
  const t = asr[which];
  let body: ReactNode;
  if (preset) body = "Synthetic sample: no spoken words to transcribe.";
  else if (mode === "demo") body = "Transcripts need the local backend (it is offline, so this is browser demo mode).";
  else if (!cleaned) body = "Clean the audio first; then both versions can be transcribed with the same local ASR.";
  else if (t) body = (
    <>
      <span data-testid={`transcript-${which}`} className="block text-on-surface">{t.text ? `“${t.text}”` : "(no speech recognised)"}</span>
      <span className="mt-2 block text-[11px] text-on-surface-variant">Whisper {t.model} • language {t.language} ({Math.round(t.language_probability * 100)}%) • {t.seconds.toFixed(1)} s</span>
    </>
  );
  else if (asr.status === "running") body = "Transcribing… on a laptop CPU this takes about a minute per 30 s of audio; long calls take several minutes.";
  else if (asr.status === "error") body = `Transcription unavailable: ${asr.error}`;
  else body = "Not transcribed yet: use “Transcribe before & after”.";
  return <div aria-live="polite" className="mt-4 rounded-xl bg-surface-container-low/70 p-4 text-sm leading-relaxed text-on-surface-variant">{body}</div>;
}
