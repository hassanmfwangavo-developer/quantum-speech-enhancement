import { createFileRoute } from "@tanstack/react-router";
import { useEffect, useRef, useState } from "react";
import { AudioWaveform, Check, CloudUpload, Download, FileAudio, Loader2, RotateCcw, ShieldCheck, Wand2, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { InstantDemoPreview } from "@/components/InstantDemoPreview";
import { WaveformPlayer, getAudioCtx } from "@/components/WaveformPlayer";
import { checkBackendHealth, enhanceAudio, DEFAULT_MODEL, DEFAULT_WET, type AudioModel } from "@/lib/audio-api";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { PRESETS, type PresetId, synthPreset, demoDenoise, encodeWav } from "@/lib/audio-dsp";
import { AUDIO_ACCEPT, acceptsAudioFile, toBackendWav } from "@/lib/audio-upload";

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

const GENERIC_BEFORE = "“[static]... sawa... *noise* ...nitakupigia... [inaudible] ...later today...”";
const GENERIC_AFTER = "“Sawa, nitakupigia tena baadaye leo — I’ll call you back later today.”";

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
  const [wet, setWet] = useState(DEFAULT_WET);
  const [connected, setConnected] = useState<boolean | null>(null);
  const [throughput, setThroughput] = useState<number | null>(null);
  const [latency, setLatency] = useState<number | null>(null);
  const [mode, setMode] = useState<"backend" | "demo" | null>(null);
  const [busy, setBusy] = useState(false);
  const [ran, setRan] = useState(false);
  const [loading, setLoading] = useState(false);
  const [drag, setDrag] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [transcripts, setTranscripts] = useState({ before: PRESETS.market.before, after: PRESETS.market.after });

  useEffect(() => {
    let active = true;
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 3000);
    void checkBackendHealth(controller.signal).then((healthy) => {
      if (active && !hasRunRef.current) setConnected(healthy);
    });
    return () => { active = false; clearTimeout(timer); controller.abort(); runRef.current?.abort(); };
  }, []);
  useEffect(() => () => { if (cleanUrl) URL.revokeObjectURL(cleanUrl); }, [cleanUrl]);

  function clearResult() {
    setClean(null); setCleanUrl(null); setThroughput(null);
  }

  async function loadFile(f: File) {
    setError(null);
    if (!acceptsAudioFile(f)) { setError("Please choose a .WAV, .MP3, .M4A, or .OGG file."); return; }
    if (f.size > 50 * 1024 * 1024) { setError("File is larger than 50MB."); return; }
    const selection = ++selectionRef.current;
    setLoading(true); setRan(false); setNoisy(null); clearResult(); setPreset(null); setFileName(f.name); setMode(null); setLatency(null);
    try {
      const buf = await getAudioCtx().decodeAudioData(await f.arrayBuffer());
      if (selection !== selectionRef.current) return;
      setNoisy({ buf, blob: f }); setClean(null); setPreset(null); setFileName(f.name); setMode(null);
      setTranscripts({ before: GENERIC_BEFORE, after: GENERIC_AFTER });
    } catch { if (selection === selectionRef.current) { setFileName(null); setError("We couldn't read that audio file. Try another recording or browser."); } }
    finally { if (selection === selectionRef.current) setLoading(false); }
  }

  function loadPreset(id: PresetId) {
    ++selectionRef.current; setLoading(false); setLatency(null); setRan(false); clearResult();
    const buf = synthPreset(getAudioCtx(), id);
    setNoisy({ buf, blob: encodeWav(buf) }); setClean(null); setPreset(id); setFileName(null); setError(null); setMode(null);
    setTranscripts({ before: PRESETS[id].before, after: PRESETS[id].after });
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
        const r = await enhanceAudio(wav, { model, wet, signal: controller.signal });
        const buf = await getAudioCtx().decodeAudioData(await r.blob.arrayBuffer());
        if (!current()) return;
        setClean({ buf, blob: r.blob }); setCleanUrl(URL.createObjectURL(r.blob)); setLatency(r.latencyMs); setMode("backend"); setConnected(true); setThroughput(r.throughputX);
      } catch {
        if (!current()) return;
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

  return (
    <div className="dot-grid min-h-screen bg-surface text-on-surface">
      <header className="sticky top-0 z-20 h-[52px] border-b sm:h-14 border-studio-border/80 bg-surface/85 backdrop-blur-xl">
        <div className="mx-auto flex h-full max-w-6xl items-center justify-between gap-2 px-4 sm:gap-4 sm:px-6">
          <div className="flex min-w-0 items-center gap-2 sm:gap-2.5">
            <div className="grid size-7 shrink-0 place-items-center rounded-lg bg-primary-container text-primary-foreground shadow-sm sm:size-8">
              <AudioWaveform className="size-4" />
            </div>
            <span className="truncate text-sm font-bold sm:text-[17px]">Quantum Voice</span>
          </div>
          <div className="flex shrink-0 items-center gap-3">
            <span className="hidden items-center gap-1.5 text-xs font-semibold text-on-surface-variant md:flex">
              <ShieldCheck className="size-3.5 text-primary-container" /> Quantum Intelligence
            </span>
            <span role="status" className="flex items-center gap-1.5 rounded-full border border-studio-border bg-card whitespace-nowrap px-2 py-1.5 text-[8px] font-semibold text-emerald-ink shadow-sm sm:gap-2 sm:px-3 sm:text-[11px] sm:tracking-wide">
              <span className="size-1.5 rounded-full bg-emerald shadow-[0_0_0_3px_var(--emerald-soft)]" />
              {connected === null ? "CONNECTING…" : connected ? `FASTAPI CPU • ${latency !== null && mode === "backend" ? `${latency}MS` : "READY"}` : "BROWSER DSP • DEMO MODE"}
            </span>
          </div>
        </div>
      </header>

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
              aria-label="Upload a WAV, MP3, M4A, or OGG call recording"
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
                {fileName || preset ? <span className="inline-flex max-w-full items-center gap-1.5 rounded-md border border-studio-border bg-card px-2 py-1 text-[13px] font-semibold"><FileAudio className="size-3.5 shrink-0 text-primary-container" /><span className="truncate">{fileName ?? `${preset ? PRESETS[preset].label : "Sample"}.wav`}</span></span> : <span className="block text-[13px] font-semibold leading-snug sm:text-[15px]">Drop your .WAV, .MP3, .M4A, or .OGG call file here, or browse</span>}
                <span className="mt-1 block text-xs text-on-surface-variant">{loading ? "Loading recording…" : "Any sample rate • Mono or stereo • Up to 50MB"}</span>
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
                <Select value={model} disabled={busy} onValueChange={(value) => { if (value === "rnnoise" || value === "rnnoise_legacy") setModel(value); }}>
                  <SelectTrigger aria-labelledby="model-label" className="h-8 w-[165px] border-studio-border bg-card/70 text-xs"><SelectValue /></SelectTrigger>
                  <SelectContent><SelectItem value="rnnoise_legacy">RNNoise Legacy</SelectItem><SelectItem value="rnnoise">RNNoise</SelectItem></SelectContent>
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
                {mode === "backend" ? `FastAPI CPU • ${latency}ms${throughput !== null ? ` • ${throughput}× real-time` : ""}` : "Browser DSP • Demo mode"}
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
          <section key={mode ?? "ready"} aria-label="Before and after audio comparison" className="comparison-reveal mx-auto mt-3 grid max-w-5xl grid-cols-1 gap-3 sm:gap-5 md:grid-cols-2">
            <div className="rounded-2xl border border-studio-border bg-card/85 p-4 shadow-sm sm:p-6 backdrop-blur">
              <CardHead dot="bg-noisy" title="Original Noisy Audio" badge="BEFORE" badgeCls="bg-noisy-soft text-noisy" />
              <div className="mt-5 rounded-xl border border-studio-border/70 bg-card p-4"><WaveformPlayer buffer={noisy.buf} tone="noisy" label="original audio" /></div>
              <p className="mt-4 rounded-xl bg-surface-container-low/70 p-4 text-sm leading-relaxed text-on-surface-variant">{transcripts.before}</p>
            </div>
            <div className="rounded-2xl border border-primary-container/15 bg-card p-4 shadow-studio sm:p-6">
              <CardHead dot="bg-primary-container" title="Cleaned AI Audio" badge={clean ? `AFTER${latency !== null ? ` • ${latency}MS` : ""}` : "CLEANING…"} badgeCls="bg-emerald-soft text-emerald-ink" />
              <div className="mt-5 rounded-xl border border-studio-border/70 bg-surface-container-low/45 p-4"><WaveformPlayer buffer={clean?.buf ?? null} sourceUrl={cleanUrl} tone="clean" label="cleaned audio" /></div>
              <p className="mt-4 rounded-xl bg-surface-container-low/70 p-4 text-sm leading-relaxed">{clean ? transcripts.after : "Your enhanced transcript will appear here after cleaning."}</p>
              <Button variant="outline" asChild
                className="mt-4 flex h-11 w-full items-center justify-center gap-2 rounded-lg border sm:h-10 border-studio-border bg-card text-sm font-semibold text-primary shadow-sm transition hover:border-primary-container/30 hover:bg-primary-fixed/50 disabled:opacity-45">
                <a href={cleanUrl ?? undefined} download={`${(fileName ?? preset ?? "call").replace(/\.(wav|mp3|m4a|ogg)$/i, "")}-clean.wav`} role="button" aria-disabled={!cleanUrl} tabIndex={cleanUrl ? 0 : -1} onClick={(event) => { if (!cleanUrl) event.preventDefault(); }} className={!cleanUrl ? "pointer-events-none opacity-45" : ""}>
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
