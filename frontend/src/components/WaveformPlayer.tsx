import { useEffect, useRef, useState } from "react";
import { Play, Pause } from "lucide-react";
import { Button } from "@/components/ui/button";

type Props = { buffer: AudioBuffer | null; sourceUrl?: string | null; tone: "noisy" | "clean"; label: string; compact?: boolean; continueOnBufferChange?: boolean };

let sharedCtx: AudioContext | null = null;
export function getAudioCtx() {
  if (!sharedCtx) sharedCtx = new AudioContext();
  return sharedCtx;
}

export function WaveformPlayer({ buffer, sourceUrl, tone, label, compact = false, continueOnBufferChange = false }: Props) {
  const mediaRef = useRef<HTMLAudioElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const srcRef = useRef<AudioBufferSourceNode | null>(null);
  const startRef = useRef(0);
  const offsetRef = useRef(0);
  const rafRef = useRef(0);
  const [playing, setPlaying] = useState(false);
  const [progress, setProgress] = useState(0);

  const draw = (p: number) => {
    const c = canvasRef.current; if (!c) return;
    const dpr = window.devicePixelRatio || 1;
    const w = c.clientWidth, h = c.clientHeight;
    c.width = w * dpr; c.height = h * dpr;
    const g = c.getContext("2d"); if (!g) return;
    g.scale(dpr, dpr); g.clearRect(0, 0, w, h);
    const css = getComputedStyle(c);
    const color = css.getPropertyValue(tone === "noisy" ? "--noisy" : "--primary-container").trim();
    const muted = css.getPropertyValue("--outline-variant").trim();
    const bars = Math.floor(w / 4);
    const data = buffer?.getChannelData(0);
    for (let i = 0; i < bars; i++) {
      let amp = 0.08;
      if (data) {
        const step = Math.floor(data.length / bars);
        let m = 0; for (let j = i * step; j < (i + 1) * step; j += 8) m = Math.max(m, Math.abs(data[j] ?? 0));
        amp = Math.max(0.04, m);
      }
      const bh = Math.max(2, amp * h * 0.95);
      g.fillStyle = i / bars <= p ? color : muted;
      g.beginPath(); g.roundRect(i * 4, (h - bh) / 2, 2.5, bh, 2); g.fill();
    }
    if (p > 0) { g.fillStyle = color; g.fillRect(p * w - 1, 0, 2, h); }
  };

  useEffect(() => { draw(progress); }, [buffer, progress, tone]);
  useEffect(() => {
    if (continueOnBufferChange && playing && buffer) {
      play(Math.min(offsetRef.current, Math.max(0, buffer.duration - 0.01)));
    } else { stop(true); setProgress(0); offsetRef.current = 0; }
  }, [buffer]);
  useEffect(() => {
    const canvas = canvasRef.current; if (!canvas) return;
    const observer = new ResizeObserver(() => draw(progress));
    observer.observe(canvas); return () => observer.disconnect();
  }, [buffer, tone, progress]);
  useEffect(() => () => stop(true), []);
  useEffect(() => {
    if (!sourceUrl) return;
    const media = new Audio(sourceUrl);
    mediaRef.current = media;
    media.onended = () => { stop(true); setProgress(0); };
    return () => { media.pause(); media.removeAttribute("src"); media.load(); mediaRef.current = null; };
  }, [sourceUrl]);

  function stop(reset = false) {
    cancelAnimationFrame(rafRef.current);
    mediaRef.current?.pause();
    if (srcRef.current) { srcRef.current.onended = null; try { srcRef.current.stop(); } catch { /* noop */ } srcRef.current = null; }
    if (reset) offsetRef.current = 0;
    setPlaying(false);
  }

  function play(from = offsetRef.current) {
    if (!buffer) return;
    const ctx = getAudioCtx(); void ctx.resume();
    stop();
    const media = mediaRef.current;
    if (media) {
      media.currentTime = from;
      offsetRef.current = from;
      setPlaying(true);
      void media.play().then(() => {
        const tick = () => {
          offsetRef.current = media.currentTime;
          setProgress(Math.min(1, media.currentTime / buffer.duration));
          rafRef.current = requestAnimationFrame(tick);
        };
        if (!media.paused) tick();
      }).catch(() => setPlaying(false));
      return;
    }
    const src = ctx.createBufferSource(); src.buffer = buffer; src.connect(ctx.destination);
    src.onended = () => { stop(true); setProgress(0); };
    src.start(0, from); srcRef.current = src;
    startRef.current = ctx.currentTime - from; offsetRef.current = from; setPlaying(true);
    const tick = () => {
      const t = ctx.currentTime - startRef.current;
      offsetRef.current = t; setProgress(Math.min(1, t / buffer.duration));
      rafRef.current = requestAnimationFrame(tick);
    };
    tick();
  }

  function seek(e: React.MouseEvent<HTMLCanvasElement>) {
    if (!buffer) return;
    const r = e.currentTarget.getBoundingClientRect();
    const p = (e.clientX - r.left) / r.width;
    offsetRef.current = p * buffer.duration; setProgress(p);
    if (playing) play(offsetRef.current);
  }

  const btn = tone === "noisy" ? "bg-noisy text-primary-foreground" : "bg-primary-container text-primary-foreground";
  return (
    <div className="flex items-center gap-5">
      <Button variant="ghost" size="icon"
        aria-label={`${playing ? "Pause" : "Play"} ${label}`}
        disabled={!buffer}
        onClick={() => (playing ? stop() : play())}
        className={`grid ${compact ? "size-9" : "size-14"} shrink-0 place-items-center rounded-full shadow-md transition hover:scale-105 disabled:opacity-40 ${btn}`}
      >
        {playing ? <Pause className="size-6 fill-current" /> : <Play className="ml-0.5 size-6 fill-current" />}
      </Button>
      <canvas ref={canvasRef} onClick={seek} aria-label={`${label} waveform`} className={`${compact ? "h-9" : "h-16"} min-w-0 flex-1 cursor-pointer`} />
      <span className="w-12 shrink-0 text-right text-xs tabular-nums text-on-surface-variant">
        {buffer ? `${(progress * buffer.duration).toFixed(1)}s` : "--"}
      </span>
    </div>
  );
}
