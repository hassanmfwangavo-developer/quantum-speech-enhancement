import { useEffect, useState } from "react";
import { AudioWaveform } from "lucide-react";
import { Button } from "@/components/ui/button";
import { WaveformPlayer, getAudioCtx } from "@/components/WaveformPlayer";
import { demoDenoise, synthPreset } from "@/lib/audio-dsp";

export function InstantDemoPreview() {
  const [buffers, setBuffers] = useState<{ noisy: AudioBuffer; clean: AudioBuffer } | null>(null);
  const [tone, setTone] = useState<"noisy" | "clean">("noisy");
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    let cancelled = false;
    async function prepare() {
      try {
        const noisy = synthPreset(getAudioCtx(), "market", 5);
        const clean = await demoDenoise(noisy);
        if (!cancelled) setBuffers({ noisy, clean });
      } catch { if (!cancelled) setFailed(true); }
    }
    void prepare();
    return () => { cancelled = true; };
  }, []);

  return (
    <section aria-label="Instant 5s Demo Preview" className="mx-auto mt-6 max-w-[720px] border-y border-studio-border px-2 py-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="flex items-center gap-2 text-xs font-semibold text-on-surface"><AudioWaveform className="size-4 text-primary-container" />Instant 5s Demo Preview</h2>
        <div role="group" aria-label="Preview audio version" className="flex shrink-0 gap-0.5 rounded-md bg-disabled-action/50 p-0.5">
          <Button variant="ghost" size="sm" aria-pressed={tone === "noisy"} onClick={() => setTone("noisy")} className={`h-7 px-2.5 text-[11px] ${tone === "noisy" ? "bg-card text-on-surface shadow-sm" : "text-on-surface-variant"}`}>Noisy Original</Button>
          <Button variant="ghost" size="sm" aria-pressed={tone === "clean"} onClick={() => setTone("clean")} className={`h-7 px-2.5 text-[11px] ${tone === "clean" ? "bg-card text-primary-container shadow-sm" : "text-on-surface-variant"}`}>AI Cleaned</Button>
        </div>
      </div>
      <div className="mt-2"><WaveformPlayer buffer={buffers?.[tone] ?? null} tone={tone} label="instant demo" compact continueOnBufferChange /></div>
      {failed && <p role="alert" className="mt-1 text-xs text-noisy">Preview unavailable in this browser.</p>}
    </section>
  );
}