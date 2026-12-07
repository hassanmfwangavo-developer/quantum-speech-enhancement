// Browser-only audio helpers: synthetic samples, demo filter pass, WAV encoding.
export type PresetId = "market" | "traffic" | "wind";

export const PRESETS: Record<PresetId, { label: string; before: string; after: string }> = {
  market: {
    label: "Market Noise",
    before: "“[inaudible]... habari ya... *honk* ...soko leo... [static] ...order for tomorrow...”",
    after: "“Habari ya asubuhi, I’m calling to confirm the order for tomorrow morning.”",
  },
  traffic: {
    label: "Roadside Traffic",
    before: "“Niko... *engine* ...daladala... [inaudible] ...nitachelewa... minutes...”",
    after: "“Niko kwenye daladala sasa, nitachelewa kama dakika kumi — about ten minutes.”",
  },
  wind: {
    label: "Street Wind",
    before: "“[wind]... tafadhali... *crackle* ...payment... M-Pesa... [static]...”",
    after: "“Tafadhali tuma payment kupitia M-Pesa leo jioni, asante sana.”",
  },
};

const SR = 16000;

function speech(t: number): number {
  // Syllable envelope ~4Hz with pauses, pitch glide, formant-ish harmonics.
  const syl = Math.max(0, Math.sin(2 * Math.PI * 3.7 * t)) ** 1.5;
  const phrase = Math.sin(2 * Math.PI * 0.35 * t) > -0.6 ? 1 : 0;
  const f0 = 140 + 25 * Math.sin(2 * Math.PI * 0.8 * t);
  let s = 0;
  for (let h = 1; h <= 8; h++) {
    const f = f0 * h;
    const formant = Math.exp(-((f - 650) ** 2) / 60000) + 0.6 * Math.exp(-((f - 1200) ** 2) / 90000);
    s += (formant + 0.05) * Math.sin(2 * Math.PI * f * t) / h;
  }
  return 0.45 * s * syl * phrase;
}

export function synthPreset(ctx: BaseAudioContext, id: PresetId, seconds = 6): AudioBuffer {
  const n = SR * seconds;
  const buf = ctx.createBuffer(1, n, SR);
  const d = buf.getChannelData(0);
  let brown = 0, lp = 0;
  for (let i = 0; i < n; i++) {
    const t = i / SR;
    const w = Math.random() * 2 - 1;
    brown = (brown + 0.02 * w) / 1.02;
    lp = lp * 0.9 + w * 0.1;
    let noise = 0;
    if (id === "market") noise = 0.18 * w + 0.12 * Math.sin(2 * Math.PI * 900 * t) * (Math.sin(2 * Math.PI * 1.3 * t) > 0.7 ? 1 : 0) + 0.1 * speech(t * 1.31 + 3) ;
    if (id === "traffic") noise = 1.6 * brown + 0.08 * Math.sin(2 * Math.PI * 55 * t) + (Math.sin(2 * Math.PI * 0.4 * t) > 0.95 ? 0.25 * Math.sin(2 * Math.PI * 420 * t) : 0);
    if (id === "wind") noise = 2.2 * brown * (0.6 + 0.4 * Math.sin(2 * Math.PI * 0.25 * t)) + 0.12 * lp;
    d[i] = Math.max(-1, Math.min(1, speech(t) + noise));
  }
  return buf;
}

/** Demo-mode "AI" pass: band-limit to voice, then a spectral-ish noise gate. */
export async function demoDenoise(input: AudioBuffer): Promise<AudioBuffer> {
  const off = new OfflineAudioContext(1, input.length, input.sampleRate);
  const src = off.createBufferSource();
  src.buffer = input;
  const hp = off.createBiquadFilter(); hp.type = "highpass"; hp.frequency.value = 120; hp.Q.value = 0.9;
  const hp2 = off.createBiquadFilter(); hp2.type = "highpass"; hp2.frequency.value = 120;
  const lp = off.createBiquadFilter(); lp.type = "lowpass"; lp.frequency.value = Math.min(3400, input.sampleRate / 2 - 100);
  const peak = off.createBiquadFilter(); peak.type = "peaking"; peak.frequency.value = 1000; peak.gain.value = 3;
  src.connect(hp).connect(hp2).connect(lp).connect(peak).connect(off.destination);
  src.start();
  const out = await off.startRendering();
  const d = out.getChannelData(0);
  // Envelope-follower gate with noise floor estimate.
  const win = Math.round(out.sampleRate * 0.02);
  const env: number[] = [];
  for (let i = 0; i < d.length; i += win) {
    let s = 0; const end = Math.min(d.length, i + win);
    for (let j = i; j < end; j++) s += (d[j] ?? 0) ** 2;
    env.push(Math.sqrt(s / (end - i)));
  }
  const sorted = [...env].sort((a, b) => a - b);
  const floor = sorted[Math.floor(sorted.length * 0.2)] ?? 0;
  let g = 0;
  for (let k = 0; k < env.length; k++) {
    const target = (env[k] ?? 0) > floor * 2.2 ? 1 : 0.08;
    for (let j = k * win; j < Math.min(d.length, (k + 1) * win); j++) {
      g += (target - g) * (target > g ? 0.01 : 0.0015);
      d[j] = (d[j] ?? 0) * g;
    }
  }
  let max = 0; for (let i = 0; i < d.length; i++) max = Math.max(max, Math.abs(d[i] ?? 0));
  if (max > 0) for (let i = 0; i < d.length; i++) d[i] = ((d[i] ?? 0) / max) * 0.9;
  return out;
}

export function encodeWav(buf: AudioBuffer): Blob {
  const ch = buf.getChannelData(0);
  const n = ch.length;
  const ab = new ArrayBuffer(44 + n * 2);
  const v = new DataView(ab);
  const w = (o: number, s: string) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  w(0, "RIFF"); v.setUint32(4, 36 + n * 2, true); w(8, "WAVE"); w(12, "fmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, buf.sampleRate, true); v.setUint32(28, buf.sampleRate * 2, true);
  v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, "data"); v.setUint32(40, n * 2, true);
  for (let i = 0; i < n; i++) {
    const s = Math.max(-1, Math.min(1, ch[i] ?? 0));
    v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([ab], { type: "audio/wav" });
}

export function downloadBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = filename;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 30_000);
}
