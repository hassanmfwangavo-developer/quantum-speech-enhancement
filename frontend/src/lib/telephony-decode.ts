// Pure decoders for telephone audio that browsers' decodeAudioData often rejects:
// WAV with G.711 µ-law / A-law, 24/32-bit integer or 64-bit float PCM, WAVE_FORMAT_EXTENSIBLE,
// Sun/NeXT .au/.snd, and headerless G.711 (.ul/.ulaw/.al/.alaw, 8 kHz by convention).
// Returns per-channel Float32Array samples; the caller turns them into an AudioBuffer.

export type DecodedPcm = { sampleRate: number; channels: Float32Array[]; format: string };

function ulawToFloat(u: number): number {
  u = ~u & 0xff;
  const sign = u & 0x80, exponent = (u >> 4) & 0x07, mantissa = u & 0x0f;
  const magnitude = (((mantissa << 3) + 0x84) << exponent) - 0x84;
  return (sign ? -magnitude : magnitude) / 32768;
}

function alawToFloat(a: number): number {
  a ^= 0x55;
  const sign = a & 0x80, exponent = (a >> 4) & 0x07, mantissa = a & 0x0f;
  const magnitude = exponent === 0 ? (mantissa << 4) + 8 : ((mantissa << 4) + 0x108) << (exponent - 1);
  return (sign ? magnitude : -magnitude) / 32768;
}

type SampleReader = (view: DataView, offset: number) => number;

function reader(format: "pcm" | "float" | "ulaw" | "alaw", bits: number, littleEndian: boolean): SampleReader | null {
  if (format === "ulaw" && bits === 8) return (v, o) => ulawToFloat(v.getUint8(o));
  if (format === "alaw" && bits === 8) return (v, o) => alawToFloat(v.getUint8(o));
  if (format === "float" && bits === 32) return (v, o) => v.getFloat32(o, littleEndian);
  if (format === "float" && bits === 64) return (v, o) => v.getFloat64(o, littleEndian);
  if (format !== "pcm") return null;
  if (bits === 8) return littleEndian ? (v, o) => (v.getUint8(o) - 128) / 128 : (v, o) => v.getInt8(o) / 128; // WAV 8-bit is unsigned
  if (bits === 16) return (v, o) => v.getInt16(o, littleEndian) / 32768;
  if (bits === 24) return littleEndian
    ? (v, o) => ((v.getUint8(o) | (v.getUint8(o + 1) << 8) | (v.getInt8(o + 2) << 16))) / 8388608
    : (v, o) => ((v.getInt8(o) << 16) | (v.getUint8(o + 1) << 8) | v.getUint8(o + 2)) / 8388608;
  if (bits === 32) return (v, o) => v.getInt32(o, littleEndian) / 2147483648;
  return null;
}

function interleaved(view: DataView, start: number, end: number, channels: number, bits: number, read: SampleReader): Float32Array[] {
  const step = bits / 8, frame = step * channels;
  const frames = Math.floor(Math.max(0, Math.min(end, view.byteLength) - start) / frame);
  const out = Array.from({ length: channels }, () => new Float32Array(frames));
  for (let i = 0; i < frames; i++) {
    for (let c = 0; c < channels; c++) out[c][i] = read(view, start + i * frame + c * step);
  }
  return out;
}

const ascii = (view: DataView, offset: number) =>
  String.fromCharCode(view.getUint8(offset), view.getUint8(offset + 1), view.getUint8(offset + 2), view.getUint8(offset + 3));

function decodeWav(view: DataView): DecodedPcm | null {
  if (view.byteLength < 12 || ascii(view, 0) !== "RIFF" || ascii(view, 8) !== "WAVE") return null;
  let fmt: { tag: number; channels: number; rate: number; bits: number } | null = null;
  let offset = 12;
  while (offset + 8 <= view.byteLength) {
    const id = ascii(view, offset), size = view.getUint32(offset + 4, true), body = offset + 8;
    if (id === "fmt " && size >= 16) {
      let tag = view.getUint16(body, true);
      if (tag === 0xfffe && size >= 26) tag = view.getUint16(body + 24, true); // EXTENSIBLE: sub-format GUID
      fmt = { tag, channels: view.getUint16(body + 2, true), rate: view.getUint32(body + 4, true), bits: view.getUint16(body + 14, true) };
    } else if (id === "data" && fmt) {
      const kind = ({ 1: "pcm", 3: "float", 6: "alaw", 7: "ulaw" } as const)[fmt.tag as 1 | 3 | 6 | 7];
      const read = kind && reader(kind, fmt.bits, true);
      if (!read || fmt.channels < 1 || fmt.rate < 1) return null;
      const end = size === 0 || size === 0xffffffff ? view.byteLength : body + size; // streamed WAVs
      return { sampleRate: fmt.rate, channels: interleaved(view, body, end, fmt.channels, fmt.bits, read), format: `WAV ${kind} ${fmt.bits}-bit` };
    }
    offset = body + size + (size & 1);
  }
  return null;
}

function decodeAu(view: DataView): DecodedPcm | null {
  if (view.byteLength < 24 || view.getUint32(0, false) !== 0x2e736e64) return null; // ".snd"
  const start = view.getUint32(4, false), size = view.getUint32(8, false);
  const encoding = view.getUint32(12, false), rate = view.getUint32(16, false), channels = view.getUint32(20, false);
  const spec = ({ 1: ["ulaw", 8], 2: ["pcm", 8], 3: ["pcm", 16], 4: ["pcm", 24], 5: ["pcm", 32], 6: ["float", 32], 7: ["float", 64], 27: ["alaw", 8] } as const)[encoding as 1];
  const read = spec && reader(spec[0], spec[1], false);
  if (!read || channels < 1 || rate < 1) return null;
  const end = size === 0xffffffff ? view.byteLength : start + size;
  return { sampleRate: rate, channels: interleaved(view, start, end, channels, spec[1], read), format: `AU ${spec[0]} ${spec[1]}-bit` };
}

function decodeRawG711(view: DataView, name: string): DecodedPcm | null {
  const ext = name.toLowerCase().split(".").pop() ?? "";
  const kind = ["ul", "ulaw", "mulaw", "u8"].includes(ext) ? "ulaw" : ["al", "alaw"].includes(ext) ? "alaw" : null;
  if (!kind || view.byteLength === 0) return null;
  return { sampleRate: 8000, channels: interleaved(view, 0, view.byteLength, 1, 8, reader(kind, 8, false)!), format: `raw ${kind} 8 kHz` };
}

/** null if the bytes are none of the formats above (the caller then tries the backend). */
export function decodeTelephony(bytes: ArrayBuffer, name: string): DecodedPcm | null {
  const view = new DataView(bytes);
  try {
    const out = decodeWav(view) ?? decodeAu(view) ?? decodeRawG711(view, name);
    return out && out.channels[0].length > 0 ? out : null;
  } catch {
    return null; // truncated or malformed header
  }
}
