import { encodeWav } from "@/lib/audio-dsp";
import { decodeTelephony } from "@/lib/telephony-decode";

/** Audio (and video sound-track) extensions we try to open. Decoding decides in the end. */
export const AUDIO_EXTENSIONS = [
  "wav", "wave", "bwf", "rf64", "w64", "mp3", "mpeg", "mpga", "mp2", "m4a", "m4b", "mp4", "aac", "adts",
  "ogg", "oga", "opus", "spx", "flac", "webm", "weba", "mka", "mkv", "amr", "awb", "3gp", "3gpp", "3g2",
  "wma", "asf", "aif", "aiff", "aifc", "caf", "au", "snd", "ul", "ulaw", "mulaw", "al", "alaw", "gsm",
  "ac3", "mov", "avi",
] as const;

export const AUDIO_ACCEPT = ["audio/*", "video/*", ...AUDIO_EXTENSIONS.map((e) => `.${e}`)].join(",");

const extensionOf = (name: string) => (/\.([a-z0-9]+)$/i.exec(name)?.[1] ?? "").toLowerCase();

export function acceptsAudioFile(file: Pick<File, "name" | "type">): boolean {
  return /^(audio|video)\//i.test(file.type) || (AUDIO_EXTENSIONS as readonly string[]).includes(extensionOf(file.name));
}

export type DecodeSource = "browser" | "telephony" | "backend";

/**
 * Any recording -> AudioBuffer, trying in order:
 *  1. the browser's own decoders (WAV PCM, MP3/MPEG, AAC/M4A, OGG/Opus, FLAC, WebM, ...);
 *  2. built-in telephony decoders (G.711 µ-law/A-law WAV, 24/32-bit & float WAV, .au, raw .ulaw/.alaw);
 *  3. the local FastAPI backend (FFmpeg: AMR, 3GP, GSM, WMA, AC3, ...), when it is reachable.
 */
export async function decodeAnyAudio(
  file: File,
  ctx: BaseAudioContext,
  backendConvert?: (file: File) => Promise<Blob>,
): Promise<{ buffer: AudioBuffer; source: DecodeSource; format?: string }> {
  const bytes = await file.arrayBuffer();
  try {
    return { buffer: await ctx.decodeAudioData(bytes.slice(0)), source: "browser" }; // slice: decoding detaches its input
  } catch { /* fall through */ }
  const pcm = decodeTelephony(bytes, file.name);
  if (pcm) {
    const buffer = ctx.createBuffer(pcm.channels.length, pcm.channels[0].length, pcm.sampleRate);
    pcm.channels.forEach((ch, i) => buffer.copyToChannel(ch, i));
    return { buffer, source: "telephony", format: pcm.format };
  }
  if (backendConvert) {
    const wav = await backendConvert(file);
    return { buffer: await ctx.decodeAudioData(await wav.arrayBuffer()), source: "backend" };
  }
  throw new Error("This audio format can't be decoded in the browser, and the backend is not reachable.");
}

/** Web Audio downmixes stereo and resamples; encodeWav writes mono PCM16. */
export async function toBackendWav(input: AudioBuffer): Promise<Blob> {
  const targetLength = Math.max(1, Math.round(input.duration * 8000));
  const context = new OfflineAudioContext(1, targetLength, 8000);
  const source = context.createBufferSource();
  source.buffer = input;
  source.connect(context.destination);
  source.start();
  return encodeWav(await context.startRendering());
}
