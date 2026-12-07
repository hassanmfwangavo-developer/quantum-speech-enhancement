import { encodeWav } from "@/lib/audio-dsp";

export const AUDIO_ACCEPT = ".wav,.mp3,.m4a,.ogg,audio/wav,audio/x-wav,audio/mpeg,audio/mp4,audio/x-m4a,audio/ogg";

export function acceptsAudioFile(file: Pick<File, "name" | "type">): boolean {
  return /\.(wav|mp3|m4a|ogg)$/i.test(file.name) ||
    ["audio/wav", "audio/x-wav", "audio/mpeg", "audio/mp4", "audio/x-m4a", "audio/ogg"].includes(file.type);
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