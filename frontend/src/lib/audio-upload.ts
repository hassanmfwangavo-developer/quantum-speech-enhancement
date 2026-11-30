export const AUDIO_ACCEPT = ".wav,.mp3,.m4a,.ogg,audio/wav,audio/x-wav,audio/mpeg,audio/mp4,audio/x-m4a,audio/ogg";

export function acceptsAudioFile(file: Pick<File, "name" | "type">): boolean {
  return /\.(wav|mp3|m4a|ogg)$/i.test(file.name) ||
    ["audio/wav", "audio/x-wav", "audio/mpeg", "audio/mp4", "audio/x-m4a", "audio/ogg"].includes(file.type);
}