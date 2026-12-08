import { z } from "zod";

export const API_BASE_URL = (import.meta.env["VITE_API_BASE_URL"] as string | undefined)?.trim().replace(/\/+$/, "") || "http://127.0.0.1:8000";
export type AudioModel = "rnnoise_legacy" | "rnnoise" | "deepfilter_runb";
export const AUDIO_MODELS: readonly AudioModel[] = ["rnnoise_legacy", "rnnoise", "deepfilter_runb"];
export const isAudioModel = (value: string): value is AudioModel => (AUDIO_MODELS as readonly string[]).includes(value);
/** Default: the team's fine-tuned DeepFilterNet3 (Run B, 20 ms). rnnoise_legacy needs an artifact most machines lack. */
export const DEFAULT_MODEL: AudioModel = "deepfilter_runb";
export const DEFAULT_WET = 0.8;
/** Fine-tuned DeepFilterNet already keeps 10 dB of the original (atten_lim_db=10): its evaluated setting is wet 1.0. */
export const defaultWetFor = (model: AudioModel) => (model === "deepfilter_runb" ? 1 : DEFAULT_WET);
/** DeepFilterNet streams at ~1-5x real time on a laptop core (RNNoise faster); long calls need time in proportion. */
export const defaultTimeoutFor = (model: AudioModel, seconds = 0) =>
  model === "deepfilter_runb" ? 30000 + 2000 * seconds : 8000 + 500 * seconds;

/** The backend answered but refused or failed the request (unlike a network failure, demo mode can't help). */
export class BackendError extends Error {
  constructor(readonly status: number, message: string) { super(message); this.name = "BackendError"; }
}

const metadataSchema = z.object({
  latency: z.object({
    worst_case_added_ms_excluding_compute: z.number().nonnegative().optional(),
    latency_ms: z.number().nonnegative().optional(),
  }).passthrough().optional(),
  throughput_x: z.number().nonnegative().optional(),
}).passthrough();
const responseSchema = z.object({
  contract_version: z.literal("1.1").optional(),
  audio_url: z.string().min(1),
  metrics_url: z.string().min(1),
  metadata: metadataSchema,
});

export type EnhanceResult = {
  blob: Blob;
  latencyMs: number;
  roundTripMs: number;
  throughputX: number | null;
  metadata: z.infer<typeof metadataSchema>;
  metrics: Record<string, unknown>;
};

async function checkedFetch(url: string | URL, options: RequestInit) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const detail = await response.json().then((b: { detail?: unknown }) => b.detail).catch(() => null);
    throw new BackendError(response.status, typeof detail === "string" ? detail : `FastAPI returned ${response.status}`);
  }
  return response;
}

/** Menu order and names. */
export const MODEL_MENU: readonly { id: AudioModel; label: string }[] = [
  { id: "deepfilter_runb", label: "DeepFilterNet ft (20 ms)" },
  { id: "rnnoise", label: "RNNoise" },
  { id: "rnnoise_legacy", label: "RNNoise Legacy" },
];
/** Shown before the backend has answered: rnnoise_legacy needs an artifact most machines lack, so it waits for confirmation. */
export const UNCONFIRMED_MODELS: readonly AudioModel[] = ["deepfilter_runb", "rnnoise"];

const inventorySchema = z.object({ models: z.array(z.object({ name: z.string(), ready: z.boolean().optional() }).passthrough()) }).passthrough();
/** Dashboard models the backend reports ready (GET /api/models), or null if it can't be reached. */
export async function fetchReadyModels(signal: AbortSignal): Promise<AudioModel[] | null> {
  try {
    const { models } = inventorySchema.parse(await (await checkedFetch(`${API_BASE_URL}/api/models`, { signal })).json());
    return AUDIO_MODELS.filter((id) => models.some((m) => m.name === id && m.ready === true));
  } catch { return null; }
}

export async function checkBackendHealth(signal: AbortSignal): Promise<boolean> {
  try {
    await checkedFetch(`${API_BASE_URL}/api/health`, { signal });
    return true;
  } catch { return false; }
}

export type AsrLanguage = "auto" | "sw" | "en";
const transcriptSchema = z.object({
  text: z.string(),
  language: z.string(),
  language_probability: z.number(),
  model: z.string(),
  seconds: z.number(),
});
export type Transcript = z.infer<typeof transcriptSchema>;

/** Real transcript from the backend's local offline Whisper. Send before and after with the same language. */
export async function transcribeAudio(wav8khz: Blob, language: AsrLanguage, signal?: AbortSignal): Promise<Transcript> {
  const form = new FormData();
  form.append("file", wav8khz, "audio_8khz.wav");
  const response = await fetch(`${API_BASE_URL}/api/audio/transcribe?language=${language}`, { method: "POST", body: form, signal });
  if (!response.ok) {
    const detail = await response.json().then((b: { detail?: unknown }) => b.detail).catch(() => null);
    throw new Error(typeof detail === "string" ? detail : `FastAPI returned ${response.status}`);
  }
  return transcriptSchema.parse(await response.json());
}

/** Formats the browser can't decode (AMR, 3GP, GSM, WMA, ...): the local backend converts to 8 kHz WAV. */
export async function convertOnBackend(file: File, timeoutMs = 30000): Promise<Blob> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const form = new FormData();
    form.append("file", file, file.name);
    const response = await fetch(`${API_BASE_URL}/api/audio/convert`, { method: "POST", body: form, signal: controller.signal });
    if (!response.ok) {
      const detail = await response.json().then((b: { detail?: unknown }) => b.detail).catch(() => null);
      throw new Error(typeof detail === "string" ? detail : `FastAPI returned ${response.status}`);
    }
    return await response.blob();
  } finally {
    clearTimeout(timer);
  }
}

/** One cancellable Contract 1.1 transaction, including both returned artifacts. */
export async function enhanceAudio(wav8khzBlob: Blob, options: {
  model?: AudioModel;
  wet?: number;
  signal?: AbortSignal;
  timeoutMs?: number;
  /** Clip length, to scale the default timeout. */
  durationSeconds?: number;
} = {}): Promise<EnhanceResult> {
  const model = options.model ?? DEFAULT_MODEL;
  const wet = options.wet ?? defaultWetFor(model);
  if (!Number.isFinite(wet) || wet < 0 || wet > 1) throw new Error("Wetness must be between 0 and 1");
  const controller = new AbortController();
  const abort = () => controller.abort();
  if (options.signal?.aborted) abort();
  options.signal?.addEventListener("abort", abort, { once: true });
  const timer = setTimeout(abort, options.timeoutMs ?? defaultTimeoutFor(model, options.durationSeconds));
  const started = performance.now();
  try {
    const form = new FormData();
    form.append("file", wav8khzBlob, "input_8khz.wav");
    const response = await checkedFetch(`${API_BASE_URL}/api/audio/enhance?model=${encodeURIComponent(model)}&wet=${wet}`, {
      method: "POST", body: form, signal: controller.signal,
    });
    const body = responseSchema.parse(await response.json());
    const [audioResponse, metricsResponse] = await Promise.all([
      checkedFetch(new URL(body.audio_url, `${API_BASE_URL}/`), { signal: controller.signal }),
      checkedFetch(new URL(body.metrics_url, `${API_BASE_URL}/`), { signal: controller.signal }),
    ]);
    const [blob, metricsJson] = await Promise.all([audioResponse.blob(), metricsResponse.json()]);
    const metrics = z.record(z.string(), z.unknown()).parse(metricsJson);
    const roundTripMs = Math.round((performance.now() - started) * 10) / 10;
    return {
      blob,
      metrics,
      metadata: body.metadata,
      latencyMs: body.metadata.latency?.worst_case_added_ms_excluding_compute ?? body.metadata.latency?.latency_ms ?? roundTripMs,
      roundTripMs,
      throughputX: body.metadata.throughput_x ?? null,
    };
  } finally {
    clearTimeout(timer);
    options.signal?.removeEventListener("abort", abort);
    controller.abort();
  }
}