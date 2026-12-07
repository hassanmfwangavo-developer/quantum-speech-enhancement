import { z } from "zod";

export const API_BASE_URL = (import.meta.env["VITE_API_BASE_URL"] as string | undefined)?.trim().replace(/\/+$/, "") || "http://127.0.0.1:8000";
export type AudioModel = "rnnoise_legacy" | "rnnoise";
export const DEFAULT_MODEL: AudioModel = "rnnoise_legacy";
export const DEFAULT_WET = 0.8;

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
  if (!response.ok) throw new Error(`FastAPI returned ${response.status}`);
  return response;
}

export async function checkBackendHealth(signal: AbortSignal): Promise<boolean> {
  try {
    await checkedFetch(`${API_BASE_URL}/api/health`, { signal });
    return true;
  } catch { return false; }
}

/** One cancellable Contract 1.1 transaction, including both returned artifacts. */
export async function enhanceAudio(wav8khzBlob: Blob, options: {
  model?: AudioModel;
  wet?: number;
  signal?: AbortSignal;
  timeoutMs?: number;
} = {}): Promise<EnhanceResult> {
  const model = options.model ?? DEFAULT_MODEL;
  const wet = options.wet ?? DEFAULT_WET;
  if (!Number.isFinite(wet) || wet < 0 || wet > 1) throw new Error("Wetness must be between 0 and 1");
  const controller = new AbortController();
  const abort = () => controller.abort();
  if (options.signal?.aborted) abort();
  options.signal?.addEventListener("abort", abort, { once: true });
  const timer = setTimeout(abort, options.timeoutMs ?? 8000);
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