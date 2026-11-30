// Service layer for the Python (FastAPI) denoising backend.
export const API_BASE_URL: string =
  (import.meta.env["VITE_API_BASE_URL"] as string | undefined) ?? "http://localhost:8000";

export type DenoiseResult = {
  blob: Blob;
  latencyMs: number;
  source: "backend" | "demo";
  transcriptBefore?: string;
  transcriptAfter?: string;
};

const ENDPOINTS = ["/denoise", "/process"];

/** POSTs the WAV as FormData; throws when the backend is unreachable. */
export async function denoiseWithBackend(file: Blob, filename = "input.wav", timeoutMs = 8000): Promise<DenoiseResult> {
  let lastError: unknown;
  for (const path of ENDPOINTS) {
    const form = new FormData();
    form.append("file", file, filename);
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), timeoutMs);
    const t0 = performance.now();
    try {
      const res = await fetch(`${API_BASE_URL}${path}`, { method: "POST", body: form, signal: ctrl.signal });
      if (res.status === 404) { lastError = new Error(`404 at ${path}`); continue; }
      if (!res.ok) throw new Error(`Backend error ${res.status}`);
      const blob = await res.blob();
      const latencyMs = Math.round(performance.now() - t0);
      const headerLatency = Number(res.headers.get("X-Latency-Ms"));
      return {
        blob,
        latencyMs: Number.isFinite(headerLatency) && headerLatency > 0 ? Math.round(headerLatency) : latencyMs,
        source: "backend",
        ...(res.headers.get("X-Transcript-Before") ? { transcriptBefore: res.headers.get("X-Transcript-Before")! } : {}),
        ...(res.headers.get("X-Transcript-After") ? { transcriptAfter: res.headers.get("X-Transcript-After")! } : {}),
      };
    } catch (e) {
      lastError = e;
    } finally {
      clearTimeout(timer);
    }
  }
  throw lastError ?? new Error("Backend unreachable");
}
