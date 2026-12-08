import { afterEach, describe, expect, it, vi } from "vitest";
import { API_BASE_URL, checkBackendHealth, defaultWetFor, enhanceAudio, fetchReadyModels, isAudioModel, defaultTimeoutFor } from "@/lib/audio-api";
import { toBackendWav } from "@/lib/audio-upload";

afterEach(() => vi.unstubAllGlobals());

async function readBlob(blob: Blob): Promise<ArrayBuffer> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => { if (reader.result instanceof ArrayBuffer) resolve(reader.result); else reject(new Error("Missing bytes")); };
    reader.onerror = () => reject(reader.error);
    reader.readAsArrayBuffer(blob);
  });
}

describe("8 kHz mono PCM16 conversion", () => {
  it.each([8000, 16000, 44100, 48000])("resamples %i Hz stereo to an 8 kHz mono PCM WAV", async (sampleRate) => {
    const samples = new Float32Array([0, 0.5, -0.5, 1, -1]);
    const rendered = { sampleRate: 8000, getChannelData: () => samples };
    const source = { buffer: null, connect: vi.fn(), start: vi.fn() };
    const offline = vi.fn(function () {
      return { createBufferSource: () => source, destination: {}, startRendering: async () => rendered };
    });
    vi.stubGlobal("OfflineAudioContext", offline);
    const input = { duration: 1.25, sampleRate, numberOfChannels: 2 } as AudioBuffer;
    const blob = await toBackendWav(input);
    expect(offline).toHaveBeenCalledWith(1, 10000, 8000);
    expect(source.buffer).toBe(input);
    expect(source.connect).toHaveBeenCalledOnce();
    expect(source.start).toHaveBeenCalledOnce();
    const view = new DataView(await readBlob(blob));
    expect(new TextDecoder().decode(new Uint8Array(view.buffer, 0, 4))).toBe("RIFF");
    expect(view.getUint16(20, true)).toBe(1);
    expect(view.getUint16(22, true)).toBe(1);
    expect(view.getUint32(24, true)).toBe(8000);
    expect(view.getUint32(28, true)).toBe(16000);
    expect(view.getUint16(34, true)).toBe(16);
    expect(view.getInt16(46, true)).toBe(16383);
    expect(view.getInt16(48, true)).toBe(-16384);
  });
});

describe("FastAPI Contract 1.1", () => {
  it("uses the loopback default", () => {
    expect(API_BASE_URL).toBe("http://127.0.0.1:8000");
  });
  it("posts the default model/wetness and reads both artifacts and real metadata", async () => {
    const wav = new Blob(["PCM"], { type: "audio/wav" });
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(Response.json({ contract_version: "1.1", audio_url: "/outputs/clean.wav", metrics_url: "/outputs/metrics.json", metadata: { latency: { worst_case_added_ms_excluding_compute: 26.3 }, throughput_x: 12.5 } }))
      .mockResolvedValueOnce(new Response("PCM"))
      .mockResolvedValueOnce(Response.json({ snr: 17.4 }));
    vi.stubGlobal("fetch", fetchMock);
    const result = await enhanceAudio(wav);
    const firstCall = fetchMock.mock.calls[0];
    expect(firstCall?.[0]).toBe("http://127.0.0.1:8000/api/audio/enhance?model=deepfilter_runb&wet=1");
    const request = firstCall?.[1] as RequestInit;
    expect(request.method).toBe("POST");
    expect(request.headers).toBeUndefined();
    const uploaded = (request.body as FormData).get("file");
    expect(uploaded).toBeInstanceOf(File);
    if (!(uploaded instanceof File)) throw new Error("Missing WAV upload");
    expect(uploaded.name).toBe("input_8khz.wav");
    expect(new TextDecoder().decode(await readBlob(uploaded))).toBe("PCM");
    expect(String(fetchMock.mock.calls[1]?.[0])).toBe("http://127.0.0.1:8000/outputs/clean.wav");
    expect(String(fetchMock.mock.calls[2]?.[0])).toBe("http://127.0.0.1:8000/outputs/metrics.json");
    expect(result.latencyMs).toBe(26.3);
    expect(result.throughputX).toBe(12.5);
    expect(result.metrics).toEqual({ snr: 17.4 });
    expect(await result.blob.text()).toBe("PCM");
  });
  it("supports the rnnoise model and wetness selection", async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response("failed", { status: 503 }));
    vi.stubGlobal("fetch", fetchMock);
    await expect(enhanceAudio(new Blob(), { model: "rnnoise", wet: 0.35 })).rejects.toThrow("503");
    expect(fetchMock.mock.calls[0]?.[0]).toBe("http://127.0.0.1:8000/api/audio/enhance?model=rnnoise&wet=0.35");
  });
  it.each([-0.1, 1.1])("rejects invalid wetness %s", async (wet) => {
    await expect(enhanceAudio(new Blob(), { wet })).rejects.toThrow("Wetness");
  });
  it("propagates caller cancellation through artifact retrieval", async () => {
    const controller = new AbortController();
    vi.stubGlobal("fetch", vi.fn(async (_url: unknown, options: RequestInit) => {
      if (options.method === "POST") return Response.json({ audio_url: "/audio.wav", metrics_url: "/metrics.json", metadata: {} });
      return new Promise((_resolve, reject) => {
        options.signal?.addEventListener("abort", () => reject(new DOMException("Cancelled", "AbortError")));
      });
    }));
    const result = enhanceAudio(new Blob(), { signal: controller.signal });
    await vi.waitFor(() => expect(fetch).toHaveBeenCalledTimes(3));
    controller.abort();
    await expect(result).rejects.toMatchObject({ name: "AbortError" });
  });
  it("reports unreachable health without throwing", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Unreachable")));
    expect(await checkBackendHealth(new AbortController().signal)).toBe(false);
    expect(fetch).toHaveBeenCalledWith("http://127.0.0.1:8000/api/health", expect.anything());
  });
});
describe("Fine-tuned DeepFilterNet profile", () => {
  it("is a selectable model whose evaluated wetness is 1.0", () => {
    expect(isAudioModel("deepfilter_runb")).toBe(true);
    expect(isAudioModel("deepfilter")).toBe(false);
    expect(defaultWetFor("deepfilter_runb")).toBe(1);
    expect(defaultWetFor("rnnoise_legacy")).toBe(0.8);
  });
  it("posts the streaming profile with wet=1", async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(Response.json({ contract_version: "1.1", audio_url: "/r", metrics_url: "/m", metadata: {} }))
      .mockResolvedValueOnce(new Response("PCM"))
      .mockResolvedValueOnce(Response.json({}));
    vi.stubGlobal("fetch", fetchMock);
    await enhanceAudio(new Blob(["PCM"], { type: "audio/wav" }), { model: "deepfilter_runb", wet: 1 });
    expect(fetchMock.mock.calls[0]?.[0]).toBe("http://127.0.0.1:8000/api/audio/enhance?model=deepfilter_runb&wet=1");
  });
});

describe("Model inventory", () => {
  it("keeps only dashboard models the backend marks ready", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(Response.json({ models: [
      { name: "rnnoise", ready: true }, { name: "rnnoise_legacy", ready: false },
      { name: "deepfilter_runb", ready: true }, { name: "dsp", ready: true },
    ] })));
    expect(await fetchReadyModels(new AbortController().signal)).toEqual(["rnnoise", "deepfilter_runb"]);
  });
  it("returns null when the backend can't be reached", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("offline")));
    expect(await fetchReadyModels(new AbortController().signal)).toBeNull();
  });
});

describe("Timeouts and backend errors", () => {
  it("scales the default timeout with clip length", () => {
    expect(defaultTimeoutFor("deepfilter_runb", 100)).toBe(230000);
    expect(defaultTimeoutFor("rnnoise", 0)).toBe(8000);
  });
  it("surfaces the backend's detail as a BackendError", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(Response.json({ detail: "Empty WAV or declared duration/size exceeds limit" }, { status: 422 })));
    await expect(enhanceAudio(new Blob(["PCM"]))).rejects.toMatchObject({ name: "BackendError", status: 422, message: "Empty WAV or declared duration/size exceeds limit" });
  });
});
