import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { acceptsAudioFile } from "@/lib/audio-upload";

const audio = vi.hoisted(() => ({ duration: 5, length: 80000, sampleRate: 16000 }));
const api = vi.hoisted(() => ({ enhance: vi.fn(), health: vi.fn(async () => false), convert: vi.fn(async () => new Blob(["converted"])) }));
vi.mock("@/lib/audio-api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/audio-api")>(),
  enhanceAudio: api.enhance,
  checkBackendHealth: api.health,
}));
vi.mock("@/lib/audio-upload", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/audio-upload")>(),
  toBackendWav: api.convert,
}));
vi.mock("@/components/WaveformPlayer", () => ({
  getAudioCtx: () => ({ decodeAudioData: async () => audio }),
  WaveformPlayer: () => null,
}));
vi.mock("@/lib/audio-dsp", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/audio-dsp")>(),
  synthPreset: vi.fn(() => audio),
  demoDenoise: vi.fn(async () => audio),
  encodeWav: () => new Blob(["wav"], { type: "audio/wav" }),
}));
import { Index } from "@/routes/index";
import { synthPreset } from "@/lib/audio-dsp";

beforeEach(() => {
  api.enhance.mockReset().mockRejectedValue(new TypeError("Offline"));
  vi.stubGlobal("URL", Object.assign(URL, { createObjectURL: vi.fn(() => "blob:clean-audio"), revokeObjectURL: vi.fn() }));
});
afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

async function renderIndex() {
  await act(async () => { render(<Index />); });
}

describe("Recording format support", () => {
  it.each(["WAV", "MP3", "M4A", "OGG"])("accepts .%s call recordings", (extension) => {
    expect(acceptsAudioFile({ name: `call.${extension}`, type: "" })).toBe(true);
  });
  it("rejects non-audio documents", () => {
    expect(acceptsAudioFile({ name: "call.pdf", type: "application/pdf" })).toBe(false);
  });
});

describe("Recording selection", () => {
  it("disables cleaning until audio is selected", async () => {
    await renderIndex();
    expect(screen.getByRole("button", { name: "Clean Audio Now" })).toBeDisabled();
  });
  it.each(["Market Noise", "Roadside Traffic", "Street Wind"])("selects %s immediately and enables cleaning", async (label) => {
    await renderIndex();
    const sample = screen.getByRole("button", { name: label });
    fireEvent.click(sample);
    expect(sample).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByRole("button", { name: "Clean Audio Now" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "Remove recording" })).toBeEnabled();
  });
  it("removing a sample disables cleaning and clears the selection", async () => {
    await renderIndex();
    fireEvent.click(screen.getByRole("button", { name: "Market Noise" }));
    fireEvent.click(screen.getByRole("button", { name: "Remove recording" }));
    expect(screen.getByRole("button", { name: "Clean Audio Now" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Market Noise" })).toHaveAttribute("aria-pressed", "false");
  });
  it("prepares an independent five-second demo without enabling main cleaning", async () => {
    await renderIndex();
    await waitFor(() => expect(synthPreset).toHaveBeenCalledWith(expect.anything(), "market", 5));
    fireEvent.click(screen.getByRole("button", { name: "AI Cleaned" }));
    expect(screen.getByRole("button", { name: "AI Cleaned" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByRole("button", { name: "Clean Audio Now" })).toBeDisabled();
  });
});
describe("Result state swap", () => {
  it("replaces the demo preview with results after cleaning and restores it on reset", async () => {
    await renderIndex();
    fireEvent.click(screen.getByRole("button", { name: "Market Noise" }));
    expect(screen.getByLabelText("Instant 5s Demo Preview")).toBeInTheDocument();
    await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Clean Audio Now" })); });
    expect(screen.queryByLabelText("Instant 5s Demo Preview")).toBeNull();
    expect(screen.getByLabelText("Before and after audio comparison")).toBeInTheDocument();
    await waitFor(() => expect(screen.getByRole("button", { name: "Reset / Clear" })).toBeEnabled());
    await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Reset / Clear" })); });
    expect(screen.getByLabelText("Instant 5s Demo Preview")).toBeInTheDocument();
    expect(screen.queryByLabelText("Before and after audio comparison")).toBeNull();
  });
});

describe("FastAPI screen workflow", () => {
  it("converts presets, passes the defaults, and uses returned audio for download with URL cleanup", async () => {
    const blob = Object.assign(new Blob(["returned WAV"]), { arrayBuffer: async () => new ArrayBuffer(1) });
    api.enhance.mockResolvedValue({ blob, latencyMs: 26.3, throughputX: 12.5 });
    await renderIndex();
    expect(screen.getByRole("slider", { name: "Wetness" })).toHaveValue("0.8");
    fireEvent.click(screen.getByRole("button", { name: "Market Noise" }));
    fireEvent.click(screen.getByRole("button", { name: "Clean Audio Now" }));
    await waitFor(() => expect(screen.getByText("FASTAPI CPU • 26.3MS")).toBeInTheDocument());
    expect(api.convert).toHaveBeenCalledWith(audio);
    expect(api.enhance).toHaveBeenCalledWith(expect.any(Blob), { model: "rnnoise_legacy", wet: 0.8, signal: expect.any(AbortSignal) });
    expect(URL.createObjectURL).toHaveBeenCalledWith(blob);
    expect(screen.getByRole("button", { name: "Download Clean .WAV" })).toHaveAttribute("href", "blob:clean-audio");
    await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Reset / Clear" })); });
    expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:clean-audio");
  });
  it("falls back to playable browser audio when FastAPI fails", async () => {
    await renderIndex();
    fireEvent.click(screen.getByRole("button", { name: "Street Wind" }));
    fireEvent.click(screen.getByRole("button", { name: "Clean Audio Now" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Download Clean .WAV" })).toHaveAttribute("href", "blob:clean-audio"));
    expect(screen.getByText("BROWSER DSP • DEMO MODE")).toBeInTheDocument();
  });
  it("aborts an active run on clear without restoring stale results", async () => {
    let resolve: ((value: unknown) => void) | undefined;
    api.enhance.mockImplementation(() => new Promise((done) => { resolve = done; }));
    await renderIndex();
    fireEvent.click(screen.getByRole("button", { name: "Market Noise" }));
    fireEvent.click(screen.getByRole("button", { name: "Clean Audio Now" }));
    await waitFor(() => expect(api.enhance).toHaveBeenCalled());
    const options = api.enhance.mock.calls[0]?.[1] as { signal: AbortSignal };
    fireEvent.click(screen.getByRole("button", { name: "Cancel / Clear" }));
    expect(options.signal.aborted).toBe(true);
    await act(async () => { resolve?.({ blob: new Blob(), latencyMs: 26.3, throughputX: null }); });
    expect(screen.getByLabelText("Instant 5s Demo Preview")).toBeInTheDocument();
    expect(screen.queryByLabelText("Before and after audio comparison")).toBeNull();
  });
});
