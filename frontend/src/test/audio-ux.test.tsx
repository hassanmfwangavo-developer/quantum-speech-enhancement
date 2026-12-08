import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { acceptsAudioFile } from "@/lib/audio-upload";
import { BackendError } from "@/lib/audio-api";

const audio = vi.hoisted(() => ({ duration: 5, length: 80000, sampleRate: 16000 }));
const api = vi.hoisted(() => ({ enhance: vi.fn(), transcribe: vi.fn(), models: vi.fn(), health: vi.fn(async () => false), convert: vi.fn(async () => new Blob(["converted"])) }));
vi.mock("@/lib/audio-api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/audio-api")>(),
  enhanceAudio: api.enhance,
  transcribeAudio: api.transcribe,
  fetchReadyModels: api.models,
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
  api.transcribe.mockReset();
  api.models.mockReset().mockResolvedValue(null);
  api.health.mockReset().mockResolvedValue(false);
  vi.stubGlobal("URL", Object.assign(URL, { createObjectURL: vi.fn(() => "blob:clean-audio"), revokeObjectURL: vi.fn() }));
});
afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

async function renderIndex() {
  await act(async () => { render(<Index />); });
}

describe("Recording format support", () => {
  it.each(["WAV", "MP3", "M4A", "OGG", "AMR", "MPEG", "FLAC"])("accepts .%s call recordings", (extension) => {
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
    expect(screen.getByRole("slider", { name: "Wetness" })).toHaveValue("1");
    fireEvent.click(screen.getByRole("button", { name: "Market Noise" }));
    fireEvent.click(screen.getByRole("button", { name: "Clean Audio Now" }));
    await waitFor(() => expect(screen.getByText("FASTAPI CPU • 26.3MS")).toBeInTheDocument());
    expect(api.convert).toHaveBeenCalledWith(audio);
    expect(api.enhance).toHaveBeenCalledWith(expect.any(Blob), { model: "deepfilter_runb", wet: 1, signal: expect.any(AbortSignal), durationSeconds: 5 });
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

describe("Transcripts are real or absent", () => {
  const returned = () => Object.assign(new Blob(["returned WAV"]), { arrayBuffer: async () => new ArrayBuffer(1) });
  async function uploadAndClean() {
    api.enhance.mockResolvedValue({ blob: returned(), latencyMs: 22.5, throughputX: 3.8400207912361237 });
    await renderIndex();
    const file = Object.assign(new File(["x"], "call.amr", { type: "audio/amr" }), { arrayBuffer: async () => new ArrayBuffer(8) });
    await act(async () => { fireEvent.change(document.querySelector("input[type=file]")!, { target: { files: [file] } }); });
    await waitFor(() => expect(screen.getByRole("button", { name: "Clean Audio Now" })).toBeEnabled());
    await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Clean Audio Now" })); });
    await waitFor(() => expect(screen.getByText(/FASTAPI CPU • 22.5MS/)).toBeInTheDocument());
  }
  const t = (text: string, language = "sw") => ({ text, language, language_probability: 0.91, model: "medium", seconds: 2.04 });

  it("never shows placeholder words before transcription", async () => {
    await uploadAndClean();
    expect(document.body.textContent).not.toMatch(/nitakupigia|inaudible|call you back/i);
    expect(screen.getAllByText(/Not transcribed yet/)).toHaveLength(2);
    expect(api.transcribe).not.toHaveBeenCalled();
    expect(screen.getByText(/3\.8× real-time/)).toBeInTheDocument();
  });

  it("sends the original and the enhanced audio through the same ASR and language", async () => {
    await uploadAndClean();
    api.transcribe.mockResolvedValueOnce(t("habari ya asubuhi kelele")).mockResolvedValueOnce(t("habari ya asubuhi"));
    fireEvent.change(screen.getByLabelText("Transcript language"), { target: { value: "sw" } });
    await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Transcribe before & after" })); });
    await waitFor(() => expect(screen.getByTestId("transcript-after")).toHaveTextContent("“habari ya asubuhi”"));
    expect(screen.getByTestId("transcript-before")).toHaveTextContent("“habari ya asubuhi kelele”");
    expect(api.transcribe).toHaveBeenCalledTimes(2);
    expect(api.transcribe.mock.calls[0]?.[1]).toBe("sw");
    expect(api.transcribe.mock.calls[1]?.[1]).toBe("sw");
    expect(api.transcribe.mock.calls[1]?.[0]).toBe(api.enhance.mock.results[0] && (await api.enhance.mock.results[0].value).blob);
    expect(screen.getAllByText(/Whisper medium • language sw \(91%\)/)).toHaveLength(2);
  });

  it("shows the ASR error instead of text when transcription fails", async () => {
    await uploadAndClean();
    api.transcribe.mockRejectedValue(new Error("ASR model 'medium' is not available offline"));
    await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Transcribe before & after" })); });
    await waitFor(() => expect(screen.getAllByText(/Transcription unavailable: ASR model 'medium'/)).toHaveLength(2));
  });

  it("synthetic presets and browser demo mode get an honest note, not words", async () => {
    await renderIndex();
    fireEvent.click(screen.getByRole("button", { name: "Market Noise" }));
    expect(screen.queryByRole("button", { name: "Transcribe before & after" })).toBeNull();
    await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Clean Audio Now" })); });
    await waitFor(() => expect(screen.getAllByText(/Synthetic sample: no spoken words/)).toHaveLength(2));
    expect(api.transcribe).not.toHaveBeenCalled();
  });
});

describe("Model menu lists only ready models", () => {
  async function options() {
    fireEvent.click(screen.getByRole("combobox", { name: "Model" }));
    const names = screen.getAllByRole("option").map((o) => o.textContent);
    fireEvent.keyDown(document.activeElement ?? document.body, { key: "Escape" });
    return names;
  }
  it("hides RNNoise Legacy when the backend does not report it ready", async () => {
    api.health.mockResolvedValue(true);
    api.models.mockResolvedValue(["rnnoise", "deepfilter_runb"]);
    await renderIndex();
    await waitFor(() => expect(api.models).toHaveBeenCalled());
    expect(await options()).toEqual(["DeepFilterNet ft (20 ms)", "RNNoise"]);
  });
  it("shows RNNoise Legacy when it is ready", async () => {
    api.health.mockResolvedValue(true);
    api.models.mockResolvedValue(["rnnoise_legacy", "rnnoise", "deepfilter_runb"]);
    await renderIndex();
    await waitFor(async () => expect(await options()).toContain("RNNoise Legacy"));
  });
  it("switches away from the default if DeepFilterNet is not ready", async () => {
    api.health.mockResolvedValue(true);
    api.models.mockResolvedValue(["rnnoise"]);
    await renderIndex();
    await waitFor(() => expect(screen.getByRole("combobox", { name: "Model" })).toHaveTextContent("RNNoise"));
    expect(screen.getByRole("slider", { name: "Wetness" })).toHaveValue("0.8");
    expect(await options()).toEqual(["RNNoise"]);
  });
  it("without a backend, RNNoise Legacy is not offered", async () => {
    await renderIndex();
    expect(await options()).toEqual(["DeepFilterNet ft (20 ms)", "RNNoise"]);
  });
});

describe("Backend rejections are reported, not hidden as demo mode", () => {
  it("explains a clip that is longer than the backend accepts", async () => {
    api.enhance.mockRejectedValue(new BackendError(422, "Empty WAV or declared duration/size exceeds limit"));
    api.health.mockResolvedValue(true);
    await renderIndex();
    fireEvent.click(screen.getByRole("button", { name: "Market Noise" }));
    await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Clean Audio Now" })); });
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent("This recording is 5 s long, more than the backend accepts"));
    expect(screen.getByText("FASTAPI CPU • READY")).toBeInTheDocument();
    expect(screen.queryByText("BROWSER DSP • DEMO MODE")).toBeNull();
    expect(screen.queryByRole("button", { name: "Download Clean .WAV" })).toBeNull();
  });
  it("shows the backend's own reason for other refusals", async () => {
    api.enhance.mockRejectedValue(new BackendError(503, "DeepFilterNet bundle is not ready"));
    await renderIndex();
    fireEvent.click(screen.getByRole("button", { name: "Street Wind" }));
    await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Clean Audio Now" })); });
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent("The backend couldn't clean this recording: DeepFilterNet bundle is not ready"));
  });
  it("passes the clip length so long calls get a longer timeout", async () => {
    await renderIndex();
    fireEvent.click(screen.getByRole("button", { name: "Market Noise" }));
    await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Clean Audio Now" })); });
    expect(api.enhance).toHaveBeenCalledWith(expect.any(Blob), expect.objectContaining({ durationSeconds: 5 }));
  });
});
