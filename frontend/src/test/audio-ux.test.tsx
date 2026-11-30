import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { acceptsAudioFile } from "@/lib/audio-upload";

const audio = vi.hoisted(() => ({ duration: 5, length: 80000, sampleRate: 16000 }));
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

afterEach(cleanup);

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
    fireEvent.click(screen.getByRole("button", { name: "Reset / Clear" }));
    expect(screen.getByLabelText("Instant 5s Demo Preview")).toBeInTheDocument();
    expect(screen.queryByLabelText("Before and after audio comparison")).toBeNull();
  });
});
