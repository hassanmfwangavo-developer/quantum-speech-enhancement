import { describe, expect, it, vi } from "vitest";
import { AUDIO_ACCEPT, acceptsAudioFile, decodeAnyAudio } from "@/lib/audio-upload";
import { decodeTelephony } from "@/lib/telephony-decode";

describe("Any audio format is accepted", () => {
  it.each(["wav", "MP3", "mpeg", "m4a", "aac", "ogg", "opus", "flac", "webm", "amr", "3gp", "wma", "aiff", "caf", "au", "ulaw", "alaw", "gsm", "mp4"])(
    "accepts .%s by extension", (ext) => expect(acceptsAudioFile({ name: `call.${ext}`, type: "" })).toBe(true));
  it.each(["audio/amr", "audio/3gpp", "audio/x-ms-wma", "audio/basic", "video/mp4", "audio/flac"])(
    "accepts MIME %s even without a known extension", (type) => expect(acceptsAudioFile({ name: "recording", type })).toBe(true));
  it.each([["notes.pdf", "application/pdf"], ["list.csv", "text/csv"], ["photo.jpg", "image/jpeg"], ["call", ""]])(
    "rejects %s", (name, type) => expect(acceptsAudioFile({ name, type })).toBe(false));
  it("lets the file picker show every audio and video file", () => {
    expect(AUDIO_ACCEPT.startsWith("audio/*,video/*,")).toBe(true);
    expect(AUDIO_ACCEPT).toContain(".amr");
  });
});

/** Minimal RIFF/WAVE file: fmt chunk + data chunk. */
function wav(tag: number, bits: number, data: number[], rate = 8000, channels = 1): ArrayBuffer {
  const b = new ArrayBuffer(44 + data.length), v = new DataView(b), s = (o: number, t: string) => [...t].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  s(0, "RIFF"); v.setUint32(4, 36 + data.length, true); s(8, "WAVE"); s(12, "fmt "); v.setUint32(16, 16, true);
  v.setUint16(20, tag, true); v.setUint16(22, channels, true); v.setUint32(24, rate, true);
  v.setUint32(28, rate * channels * bits / 8, true); v.setUint16(32, channels * bits / 8, true); v.setUint16(34, bits, true);
  s(36, "data"); v.setUint32(40, data.length, true); data.forEach((x, i) => v.setUint8(44 + i, x));
  return b;
}

describe("Telephony decoders (G.711 reference values)", () => {
  it("decodes µ-law WAV", () => {
    const out = decodeTelephony(wav(7, 8, [0xff, 0x80, 0x00, 0x7f]), "call.wav")!;
    expect(out.format).toBe("WAV ulaw 8-bit");
    expect(Array.from(out.channels[0], (x) => Math.round(x * 32768) + 0)).toEqual([0, 32124, -32124, 0]);
  });
  it("decodes A-law WAV", () => {
    const out = decodeTelephony(wav(6, 8, [0xd5, 0x55, 0xaa, 0x2a]), "call.wav")!;
    expect(Array.from(out.channels[0], (x) => Math.round(x * 32768) + 0)).toEqual([8, -8, 32256, -32256]);
  });
  it("decodes 24-bit stereo PCM WAV, little-endian", () => {
    const out = decodeTelephony(wav(1, 24, [0x00, 0x00, 0x40, 0x00, 0x00, 0xc0], 48000, 2), "x.wav")!;
    expect(out.sampleRate).toBe(48000);
    expect(out.channels.map((c) => c[0])).toEqual([0.5, -0.5]);
  });
  it("decodes Sun .au µ-law (big-endian header)", () => {
    const b = new ArrayBuffer(26), v = new DataView(b);
    v.setUint32(0, 0x2e736e64); v.setUint32(4, 24); v.setUint32(8, 2); v.setUint32(12, 1); v.setUint32(16, 8000); v.setUint32(20, 1);
    v.setUint8(24, 0x80); v.setUint8(25, 0x00);
    expect(Array.from(decodeTelephony(b, "call.au")!.channels[0], (x) => Math.round(x * 32768) + 0)).toEqual([32124, -32124]);
  });
  it("decodes headerless G.711 from the file name only", () => {
    const raw = new Uint8Array([0x80, 0x00]).buffer;
    expect(decodeTelephony(raw, "call.ulaw")!.sampleRate).toBe(8000);
    expect(decodeTelephony(raw, "call.alaw")!.format).toBe("raw alaw 8 kHz");
    expect(decodeTelephony(raw, "call.bin")).toBeNull();
  });
  it("leaves compressed or truncated files to the other decoders", () => {
    expect(decodeTelephony(new TextEncoder().encode("#!AMR\n....").buffer, "call.amr")).toBeNull();
    expect(decodeTelephony(wav(7, 8, [1, 2]).slice(0, 30), "cut.wav")).toBeNull();
  });
});

describe("Decode order: browser, then telephony decoder, then backend", () => {
  // jsdom File has no arrayBuffer() (all browsers do), so provide it
  const file = (bytes: ArrayBuffer, name: string) => Object.assign(new File([bytes], name), { arrayBuffer: async () => bytes });
  const fakeBuffer = (channels: number, length: number, sampleRate: number) =>
    ({ numberOfChannels: channels, length, sampleRate, copyToChannel: vi.fn() }) as unknown as AudioBuffer;

  it("uses the browser when it can decode", async () => {
    const ctx = { decodeAudioData: vi.fn(async () => fakeBuffer(1, 10, 8000)) } as unknown as BaseAudioContext;
    const backend = vi.fn();
    expect((await decodeAnyAudio(file(new ArrayBuffer(8), "a.mp3"), ctx, backend)).source).toBe("browser");
    expect(backend).not.toHaveBeenCalled();
  });
  it("falls back to the telephony decoder for µ-law WAV", async () => {
    const ctx = { decodeAudioData: vi.fn(async () => { throw new Error("EncodingError"); }), createBuffer: vi.fn(fakeBuffer) } as unknown as BaseAudioContext;
    const result = await decodeAnyAudio(file(wav(7, 8, [0x80, 0x00]), "call.wav"), ctx);
    expect(result.source).toBe("telephony");
    expect(ctx.createBuffer).toHaveBeenCalledWith(1, 2, 8000);
  });
  it("sends AMR to the backend and decodes the WAV it returns", async () => {
    const decode = vi.fn().mockRejectedValueOnce(new Error("EncodingError")).mockResolvedValueOnce(fakeBuffer(1, 8000, 8000));
    const ctx = { decodeAudioData: decode } as unknown as BaseAudioContext;
    const wavBytes = wav(1, 16, [0, 0]);
    const backend = vi.fn(async () => Object.assign(new Blob([wavBytes]), { arrayBuffer: async () => wavBytes }));
    const result = await decodeAnyAudio(file(new TextEncoder().encode("#!AMR\n").buffer, "call.amr"), ctx, backend);
    expect(result.source).toBe("backend");
    expect(backend).toHaveBeenCalledOnce();
  });
  it("explains the failure when the backend is unavailable", async () => {
    const ctx = { decodeAudioData: vi.fn(async () => { throw new Error("EncodingError"); }) } as unknown as BaseAudioContext;
    await expect(decodeAnyAudio(file(new ArrayBuffer(4), "call.amr"), ctx)).rejects.toThrow(/backend is not reachable/);
  });
});
