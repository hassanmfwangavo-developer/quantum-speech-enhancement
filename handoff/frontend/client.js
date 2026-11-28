// Example only; integrate into Hassani's UI. Backend response keys are contract 1.1.
const base = 'http://127.0.0.1:8000';
export async function enhance(file, model = 'rnnoise', wet = 0.8, signal) {
  const form = new FormData();
  form.append('file', file);
  const response = await fetch(`${base}/api/audio/enhance?model=${encodeURIComponent(model)}&wet=${wet}`, {
    method: 'POST', body: form, signal
  }); // Do not set Content-Type: the browser supplies the multipart boundary.
  const body = await response.json();
  if (!response.ok) throw new Error(`${response.status}: ${JSON.stringify(body.detail)}`);
  const [audio, metrics] = await Promise.all([
    fetch(new URL(body.audio_url, base), { signal }),
    fetch(new URL(body.metrics_url, base), { signal })
  ]);
  if (!audio.ok || !metrics.ok) throw new Error('Result expired, evicted, or unavailable; request enhancement again.');
  return { audioBlob: await audio.blob(), metrics: await metrics.json(), metadata: body.metadata };
}
// const controller = new AbortController();
// const result = await enhance(fileInput.files[0], 'rnnoise', 0.8, controller.signal);
// const previewUrl = URL.createObjectURL(result.audioBlob); // Revoke when replaced/unmounted.
// controller.abort(); // Best-effort request cancellation; native calls stop at their next cooperative check.
