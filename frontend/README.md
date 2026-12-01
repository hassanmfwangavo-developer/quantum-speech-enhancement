# Hushwave Audio Studio

Build a sleek, ultra-clean, light-mode AI Audio Denoising web application called "Quantum Voice" based strictly on the attached screen.png layout, DESIGN.md tokens, and code.html structure.
1. Visual & Aesthetic Direction:
Follow the exact clean, bright, conversion-focused light-mode layout from the attached design files (no sidebars, no cluttered technical tables).
Enhance the page background with a very subtle, low-opacity dot grid pattern (#CBD5E1 at 35% opacity, 24px spacing) with a smooth radial mask fade toward the center so the white action cards pop cleanly without visual distraction.
Use vibrant royal blue (#2563EB) for primary CTAs and clean audio waveforms, coral (#F43F5E) for original noisy audio, and emerald green (#10B981) for the "Offline CPU Ready • < 40ms" status badge.
2. Core Interactive Features & Functionality:
File Upload & Presets: Allow users to drag-and-drop or browse for .WAV audio files, OR click one of the 3 preset Tanzanian call scenario pills (Market Noise, Traffic, Street Wind) which load ready-to-test sample audio states.
Real Audio Playback & Waveforms: Use the Web Audio API (or WaveSurfer.js) so clicking Play on either the "Original Noisy Audio" card or "Cleaned AI Audio" card actually plays real audio with an animated progress scrubber on the waveform.
Backend API Integration Ready (FastAPI / Python):
Create a clean service layer (src/services/audioApi.ts) with a configurable API_BASE_URL (defaulting to http://localhost:8000).
When the user clicks "Clean Audio Now", send the uploaded .WAV file as FormData (POST /denoise or /process) to the Python backend, measure the real round-trip latency in milliseconds (ms), and display the returned cleaned .WAV audio + updated latency badge.
Smart Fallback / Demo Mode: If the local Python backend is unreachable (e.g., when previewing online), automatically fall back to a simulated client-side Web Audio filter pass so the demo never crashes and always produces playable "Before" and "After" audio with realistic Swahili/English Speech-to-Text comparison transcripts and a working "Download Clean .WAV" button.

This project was built with [Lovable](https://lovable.dev).

## Build with Lovable

Continue developing this project in the [Lovable editor](https://lovable.dev/projects/f8ade0bd-cd9e-4f79-9b0e-9c6d69d75b30).

- **Ship faster**: describe what you want to build and Lovable handles the code.
- **Stay in sync**: every change made in Lovable is committed straight to this repository.
- **Full ownership**: this code is yours. Push to `main` on GitHub and your changes sync back into Lovable, ready for your next prompt.

## Development

Prefer working locally? You need Node.js and npm — [install with nvm](https://github.com/nvm-sh/nvm#installing-and-updating).

```sh
git clone <this-repository-url>
cd <repository-name>
npm i
npm run dev
```
