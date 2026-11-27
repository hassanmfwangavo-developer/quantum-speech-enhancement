# Model delivery contract for Claverfred

Training and fine-tuning are outside this repository's implementation scope. Supply your trained/exported artifact locally, its license and provenance, SHA256, model/version identifier, and an independent validation summary. Never train or tune on Quantum's locked evaluation clips.

For the ONNX waveform adapter, deliver `model.onnx` and a manifest based on `models/custom.example.json`. Required fields: `name`, `version`, relative `model_path`, `sample_rate` (8000/16000/48000), `frame_size`, `input_name`, `input_shape`, `output_name`, `output_shape`, `delay_samples`. Each waveform tensor is float32, normalized [-1,1], batch 1, exactly one frame's samples. Shapes are explicit static dimensions. Output must contain exactly as many waveform samples as input.

`states` is a list of `{input_name, output_name, shape}`. States initialize to zero, use float32, and must retain the same shape. State tensors must represent all temporal context; Python global state or cross-caller caches are forbidden. Frame size and declared model delay must align to integer telephone samples. Supply reset and EOS/drain test vectors; the pipeline drains declared delay by feeding zeros.

Model delay must account for windowing, internal overlap and lookahead. Provide sample-aligned input/output examples proving the delay. Specify any normalization, feature extraction, padding and postprocessing; the existing waveform adapter does not invent these. DeepFilterNet's spectral/recurrent submodels need a dedicated verified adapter and cannot be called waveform models by changing a filename.

Use `AudioPipeline(PipelineConfig(model='onnx', model_path='models/custom.json', fail_safe=False))`. Install optional `onnxruntime` CPU only in a separate tested environment. The adapter fixes both runtime thread counts to one; GPU providers are not enabled. No ONNX export or neural ONNX inference is currently claimed.

Implement another engine by subclassing `Denoiser`: `sample_rate`, `frame_size`, `delay_samples`, `process_frame`, `reset`, `close`, `get_metadata`; each instance owns all state. Register it in the factory and include impulse/correlation delay, chunk-partition invariance, session isolation, EOS duration, finite output, licensing, CPU throughput and speech comparison tests. Add no network activity inside inference.

Before replacing RNNoise, evaluate on a separate development/validation set with Swahili, English and mixed speech, soft speech, names and numbers. Freeze configuration before Wilson runs the untouched official evaluation. Model selection remains provisional until speech preservation and WER are measured.
