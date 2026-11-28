"""Fresh same-fixture file quality comparison, including preserved DeepFilterNet baseline."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','RAYON_NUM_THREADS'):
    os.environ[key] = '1'
import json
import sys
from pathlib import Path
import numpy as np
import psutil
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from audio_pipeline import AudioPipeline, PipelineConfig
from audio_pipeline.ingestion import read_wav
from evaluation.audio_metrics import reference_metrics, audio_stats


def main():
    clean = read_wav(ROOT/'samples/development_clean.wav').samples
    noisy = read_wav(ROOT/'samples/development_noisy.wav').samples
    active = np.abs(clean) > .01
    process = psutil.Process(); old = process.cpu_affinity(); process.cpu_affinity([min(old)])
    report = {'input_samples': len(clean), 'affinity': process.cpu_affinity(), 'settings': {'wet': .8, 'highpass_hz': 40, 'gain_db': 0},
              'input_metrics': reference_metrics(clean, noisy), 'engines': {},
              'scope': 'Public FSDD English digits and synthetic noise, file-aligned output; no live latency or WER claim'}
    try:
        for name in ('rnnoise', 'rnnoise_legacy', 'deepfilter'):
            pipe = AudioPipeline(PipelineConfig(model=name, fail_safe=False))
            rows = []
            for condition, signal in (('clean', clean), ('noisy', noisy), ('noise_only', noisy-clean)):
                for gain in (1., .1):
                    result = pipe.process_array(signal*gain)
                    assert not result.metadata['fallback'] and result.metadata['model']['neural'] and len(result.audio) == len(clean)
                    y = result.audio
                    rows.append({'condition': condition, 'input_gain': gain, 'model': result.metadata['model'],
                                 'metrics': reference_metrics(clean*gain, y) if condition != 'noise_only' else None,
                                 'active_rms_change_db': float(20*np.log10(np.sqrt(np.mean(y[active]**2))/np.sqrt(np.mean((clean*gain)[active]**2)))) if condition != 'noise_only' else None,
                                 'rms_noise_suppression_db': float(20*np.log10(np.sqrt(np.mean((signal*gain)**2))/max(np.sqrt(np.mean(y*y)), 1e-12))) if condition == 'noise_only' else None,
                                 'output_stats': audio_stats(y), 'fallback': False, 'exact_sample_count': True})
            report['engines'][name] = rows
    finally:
        process.cpu_affinity(old)
    (ROOT/'reports/latency_rescue/baseline_quality_comparison.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({'models': list(report['engines']), 'rows': sum(map(len, report['engines'].values())), 'input_metrics': report['input_metrics']}, indent=2))


if __name__ == '__main__':
    main()
