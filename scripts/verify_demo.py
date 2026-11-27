"""Rebuild small public development demo and inspect actual local engines."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','RAYON_NUM_THREADS'):os.environ[key]='1'
import sys,json,hashlib,platform,importlib.metadata,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.signal import correlate,correlation_lags
from audio_pipeline import *
from audio_pipeline.ingestion import *
from audio_pipeline.noise_simulation import *
from audio_pipeline.denoisers.rnnoise import RNNoiseDenoiser
from evaluation.audio_metrics import *
from evaluation.benchmark import benchmark


def main():
    root=Path(__file__).resolve().parents[1];os.chdir(root)
    sources=[f'{i}_jackson_10.wav' for i in range(3)]
    clean=np.concatenate([part for name in sources for part in (np.zeros(1600,np.float32),read_wav(root/'samples'/name).samples)])
    clean=np.concatenate((clean,np.zeros(2400,np.float32)))
    reference,noisy,simulation=mix_at_snr(clean,noise('traffic',len(clean),seed=42),5)
    write_wav('samples/development_clean.wav',reference);write_wav('samples/development_noisy.wav',noisy)
    baseline=reference_metrics(reference,noisy); results={}
    for model in ('rnnoise','deepfilter'):
        start=time.perf_counter();result=clean_audio('samples/development_noisy.wav',f'samples/development_{model}.wav',model=model,fail_safe=False)
        metrics=reference_metrics(read_wav('samples/development_clean.wav').samples,result.audio)
        results[model]={'processing':result.metadata,'quality':metrics,'snr_improvement_db':metrics['snr_db']-baseline['snr_db'],
                        'interpretation':'development signal comparison only; no WER or multilingual preservation claim'}
        print(model,result.metadata['processing_seconds'],flush=True)
    report=benchmark(noisy,'rnnoise',2,'reports/rnnoise_benchmark')
    # Verify bundled RNNoise waveform alignment using an amplitude-varying
    # synthetic excitation, independently of pipeline compensation.
    rng=np.random.default_rng(19)
    excitation=(rng.normal(0,.15,48000)*np.repeat(rng.uniform(.2,1,100),480)).astype(np.float32)
    engine=RNNoiseDenoiser();output=np.concatenate([engine.process_frame(f) for f in excitation.reshape(-1,480)]);engine.close()
    lags=correlation_lags(len(output),len(excitation));corr=correlate(output,excitation,method='fft')
    lag=int(lags[np.argmax(abs(corr))]);print('RNNoise native correlation lag',lag,flush=True)
    results['native_delay_check']={'signal':'synthetic amplitude-varying random excitation, not speech','measured_peak_correlation_lag_samples':lag,
                                   'sample_rate':48000,'declared_delay_samples':960,'method':'absolute cross-correlation peak; signal-dependent diagnostic, not full latency distribution'}
    # Explicitly measure optional file-only engine throughput on one allowed core.
    import psutil
    proc=psutil.Process();original=proc.cpu_affinity();proc.cpu_affinity([min(original)])
    try:
        d=AudioPipeline(PipelineConfig(model='deepfilter',fail_safe=False)).process_array(noisy)
        results['deepfilter_file_benchmark']={'processing_seconds':d.metadata['processing_seconds'],'throughput_x':d.metadata['throughput_x'],
                                            'affinity_verified':proc.cpu_affinity()==[min(original)],'latency':'streaming unavailable; includes launch, model load, resampling and file I/O'}
    finally:proc.cpu_affinity(original)
    Path('reports/audio_quality.json').write_text(json.dumps({'baseline':baseline,'models':results,'official_evaluation':'Pending; no Quantum recordings or ASR supplied'},indent=2),encoding='utf-8')
    Path('samples/comparison.json').write_text(json.dumps({'original':comparison_data(noisy),'enhanced':comparison_data(read_wav('samples/development_rnnoise.wav').samples)},indent=2),encoding='utf-8')
    records=[]
    for name in sources:
        p=root/'samples'/name
        records.append({'path':name,'source':'https://raw.githubusercontent.com/Jakobovski/free-spoken-digit-dataset/v1.0.10/recordings/'+name,
                        'license':'CC-BY-SA-4.0','attribution':'Free Spoken Digit Dataset; Jackson; Jakobovski and contributors',
                        'language':'English','sample_rate':8000,'transcript':{'0':'zero','1':'one','2':'two'}[name[0]],
                        'transcript_provenance':'digit label from filename, not independently reviewed verbatim annotation',
                        'classification':'public','split':'development (upstream train-split clip)','bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
    manifest={'files':records,'source_file_count':3,'development_only':True,'simulation':{'seed':42,'kind':'synthetic traffic-like shaped noise',**simulation},
              'derivatives':{'development_clean.wav':'three source clips concatenated with silence and common headroom scaling',
                             'development_noisy.wav':'5 dB synthetic noise mixture','development_rnnoise.wav':'RNNoise enhanced derivative','development_deepfilter.wav':'DeepFilterNet enhanced derivative'},
              'derivative_license':'CC-BY-SA-4.0','not_representative_of':'Swahili, code-switching, conversations or Quantum private data'}
    Path('samples/manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    from api.main import app
    Path('reports/openapi.json').write_text(json.dumps(app.openapi(),indent=2),encoding='utf-8')
    dependencies=[]
    for dist in importlib.metadata.distributions():
        dependencies.append({'name':dist.metadata['Name'],'version':dist.version,'license':dist.metadata.get('License-Expression') or dist.metadata.get('License','See package notices')})
    Path('reports/dependencies.json').write_text(json.dumps(dependencies,indent=2),encoding='utf-8')
    Path('requirements-verified.txt').write_text('\n'.join(f"{d['name']}=={d['version']}" for d in sorted(dependencies,key=lambda v:v['name'].casefold()) if d['name'].casefold() not in ('pip','setuptools','pyrnnoise','quantum-speech-enhancement'))+'\n',encoding='utf-8')
    print(json.dumps({'rnnoise_throughput_x':report['throughput_x'],'latency_bound_ms':report['added_latency_bound_with_p95_compute_ms'],'delay_check':lag}),flush=True)


if __name__=='__main__':main()
