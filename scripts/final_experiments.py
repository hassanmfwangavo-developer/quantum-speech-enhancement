"""Bounded FIR and quiet-speech investigations; never edits production defaults."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[key] = "1"
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import psutil
from scipy.signal import firwin, minimum_phase, freqz, group_delay, correlate, correlation_lags
from audio_pipeline import AudioPipeline, PipelineConfig
from audio_pipeline.ingestion import read_wav
from audio_pipeline.resampling import StreamingResampler
from evaluation.audio_metrics import audio_stats, reference_metrics

ROOT = Path(__file__).resolve().parents[1]


def converter(source, target, taps):
    obj = StreamingResampler(source, target)
    obj.taps = (taps * obj.up).astype(np.float32)
    obj.history_samples = (len(obj.taps)-1+obj.up-1)//obj.up
    obj.reset()
    return obj


def run_chunks(source, target, taps, x, chunk):
    obj = converter(source, target, taps)
    return np.concatenate([obj.process(x[i:i+chunk]) for i in range(0,len(x),chunk)])


def main():
    proc = psutil.Process(); affinity = proc.cpu_affinity(); proc.cpu_affinity([min(affinity)])
    try:
        clean = read_wav(ROOT/'samples/development_clean.wav').samples
        noisy = read_wav(ROOT/'samples/development_noisy.wav').samples
        reference = firwin(121, 1/6, window=("kaiser",5.0))
        designs = {"baseline_121": reference, "short_61": firwin(61,1/6,window=("kaiser",5.0)),
                   "short_37": firwin(37,1/6,window=("kaiser",5.0)),
                   "minimum_phase_121": minimum_phase(reference, method="homomorphic", half=False)}
        fir = []
        for name,taps in designs.items():
            f,response = freqz(taps, worN=16384, fs=48000)
            db = 20*np.log10(np.maximum(np.abs(response),1e-12))
            _,gd = group_delay((taps,[1]), w=np.array([300,1000,3000,3400]), fs=48000)
            x = np.pad(clean,(0,160))
            up = run_chunks(8000,48000,taps,x,37)
            out = run_chunks(48000,8000,taps,up,97)
            one = run_chunks(48000,8000,taps,run_chunks(8000,48000,taps,x,len(x)),len(up))
            corr=correlate(out,clean,mode='full',method='fft'); lag=int(correlation_lags(len(out),len(clean))[np.argmax(corr)])
            start=max(0,lag); aligned=out[start:start+len(clean)]
            # Isolated filter-only alignment is diagnostic; never used to relabel actual live pipeline delay.
            tones={}
            for hz in (4600,6000,10000):
                t=np.arange(24000)/48000; tone=.1*np.sin(2*np.pi*hz*t)
                y=run_chunks(48000,8000,taps,tone,97)[500:]
                tones[str(hz)]=float(20*np.log10(np.sqrt(np.mean(y*y))/(.1/np.sqrt(2))))
            fir.append({"design":name,"taps":len(taps),"passband_0_to_3400hz_min_db":float(db[f<=3400].min()),
                        "passband_0_to_3400hz_max_db":float(db[f<=3400].max()),
                        "stopband_4600hz_up_least_attenuation_db":float(-db[f>=4600].max()),
                        "group_delay_each_leg_ms_at_300_1000_3000_3400hz":(1000*gd/48000).tolist(),
                        "alias_probe_output_to_input_db":tones,"chunk_max_difference":float(np.max(np.abs(out-one))),
                        "emitted_samples_with_160_zero_tail":len(out),"expected_samples_with_tail":len(x),
                        "diagnostic_roundtrip_peak_lag_samples":lag,"aligned_roundtrip_metrics":reference_metrics(clean,aligned),
                        "active_speech_rms_change_db":float(20*np.log10(np.sqrt(np.mean(aligned[np.abs(clean)>.01]**2))/np.sqrt(np.mean(clean[np.abs(clean)>.01]**2)))),
                        "adopted":name=='baseline_121'})
        quality=[]
        for engine in ('rnnoise','deepfilter'):
            for wet in (.8,.5):
                cfg=PipelineConfig(model=engine,wet=wet,fail_safe=False)
                for gain in (1.0,.1):
                    x=clean*gain; n=noisy*gain
                    result=AudioPipeline(cfg).process_array(x)
                    denoised=AudioPipeline(cfg).process_array(n)
                    active=np.abs(x)>.01*gain
                    noise=np.zeros(4000,np.float32)
                    # Synthetic traffic component independent from the clean reference, same fixture-derived noise.
                    noise=(noisy-clean)*gain
                    noise_result=AudioPipeline(cfg).process_array(noise)
                    quality.append({'engine':engine,'wet':wet,'input_gain':gain,
                                    'clean_active_rms_change_db':float(20*np.log10(np.sqrt(np.mean(result.audio[active]**2))/np.sqrt(np.mean(x[active]**2)))),
                                    'noisy_metrics':reference_metrics(x,denoised.audio),'clean_metrics':reference_metrics(x,result.audio),
                                    'noise_only_rms_reduction_db':float(20*np.log10(np.sqrt(np.mean(noise**2))/max(np.sqrt(np.mean(noise_result.audio**2)),1e-12))),
                                    'output_stats':audio_stats(denoised.audio),'duration_preserved':len(denoised.audio)==len(x),
                                    'fallback':result.metadata['fallback'] or denoised.metadata['fallback'] or noise_result.metadata['fallback']})
        report={'affinity':proc.cpu_affinity(),'fir':fir,'speech_mix':quality,
                'decision':'Retain baseline FIR and default wet=0.8. Shorter FIRs weaken transition-band rejection. Minimum phase introduces frequency-dependent delay. None removes the native 20ms + frame 10ms strict-boundary blocker. wet=0.5 remains an explicit optional conservative setting; confirm on representative consented speech before selection.',
                'scope':'Three English digit recordings with fixed synthetic noise, and gain=0.1 proxy for quiet speech; no multilingual, listening-panel, WER, official acceptance or general soft-speech claim.'}
        (ROOT/'reports/final/experiments.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
        print(json.dumps({'FIR_candidates':len(fir),'speech_conditions':len(quality),'decision':report['decision']}))
    finally:proc.cpu_affinity(affinity)


if __name__=='__main__':main()
