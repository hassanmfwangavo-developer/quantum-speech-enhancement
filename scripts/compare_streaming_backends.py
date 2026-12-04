"""Reproduce the same-weight, native-frame CPU implementation comparison."""
import json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch,numpy as np,psutil
from audio_pipeline.denoisers.deepfilter_stream import DeepFilterStreamingDenoiser


def main():
    process=psutil.Process();original=process.cpu_affinity();core=min(original);process.cpu_affinity([core]);torch.set_num_threads(1)
    try:
        x=np.random.default_rng(5).normal(0,.03,(300,480)).astype('float32');outputs=[];rows=[]
        for backend in ('eager','torchscript'):
            start=time.perf_counter();model=DeepFilterStreamingDenoiser(backend=backend);init=time.perf_counter()-start
            for frame in x[:10]:model.process_frame(frame)
            model.reset();start=time.perf_counter();y=np.concatenate([model.process_frame(frame) for frame in x]);elapsed=time.perf_counter()-start
            outputs.append(y);rows.append({'backend':backend,'init_seconds':init,'service_seconds':elapsed,'native_throughput_x':3/elapsed})
            model.close()
        error=float(np.max(abs(outputs[0]-outputs[1])))
        assert np.allclose(outputs[0],outputs[1],atol=1e-6,rtol=1e-4)
        report={'seed':5,'frames':300,'affinity':[core],'torch_threads':1,'comparisons':rows,'max_waveform_error':error,
            'speech_selection':False,'notes':'Same float32 checkpoint; bounded grouped convolution/linear vectorization and explicit-state graph; no quantization, export or training'}
        (ROOT/'reports/model_optimization/cpu_backend_comparison.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps(report,indent=2))
    finally:process.cpu_affinity(original)


if __name__=='__main__':main()
