"""Run the public incremental PCM interface on an approved local WAV."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','RAYON_NUM_THREADS'):os.environ[key]='1'
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from audio_pipeline import AudioPipeline,PipelineConfig
from audio_pipeline.ingestion import read_wav,float_to_pcm,pcm_to_float,write_wav


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--model-path');args=parser.parse_args()
    if Path(args.input).resolve()==Path(args.output).resolve():parser.error('Output must not replace the input recording')
    x=read_wav(args.input).samples;pcm=float_to_pcm(x);chunks=[];first=None
    cfg=PipelineConfig(model='deepfilter_ft_v1_streaming',model_path=args.model_path,max_chunk_samples=80,fail_safe=False)
    with AudioPipeline(cfg).create_session() as session:
        for i in range(0,len(pcm),160):
            result=session.process(pcm[i:i+160]);chunks.append(result)
            if result and first is None:first=i//160+1
        state=session.engine.state_summary();chunks.append(session.flush());metadata=session.get_metadata()
    output=b''.join(chunks);assert len(output)==len(pcm) and not metadata['fallback']
    write_wav(args.output,pcm_to_float(output))
    print(json.dumps({'metadata':metadata,'live_state_before_flush':state,'first_nonempty_caller_chunk':first,
        'input_samples':len(x),'output_samples':len(output)//2,'chunk_ms':10,
        'timing_note':'Fast file-fed loop; first output chunk is not a paced latency measurement. Use benchmark_supplier_stream.py for causal timing.'},indent=2))


if __name__=='__main__':main()
