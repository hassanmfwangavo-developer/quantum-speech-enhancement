import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','RAYON_NUM_THREADS'):
    os.environ[key]='1'
import argparse,json,sys
from pathlib import Path
from audio_pipeline import AudioPipeline,PipelineConfig,clean_audio,AudioError,ModelUnavailable
from audio_pipeline.ingestion import read_wav,write_wav
from audio_pipeline.denoisers import model_inventory
from audio_pipeline.noise_simulation import noise,mix_at_snr,telephone_bandlimit,codec_roundtrip,packet_loss
from evaluation.audio_metrics import audio_stats,reference_metrics
from evaluation.benchmark import benchmark
from evaluation.wer import paired_wer


def main(argv=None):
    parser=argparse.ArgumentParser(description='Offline CPU telephone audio tools')
    commands=parser.add_subparsers(dest='command',required=True)
    for name in ('inspect','validate','enhance','batch','simulate','benchmark','evaluate'):
        cmd=commands.add_parser(name); cmd.add_argument('--input',required=True)
        if name in ('enhance','batch','simulate'): cmd.add_argument('--output',required=True)
        if name in ('enhance','batch','benchmark'): cmd.add_argument('--model',default='auto' if name!='benchmark' else 'rnnoise')
        if name in ('enhance','batch'): cmd.add_argument('--wet',type=float,default=.8,help='Neural mix, 0..1; lower retains more original noise and speech')
        if name in ('inspect','validate','enhance','batch'): cmd.add_argument('--convert',action='store_true')
        if name=='simulate':
            cmd.add_argument('--noise',choices=['white','pink','wind','traffic','crowd'],default='traffic')
            cmd.add_argument('--snr',type=float,default=5);cmd.add_argument('--seed',type=int,default=42)
            cmd.add_argument('--codec',choices=['alaw','ulaw']);cmd.add_argument('--loss',type=float,default=0)
            cmd.add_argument('--gain-db',type=float,default=0);cmd.add_argument('--bandlimit',action='store_true')
        if name=='benchmark': cmd.add_argument('--report',default='reports/benchmark');cmd.add_argument('--repeats',type=int,default=2)
        if name=='evaluate': cmd.add_argument('--reference',required=True)
    commands.add_parser('models')
    wer=commands.add_parser('wer');wer.add_argument('--pairs',required=True,help='JSON list: reference, raw_hypothesis, enhanced_hypothesis')
    args=parser.parse_args(argv)
    try:
        if args.command=='models': output={'models':model_inventory()}
        elif args.command=='wer': output=paired_wer(json.loads(Path(args.pairs).read_text(encoding='utf-8')))
        elif args.command in ('enhance','batch'):
            cfg=PipelineConfig(model=args.model,strict=not args.convert,wet=args.wet)
            if args.command=='enhance': output=AudioPipeline(cfg).process_file(args.input,args.output).metadata
            else:
                files=sorted(Path(args.input).glob('*.wav'))
                if not files or len(files)>100: raise AudioError('Batch requires 1..100 WAV files')
                output=[AudioPipeline(cfg).process_file(p,Path(args.output)/p.name).metadata for p in files]
        else:
            cfg=PipelineConfig(strict=not getattr(args,'convert',False)); audio=read_wav(args.input,cfg); x=audio.samples
            if args.command in ('inspect','validate'): output={'metadata':audio.metadata,'warnings':audio.warnings,'stats':audio_stats(x,audio.sample_rate)}
            elif args.command=='benchmark': output=benchmark(x,args.model,args.repeats,args.report)
            elif args.command=='evaluate':
                ref=read_wav(args.reference).samples
                output={'stats':audio_stats(x),'reference_metrics':reference_metrics(ref,x)}
            elif args.command=='simulate':
                import numpy as np
                x=x*10**(args.gain_db/20)
                if args.bandlimit: x=telephone_bandlimit(x)
                ref,y,info=mix_at_snr(x,noise(args.noise,len(x),seed=args.seed),args.snr)
                if args.codec: y=codec_roundtrip(y,args.codec)
                if args.loss: y=packet_loss(y,args.loss,seed=args.seed)
                dest=Path(args.output); reference=dest.with_name(dest.stem+'_reference.wav')
                write_wav(dest,y);write_wav(reference,ref)
                output={**info,'noise_kind':args.noise,'synthetic_noise':True,'seed':args.seed,'codec':args.codec,'packet_loss':args.loss,'reference':str(reference)}
                dest.with_suffix('.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
        print(json.dumps(output,indent=2,allow_nan=False)); return 0
    except (AudioError,ModelUnavailable,ValueError,OSError) as exc:
        print(json.dumps({'error':str(exc)}),file=sys.stderr); return 2


if __name__=='__main__': raise SystemExit(main())
