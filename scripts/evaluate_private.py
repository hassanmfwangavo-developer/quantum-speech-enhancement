"""Run only on authorized infrastructure. Writes aggregate metrics, no transcripts."""
import argparse,json,sys,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audio_pipeline import clean_audio
from evaluation.wer import LocalWhisper,paired_wer,word_errors
from evaluation.key_details import detail_accuracy


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True,help='Private JSON list; see TESTING_GUIDE.md')
    p.add_argument('--asr-model-dir',help='Optional already-installed CTranslate2 model')
    p.add_argument('--language',default=None,help='sw, en, or omit for auto language detection')
    p.add_argument('--model',default='rnnoise');p.add_argument('--output',required=True)
    p.add_argument('--confirm-authorized',action='store_true',required=True)
    args=p.parse_args();path=Path(args.manifest).resolve();records=json.loads(path.read_text(encoding='utf-8'))
    asr=LocalWhisper(args.asr_model_dir,args.language) if args.asr_model_dir else None
    pairs=[];clean_before=clean_after=clean_words=0;detail_raw=detail_enh=detail_total=0
    for r in records:
        if asr:
            source=(path.parent/r['audio']).resolve()
            with tempfile.TemporaryDirectory(prefix='quantum-private-') as temp:
                dest=Path(temp)/'enhanced.wav'
                clean_audio(source,dest,model=args.model,fail_safe=False)
                raw_hyp=asr.transcribe(source);enh_hyp=asr.transcribe(dest)
        else: raw_hyp,enh_hyp=r['raw_hypothesis'],r['enhanced_hypothesis']
        pairs.append({'reference':r['reference'],'raw_hypothesis':raw_hyp,'enhanced_hypothesis':enh_hyp})
        if r.get('split')=='clean_safety':
            a=word_errors(r['reference'],raw_hyp);b=word_errors(r['reference'],enh_hyp)
            clean_before+=a['errors'];clean_after+=b['errors'];clean_words+=a['reference_words']
        if r.get('key_details'):
            a=detail_accuracy(r['key_details'],r['raw_details']);b=detail_accuracy(r['key_details'],r['enhanced_details'])
            detail_raw+=a['correct'];detail_enh+=b['correct'];detail_total+=a['total']
    noisy=[pair for pair,r in zip(pairs,records) if r.get('split')!='clean_safety']
    result={'clips':len(records),'noisy_wer':paired_wer(noisy) if noisy else None,
            'clean_wer_degradation_percentage_points':100*(clean_after-clean_before)/clean_words if clean_words else None,
            'key_detail_improvement_percentage_points':100*(detail_enh-detail_raw)/detail_total if detail_total else None,
            'asr':'local Faster-Whisper proxy' if asr else 'startup-supplied paired hypotheses',
            'adoption':'Pending startup decision','privacy':'aggregate only; no transcripts exported'}
    Path(args.output).write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('Aggregate evaluation written to the requested private output path.')


if __name__=='__main__':main()
