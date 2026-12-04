"""Optional coordinated training extension; never launched by optimization scripts.

Reuses Claverfred's spectral loss, optimizer, schedule, early stopping and resume.
Adds actual uncapped WER-based checkpoint selection and an expanded validation log.
"""
import argparse
import json
import os
from pathlib import Path
import sys


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--coordinator-approved-training',action='store_true',required=True)
    parser.add_argument('--recognition-manifest',required=True,help='Consented/public development manifest with transcripts and keywords')
    parser.add_argument('--asr-directory',required=True)
    parser.add_argument('--eval-attenuation-db',type=float,default=10)
    args,remaining=parser.parse_known_args(argv)
    os.environ['TORCH_FORCE_WEIGHTS_ONLY_LOAD']='1'
    os.environ['HF_HUB_OFFLINE']='1'
    from evaluation.supplier_model import supplier_source
    supplier_source()
    from training.finetune import train as T
    from training.eval import evaluate as E,metrics as M
    from training.eval.asr import WhisperASR
    from evaluation.optimization_acceptance import recognition_metrics
    from evaluation.wer_selection import eligible
    manifest=Path(args.recognition_manifest)
    metadata=manifest.with_suffix('.provenance.json')
    provenance=json.loads(metadata.read_text(encoding='utf-8'))
    if provenance.get('role')!='development' or provenance.get('approved_for_optimization') is not True:
        raise ValueError('Approved development provenance is required; official evaluation is prohibited')
    items=E.items_from_manifest(manifest)
    if not items or any(not x.transcript or not x.clean or not x.keywords for x in items):
        raise ValueError('Each validation item needs clean/noisy paths, real transcript and key-detail labels')
    for item in items:
        for path in (item.noisy,item.clean):
            if any('official' in part.lower() or part.lower() in ('qi','qi_eval','locked') for part in Path(path).resolve().parts):
                raise ValueError('Locked official evaluation paths cannot be used for checkpoint selection')
    if not (Path(args.asr_directory)/'model.bin').is_file():
        raise ValueError('Provide an approved existing local ASR directory; no implicit model download')
    asr=WhisperASR(args.asr_directory,device='cpu',compute_type='int8',beam_size=5)
    raw=[];raw_clean=[]
    for item in items:
        for path,target in ((item.noisy,raw),(item.clean,raw_clean)):
            hypothesis=asr.transcribe(E.load_wav_8k(path),item.lang)
            we,rw=M.word_errors(item.transcript,hypothesis);ce,rc=M.char_errors(item.transcript,hypothesis)
            target.append(dict(word_err=we,ref_words=rw,char_err=ce,ref_chars=rc,kw_hit=M.keyword_hits(item.keywords,hypothesis),kw_total=len(item.keywords),lang=item.lang or 'mixed'))
    raw_metrics=recognition_metrics(raw);clean_metrics=recognition_metrics(raw_clean)
    original_validate=T.validate;original_eligible=T.eligible
    def validate(model,st,loss_fn,dev_loader,dev_pairs,n_metric,device):
        result=original_validate(model,st,loss_fn,dev_loader,dev_pairs,n_metric,device)
        rows=[];clean_rows=[]
        for item in items:
            for path,target in ((item.noisy,rows),(item.clean,clean_rows)):
                x=E.load_wav_8k(path);y=T.W.enhance_8k(model,st,x,args.eval_attenuation_db)
                hypothesis=asr.transcribe(y,item.lang)
                we,rw=M.word_errors(item.transcript,hypothesis);ce,rc=M.char_errors(item.transcript,hypothesis)
                target.append(dict(word_err=we,ref_words=rw,char_err=ce,ref_chars=rc,kw_hit=M.keyword_hits(item.keywords,hypothesis),kw_total=len(item.keywords),lang=item.lang or 'mixed'))
        metrics=recognition_metrics(rows);safe=recognition_metrics(clean_rows)
        result.update(val_wer_pct=metrics['wer_pct'],val_cer_pct=metrics['cer_pct'],val_keyword_acc_pct=metrics['keyword_acc_pct'],val_clean_wer_pct=safe['wer_pct'])
        result['per_language']={lang:recognition_metrics([r for r in rows if r['lang']==lang]) for lang in sorted({r['lang'] for r in rows})}
        # Separate expanded log preserves original training CSV and resume semantics.
        out=Path(remaining[remaining.index('--out')+1]);out.mkdir(parents=True,exist_ok=True)
        with (out/'wer_validation.jsonl').open('a',encoding='utf-8') as file:
            file.write(json.dumps({'metrics':result,'raw':raw_metrics,'raw_clean':clean_metrics['wer_pct'],'provenance':provenance},allow_nan=True)+'\n')
        return result
    def safety(values,ref_clean_pesq,max_lag_ms,safety_tol):
        ok,reason=original_eligible(values,ref_clean_pesq,max_lag_ms,safety_tol)
        if not ok:return ok,reason
        return eligible({'wer_pct':values['val_wer_pct'],'clean_wer_pct':values['val_clean_wer_pct'],'keyword_acc_pct':values['val_keyword_acc_pct']},clean_metrics['wer_pct'],raw_metrics['keyword_acc_pct'])
    T.validate=validate;T.eligible=safety;T.SELECT['wer']=('val_wer_pct','min')
    if '--select' not in remaining:remaining+=['--select','wer']
    if '--base' not in remaining:remaining+=['--base','models/ft_v1']
    if '--out' not in remaining:raise ValueError('A separate ignored experimental --out directory is mandatory')
    out=Path(remaining[remaining.index('--out')+1]).resolve()
    original=Path('models/ft_v1').resolve()
    if out==original or original.is_relative_to(out) or out.is_relative_to(original):raise ValueError('Never train into, inside or above the original supplier model directory')
    if not out.is_relative_to(Path('models/experiments').resolve()):raise ValueError('Training output must be inside ignored models/experiments')
    T.main(remaining)


if __name__=='__main__':main()
