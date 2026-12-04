"""Frozen development-only WER through actual 10 ms PCM streaming sessions.

No official-evaluation mode, implicit downloads, transcript export or training.
"""
from dataclasses import asdict
import hashlib,json
from pathlib import Path
from time import perf_counter
import numpy as np
from audio_pipeline import AudioPipeline,PipelineConfig,AudioError
from audio_pipeline.ingestion import read_wav,float_to_pcm,pcm_to_float
from .wer import word_errors


def file_sha(path):
    with Path(path).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()


def reject_official_path(path):
    if any(part.lower().startswith(('official','qi_test','qi_final')) or part.lower()=='qi' for part in Path(path).parts):
        raise AudioError('Official/QI paths are prohibited in development')


def development_manifest(path):
    path=Path(path).resolve()
    reject_official_path(path)
    if path.suffix.lower()!='.json':raise AudioError('Development input must be a JSON manifest, never an audio file')
    if path.stat().st_size>2_000_000:raise AudioError('Development manifest exceeds bounded size')
    spec=json.loads(path.read_text(encoding='utf-8'))
    if (spec.get('purpose')!='development' or spec.get('official_quantum_audio') is not False or
        spec.get('approved_for_optimization') is not True or spec.get('transcripts_verified') is not True or
        spec.get('dataset') not in ('sim_v1/dev','public_digits_diagnostic')):
        raise AudioError('Only declared approved development data with verified real transcripts is permitted')
    root=Path(spec['audio_root']).resolve()
    reject_official_path(root)
    records=spec.get('records')
    if not isinstance(records,list) or not 1<=len(records)<=500:raise AudioError('Provide 1..500 frozen development pairs')
    cfg=PipelineConfig(**spec['pipeline'])
    if cfg.model!='deepfilter_ft_v1_streaming' or cfg.max_chunk_samples!=80 or cfg.fail_safe or not cfg.strict:
        raise AudioError('Use the explicit neural stream, 10 ms chunks, strict input and no fallback')
    seen=set();validated=[]
    for record in records:
        if record['id'] in seen or record.get('language') not in ('sw','en','mixed') or not isinstance(record.get('reference'),str) or not record['reference'].strip():
            raise AudioError('Unique IDs, known language and actual reference text required')
        seen.add(record['id']);entry=dict(record)
        for condition in ('clean','noisy'):
            file=(root/record[condition+'_audio']).resolve()
            if not file.is_relative_to(root) or any(part.lower().startswith(('official','qi_test','qi_final')) for part in file.relative_to(root).parts):
                raise AudioError('Development audio path escapes its root or names official data')
            if file_sha(file)!=record[condition+'_sha256']:raise AudioError('Frozen development audio hash mismatch')
            entry[condition+'_path']=file
        validated.append(entry)
    return spec,cfg,validated


class FrozenLocalASR:
    def __init__(self,spec):
        folder=Path(spec['directory']).resolve()
        required={'model.bin','config.json','tokenizer.json','vocabulary.txt'}
        if set(spec['artifacts'])!=required:raise AudioError('Freeze all four local ASR artifact hashes')
        if any(file_sha(folder/name)!=digest for name,digest in spec['artifacts'].items()):raise AudioError('ASR artifact identity changed')
        from faster_whisper import WhisperModel
        self.model=WhisperModel(str(folder),device='cpu',compute_type='int8',cpu_threads=1,num_workers=1,local_files_only=True)
    def transcribe(self,samples,language):
        from scipy.signal import resample_poly
        x=resample_poly(samples,2,1).astype(np.float32)
        segments,_=self.model.transcribe(x,language=language if language!='mixed' else None,beam_size=5,
            vad_filter=False,condition_on_previous_text=False)
        return ' '.join(segment.text.strip() for segment in segments).strip()


def stream_audio(samples,cfg,identity):
    pcm=float_to_pcm(samples);chunks=[];start=perf_counter()
    with AudioPipeline(cfg).create_session() as session:
        initialized=perf_counter()-start;metadata=session.engine.get_metadata()
        if any(metadata['source'][key]!=identity[key] for key in ('checkpoint_sha256','config_sha256')):
            raise AudioError('Streaming model differs from frozen development identity')
        began=perf_counter()
        for at in range(0,len(pcm),160):chunks.append(session.process(pcm[at:at+160]))
        chunks.append(session.flush());elapsed=perf_counter()-began
        if session.fallback:raise AudioError('Neural streaming failed')
    output=pcm_to_float(b''.join(chunks))
    if len(output)!=len(samples) or not np.isfinite(output).all():raise AudioError('Stream violated duration/finite contract')
    return output,elapsed,initialized


def evaluate_development(path,*,asr=None,streamer=stream_audio):
    spec,cfg,records=development_manifest(path)
    asr=asr or FrozenLocalASR(spec['asr'])
    totals={};durations=service=initialization=0.;clipping=0
    for item in records:
        audios={condition:read_wav(item[condition+'_path'],cfg).samples for condition in ('clean','noisy')}
        if len(audios['clean'])!=len(audios['noisy']):raise AudioError('Clean/noisy pair must be sample-aligned and equal length')
        for condition,x in audios.items():
            enhanced,seconds,load_seconds=streamer(x,cfg,spec['model_identity'])
            raw=word_errors(item['reference'],asr.transcribe(x,item['language']))
            wet=word_errors(item['reference'],asr.transcribe(enhanced,item['language']))
            for language in (item['language'],'combined'):
                group=totals.setdefault(language,{}).setdefault(condition,{'raw_errors':0,'enhanced_errors':0,'reference_words':0,'pairs':0})
                group['raw_errors']+=raw['errors'];group['enhanced_errors']+=wet['errors'];group['reference_words']+=raw['reference_words'];group['pairs']+=1
            clipping+=int(np.count_nonzero((enhanced<=-1)|(enhanced>=32767/32768)))
            if condition=='noisy':durations+=len(x)/8000;service+=seconds;initialization+=load_seconds
    for language,conditions in totals.items():
        for condition,group in conditions.items():
            group['raw_wer_pct']=100*group['raw_errors']/group['reference_words']
            group['enhanced_wer_pct']=100*group['enhanced_errors']/group['reference_words']
            group['relative_improvement_pct']=100*(group['raw_errors']-group['enhanced_errors'])/group['raw_errors'] if group['raw_errors'] else None
        clean=conditions['clean'];conditions['clean_safety_delta_pp']=clean['enhanced_wer_pct']-clean['raw_wer_pct']
        conditions['clean_safety_at_most_1pp']=conditions['clean_safety_delta_pp']<=1
    public_cfg={key:value for key,value in asdict(cfg).items() if key!='model_path'}
    return {'scope':'Development-only streaming-path WER; not representative or official acceptance','dataset':spec['dataset'],
        'manifest_sha256':file_sha(path),'pipeline':public_cfg,'model_identity':spec['model_identity'],
        'asr_settings':{'device':'cpu','compute_type':'int8','cpu_threads':1,'workers':1,'beam_size':5,'vad_filter':False,
            'condition_on_previous_text':False,'temperature':'pinned faster-whisper default fallback','language':'sw/en fixed, mixed auto; identical for every paired condition'},
        'asr_artifact_hashes':spec.get('asr',{}).get('artifacts',{}),'asr_implementation':type(asr).__name__,'metrics':totals,
        'missing_languages':sorted({'sw','en','mixed'}-set(totals)),
        'noisy_full_stream_throughput_x_excluding_load_and_ASR':durations/service if service else None,
        'noisy_initialization_seconds':initialization,'clipped_output_samples_all_conditions':clipping,
        'business_detail_and_listening_acceptance':'pending annotations and independent review','production_asr_confirmed':False,
        'official_audio_accessed':False,'model_accepted':False,'privacy':'Aggregate counts only; references, hypotheses, clip IDs and local paths are not exported'}
