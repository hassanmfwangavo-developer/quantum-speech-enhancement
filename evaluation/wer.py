"""Local transcript scoring and optional CPU ASR; never downloads a model."""
from pathlib import Path
import re
from audio_pipeline.exceptions import AudioError,ModelUnavailable


def normalize(text):
    # Unicode letters/digits retained; punctuation removed, whitespace collapsed.
    # No digit spelling conversion, translation, stemming, or language substitution.
    return re.sub(r'[^\w\s]', ' ', text.casefold(), flags=re.UNICODE).split()


def word_errors(reference,hypothesis):
    r,h=normalize(reference),normalize(hypothesis)
    if not r: raise AudioError("WER requires nonempty reference words")
    row=[(j,0,0,j) for j in range(len(h)+1)]
    for i,a in enumerate(r,1):
        new=[(i,0,i,0)]
        for j,b in enumerate(h,1):
            if a==b: new.append(row[j-1]); continue
            candidates=[(row[j-1][0]+1,row[j-1][1]+1,row[j-1][2],row[j-1][3]),
                        (row[j][0]+1,row[j][1],row[j][2]+1,row[j][3]),
                        (new[j-1][0]+1,new[j-1][1],new[j-1][2],new[j-1][3]+1)]
            new.append(min(candidates,key=lambda v:v[0]))
        row=new
    errors,s,d,i=row[-1]
    return {"errors":errors,"substitutions":s,"deletions":d,"insertions":i,"reference_words":len(r),"wer":errors/len(r)}


def paired_wer(records):
    before=after=words=0
    for record in records:
        raw=word_errors(record['reference'],record['raw_hypothesis'])
        enhanced=word_errors(record['reference'],record['enhanced_hypothesis'])
        before+=raw['errors']; after+=enhanced['errors']; words+=raw['reference_words']
    if not words: raise AudioError("No reference words to score")
    return {"reference_words":words,"baseline_wer":before/words,"enhanced_wer":after/words,
            "relative_wer_reduction_percent":100*(before-after)/before if before else None,
            "normalization":"Unicode casefold; punctuation to spaces; no number/language rewriting"}


class LocalWhisper:
    def __init__(self,model_dir,language=None):
        if not Path(model_dir).is_dir(): raise ModelUnavailable("ASR requires an existing local CTranslate2 model directory")
        try: from faster_whisper import WhisperModel
        except ImportError as exc: raise ModelUnavailable("Install optional faster-whisper in your own environment") from exc
        self.model=WhisperModel(str(model_dir),device='cpu',compute_type='int8',cpu_threads=1,num_workers=1,local_files_only=True)
        self.language=language
    def transcribe(self,path):
        segments,_=self.model.transcribe(str(path),language=self.language,beam_size=5,vad_filter=False,temperature=0)
        return ' '.join(s.text for s in segments)
