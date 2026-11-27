from .wer import normalize
from audio_pipeline.exceptions import AudioError


def detail_accuracy(reference:dict,prediction:dict):
    if not reference: raise AudioError("Startup-supplied key detail labels are required")
    correct=sum(normalize(str(value))==normalize(str(prediction.get(key,''))) for key,value in reference.items())
    return {"correct":correct,"total":len(reference),"accuracy":correct/len(reference),"matching":"exact normalized field value"}
