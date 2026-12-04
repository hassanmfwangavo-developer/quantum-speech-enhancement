"""Reproducible WER-aware checkpoint eligibility, separate from final acceptance."""
import math


def eligible(metrics, raw_clean_wer, raw_details):
    required=('wer_pct','clean_wer_pct','keyword_acc_pct')
    if any(metrics.get(k) is None or not math.isfinite(metrics[k]) for k in required):
        return False,'Missing actual recognition validation'
    if metrics['clean_wer_pct']-raw_clean_wer>1:
        return False,'Clean WER safety exceeded1percentage point'
    if metrics['keyword_acc_pct']<raw_details:
        return False,'Key-detail regression'
    return True,'Eligible for development checkpoint selection, not full acceptance'


def frozen_feature_loss(encoder, enhanced_waveform, clean_waveform):
    """Optional differentiable encoder feature distance; not discrete faster-whisper WER.

    The caller must supply an approved frozen multilingual PyTorch encoder accepting
    differentiable waveform tensors. No encoder/model is downloaded by this function.
    Its coefficient is not enabled in the supplier spectral training by default.
    """
    import torch
    encoder.eval()
    for parameter in encoder.parameters():parameter.requires_grad_(False)
    predicted=encoder(enhanced_waveform)
    with torch.no_grad():target=encoder(clean_waveform)
    if not isinstance(predicted,torch.Tensor) or not predicted.requires_grad:
        raise ValueError('A differentiable PyTorch tensor encoder is required; detached ASR/WER cannot be used')
    return torch.nn.functional.mse_loss(predicted,target)
