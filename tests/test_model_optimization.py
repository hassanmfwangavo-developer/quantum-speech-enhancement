import numpy as np
import pytest
from audio_pipeline.adaptive import BlendPolicy, SpeechPreservingBlend, blend_file
from evaluation.optimization_acceptance import assess, recognition_metrics


def test_uncapped_corpus_wer_and_reference_weighting():
    rows=[{'word_err':25,'ref_words':10,'char_err':20,'ref_chars':10},
          {'word_err':0,'ref_words':90,'char_err':0,'ref_chars':90}]
    assert recognition_metrics(rows)['wer_pct']==25
    assert recognition_metrics([rows[0]])['wer_pct']==250
    with pytest.raises(ValueError):recognition_metrics([{'kw_hit':2,'kw_total':1}])


def evidence():
    return dict(wer_pct=59.68,clean_wer_pct=11,keyword_acc_pct=65,causal_max_ms=29.999,
                single_core_throughput_x=5,languages_verified=['sw','en','mixed'],
                **{k:True for k in ('actual_neural_inference_verified','annotated_business_details_verified','genuine_streaming','one_core_verified','offline_verified','cpu_only_verified',
                                   'telephone_format_verified','exact_duration_verified','speech_review_passed',
                                   'model_rights_cleared','representative_heldout_verified')})


def test_acceptance_requires_all_evidence_and_strict_latency():
    raw={'wer_pct':74.6,'clean_wer_pct':10,'keyword_acc_pct':50}
    candidate=evidence()
    assert assess(candidate,raw)['accepted']
    candidate['causal_max_ms']=30
    assert not assess(candidate,raw)['accepted']
    assert assess(candidate,raw)['gates']['causal_max_ms']['status']=='fail'
    candidate=evidence();candidate['clean_wer_pct']=11.001
    assert not assess(candidate,raw)['accepted']
    candidate=evidence();candidate['wer_pct']=79.1
    assert not assess(candidate,raw)['accepted']
    assert assess({},raw)['status']=='pending'


def test_missing_recognition_or_streaming_is_not_acceptance():
    candidate=evidence();candidate['genuine_streaming']=False
    assert not assess(candidate,{'wer_pct':0})['accepted']
    assert assess(candidate,{'wer_pct':0})['gates']['relative_wer_reduction_pct']['status']=='pending'
    candidate=evidence();candidate['actual_neural_inference_verified']=False
    assert not assess(candidate,{'wer_pct':74.6,'clean_wer_pct':10,'keyword_acc_pct':50})['accepted']


def test_adaptive_prefix_invariance_state_reset_and_bounds():
    rng=np.random.default_rng(45);x=rng.normal(0,.01,809).astype(np.float32);y=x*.2
    policy=BlendPolicy(True,True,True,True)
    full,meta=blend_file(x,y,policy);prefix,_=blend_file(x[:400],y[:400],policy)
    assert np.array_equal(prefix,full[:400]) and len(full)==len(x)
    state=SpeechPreservingBlend(policy);other=SpeechPreservingBlend(policy)
    for i in range(0,400,80):state.process(x[i:i+80],y[i:i+80])
    state.reset()
    assert np.array_equal(state.process(x[:80],y[:80]),other.process(x[:80],y[:80]))
    assert np.isfinite(full).all() and np.max(np.abs(full))<=1 and meta['frames']==11


def test_blend_controls_and_invalid_input():
    x=np.linspace(-.5,.5,80,dtype=np.float32);y=x*.1
    output,_=blend_file(x,y,BlendPolicy(wet=0));assert np.array_equal(output,x)
    output,_=blend_file(x,y,BlendPolicy(wet=1));assert np.allclose(output,y,atol=4e-8)
    with pytest.raises(ValueError):SpeechPreservingBlend().process(x,np.full(80,np.nan))
    with pytest.raises(ValueError):blend_file(x,y[:20],BlendPolicy())


def test_checkpoint_selection_never_substitutes_signal_metrics_for_words():
    from evaluation.wer_selection import eligible
    assert not eligible({'wer_pct':None,'clean_wer_pct':10,'keyword_acc_pct':50},10,50)[0]
    assert not eligible({'wer_pct':20,'clean_wer_pct':11.001,'keyword_acc_pct':50},10,50)[0]
    assert not eligible({'wer_pct':20,'clean_wer_pct':10,'keyword_acc_pct':49},10,50)[0]
    assert eligible({'wer_pct':20,'clean_wer_pct':11,'keyword_acc_pct':50},10,50)[0]
