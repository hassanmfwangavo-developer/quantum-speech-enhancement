"""Actual CPU checkpoint tests: no neural mocks or independent chunk enhancement."""
from dataclasses import replace
import numpy as np
import pytest
import torch
from audio_pipeline import AudioPipeline,PipelineConfig
from audio_pipeline.ingestion import float_to_pcm,read_wav
from audio_pipeline.exceptions import SessionClosed
from audio_pipeline.denoisers.deepfilter_stream import DeepFilterStreamingDenoiser
from scripts.verify_stateful_native import verify,ROOT

torch.set_num_threads(1)


@pytest.mark.neural
@pytest.mark.parametrize('lookahead',[2,0])
def test_incremental_matches_unmodified_batch_and_eos(lookahead):
    assert verify(lookahead)['passed']


def run(pcm,partitions,session=None):
    session=session or AudioPipeline(PipelineConfig(model='deepfilter_ft_v1_streaming',fail_safe=False,max_chunk_samples=8000)).create_session()
    output=[];at=0
    for size in partitions:
        chunk=pcm[at:at+2*size];at+=len(chunk)
        output.append(session.process(chunk))
        if at==len(pcm):break
    assert at==len(pcm)
    output.append(session.flush())
    assert session.flush()==b'' and len(b''.join(output))==len(pcm)
    with pytest.raises(SessionClosed):session.process(b'\0\0')
    return b''.join(output),session


@pytest.mark.neural
def test_partition_invariance_reset_and_interleaved_session_isolation():
    pcm=float_to_pcm(read_wav(ROOT/'samples/development_noisy.wav').samples[:4123])
    a,first=run(pcm,[80]*60)
    sizes=[];left=len(pcm)//2;rng=np.random.default_rng(881)
    while left:
        n=min(left,int(rng.integers(1,200)));sizes.append(n);left-=n
    b,_=run(pcm,sizes)
    assert a==b
    assert first.reset().engine.state_summary()['frames']==0
    again,_=run(pcm,[80]*60,first);assert again==a
    cfg=PipelineConfig(model='deepfilter_ft_v1_streaming',fail_safe=False,max_chunk_samples=80)
    x=AudioPipeline(cfg).create_session();silence=AudioPipeline(cfg).create_session();pieces=[];quiet=[]
    try:
        for i in range(0,len(pcm),160):
            chunk=pcm[i:i+160];pieces.append(x.process(chunk));quiet.append(silence.process(bytes(len(chunk))))
        pieces.append(x.flush());quiet.append(silence.flush())
        assert b''.join(pieces)==a and not np.frombuffer(b''.join(quiet),'<i2').any()
    finally:x.close();silence.close()


@pytest.mark.neural
def test_bounded_state_and_no_replay():
    engine=DeepFilterStreamingDenoiser(backend='eager');rng=np.random.default_rng(71)
    sizes=[];calls=[]
    hook=engine.model.enc.register_forward_pre_hook(lambda module,args:calls.append(args[0].shape[2]))
    try:
        for i in range(600):
            engine.process_frame(rng.normal(0,.01,480).astype(np.float32))
            if i in (99,599):
                state=engine.state_summary();sizes.append((state['spectral_history_frames'],state['recurrent_and_conv_states']))
        assert sizes[0]==sizes[1] and calls==[1]*598
        assert len(engine.history)==engine.order+engine.lookahead-engine.df_lookahead
        assert sum(s.hidden.numel() for _,s in engine.states if hasattr(s,'hidden'))==1280
    finally:hook.remove();engine.close()


@pytest.mark.neural
@pytest.mark.parametrize('count',[1,79,80,81,319,320,321])
def test_short_partial_stream_flush_exact_length(count):
    pcm=float_to_pcm(np.sin(np.arange(count)*.3).astype(np.float32)*.03)
    output,session=run(pcm,[80]*6)
    assert not session.fallback and len(output)==count*2


@pytest.mark.neural
def test_future_manifest_uses_same_api_without_changing_original_weights(tmp_path):
    import json,shutil
    from evaluation.supplier_model import sha,CHECKPOINT_SHA256,CONFIG_SHA256
    # Use existing config-only LA0 copy as an interface test, never a trained
    # low-latency acceptance claim. Isolated bundle is removed even on failure.
    folder=ROOT/'models/experiments/test_future_stream_bundle'
    assert not folder.exists()
    try:
        shutil.copytree(ROOT/'models/experiments/ft_v1_la0',folder)
        (folder/'streaming-model.json').write_text(json.dumps({'version':'untrained-LA0-interface-test',
            'checkpoint':'checkpoints/model_126.ckpt.best','checkpoint_sha256':CHECKPOINT_SHA256,
            'config_sha256':sha(folder/'config.ini')}),encoding='utf-8')
        cfg=PipelineConfig(model='deepfilter_ft_v1_streaming',model_path=str(folder),fail_safe=False)
        out=AudioPipeline(cfg).process_array(np.zeros(321,np.float32))
        assert out.metadata['model']['lookahead_frames']==0 and out.metadata['model']['streaming']
        assert not out.metadata['model']['accepted'] and len(out.audio)==321
        assert sha(ROOT/'models/ft_v1/config.ini')==CONFIG_SHA256
    finally:
        if folder.exists():shutil.rmtree(folder)
