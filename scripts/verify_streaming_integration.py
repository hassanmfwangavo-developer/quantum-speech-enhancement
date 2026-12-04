"""Actual CLI/localhost HTTP plus private cached-file-worker recovery checks."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','RAYON_NUM_THREADS'):os.environ[key]='1'
import hashlib,json,socket,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import httpx,numpy as np,psutil
from audio_pipeline import AudioPipeline,PipelineConfig
from audio_pipeline.ingestion import read_wav
from audio_pipeline.denoisers import supplier_worker


def main():
    process=psutil.Process();process.cpu_affinity([min(process.cpu_affinity())])
    source=ROOT/'samples/development_noisy.wav';x=read_wav(source).samples
    scratch=ROOT/'work/model-optimization';captures=ROOT/'handoff/frontend/stateful_streaming';captures.mkdir(parents=True,exist_ok=True)
    # Cached weights improve file transport; each file still resets DSP/model
    # states. This deliberately remains a separate file-only public profile.
    supplier_worker.shutdown_worker();times=[];pids=[]
    file_pipeline=AudioPipeline(PipelineConfig(model='deepfilter_ft_v1_experimental',fail_safe=False))
    for _ in range(2):
        start=time.perf_counter();out=file_pipeline.process_array(x);times.append(time.perf_counter()-start)
        pids.append(supplier_worker._process.pid)
        assert not out.metadata['fallback']
    assert pids[0]==pids[1]
    supplier_worker._process.kill();supplier_worker._process.wait(timeout=5)
    recovered=file_pipeline.process_array(x);recovered_pid=supplier_worker._process.pid
    assert recovered_pid!=pids[0] and np.array_equal(out.audio,recovered.audio)
    supplier_worker.shutdown_worker()
    cli_out=scratch/'stateful-cli.wav'
    cli=subprocess.run([sys.executable,'cli.py','enhance','--input',str(source),'--output',str(cli_out),
        '--model','deepfilter_ft_v1_streaming'],cwd=ROOT,capture_output=True,text=True,timeout=45)
    assert cli.returncode==0,cli.stderr
    cm=json.loads(cli.stdout);assert not cm['fallback'] and cm['model']['streaming']
    with socket.socket() as probe:probe.bind(('127.0.0.1',0));port=probe.getsockname()[1]
    server=subprocess.Popen([sys.executable,'-m','uvicorn','api.main:app','--host','127.0.0.1','--port',str(port),'--workers','1'],
        cwd=ROOT,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    events=[]
    try:
        with httpx.Client(base_url=f'http://127.0.0.1:{port}',timeout=45) as client:
            for _ in range(200):
                try:
                    response=client.get('/api/health')
                    if response.status_code==200:break
                except httpx.TransportError:pass
                time.sleep(.1)
            else:raise RuntimeError('Local isolated-runtime API did not start')
            def record(name,r):
                assert r.status_code==200,(name,r.status_code,r.text[:400])
                body=r.json();(captures/(name+'.json')).write_text(json.dumps(body,indent=2),encoding='utf-8')
                events.append({'case':name,'status':r.status_code});return body
            record('health',response);inventory=record('models',client.get('/api/models'))
            assert inventory['default']=='rnnoise'
            model=next(m for m in inventory['models'] if m['name']=='deepfilter_ft_v1_streaming')
            assert model['ready'] and model['streaming'] and model['development_only'] and not model['accepted']
            result=record('enhance',client.post('/api/audio/enhance?model=deepfilter_ft_v1_streaming&wet=0.8',
                files={'file':('public.wav',source.read_bytes(),'audio/wav')}))
            assert not result['metadata']['fallback']
            payload=client.get(result['audio_url']);payload.raise_for_status();audio=read_wav(payload.content)
            assert payload.content==cli_out.read_bytes() and len(audio.samples)==len(x)
            record('metrics',client.get(result['metrics_url']))
            benchmark=record('benchmark',client.post('/api/audio/benchmark?model=deepfilter_ft_v1_streaming',
                files={'file':('public.wav',source.read_bytes(),'audio/wav')}))
            assert benchmark['model_metadata']['streaming'] and benchmark['latency_target']=='Not achieved'
            (captures/'openapi.json').write_text(json.dumps(client.get('/openapi.json').json(),indent=2),encoding='utf-8')
    finally:
        server.terminate()
        try:server.wait(timeout=10)
        except subprocess.TimeoutExpired:server.kill();server.wait(timeout=5)
    # Deny networking in this interpreter and run actual incremental inference.
    import urllib.request
    original_connect=socket.socket.connect;original_open=urllib.request.urlopen
    def denied(*args,**kwargs):raise AssertionError('Network attempted during offline streaming')
    try:
        socket.socket.connect=denied;urllib.request.urlopen=denied
        cfg=PipelineConfig(model='deepfilter_ft_v1_streaming',max_chunk_samples=80,fail_safe=False)
        offline=AudioPipeline(cfg).process_array(x)
        assert not offline.metadata['fallback'] and len(offline.audio)==len(x)
    finally:socket.socket.connect=original_connect;urllib.request.urlopen=original_open
    report={'date':'2026-12-04','actual_http':events,'actual_cli_exit_code':cli.returncode,
        'cli_http_byte_identical':True,'output_format':'8 kHz mono PCM16','output_samples':len(x),
        'output_sha256':hashlib.sha256(cli_out.read_bytes()).hexdigest(),'profile':'deepfilter_ft_v1_streaming',
        'default_profile':'rnnoise','python_stream_chunks_ms':10,'actual_offline_incremental_inference':True,
        'offline_scope':'Python connect/urlopen denied, not an OS firewall guarantee',
        'file_worker':{'cold_seconds':times[0],'warm_seconds':times[1],'warm_throughput_x':len(x)/8000/times[1],
            'same_process_reused':True,'restarted_after_forced_exit':True,'recovered_audio_identical':True,
            'streaming':False,'scope':'Private file worker caches weights only; DSP and recurrent states reset per independent file'},
        'network_stream_transport':'Python StreamingSession is the incremental PCM API. REST accepts complete files and uses it internally; no live WebSocket/audio-device transport is implemented.',
        'accepted':False,'weights_changed':False}
    (ROOT/'reports/model_optimization/streaming_interface_verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
