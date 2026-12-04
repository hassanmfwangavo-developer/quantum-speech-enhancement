"""Actual localhost HTTP, CLI and offline supplied-model integration checks."""
import hashlib,json,os,socket,subprocess,sys,time,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import httpx
from audio_pipeline import AudioPipeline,PipelineConfig
from audio_pipeline.ingestion import read_wav


def main():
    output=ROOT/'reports/model_optimization';captures=ROOT/'handoff/frontend/model_optimization';captures.mkdir(parents=True,exist_ok=True)
    source=ROOT/'samples/development_noisy.wav';payload=source.read_bytes();scratch=ROOT/'work/model-optimization'
    cli=subprocess.run([sys.executable,str(ROOT/'cli.py'),'enhance','--input',str(source),'--output',str(scratch/'integration.wav'),
                        '--model','deepfilter_ft_v1_experimental'],cwd=ROOT,capture_output=True,text=True,timeout=45)
    assert cli.returncode==0,cli.stderr
    cm=json.loads(cli.stdout);assert not cm['fallback'] and cm['model']['streaming'] is False
    with socket.socket() as probe:probe.bind(('127.0.0.1',0));port=probe.getsockname()[1]
    env=os.environ.copy();env.update({'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','HF_HUB_OFFLINE':'1'})
    server=subprocess.Popen([sys.executable,'-m','uvicorn','api.main:app','--host','127.0.0.1','--port',str(port),'--workers','1'],cwd=ROOT,
        stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,env=env,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    events=[]
    def record(name,response,status=200):
        assert response.status_code==status,(name,response.status_code,response.text[:300]);body=response.json()
        (captures/(name+'.json')).write_text(json.dumps(body,indent=2),encoding='utf-8');events.append({'case':name,'status':status});return body
    try:
        with httpx.Client(base_url=f'http://127.0.0.1:{port}',timeout=40) as client:
            for _ in range(150):
                try:
                    response=client.get('/api/health')
                    if response.status_code==200:break
                except httpx.TransportError:pass
                time.sleep(.1)
            else:raise RuntimeError('Temporary local API did not become ready')
            record('health',response);inventory=record('models',client.get('/api/models'))
            assert inventory['default']=='rnnoise'
            model=next(m for m in inventory['models'] if m['name']=='deepfilter_ft_v1_experimental')
            assert model['ready'] and model['development_only'] and not model['accepted'] and model['streaming'] is False
            enhanced=record('enhance',client.post('/api/audio/enhance?model=deepfilter_ft_v1_experimental&wet=0.8',files={'file':('public.wav',payload,'audio/wav')}))
            assert enhanced['contract_version']=='1.1' and not enhanced['metadata']['fallback']
            result=client.get(enhanced['audio_url']);result.raise_for_status();audio=read_wav(result.content)
            assert audio.sample_rate==8000 and audio.metadata['bit_depth']==16 and len(audio.samples)==21525
            assert result.content==(scratch/'integration.wav').read_bytes()
            record('metrics',client.get(enhanced['metrics_url']))
            record('file_profile_not_stream_benchmark',client.post('/api/audio/benchmark?model=deepfilter_ft_v1_experimental',files={'file':('public.wav',payload,'audio/wav')}),422)
            (captures/'openapi.json').write_text(json.dumps(client.get('/openapi.json').json(),indent=2),encoding='utf-8')
    finally:
        server.terminate()
        try:server.wait(timeout=10)
        except subprocess.TimeoutExpired:server.kill();server.wait(timeout=5)
    # The worker has its own interpreter: deny network in that interpreter too.
    script="""import socket,urllib.request,sys;from pathlib import Path
sys.path.insert(0,str(Path('.').resolve()))
def denied(*args,**kwargs):raise AssertionError('Network attempted during offline inference')
socket.socket.connect=denied;urllib.request.urlopen=denied
from evaluation.supplier_model import SupplierFileModel
from audio_pipeline.ingestion import read_wav
m=SupplierFileModel('models/experiments/ft_v1_la2');x=read_wav('samples/development_noisy.wav').samples;y=m.enhance(x,10)
assert len(x)==len(y);print('actual_offline_inference_passed')
"""
    offline=subprocess.run([str(scratch/'venv/Scripts/python.exe'),'-c',script],cwd=ROOT,capture_output=True,text=True,timeout=45)
    assert offline.returncode==0,offline.stderr
    report={'actual_http':events,'cli_exit_code':cli.returncode,'output_matches_cli_bytes':True,'output_samples':21525,'output_format':'8kHz mono PCM16',
            'default_unchanged':'rnnoise','genuine_supplier_streaming':False,'model_weights_changed':False,'actual_offline_worker_inference':True,
            'offline_scope':'Python connect/urlopen denied inside actual worker interpreter; not an OS firewall claim',
            'output_sha256':hashlib.sha256((scratch/'integration.wav').read_bytes()).hexdigest(),'contract_version':'1.1',
            'profile':'deepfilter_ft_v1_experimental','pipeline_settings':'SupplierLA2atten10 plus existing pipelinehighpass40Hz/wet0.8/gain0; differs from pure supplier benchmark',
            'frontend_scope':'Existing RNNoise choices remain; opt-in file profile requires frontend union/nullable latency and explicit file-only label'}
    (output/'interface_verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
