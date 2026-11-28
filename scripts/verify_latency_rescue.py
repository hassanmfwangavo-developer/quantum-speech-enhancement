"""Actual local HTTP/CLI/offline verification of the explicit legacy profile."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','RAYON_NUM_THREADS'):os.environ[key]='1'
import hashlib,importlib.util,json,socket,subprocess,sys,time,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import httpx
from audio_pipeline import AudioPipeline,PipelineConfig
from audio_pipeline.ingestion import read_wav
from audio_pipeline.denoisers.rnnoise_legacy import NATIVE_SHA256


def main():
    destination=ROOT/'handoff/frontend/latency_rescue';destination.mkdir(parents=True,exist_ok=True)
    scratch=ROOT/'work/latency-rescue/verification';scratch.mkdir(parents=True,exist_ok=True)
    source=ROOT/'samples/development_noisy.wav';payload=source.read_bytes()
    cli=subprocess.run([sys.executable,'cli.py','enhance','--input',str(source),'--output',str(scratch/'legacy.wav'),'--model','rnnoise_legacy'],cwd=ROOT,capture_output=True,text=True,timeout=20)
    if cli.returncode:raise RuntimeError(cli.stderr)
    cli_metadata=json.loads(cli.stdout);assert not cli_metadata['fallback'] and cli_metadata['model']['name']=='rnnoise_legacy'
    (destination/'cli_enhance.json').write_text(json.dumps(cli_metadata,indent=2),encoding='utf-8')
    with socket.socket() as listener:listener.bind(('127.0.0.1',0));port=listener.getsockname()[1]
    process=subprocess.Popen([sys.executable,'-m','uvicorn','api.main:app','--host','127.0.0.1','--port',str(port),'--workers','1'],cwd=ROOT,
                             stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    events=[]
    def record(label,response,expected=200):
        if response.status_code!=expected:raise RuntimeError(f'{label}: {response.status_code} {response.text[:300]}')
        data=response.json();(destination/(label+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8');events.append({'case':label,'status':expected});return data
    try:
        with httpx.Client(base_url=f'http://127.0.0.1:{port}',timeout=30,trust_env=False) as client:
            for _ in range(100):
                if process.poll() is not None:raise RuntimeError('Temporary local server exited')
                try:
                    response=client.get('/api/health')
                    if response.status_code==200:break
                except httpx.TransportError:pass
                time.sleep(.1)
            else:raise RuntimeError('Local API did not start')
            health=record('health',response);assert health['contract_version']=='1.1' and health['default_model_ready']
            models=record('models',client.get('/api/models'));assert models['default']=='rnnoise'
            legacy=next(m for m in models['models'] if m['name']=='rnnoise_legacy');assert legacy['ready'] and legacy['commercial_approval'] is False
            schema=client.get('/openapi.json');schema.raise_for_status()
            (ROOT/'handoff/frontend/openapi.json').write_text(json.dumps(schema.json(),indent=2),encoding='utf-8')
            enhance=record('enhance_legacy',client.post('/api/audio/enhance?model=rnnoise_legacy&wet=0.8',files={'file':('development.wav',payload,'audio/wav')}))
            assert enhance['metadata']['model']['name']=='rnnoise_legacy' and enhance['metadata']['model']['native_sha256']==NATIVE_SHA256
            assert not enhance['metadata']['fallback'] and enhance['contract_version']=='1.1'
            output=client.get(enhance['audio_url']);output.raise_for_status();decoded=read_wav(output.content)
            assert decoded.sample_rate==8000 and len(decoded.samples)==21525 and decoded.metadata['bit_depth']==16
            assert output.content==(scratch/'legacy.wav').read_bytes()
            record('metrics_legacy',client.get(enhance['metrics_url']))
            record('benchmark_legacy',client.post('/api/audio/benchmark?model=rnnoise_legacy',files={'file':('development.wav',payload,'audio/wav')}))
            record('rejected_call_v4',client.post('/api/audio/enhance?model=call_v4',files={'file':('development.wav',payload,'audio/wav')}),422)
            (ROOT/'samples/latency_rescue_rnnoise_legacy.wav').write_bytes(output.content)
            output_sha=hashlib.sha256(output.content).hexdigest()
    finally:
        process.terminate()
        try:process.wait(timeout=10)
        except subprocess.TimeoutExpired:process.kill();process.wait(timeout=5)
    # Deny Python network calls during actual locally provisioned native inference.
    original_connect=socket.socket.connect;original_urlopen=urllib.request.urlopen
    def denied(*args,**kwargs):raise AssertionError('Offline inference attempted network')
    socket.socket.connect=denied;urllib.request.urlopen=denied
    try:
        result=AudioPipeline(PipelineConfig(model='rnnoise_legacy',fail_safe=False)).process_array(read_wav(source).samples)
        assert not result.metadata['fallback'] and len(result.audio)==21525
    finally:socket.socket.connect=original_connect;urllib.request.urlopen=original_urlopen
    report={'actual_localhost_http':events,'cli_exit_code':cli.returncode,'output_sha256':output_sha,'output_samples':21525,'output_format':'8000Hz mono PCM16',
            'http_matches_cli_bytes':True,'offline_actual_native_inference':True,'offline_scope':'Python connect/urlopen denied; no system firewall claim',
            'default_unchanged':'rnnoise','contract_version':'1.1','main_onnxruntime_installed':importlib.util.find_spec('onnxruntime') is not None,
            'native_sha256':NATIVE_SHA256,'model_license_approval':False,'rejected_candidate_not_exposed':'call_v4 returns422',
            'preview_audio':'samples/latency_rescue_rnnoise_legacy.wav; CC BY-SA4.0 FSDD derivative; no model binaries included'}
    (ROOT/'reports/latency_rescue/interface_verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (ROOT/'samples/latency_rescue_manifest.json').write_text(json.dumps({'source_manifest':'samples/manifest.json','license':'CC-BY-SA-4.0','attribution':'FSDDv1.0.10, Jackson, Jakobovski and contributors',
         'input':'development_noisy.wav','input_sha256':hashlib.sha256(payload).hexdigest(),'output':'latency_rescue_rnnoise_legacy.wav','output_sha256':output_sha,'transformation':'Actual explicit legacy neural profile, wet0.8,40Hzhighpass,0dBgain,8kmonoPCM16; no extra waveform shift beyond declared pipeline alignment',
         'model_sha256':NATIVE_SHA256,'private_data':False},indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
