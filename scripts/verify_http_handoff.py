"""Actual localhost Uvicorn HTTP acceptance using public development audio."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from audio_pipeline.ingestion import read_wav


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',default='handoff/frontend/verified')
    p.add_argument('--base-url',help='Use an already-running localhost backend instead of starting a temporary one')
    args=p.parse_args(argv)
    destination=(ROOT/args.output_dir).resolve();destination.mkdir(parents=True,exist_ok=True)
    audio=(ROOT/'samples/development_noisy.wav').read_bytes()
    proc=None
    if args.base_url:
        from urllib.parse import urlsplit
        url=urlsplit(args.base_url)
        if url.scheme!='http' or url.hostname not in ('localhost','127.0.0.1') or url.username or url.password:
            p.error('This smoke script accepts local HTTP only')
        base=args.base_url.rstrip('/')
    else:
        with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        base=f'http://127.0.0.1:{port}'
        proc=subprocess.Popen([sys.executable,'-m','uvicorn','api.main:app','--host','127.0.0.1','--port',str(port),'--workers','1'],
                              cwd=ROOT,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                              creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    events=[]
    def capture(label,response,expected):
        if response.status_code!=expected:
            raise RuntimeError(f'{label}: expected {expected}, observed {response.status_code}: {response.text[:300]}')
        data=response.json()
        (destination/(label+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
        events.append({'case':label,'status':response.status_code,'expected':expected,'verified':True})
        return data
    try:
        with httpx.Client(base_url=base,timeout=30,trust_env=False) as client:
            for attempt in range(100):
                if proc and proc.poll() is not None:raise RuntimeError('Temporary Uvicorn exited during startup')
                try:
                    response=client.get('/api/health')
                    if response.status_code==200:break
                except httpx.TransportError:pass
                time.sleep(.1)
            else:raise RuntimeError('Backend did not become ready')
            health=capture('health',response,200)
            assert health['neural_ready'] and health['default_model_ready']
            capture('models',client.get('/api/models'),200)
            schema=client.get('/openapi.json');schema.raise_for_status()
            (destination.parent/'openapi.json').write_text(json.dumps(schema.json(),indent=2),encoding='utf-8')
            capture('inspect',client.post('/api/audio/inspect',files={'file':('development.wav',audio,'audio/wav')}),200)
            outputs=[]
            for engine in ('rnnoise','deepfilter'):
                enhanced=capture('enhance_'+engine,client.post('/api/audio/enhance',params={'model':engine,'wet':.8},files={'file':('development.wav',audio,'audio/wav')}),200)
                assert enhanced['metadata']['model']['neural'] and not enhanced['metadata']['fallback']
                response=client.get(enhanced['audio_url']);response.raise_for_status()
                assert response.headers['content-type'].startswith('audio/wav') and response.headers['cache-control']=='no-store'
                decoded=read_wav(response.content)
                assert len(decoded.samples)==21525 and decoded.sample_rate==8000
                outputs.append({'engine':engine,'samples':len(decoded.samples),'bytes':len(response.content),'sha256':hashlib.sha256(response.content).hexdigest(),'format':'8000 Hz mono PCM16 WAV'})
                metrics=capture('metrics_'+engine,client.get(enhanced['metrics_url']),200)
                assert 'waveform' in metrics['original'] and 'spectrogram' in metrics['enhanced']
            capture('benchmark',client.post('/api/audio/benchmark',params={'model':'rnnoise'},files={'file':('development.wav',audio,'audio/wav')}),200)
            capture('error_unknown_result',client.get('/api/audio/result/unknown'),404)
            capture('error_malformed_wav',client.post('/api/audio/inspect',files={'file':('bad.wav',b'not WAV','audio/wav')}),422)
            capture('error_model',client.post('/api/audio/enhance?model=unknown',files={'file':('development.wav',audio,'audio/wav')}),422)
            capture('error_wet',client.post('/api/audio/enhance?wet=-1',files={'file':('development.wav',audio,'audio/wav')}),422)
            capture('error_size',client.post('/api/audio/inspect',content=b'x'*8_065_537,headers={'Content-Type':'application/octet-stream'}),413)
            cors=client.options('/api/audio/enhance',headers={'Origin':'http://localhost:5173','Access-Control-Request-Method':'POST'})
            assert cors.headers.get('access-control-allow-origin')=='http://localhost:5173'
            denied=client.options('/api/audio/enhance',headers={'Origin':'https://example.invalid','Access-Control-Request-Method':'POST'})
            assert 'access-control-allow-origin' not in denied.headers
            def upload(_):
                with httpx.Client(base_url=base,timeout=30,trust_env=False) as parallel:
                    return parallel.post('/api/audio/enhance?model=deepfilter',files={'file':('development.wav',audio,'audio/wav')})
            with ThreadPoolExecutor(max_workers=4) as executor:parallel=list(executor.map(upload,range(4)))
            assert all(r.status_code in (200,429) for r in parallel)
            busy=next((r for r in parallel if r.status_code==429),None)
            if busy is None:raise RuntimeError('Concurrency fixture did not observe the required busy response')
            capture('error_busy',busy,429)
            report={'transport':'Actual localhost HTTP to Uvicorn; no TestClient or injected engine',
                    'events':events,'outputs':outputs,'cors_allowed_and_denied_verified':True,
                    'parallel_statuses':[r.status_code for r in parallel],
                    'timeouts_expiration_cancellation_fallback':'Deterministic contract tests and separately marked mocks; not forced on the real default server',
                    'sample':'CC BY-SA 4.0 FSDD English digit derivative; no private/official data',
                    'api_version':health['version'],'contract_version':health['contract_version']}
            (destination/'http-verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
            print(json.dumps({'verified_cases':len(events),'engines':[r['engine'] for r in outputs],'parallel_statuses':report['parallel_statuses'],'contract_version':health['contract_version']}))
    finally:
        if proc:
            proc.terminate()
            try:proc.wait(timeout=10)
            except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=5)


if __name__=='__main__':main()
