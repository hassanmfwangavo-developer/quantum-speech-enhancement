"""Final short regression, CLI, WAV and Python-network-denied neural checks."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[key] = "1"
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import socket
import subprocess
import sys
import urllib.request
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
from audio_pipeline import AudioPipeline, PipelineConfig
from audio_pipeline.ingestion import read_wav


def main():
    report_dir=ROOT/'reports/final';report_dir.mkdir(parents=True,exist_ok=True)
    scratch=ROOT/'work/final-verification';scratch.mkdir(parents=True,exist_ok=True)
    def run(command,timeout=60):
        result=subprocess.run([sys.executable,*command],capture_output=True,text=True,encoding='utf-8',timeout=timeout)
        if result.returncode:raise RuntimeError('Verification failed: '+str(command)+'\n'+result.stdout+'\n'+result.stderr)
        return result
    tests=run(['-m','pytest','-q','--junitxml=reports/final/tests.xml'])
    (report_dir/'regression.txt').write_text(tests.stdout+tests.stderr,encoding='utf-8')
    suite=ET.parse(report_dir/'tests.xml').getroot().find('testsuite')
    counts={key:int(suite.get(key,'0')) for key in ('tests','failures','errors','skipped')}
    counts['passed']=counts['tests']-counts['failures']-counts['errors']-counts['skipped']
    pip=run(['-m','pip','check'])
    packages=sorted([{'name':d.metadata['Name'],'version':d.version,'requires':d.requires or [],
                      'license_expression':d.metadata.get('License-Expression')} for d in metadata.distributions()],key=lambda d:d['name'].casefold())
    (report_dir/'dependency_verification.json').write_text(json.dumps({'pip_check':pip.stdout.strip(),'packages':packages},indent=2),encoding='utf-8')
    pins=sorted(d['name']+'=='+d['version'] for d in packages if d['name'].casefold() not in ('quantum-speech-enhancement','pip','setuptools'))
    (ROOT/'requirements-verified.txt').write_text('\n'.join(pins)+'\n',encoding='utf-8')
    # Preserve prior notices, adding only new/changed notice content for updated packages.
    notices=[]
    for name in ('fastapi','starlette','uvicorn','python-multipart','annotated-doc','opentelemetry-api'):
        dist=metadata.distribution(name)
        for item in dist.files or []:
            if Path(str(item)).name.lower().startswith(('license','copying','notice')):
                source=dist.locate_file(item)
                if not source.is_file() or source.stat().st_size>1_000_000:continue
                data=source.read_bytes();digest=hashlib.sha256(data).hexdigest()
                dest=ROOT/'docs/licenses'/f'{name}_{digest[:10]}_{source.name}'
                if not dest.exists():dest.write_bytes(data)
                notices.append({'package':name,'version':dist.version,'file':dest.relative_to(ROOT).as_posix(),'sha256':digest})
    (report_dir/'updated_dependency_notices.json').write_text(json.dumps(notices,indent=2),encoding='utf-8')
    cases=[['--help'],['inspect','--input','samples/development_noisy.wav'],['validate','--input','samples/development_noisy.wav'],['models'],
           ['enhance','--input','samples/development_noisy.wav','--output','work/final-verification/rnnoise.wav','--model','rnnoise'],
           ['enhance','--input','samples/development_noisy.wav','--output','work/final-verification/deepfilter.wav','--model','deepfilter','--wet','.5'],
           ['batch','--input','samples','--output','work/final-verification/batch','--model','passthrough'],
           ['simulate','--input','samples/0_jackson_10.wav','--output','work/final-verification/sim.wav','--noise','pink','--snr','3','--codec','ulaw','--loss','.01'],
           ['evaluate','--input','samples/phase2_rnnoise.wav','--reference','samples/development_clean.wav'],
           ['benchmark','--input','samples/0_jackson_10.wav','--model','passthrough','--report','work/final-verification/cli-benchmark','--repeats','1']]
    (scratch/'pairs.json').write_text(json.dumps([{'reference':'synthetic scoring fixture','raw_hypothesis':'scoring fixture','enhanced_hypothesis':'synthetic scoring fixture'}]),encoding='utf-8')
    cases.append(['wer','--pairs','work/final-verification/pairs.json'])
    cli=[]
    for args in cases:
        result=run(['cli.py',*args]);cli.append({'arguments':args,'exit_code':result.returncode})
        if args[0] in ('enhance','models'):
            (scratch/(args[0]+'_'+str(len(cli))+'.json')).write_text(result.stdout,encoding='utf-8')
    # Original legacy evaluator stays executable. Fixture text is not an observed ASR result.
    run(['scripts/evaluate_private.py','--manifest','work/final-verification/pairs.json','--output','work/final-verification/legacy.json','--confirm-authorized'])
    x=read_wav('samples/development_noisy.wav').samples
    original_connect=socket.socket.connect;original_urlopen=urllib.request.urlopen
    def denied(*args,**kwargs):raise RuntimeError('Network denied by final verification harness')
    socket.socket.connect=denied;urllib.request.urlopen=denied
    offline=[]
    try:
        for engine in ('rnnoise','deepfilter'):
            result=AudioPipeline(PipelineConfig(model=engine,fail_safe=False)).process_array(x)
            assert not result.metadata['fallback'] and len(result.audio)==len(x)
            offline.append({'engine':engine,'samples':len(result.audio),'fallback':result.metadata['fallback'],'neural':result.metadata['model']['neural']})
    finally:socket.socket.connect=original_connect;urllib.request.urlopen=original_urlopen
    wavs=[]
    for filename in ('rnnoise.wav','deepfilter.wav'):
        path=scratch/filename;audio=read_wav(path)
        assert len(audio.samples)==len(x) and audio.sample_rate==8000 and audio.metadata['bit_depth']==16
        wavs.append({'file':filename,'sample_count':len(audio.samples),'format':'8000Hz mono PCM16','sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    report={'regression':counts,'pip_check':pip.stdout.strip(),'cli':cli,'output_wavs':wavs,'offline_neural':offline,
            'offline_scope':'Python socket.connect and urllib.urlopen denied during real RNNoise/DeepFilterNet processing; no OS-level network sandbox of native libraries claimed',
            'legacy_evaluator':'Executed on synthetic unit text only, not actual ASR or official WER',
            'onnx_asr_multilingual_linux':'Actual inference/data/platform verification pending; not counted as skipped applicable tests'}
    (report_dir/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({'tests':counts,'pip_check':pip.stdout.strip(),'CLI_cases':len(cli),'offline_engines':[r['engine'] for r in offline]}))


if __name__=='__main__':main()
