"""Short actual CLI and localhost-server checks; all scratch data stays in work/."""
import json,os,subprocess,sys,socket,time,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','RAYON_NUM_THREADS'):os.environ[key]='1'


def main():
    Path('work/smoke').mkdir(parents=True,exist_ok=True)
    cases=[['--help'],['inspect','--input','samples/development_noisy.wav'],['validate','--input','samples/development_noisy.wav'],
      ['models'],['enhance','--input','samples/development_noisy.wav','--output','work/smoke/enhanced.wav','--model','rnnoise'],
      ['batch','--input','samples','--output','work/smoke/batch','--model','passthrough'],
      ['simulate','--input','samples/0_jackson_10.wav','--output','work/smoke/noisy.wav','--noise','pink','--snr','3','--codec','ulaw','--loss','.01'],
      ['evaluate','--input','samples/development_rnnoise.wav','--reference','samples/development_clean.wav'],
      ['benchmark','--input','samples/0_jackson_10.wav','--model','passthrough','--report','work/smoke/benchmark','--repeats','1']]
    fixture=[{'reference':'test fixture words','raw_hypothesis':'test words','enhanced_hypothesis':'test fixture words'}]
    Path('work/smoke/pairs.json').write_text(json.dumps(fixture))
    cases.append(['wer','--pairs','work/smoke/pairs.json'])
    checked=[]
    for args in cases:
        r=subprocess.run([sys.executable,'cli.py',*args],capture_output=True,text=True,timeout=30)
        if r.returncode:raise RuntimeError(str(args)+'\n'+r.stderr)
        checked.append({'command':args[0],'exit_code':r.returncode})
    r=subprocess.run([sys.executable,'scripts/evaluate_private.py','--manifest','work/smoke/pairs.json','--output','work/smoke/aggregates.json','--confirm-authorized'],capture_output=True,text=True,timeout=10)
    if r.returncode:raise RuntimeError(r.stderr)
    with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    proc=subprocess.Popen([sys.executable,'-m','uvicorn','api.main:app','--host','127.0.0.1','--port',str(port),'--workers','1'],
                          stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    try:
        health=None
        for _ in range(100):
            if proc.poll() is not None:raise RuntimeError('Local API server exited')
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{port}/api/health',timeout=1) as response:health=json.load(response)
                break
            except OSError:time.sleep(.1)
        if not health or health['status']!='ok':raise RuntimeError('Local server health failed')
    finally:proc.terminate();proc.wait(timeout=10)
    report={'cli':checked,'private_evaluator':'mock text fixture only; aggregate script executed',
            'localhost_uvicorn':'started, actual HTTP health returned ok, then process terminated','paid_services':False}
    Path('reports/interface_smoke.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
