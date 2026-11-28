"""Explicit small pinned ONNX download for isolated candidate comparison, not auto setup."""
import argparse,hashlib,json,shutil,sys,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from evaluation.neural_candidates import ASSETS


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('candidate',choices=ASSETS)
    p.add_argument('--destination',required=True,help='Ignored private/local model storage; never a source directory')
    args=p.parse_args();spec=ASSETS[args.candidate];target=Path(args.destination).resolve()
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        if target.stat().st_size==spec['bytes'] and hashlib.sha256(target.read_bytes()).hexdigest()==spec['sha256']:
            print('Existing pinned artifact verified');return
        p.error('Destination exists with different contents; preserve it and choose another path')
    if shutil.disk_usage(target.parent).free<100_000_000:p.error('Need100MBfree disk for bounded provisioning')
    temporary=target.with_suffix('.download')
    try:
        with urllib.request.urlopen(spec['url'],timeout=45) as response,temporary.open('wb') as out:
            total=0;h=hashlib.sha256()
            while chunk:=response.read(262144):
                total+=len(chunk)
                if total>spec['bytes']:raise RuntimeError('Pinned model size exceeded')
                out.write(chunk);h.update(chunk)
        if total!=spec['bytes'] or h.hexdigest()!=spec['sha256']:raise RuntimeError('Model checksum/size mismatch')
        temporary.replace(target);print(json.dumps({'candidate':args.candidate,'bytes':total,'sha256':h.hexdigest()}))
    finally:temporary.unlink(missing_ok=True)


if __name__=='__main__':main()
