"""Explicit pinned local/offline ASR provisioning; downloads require the approval flag."""
import argparse,hashlib,json,shutil,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda:file.read(1048576),b''):h.update(block)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',help='Existing offline model folder')
    parser.add_argument('--approved-download',action='store_true',help='Explicit approval within the recorded runtime+ASR budget')
    args=parser.parse_args()
    spec=json.loads((ROOT/'reports/model_optimization/asr_artifacts.json').read_text(encoding='utf-8'))
    folder=ROOT/'work/model-optimization/asr/faster-whisper-small';folder.mkdir(parents=True,exist_ok=True)
    for item in spec['files']:
        target=folder/item['file']
        if target.is_file() and target.stat().st_size==item['bytes'] and digest(target)==item['sha256']:continue
        temporary=target.with_suffix('.provisioning')
        if args.source:
            source=Path(args.source)/item['file']
            if source.stat().st_size!=item['bytes'] or digest(source)!=item['sha256']:raise ValueError('Offline source identity mismatch')
            shutil.copyfile(source,temporary)
        elif args.approved_download:
            if shutil.disk_usage(folder).free<600000000:raise RuntimeError('Need600MBfree disk for explicit ASR provisioning')
            url=f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{item['file']}"
            with urllib.request.urlopen(url,timeout=45) as response,temporary.open('wb') as out:
                total=0
                while chunk:=response.read(1048576):
                    total+=len(chunk)
                    if total>item['bytes']:raise RuntimeError('Pinned ASR size exceeded')
                    out.write(chunk)
        else:raise RuntimeError('Missing model: provide offline source or explicit download approval; no automatic download')
        if temporary.stat().st_size!=item['bytes'] or digest(temporary)!=item['sha256']:raise RuntimeError('ASR checksum mismatch')
        temporary.replace(target)
    print(json.dumps({'repo':spec['repo'],'revision':spec['revision'],'verified_files':len(spec['files']),'bytes':sum(x['bytes'] for x in spec['files']),'runtime':'CPUint8, no data upload'}))


if __name__=='__main__':main()
