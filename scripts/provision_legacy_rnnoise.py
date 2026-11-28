"""Copy only the exact reproducibly built development DLL into ignored model storage."""
import argparse,hashlib,json,shutil,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from audio_pipeline.denoisers.rnnoise_legacy import NATIVE_SHA256,NATIVE_BYTES,SOURCE_COMMIT


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary',required=True,help='Existing locally built/offline transferred DLL; no network or compiler is invoked')
    args=parser.parse_args();source=Path(args.binary)
    if not source.is_file() or source.stat().st_size!=NATIVE_BYTES or hashlib.sha256(source.read_bytes()).hexdigest()!=NATIVE_SHA256:
        parser.error('Binary differs from the verified legacy build; no arbitrary native asset is accepted')
    folder=ROOT/'models/rnnoise_legacy';folder.mkdir(parents=True,exist_ok=True)
    metadata={'native_sha256':NATIVE_SHA256,'native_bytes':NATIVE_BYTES,'source_commit':SOURCE_COMMIT,'filename':'rnnoise_legacy.dll',
              'compiler':'Zig0.15.2 standalone Clang/LLD','byte_reproducible':True,'development_only':True,'commercial_approval':False,
              'restriction':'Source BSD-3-Clause; exact embedded-weight commercial/redistribution rights require startup review; no binary included in source delivery'}
    with tempfile.TemporaryDirectory(prefix='provision-',dir=folder) as temporary:
        staging=Path(temporary)/'rnnoise_legacy.dll';shutil.copyfile(source,staging)
        if hashlib.sha256(staging.read_bytes()).hexdigest()!=NATIVE_SHA256:raise RuntimeError('Staged asset integrity failed')
        staging.replace(folder/'rnnoise_legacy.dll')
        manifest=Path(temporary)/'runtime.json';manifest.write_text(json.dumps(metadata,indent=2),encoding='utf-8');manifest.replace(folder/'runtime.json')
    print(json.dumps(metadata,indent=2))


if __name__=='__main__':main()
