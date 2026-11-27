"""Explicit optional download of an official CPU executable (27-36 MB)."""
import hashlib,json,platform,shutil,urllib.request
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
ASSETS={
    ('Windows','AMD64'):('deep-filter-0.5.6-x86_64-pc-windows-msvc.exe',26912256,'75e11fa16445f560cb6b021521ddb89e89270d13b83089705d98776f58fd7915'),
    ('Linux','x86_64'):('deep-filter-0.5.6-x86_64-unknown-linux-musl',36417296,None),
}
def main():
    asset,size,checksum=ASSETS[(platform.system(),platform.machine())]
    if shutil.disk_usage(ROOT).free<size*3: raise RuntimeError('Insufficient disk space')
    url='https://github.com/Rikorose/DeepFilterNet/releases/download/v0.5.6/'+asset
    path=ROOT/'models'/('deep-filter.exe' if platform.system()=='Windows' else 'deep-filter')
    path.parent.mkdir(exist_ok=True);temp=path.with_suffix('.download')
    try:
        with urllib.request.urlopen(url,timeout=60) as response,temp.open('wb') as out:
            total=0
            while chunk:=response.read(1024*1024):
                total+=len(chunk)
                if total>size: raise RuntimeError('Unexpected asset size')
                out.write(chunk)
        digest=hashlib.sha256(temp.read_bytes()).hexdigest()
        if total!=size or (checksum and digest!=checksum): raise RuntimeError('Checksum/size mismatch')
        temp.replace(path);path.chmod(path.stat().st_mode|0o100)
        print(json.dumps({'path':str(path),'bytes':total,'sha256':digest,'pinned_checksum_verified':checksum is not None}))
    finally:
        temp.unlink(missing_ok=True)
if __name__=='__main__':main()
