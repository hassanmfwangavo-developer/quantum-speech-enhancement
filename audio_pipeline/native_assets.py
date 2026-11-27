"""Small, hash-pinned native-provider provisioning without frontend packages.

Provisioned assets stay local under ignored models/. This does not grant or
resolve RNNoise model-weight redistribution rights.
"""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import tempfile
import urllib.request
import zipfile
from .exceptions import ModelUnavailable

ROOT = Path(__file__).resolve().parents[1]
WINDOWS_NATIVE_SHA = "2ed431c1e2924d7f8c0e2b785d8f3a55a84b9cdda649b0e7a82392636244ec1d"
ASSETS = {
    ("Windows", "AMD64"): ("rnnoise.dll", 13263771, "f34c07815581e110a84e820e7abf452578ad6d2d8af4b4178e2541d247e2d634", "https://files.pythonhosted.org/packages/e3/a0/d15da42873e1a8474c9147de59845345ba91e495e6a2f505dfd30d39cfde/pyrnnoise-0.4.6-py3-none-win_amd64.whl"),
    ("Linux", "x86_64"): ("librnnoise.so", 13280211, "60a4819f4f1d1160c853846c3f88dd33d4378fd0cd1b273a35067a62a02a12ce", "https://files.pythonhosted.org/packages/48/61/640fbfdcc3cb140bac9e9e68764d0b9c92719c900f8c5a8e51371cbae26b/pyrnnoise-0.4.6-py3-none-manylinux1_x86_64.whl"),
    ("Linux", "aarch64"): ("librnnoise.so", 13267268, "30f5246645b7f9a48ee98a6fcf711876b576dc1c63eaf03afee864bcb61623c0", "https://files.pythonhosted.org/packages/23/39/cb6f57478c4efeddbf01b942f1f440453db68ae67fb93a03aa4730d08ee1/pyrnnoise-0.4.6-py3-none-manylinux2014_aarch64.whl"),
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""): h.update(chunk)
    return h.hexdigest()


def asset_spec():
    try: return ASSETS[(platform.system(), platform.machine())]
    except KeyError as exc: raise ModelUnavailable("No verified native-provider asset for this platform") from exc


def extract_verified(wheel, expected_sha, member, destination):
    """Read one exact member, never extract arbitrary archive paths."""
    if Path(wheel).stat().st_size > 50_000_000 or digest(wheel) != expected_sha:
        raise ModelUnavailable("Native-provider wheel checksum/size verification failed")
    with zipfile.ZipFile(wheel) as archive:
        try:info = archive.getinfo(member)
        except KeyError as exc:raise ModelUnavailable("Pinned native member is missing from provider wheel") from exc
        if not 0 < info.file_size <= 50_000_000:
            raise ModelUnavailable("Native library exceeds asset limit")
        with archive.open(info) as source, Path(destination).open("wb") as out:
            shutil.copyfileobj(source, out, 1024*1024)


def provision(*, from_installed=False, wheel=None, destination=None):
    filename, size, wheel_sha, url = asset_spec()
    target = Path(destination) if destination else ROOT/"models"/"rnnoise"
    target.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(target).free < 150_000_000:
        raise ModelUnavailable("Insufficient free space for bounded native provisioning")
    with tempfile.TemporaryDirectory(prefix="native-", dir=target) as temp:
        temp = Path(temp)
        library = temp/filename
        if from_installed:
            try: dist = importlib.metadata.distribution("pyrnnoise")
            except importlib.metadata.PackageNotFoundError as exc:
                raise ModelUnavailable("No installed provider; use a verified wheel or explicit download") from exc
            if dist.version != "0.4.6" or platform.system() != "Windows":
                raise ModelUnavailable("Installed-provider migration is verified only for Windows 0.4.6; use a pinned wheel")
            shutil.copyfile(dist.locate_file("pyrnnoise/"+filename), library)
        else:
            if wheel is None:
                wheel = temp/"provider.whl"
                with urllib.request.urlopen(url, timeout=45) as response, wheel.open("wb") as out:
                    total = 0
                    while chunk := response.read(1024*1024):
                        total += len(chunk)
                        if total > size: raise ModelUnavailable("Provider download exceeds pinned size")
                        out.write(chunk)
                if total != size: raise ModelUnavailable("Provider download is truncated")
            extract_verified(wheel, wheel_sha, "pyrnnoise-0.4.6.data/purelib/pyrnnoise/"+filename, library)
        native_sha = digest(library)
        if platform.system() == "Windows" and native_sha != WINDOWS_NATIVE_SHA:
            raise ModelUnavailable("Bundled RNNoise native binary differs from the verified Windows asset")
        metadata = {"provider": "pyrnnoise", "provider_version": "0.4.6", "filename": filename,
                    "native_sha256": native_sha, "native_bytes": library.stat().st_size,
                    "provider_wheel_sha256": wheel_sha, "provider_url": url,
                    "model_weight_license": "Unclear upstream; local testing only, redistribution/adoption review blocked"}
        library.replace(target/filename)
        staged = temp/"runtime.json"
        staged.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        staged.replace(target/"runtime.json")
    return metadata
