"""Phase 1: dataset acquisition. Every source is streamed and selectively extracted, so the
full archives (CV English is 95 GB) never have to fit on Colab disk or Google Drive.
Each run appends a provenance row (source, URL, licence, files, bytes) to data/sources.csv.

Sources (verified 30 Nov 2026):
  musan   OpenSLR 17, 11 GB, CC BY 4.0   -> keeps noise/ + music/ only (speech/ skipped)
  rirs    OpenSLR 28, 1.3 GB, Apache 2.0 -> room impulse responses
  dns     DNS Challenge 5 noise, 9 parts x ~4 GB (.tar.bz2), Freesound CC0 / AudioSet CC BY 4.0
  mdc     Mozilla Data Collective (Common Voice). Needs: an MDC account, the dataset's terms
          accepted ON THE WEBSITE, and an API key in $MDC_API_KEY. Limit: 7 downloads/day.
            Common Voice Scripted Speech 27.0 - Swahili  cmu5sgles002zo1071nphgtby  22.4 GB CC0
            Common Voice Scripted Speech 27.0 - English  cmu5jplf300nwmh07iqvk9leo  95.0 GB CC0
  local   Quantum Intelligence local noise recordings (any format) -> 16 kHz mono 10 s segments

Examples:
  python -m training.data.download musan --out data/raw
  python -m training.data.download rirs  --out data/raw
  python -m training.data.download dns   --out data/raw --parts freesound_000 audioset_000 --keep-frac 0.35
  MDC_API_KEY=... python -m training.data.download mdc --dataset cmu5sgles002zo1071nphgtby \
        --name cv_sw --out data/raw/cv/sw --target-clips 20000
  python -m training.data.download local --src "/content/drive/MyDrive/qse/qi_noise" --out data/raw/qi_noise
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import http.client
import io
import itertools
import json
import os
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from collections import Counter
from pathlib import Path
from typing import Callable

UA = {"User-Agent": "qse-dataset-fetch/1.0"}
OPENSLR_MIRRORS = ["https://openslr.trmal.net", "https://openslr.elda.org", "https://openslr.magicdatatech.com"]
DNS_BASE = "https://dnschallengepublic.blob.core.windows.net/dns5archive/V5_training_dataset"
DNS_PARTS = [f"audioset_{i:03d}" for i in range(7)] + ["freesound_000", "freesound_001"]
MDC_API = "https://mozilladatacollective.com/api"
AUDIO_EXT = (".wav", ".flac", ".mp3", ".ogg", ".opus")


# --------------------------------------------------------------------------- streaming I/O
class ResumableStream(io.RawIOBase):
    """Read-only HTTP(S) or local-file stream that transparently reconnects with a Range
    request after a dropped connection, so a decompressor reading it never notices.
    `url_factory` is called again on reconnect (presigned URLs can expire)."""

    def __init__(self, url_factory: Callable[[], str], retries: int = 8, chunk_log_mb: int = 512):
        self.url_factory, self.retries = url_factory, retries
        self.pos, self.total, self._r, self._url = 0, None, None, None
        self._next_log = chunk_log_mb << 20
        self._log_step = chunk_log_mb << 20
        self._t0 = time.time()
        self._open()

    def _connect(self, url: str):
        if os.path.exists(url):  # local path (tests, or an archive already on disk)
            self._r = open(url, "rb")
            self._r.seek(self.pos)
            self.total = os.path.getsize(url)
            return
        h = dict(UA)
        if self.pos:
            h["Range"] = f"bytes={self.pos}-"
        self._r = urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120)
        if self.pos and self._r.status != 206:
            raise IOError("server ignored Range request; cannot resume")
        n = self._r.headers.get("Content-Length")
        if n and self.total is None:
            self.total = int(n) + self.pos

    def _open(self):
        """Reuse the same URL when resuming; only ask url_factory for a fresh one (e.g. an
        expired presigned link) if the old one is refused. MDC counts each new link as a
        download (7/day), so we avoid requesting one per reconnect."""
        if self._url is not None:
            try:
                return self._connect(self._url)
            except urllib.error.HTTPError as e:
                print(f"    cached URL refused (HTTP {e.code}); requesting a fresh one")
        self._url = self.url_factory()
        self._connect(self._url)

    def readable(self):
        return True

    def readinto(self, b):
        for attempt in range(self.retries + 1):
            try:
                n = self._r.readinto(b)
                if n == 0 and self.total and self.pos < self.total:
                    # server closed the connection cleanly before the end: not a real EOF
                    raise ConnectionError(f"stream ended early at {self.pos} of {self.total} bytes")
                self.pos += n
                if self.pos >= self._next_log:
                    self._next_log += self._log_step
                    mb, s = self.pos / 2**20, time.time() - self._t0
                    tot = f"/{self.total / 2**20:.0f}" if self.total else ""
                    print(f"    {mb:.0f}{tot} MB  ({mb / max(s, 1e-6):.1f} MB/s)", flush=True)
                return n
            except (urllib.error.URLError, ConnectionError, TimeoutError, OSError,
                    http.client.HTTPException) as e:
                if attempt == self.retries:
                    raise
                wait = min(60, 2 ** attempt)
                print(f"    connection error at {self.pos / 2**20:.0f} MB ({e}); resuming in {wait}s")
                time.sleep(wait)
                try:
                    self._r.close()
                except Exception:
                    pass
                self._open()
        return 0

    def close(self):
        try:
            self._r.close()
        finally:
            super().close()


def keep_by_hash(name: str, frac: float) -> bool:
    """Deterministic sampling: the same files are kept on every run / machine."""
    return frac >= 1.0 or (zlib.crc32(os.path.basename(name).encode()) % 1_000_000) < frac * 1_000_000


def stream_extract_tar(url_factory, out: Path, mode: str, want: Callable[[str], bool],
                       max_files: int | None = None, strip: int = 0) -> tuple[int, int]:
    """Single pass over a (compressed) tar stream; writes only members where want(name).
    Stops early after max_files audio files (saves bandwidth). Returns (files, bytes)."""
    n_files = n_bytes = n_audio = 0
    with ResumableStream(url_factory) as raw, \
            tarfile.open(fileobj=io.BufferedReader(raw, 1 << 20), mode=mode) as tf:
        for m in tf:
            if not m.isfile() or not want(m.name):
                continue
            parts = Path(m.name).parts[strip:]
            if not parts:
                continue
            dst = out.joinpath(*parts)
            if dst.exists() and dst.stat().st_size == m.size:
                n_files += 1
                n_audio += m.name.lower().endswith(AUDIO_EXT)
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(m)
            tmp = dst.with_suffix(dst.suffix + ".part")
            with open(tmp, "wb") as f:
                while chunk := src.read(1 << 20):
                    f.write(chunk)
            os.replace(tmp, dst)
            n_files += 1
            n_bytes += m.size
            if m.name.lower().endswith(AUDIO_EXT):
                n_audio += 1
                if max_files and n_audio >= max_files:
                    print(f"    reached --max-files {max_files}; stopping stream early")
                    break
    return n_files, n_bytes


def download_file(urls: list[str], dst: Path) -> Path:
    """Resumable whole-file download (tries mirrors in order). Skips if complete."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(dst.suffix + ".part")
    for url in urls:
        try:
            if dst.exists():
                return dst
            done = part.stat().st_size if part.exists() else 0
            h = dict(UA, **({"Range": f"bytes={done}-"} if done else {}))
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120) as r, \
                    open(part, "ab" if done and r.status == 206 else "wb") as f:
                print(f"  {url}  ({'resuming at %d MB' % (done >> 20) if done and r.status == 206 else 'start'})")
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            os.replace(part, dst)
            return dst
        except Exception as e:
            print(f"  mirror failed: {url} ({e})")
    raise SystemExit(f"all mirrors failed for {dst.name}")


def log_source(out_root: Path, **row):
    p = out_root / "sources.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    row = {"date": dt.datetime.now().isoformat(timespec="seconds"), **row}
    new = not p.exists()
    with open(p, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["date", "source", "url", "license", "files", "bytes", "dest", "notes"],
                           extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def _sources_root(out: Path) -> Path:
    """data/raw/... -> data/ (sources.csv lives next to raw/)."""
    for p in [out, *out.parents]:
        if p.name == "raw":
            return p.parent
    return out


# --------------------------------------------------------------------------- sources
def cmd_musan(a):
    out = Path(a.out)
    urls = [f"{m}/resources/17/musan.tar.gz" for m in OPENSLR_MIRRORS]
    # match on folder names, not an assumed path prefix (archive layout not verified offline)
    want = lambda n: ("/noise/" in f"/{n}" or "/music/" in f"/{n}") and "/speech/" not in f"/{n}" and (
        n.endswith(".wav") or n.endswith((".txt", "LICENSE", "README")))
    mirrors = itertools.cycle(urls)  # same bytes on every mirror -> Range-resume on the next one
    files, nbytes = stream_extract_tar(lambda: a.archive or next(mirrors), out, "r|gz", want)
    if files == 0:
        raise SystemExit("musan: nothing matched noise/ or music/: archive layout differs, check it")
    log_source(_sources_root(out), source="musan (OpenSLR 17), noise+music", url=urls[0], license="CC BY 4.0",
               files=files, bytes=nbytes, dest=str(out / "musan"))
    print(f"musan: {files} files, {nbytes / 2**30:.2f} GB -> {out / 'musan'}")


def cmd_rirs(a):
    out = Path(a.out)
    cache = Path(a.cache or out) / "rirs_noises.zip"
    z = Path(a.archive) if a.archive else download_file(
        [f"{m}/resources/28/rirs_noises.zip" for m in OPENSLR_MIRRORS], cache)
    n = 0
    with zipfile.ZipFile(z) as zf:
        for m in zf.infolist():
            if m.filename.endswith(".wav") and "/pointsource_noises/" not in m.filename:  # MUSAN dupes
                dst = out / m.filename
                if not dst.exists():
                    zf.extract(m, out)
                n += 1
    log_source(_sources_root(out), source="RIRS_NOISES (OpenSLR 28)", url=str(z), license="Apache 2.0",
               files=n, bytes=z.stat().st_size, dest=str(out / "RIRS_NOISES"),
               notes="pointsource_noises skipped (MUSAN duplicates)")
    if not a.keep_archive and not a.archive:
        z.unlink()
    print(f"rirs: {n} wav files -> {out / 'RIRS_NOISES'}")


def noise_category(name: str) -> str:
    """'door_Freesound_validated_145210_10.wav' -> 'door' (DNS file naming)."""
    base = os.path.basename(name)
    for tag in ("_Freesound", "_AudioSet", "_audioset", "_freesound"):
        if tag in base:
            return base.split(tag)[0]
    return base.rsplit("_", 1)[0]


def cmd_dns(a):
    import re
    out = Path(a.out) / "dns_noise"
    inc = re.compile(a.include, re.I) if a.include else None
    for part in a.parts:
        if part not in DNS_PARTS:
            raise SystemExit(f"unknown part {part}; choose from {DNS_PARTS}")
        url = f"{DNS_BASE}/noise_fullband/datasets_fullband.noise_fullband.{part}.tar.bz2"
        print(f"dns {part}: streaming whole part, keeping ~{a.keep_frac:.0%} by hash (bz2: ~10-30 MB/s)")
        want = lambda n: (n.lower().endswith(".wav") and keep_by_hash(n, a.keep_frac)
                          and (inc is None or inc.search(noise_category(n))))
        files, nbytes = stream_extract_tar(lambda: url, out / part, "r|bz2", want,
                                           max_files=a.max_files or None, strip=a.strip)
        cats = Counter(noise_category(str(p)) for p in (out / part).rglob("*.wav"))
        if a.max_files and files >= a.max_files:
            print("  WARNING: stopped at --max-files. The archive is grouped by category, so this "
                  "sample is biased toward the categories stored first. Prefer --keep-frac without a cap.")
        lic = "CC0 (Freesound subset)" if part.startswith("freesound") else "CC BY 4.0 (AudioSet)"
        log_source(_sources_root(Path(a.out)), source=f"DNS Challenge 5 noise {part}", url=url, license=lic,
                   files=files, bytes=nbytes, dest=str(out / part),
                   notes=f"keep_frac={a.keep_frac} max_files={a.max_files} include={a.include} "
                         f"categories={len(cats)}")
        print(f"dns {part}: {files} files, {nbytes / 2**30:.2f} GB, {len(cats)} categories; top: "
              + ", ".join(f"{k} {v}" for k, v in cats.most_common(12)))


def mdc_request(path: str, key: str | None, method="GET") -> dict:
    h = dict(UA, Accept="application/json")
    if key:
        h["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(f"{MDC_API}{path}", headers=h, method=method,
                                 data=b"{}" if method == "POST" else None)
    if method == "POST":
        req.add_header("Content-Type", "application/json")
    try:
        return json.load(urllib.request.urlopen(req, timeout=60))
    except urllib.error.HTTPError as e:
        hint = {401: "API key missing/invalid (create one at mozilladatacollective.com/profile/credentials)",
                403: "terms not accepted on the website, profile incomplete, or access not approved",
                402: "paid dataset", 429: "daily download limit reached (7/day, resets 00:00 UTC)"}.get(e.code, "")
        raise SystemExit(f"MDC {method} {path} -> HTTP {e.code}. {hint}")


def cmd_mdc(a):
    key = os.environ.get("MDC_API_KEY")
    if not key and not a.archive:
        raise SystemExit("set MDC_API_KEY (and accept the dataset terms on the MDC website first)")
    info = mdc_request(f"/datasets/{a.dataset}", None)
    info = info.get("dataset", info)
    size, lic = int(info.get("sizeBytes") or 0), info.get("licenseAbbreviation") or info.get("license")
    print(f"{info.get('name')}: {size / 2**30:.1f} GB, licence {lic}, paid={info.get('isPaid')}")
    if info.get("isPaid"):
        raise SystemExit("paid dataset: needs a purchase decision (Wilson)")
    frac = a.keep_frac
    if frac is None:
        est = max(1, size // a.avg_clip_bytes)  # CV MP3 clips average ~35-40 KB
        frac = min(1.0, a.target_clips / est)
        print(f"  ~{est:,} clips in archive -> keep_frac {frac:.4f} for ~{a.target_clips:,} clips "
              f"(+ all .tsv metadata); validation filtering happens in build_manifest")

    def url_factory():
        if a.archive:
            return a.archive
        r = mdc_request(f"/datasets/{a.dataset}/download", key, method="POST")
        return r["downloadUrl"]

    out = Path(a.out)
    want = lambda n: n.endswith(".tsv") or (n.lower().endswith(".mp3") and keep_by_hash(n, frac))
    files, nbytes = stream_extract_tar(url_factory, out, "r|gz", want)
    (out / ".complete").write_text(f"{files} files" + chr(10))   # notebook re-runs check this, not the folder
    log_source(_sources_root(out), source=f"MDC {info.get('name')} ({a.dataset})",
               url=f"https://mozilladatacollective.com/datasets/{a.dataset}", license=lic,
               files=files, bytes=nbytes, dest=str(out), notes=f"keep_frac={frac:.4f}")
    tsv = sorted(out.rglob("validated.tsv"))
    print(f"mdc: {files} files ({nbytes / 2**30:.2f} GB) -> {out}")
    if tsv:
        print(f"  validated.tsv: {tsv[0]}\n  next: python -m training.data.build_manifest cv --tsv {out} ...")


def cmd_local(a):
    """QI local noise: any readable format -> 16 kHz mono 16-bit, cut into segments,
    near-silent segments dropped. Original files are never modified."""
    import numpy as np
    import soundfile as sf
    from training.simulate.telephony import resample, to_mono_float

    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = [p for p in sorted(src.rglob("*")) if p.suffix.lower() in AUDIO_EXT]
    n_seg = n_bad = 0
    for p in files:
        try:
            x, sr = sf.read(p, dtype="float32", always_2d=False)
        except Exception as e:
            print(f"  unreadable, skipped: {p.name} ({e})")
            n_bad += 1
            continue
        x = resample(to_mono_float(x), sr, a.sr)
        L = int(a.segment_sec * a.sr)
        for i, s in enumerate(range(0, len(x), L)):  # last partial segment kept if >= half length
            seg = x[s:s + L]
            if len(seg) < L // 2 or 20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-10) < a.min_dbfs:
                continue
            sf.write(out / f"{p.stem}_{i:03d}.wav", seg, a.sr, subtype="PCM_16")
            n_seg += 1
    log_source(_sources_root(out), source="Quantum Intelligence local noise", url=str(src),
               license="QI internal (consented recordings)", files=n_seg, bytes=0, dest=str(out),
               notes=f"{len(files)} source files, {n_bad} unreadable")
    print(f"local: {len(files)} files -> {n_seg} segments of {a.segment_sec:g}s -> {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("musan")
    m.add_argument("--archive", help="use a local musan.tar.gz instead of downloading")
    m.set_defaults(fn=cmd_musan)
    r = sub.add_parser("rirs")
    r.add_argument("--archive")
    r.add_argument("--cache", help="where to keep the zip while extracting (e.g. Drive)")
    r.add_argument("--keep-archive", action="store_true")
    r.set_defaults(fn=cmd_rirs)
    d = sub.add_parser("dns")
    d.add_argument("--parts", nargs="+", default=["freesound_000", "audioset_000"])
    d.add_argument("--keep-frac", type=float, default=0.35,
                   help="fraction kept by hash over the WHOLE part (representative categories)")
    d.add_argument("--max-files", type=int, default=0,
                   help="optional cap per part (stops the stream early, biases categories)")
    d.add_argument("--include", default=None,
                   help="regex on noise category, e.g. 'traffic|car|bus|engine|crowd|babble|street|wind|rain|music'")
    d.add_argument("--strip", type=int, default=0, help="leading path components to drop")
    d.set_defaults(fn=cmd_dns)
    c = sub.add_parser("mdc")
    c.add_argument("--dataset", required=True, help="MDC dataset id or slug")
    c.add_argument("--name", default="")
    c.add_argument("--target-clips", type=int, default=20000)
    c.add_argument("--keep-frac", type=float, default=None, help="overrides --target-clips")
    c.add_argument("--avg-clip-bytes", type=int, default=38000)
    c.add_argument("--archive", help="local .tar.gz instead of the API download")
    c.set_defaults(fn=cmd_mdc)
    lo = sub.add_parser("local")
    lo.add_argument("--src", required=True)
    lo.add_argument("--sr", type=int, default=16000)
    lo.add_argument("--segment-sec", type=float, default=10.0)
    lo.add_argument("--min-dbfs", type=float, default=-60.0)
    lo.set_defaults(fn=cmd_local)
    for p in (m, r, d, c, lo):
        p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
