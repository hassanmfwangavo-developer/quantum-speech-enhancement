"""Reproduce the pinned Windows development DLL using an existing approved portable compiler.

No compiler download, installation, PATH change or remote Git command occurs. Source
retrieval is a separate explicit option. Run only after approving local tool use.
"""
import argparse
import hashlib
import json
import platform
import re
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path
from time import perf_counter_ns

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from audio_pipeline.denoisers.rnnoise_legacy import NATIVE_SHA256, SOURCE_COMMIT

ARCHIVE_SHA256 = '3a0ed1e8799a2f8ce2a6e6290a9ff22e6906f8227865911fb7ddedc3cc14cb0c'
STACK_SHA256 = '968cff3a1f91e64c8e1fbc1d95298418569d8a462d593f04ed1df42ceffbe112'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda: file.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--zig-directory', required=True)
    parser.add_argument('--zig-archive', required=True, help='Publisher-verified original0.15.2 ZIP')
    parser.add_argument('--source-directory', default='work/latency-rescue/legacy-source')
    parser.add_argument('--output-directory', default='work/latency-rescue/reproduced-build')
    parser.add_argument('--fetch-source', action='store_true', help='Explicit HTTPS retrieval of only the pinned source manifest')
    parser.add_argument('--approved-local-tool-use', action='store_true', required=True)
    args = parser.parse_args()
    if (platform.system(), platform.machine()) != ('Windows', 'AMD64'):
        parser.error('This exact build recipe is verified only on WindowsAMD64')
    source = Path(args.source_directory).resolve()
    out = Path(args.output_directory).resolve()
    # Confine compiler products and upstream weight source to ignored project work.
    work = (ROOT/'work').resolve()
    for folder in (source, out):
        if folder == work or not folder.is_relative_to(work):
            parser.error('Source/output directories must be child directories of ignored project work/')
    manifest = json.loads((ROOT/'handoff/model/legacy-source-manifest.json').read_text())
    if manifest['commit'] != SOURCE_COMMIT:
        raise RuntimeError('Source manifest commit differs from adapter')
    for item in manifest['files']:
        target = source/item['path']
        if not target.resolve().is_relative_to(source):
            raise RuntimeError('Invalid manifest path')
        if args.fetch_source and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://raw.githubusercontent.com/xiph/rnnoise/{SOURCE_COMMIT}/{item['path']}"
            with urllib.request.urlopen(url, timeout=30) as response:
                data = response.read(item['bytes']+1)
            blob = hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
            if len(data) != item['bytes'] or hashlib.sha256(data).hexdigest() != item['sha256'] or blob != item['git_blob']:
                raise RuntimeError('Pinned upstream source identity mismatch')
            target.write_bytes(data)
        if not target.is_file() or target.stat().st_size != item['bytes'] or sha(target) != item['sha256']:
            raise RuntimeError(f"Missing or altered pinned source: {item['path']}")
    archive = Path(args.zig_archive).resolve()
    zig = Path(args.zig_directory).resolve()/'zig.exe'
    lib = zig.parent/'lib'
    if archive.stat().st_size != 92614574 or sha(archive) != ARCHIVE_SHA256:
        raise RuntimeError('Compiler archive publisher checksum/size mismatch')
    with zipfile.ZipFile(archive) as bundle:
        compiler = bundle.read('zig-x86_64-windows-0.15.2/zig.exe')
    if hashlib.sha256(compiler).hexdigest() != sha(zig):
        raise RuntimeError('Compiler executable differs from verified archive')
    runtime_source = lib/'compiler_rt/stack_probe.zig'
    if sha(runtime_source) != STACK_SHA256:
        raise RuntimeError('Toolchain stack probe source differs from pinned distribution')
    out.mkdir(parents=True, exist_ok=True)
    commands = []
    def run(args):
        command = [str(zig), *map(str, args)]
        commands.append(command)
        subprocess.run(command, cwd=source, check=True, capture_output=True, timeout=15,
                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    process = psutil.Process()
    old = process.cpu_affinity()
    process.cpu_affinity([min(old)])
    try:
        start = perf_counter_ns()
        objects = []
        for filename in ('denoise.c', 'rnn.c', 'rnn_data.c', 'rnn_reader.c', 'pitch.c', 'kiss_fft.c', 'celt_lpc.c'):
            obj = out/(Path(filename).stem+'.obj')
            run(['clang', '-cc1', '-triple', 'x86_64-w64-windows-gnu', '-fdeclspec', '-fms-extensions', '-fgnuc-version=4.2.1',
                 '-ferror-limit', '8', '-O2', '-std=gnu99', '-ffp-contract=off', '-fno-builtin-sin', '-fno-builtin-cos', '-emit-obj',
                 '-DCOMPILE_OPUS', '-DRNNOISE_BUILD', '-DDLL_EXPORT', '-D__USE_MINGW_ANSI_STDIO=0', '-D__MSVCRT_VERSION__=0x700',
                 '-isystem', lib/'include', '-isystem', lib/'libc/include/any-windows-any', '-isystem', lib/'libc/include/x86_64-windows-gnu',
                 '-Iinclude', '-Isrc', '-o', obj, 'src/'+filename])
            objects.append(obj)
        # Preserve approved compiler runtime stack probing; remove Zig syntax escaping only.
        function = runtime_source.read_text().split('fn win_probe_stack_only()', 1)[1]
        assembly = re.search(r'\.x86_64 => \{\s+asm volatile \((.*?)\n\s+\);', function, re.S).group(1)
        lines = [line.split(r'\\', 1)[1].replace('%%', '%').strip() for line in assembly.splitlines() if r'\\' in line]
        asm = out/'stack_probe.S'
        asm.write_text('.text\n.globl ___chkstk_ms\n.p2align 4\n___chkstk_ms:\n'+'\n'.join(lines)+'\n')
        run(['clang', '-cc1as', '-triple', 'x86_64-w64-windows-gnu', '-filetype', 'obj', '-o', out/'stack_probe.obj', asm])
        objects.append(out/'stack_probe.obj')
        exports = ['calloc','malloc','free','memset','memcpy','memmove','fopen','fclose','fscanf','printf','fprintf','fread','fwrite','puts',
                   '__iob_func','_assert','abort','sin','cos','sqrt','exp','atan2','floor','pow','tanh','log','log10','ceil',
                   'sqrtf','sinf','cosf','expf','logf','tanhf','powf','floorf','ceilf','lrintf']
        definitions = out/'msvcrt.def'
        definitions.write_text('LIBRARY msvcrt.dll\nEXPORTS\n'+'\n'.join(exports)+'\n')
        run(['dlltool', '-m', 'i386:x86-64', '-d', definitions, '-l', out/'msvcrt.lib'])
        binary = out/'rnnoise_legacy.dll'
        run(['lld-link', '/dll', '/noentry', '/nodefaultlib', '/timestamp:0', '/out:'+str(binary), *objects, out/'msvcrt.lib'])
        if sha(binary) != NATIVE_SHA256:
            raise RuntimeError('Build differs from verified runtime; do not provision or load it')
        report = {'native_sha256': sha(binary), 'native_bytes': binary.stat().st_size, 'source_commit': SOURCE_COMMIT,
                  'compiler_archive_sha256': ARCHIVE_SHA256, 'stack_probe_source_sha256': STACK_SHA256,
                  'affinity': process.cpu_affinity(), 'commands': commands, 'elapsed_seconds': (perf_counter_ns()-start)/1e9,
                  'exact_verified_build_reproduced': True, 'commercial_approval': False}
        (out/'reproduction.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps({k:v for k,v in report.items() if k != 'commands'}, indent=2))
    finally:
        process.cpu_affinity(old)


if __name__ == '__main__':
    main()
