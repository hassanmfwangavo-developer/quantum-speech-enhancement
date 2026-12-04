"""One bounded isolated file-inference worker; cached weights are not streaming state."""
import atexit
import json
import os
from pathlib import Path
import queue
import subprocess
import threading
from ..exceptions import ModelUnavailable

ROOT=Path(__file__).resolve().parents[2]
_lock=threading.Lock()
_process=None
_messages=None


def _stop():
    global _process,_messages
    process=_process;_process=None;_messages=None
    if process is not None:
        if process.poll() is None:
            try:process.terminate()
            except OSError:pass
            try:process.wait(timeout=3)
            except subprocess.TimeoutExpired:process.kill();process.wait(timeout=3)
        for file in (process.stdin,process.stdout):
            if file is not None:
                try:file.close()
                except OSError:pass


def shutdown_worker():
    with _lock:_stop()


def _receive(control):
    while True:
        control.check()
        try:message=_messages.get(timeout=min(.1,max(.001,control.remaining)))
        except queue.Empty:continue
        if not isinstance(message,dict) or message.get('error'):
            raise ModelUnavailable('Supplier worker failed: '+str(message.get('error','invalidmessage') if isinstance(message,dict) else 'invalidmessage')[:500])
        return message


def run_file(python,input_path,output_path,control):
    global _process,_messages
    acquired=False
    try:
        while not acquired:
            control.check();acquired=_lock.acquire(timeout=min(.1,max(.001,control.remaining)))
        if _process is None or _process.poll() is not None:
            _stop()
            env=os.environ.copy();env.update({'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
                'RAYON_NUM_THREADS':'1','TORCH_FORCE_WEIGHTS_ONLY_LOAD':'1','CUDA_VISIBLE_DEVICES':'','HF_HUB_OFFLINE':'1'})
            _messages=queue.Queue(maxsize=2)
            _process=subprocess.Popen([str(python),str(ROOT/'scripts/supplier_file_worker.py'),'--serve'],cwd=ROOT,
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,bufsize=1,env=env,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            process=_process;messages=_messages
            def reader():
                try:
                    while True:
                        line=process.stdout.readline(65537)
                        if not line:
                            messages.put({'error':'Worker output closed'},timeout=1);break
                        if len(line)>65536:raise ValueError('Worker protocol size exceeded')
                        messages.put(json.loads(line),timeout=1)
                except (OSError,ValueError,queue.Full) as exc:
                    try:messages.put({'error':type(exc).__name__},timeout=.1)
                    except queue.Full:pass
            threading.Thread(target=reader,daemon=True).start()
            if not _receive(control).get('ready'):raise ModelUnavailable('Supplier worker did not initialize')
        _process.stdin.write(json.dumps({'input':str(input_path),'output':str(output_path)})+'\n');_process.stdin.flush()
        result=_receive(control)
        if result.get('ok') is not True:raise ModelUnavailable('Supplier worker did not complete file inference')
        return result
    except (OSError,ValueError) as exc:
        if acquired:_stop()
        raise ModelUnavailable('Supplier worker transport failed') from exc
    except BaseException:
        if acquired:_stop()
        raise
    finally:
        if acquired:_lock.release()


atexit.register(shutdown_worker)
