"""Optional official Rust executable adapter: whole-file only, not streaming."""
import os
from pathlib import Path
import subprocess
import tempfile
import wave
import numpy as np
from ..exceptions import ModelUnavailable
from ..ingestion import write_wav, read_wav
from ..config import PipelineConfig
from ..control import ProcessingControl


class DeepFilterFile:
    def __init__(self,path=None):
        suffix=".exe" if os.name=="nt" else ""
        self.path=Path(path or os.environ.get("QUANTUM_DEEPFILTER_BINARY",Path(__file__).resolve().parents[2]/"models"/("deep-filter"+suffix)))
        if not self.path.is_file():
            raise ModelUnavailable("Install official deep-filter 0.5.6 binary; see models/README.md")

    def get_metadata(self):
        return {"name":"deepfilter","version":"0.5.6","model":"embedded DeepFilterNet3", "neural":True,
                "sample_rate":48000,"frame_size":480,"streaming":False,"algorithmic_delay_ms":30.0,
                "algorithmic_delay_status":"derived from binary -D removing 1440 samples; runtime reports lookahead 2; no live stream verified"}

    def process_audio(self,x,control=None):
        control=control or ProcessingControl(120)
        control.check()
        with tempfile.TemporaryDirectory(prefix="quantum-df-") as temp:
            # The official -D option removes 1440 leading samples without
            # replacing the tail. Supply 4 hops of zero context before slicing.
            root=Path(temp); write_wav(root/"input.wav",np.pad(x,(0,1920)),48000)
            env=os.environ.copy(); env.update({"OMP_NUM_THREADS":"1","RAYON_NUM_THREADS":"1"})
            try:
                proc=subprocess.Popen([str(self.path.resolve()),"-D","-o",str(root/"out"),str(root/"input.wav")],
                                      stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=env,
                                      creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            except OSError as exc: raise ModelUnavailable(f"Cannot launch DeepFilterNet: {exc}") from exc
            try:
                while True:
                    control.check()
                    try:
                        stdout,stderr=proc.communicate(timeout=min(.1,max(.001,control.remaining)))
                        break
                    except subprocess.TimeoutExpired: continue
            finally:
                if proc.poll() is None:
                    proc.kill(); proc.communicate()
            control.check()
            files=list((root/"out").glob("*.wav"))
            if proc.returncode or len(files)!=1:
                raise ModelUnavailable(f"DeepFilterNet failed ({proc.returncode}): {stderr[-500:]}")
            # Internal padded output may be slightly longer than the public
            # duration limit; validate it against the bounded padded input.
            with wave.open(str(files[0]),'rb') as wav:
                if (wav.getframerate(),wav.getnchannels(),wav.getsampwidth())!=(48000,1,2) or wav.getnframes()>len(x)+1920:
                    raise ModelUnavailable("Unexpected DeepFilterNet WAV format/size")
                raw=wav.readframes(wav.getnframes())
            y=np.frombuffer(raw,dtype='<i2').astype(np.float32)/32768
            if len(y)<len(x):
                raise ModelUnavailable("DeepFilterNet output shorter than input after delay compensation")
            return y[:len(x)]
