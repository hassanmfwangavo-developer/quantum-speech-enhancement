import subprocess
import sys
import pytest
import numpy as np
from audio_pipeline.control import ProcessingControl,ProcessingTimeout
from audio_pipeline.denoisers.deepfilter import DeepFilterFile


@pytest.mark.mock
def test_deepfilter_deadline_kills_and_reaps_owned_subprocess(tmp_path,monkeypatch):
    original=subprocess.Popen;children=[]
    def sleeping_process(argv,**kwargs):
        child=original([sys.executable,'-c','import time;time.sleep(10)'],**kwargs)
        children.append(child);return child
    monkeypatch.setattr(subprocess,'Popen',sleeping_process)
    placeholder=tmp_path/'mock.exe';placeholder.write_bytes(b'placeholder, not a neural binary')
    with pytest.raises(ProcessingTimeout):
        DeepFilterFile(placeholder).process_audio(np.zeros(480,np.float32),control=ProcessingControl(.05))
    assert len(children)==1 and children[0].poll() is not None
