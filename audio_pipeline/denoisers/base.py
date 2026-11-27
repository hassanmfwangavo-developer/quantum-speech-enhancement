from abc import ABC, abstractmethod
import numpy as np


class Denoiser(ABC):
    sample_rate = 48000
    frame_size = 480
    delay_samples = 0
    name = "abstract"
    version = "1"
    neural = False
    delay_status = "documented"

    def initialize(self):
        return self

    @abstractmethod
    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """Consume exactly frame_size normalized float samples."""

    def reset(self):
        pass

    def flush(self):
        # The session drains known model delay with zero frames, then closes.
        return np.empty(0, np.float32)

    def close(self):
        pass

    def get_metadata(self):
        return {"name":self.name,"version":self.version,"neural":self.neural,
                "sample_rate":self.sample_rate,"frame_size":self.frame_size,
                "algorithmic_delay_ms":1000*self.delay_samples/self.sample_rate,
                "algorithmic_delay_status":self.delay_status,"streaming":True}
