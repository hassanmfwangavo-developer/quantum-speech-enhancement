"""Example of startup-owned local ASR injection; no remote client or model download."""
from audio_pipeline import AudioPipeline, PipelineConfig


def recognize_pair(samples_8000hz, local_asr):
    """local_asr(audio, sample_rate) must use identical frozen settings for both calls.

    The owner retains audio and returned hypotheses privately; do not log them.
    This example has not run against Quantum's production recognizer.
    """
    result = AudioPipeline(PipelineConfig(model="rnnoise", fail_safe=False)).process_array(samples_8000hz)
    if result.metadata["fallback"]:
        raise RuntimeError("Neural enhancement unavailable")
    return {"raw_hypothesis": local_asr(samples_8000hz, 8000),
            "enhanced_hypothesis": local_asr(result.audio, 8000),
            "enhancement_metadata": result.metadata}
