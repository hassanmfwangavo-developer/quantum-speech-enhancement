# Inactive training handoff

The optional WER-aware training script and notebook in this folder were prepared
before the revised supplier priorities. They have not trained a checkpoint.

As of December 4, Claverfred owns zero-lookahead Run B in cell 20 of his Colab
notebook. Do not launch a competing training or ONNX-export job. Our active work
is the stateful CPU adapter in `audio_pipeline/denoisers/deepfilter_stream.py`.

The optional notebook has guarded local dry-run evidence only. Full Colab
execution and notebook visual inspection have not been performed. Its code is
preserved for coordination, not presented as a completed experiment. Any future
training requires Claverfred's coordination and approved development data. The
five Quantum final evaluation clips must never enter training or selection.
