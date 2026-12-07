import csv

import numpy as np
import pytest
import soundfile as sf

from training.eval import draft_transcripts as DT
from training.eval.evaluate import items_from_manifest


def _setup(tmp_path, n=2):
    (tmp_path / "audio").mkdir()
    with open(tmp_path / "m.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=DT.MANIFEST_FIELDS)
        w.writeheader()
        for i in range(n):
            sf.write(tmp_path / "audio" / f"c{i}.wav", 0.1 * np.ones(8000 * (i + 1), np.float32), 8000)
            w.writerow({"id": f"c{i}", "noisy": f"audio/c{i}.wav"})
    return tmp_path / "m.csv"


def fake(x16, lang):
    assert lang is None                                      # empty lang -> auto-detect
    return [(0.0, 1.0, "habari"), (1.0, 2.0, "ya leo")], "sw", 0.97


def test_draft_then_finalize_roundtrip(tmp_path):
    m = _setup(tmp_path)
    d = DT.draft(m, fake, "fake", log=lambda *_: None)
    rows = list(csv.DictReader(open(d, encoding="utf-8-sig")))
    assert [r["transcript"] for r in rows] == ["habari ya leo"] * 2
    assert all(r["reviewed"] == "no" and r["lang"] == "sw" for r in rows)
    segs = list(csv.DictReader(open(tmp_path / "m_segments.csv", encoding="utf-8-sig")))
    assert len(segs) == 4 and segs[1]["start"] == "0:01.0"

    with pytest.raises(SystemExit, match="not reviewed"):     # uncorrected draft is refused
        DT.finalize(m, log=lambda *_: None)

    rows[0]["transcript"] = "habari za leo"                    # human correction
    for r in rows:
        r["reviewed"] = "yes"
    DT._write(d, rows, DT.DRAFT_FIELDS, excel=True)           # saved again "from Excel" (BOM)
    DT.finalize(m, log=lambda *_: None)
    items = items_from_manifest(m)
    assert items[0].transcript == "habari za leo" and items[0].lang == "sw"
    assert items[1].noisy.endswith("c1.wav")


def test_draft_does_not_overwrite_corrections(tmp_path):
    m = _setup(tmp_path, 1)
    DT.draft(m, fake, "fake", log=lambda *_: None)
    with pytest.raises(SystemExit, match="overwrite"):
        DT.draft(m, fake, "fake", log=lambda *_: None)


def test_manifest_with_excel_bom_loads(tmp_path):
    m = _setup(tmp_path, 1)
    m.write_text(m.read_text(encoding="utf-8"), encoding="utf-8-sig")
    assert items_from_manifest(m)[0].id == "c0"
