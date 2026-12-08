import io
import wave

import numpy as np
import pytest

from full_duplex_eot.tail_prosody import smoke, tail_details


def test_synthetic_contours_and_future_invariance():
    result = smoke()
    assert result["flat_st"] < 0.3
    assert result["glide_st"] > 3.0
    assert result["identical_with_changed_future"]


@pytest.mark.parametrize("start,end", [(-0.1, 0.2), (0.3, 0.2), (0, float("inf"))])
def test_invalid_source_spans(start, end):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setparams((1, 2, 8000, 0, "NONE", ""))
    buffer.seek(0)
    with wave.open(buffer, "rb") as reader, pytest.raises(ValueError, match="span"):
        tail_details(reader, start, end)


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_pcm_sample_widths(width):
    rate = 8000
    phase = np.arange(rate // 3) * (2 * np.pi * 170 / rate)
    values = (np.sin(phase) * (1 << (width * 8 - 2))).astype(np.int64)
    if width == 1:
        raw = (values + 128).astype("u1").tobytes()
    elif width == 3:
        raw = ((values[:, None] >> (8 * np.arange(3))) & 255).astype("u1").tobytes()
    else:
        raw = values.astype(f"<i{width}").tobytes()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setparams((1, width, rate, len(values), "NONE", ""))
        out.writeframes(raw)
    buffer.seek(0)
    with wave.open(buffer, "rb") as reader:
        result = tail_details(reader, 0, 0.3)
    assert result["change_st"] < 0.3
    assert result["voiced_fraction"] >= 0.95
