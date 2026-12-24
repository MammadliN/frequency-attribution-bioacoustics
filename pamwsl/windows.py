"""Window grid of model inputs with a fixed native length."""

from __future__ import annotations

import math
from typing import List, Tuple

TAIL_TOLERANCE_S = 0.05             # see make_grid
EPS = 1e-9


def make_grid(duration: float, length: float, tail_tolerance: float = TAIL_TOLERANCE_S) -> List[Tuple[float, float]]:
    """Non-overlapping windows [k*L, (k+1)*L) for k = 0 .. floor(D/L)-1 (hop = window length).

    The AnuraSet recordings are 59.989 s long (1,510 of 1,612), i.e. 11 ms short of 60 s, so a
    plain grid would drop the last window (up to 10 s of audio and its calls). If the remaining
    tail is at least L - tail_tolerance long, one more window is placed at [D - L, D] (ending
    exactly at the end of the file); it overlaps its neighbour by < tail_tolerance (11 ms for the
    59.989-s files). A shorter tail is dropped. No window is ever padded or extends past the file.
    tail_tolerance = 0 gives strictly non-overlapping windows.
    """
    if length <= 0 or duration <= 0:
        raise ValueError("length and duration must be positive")
    n = int(math.floor(duration / length + EPS))
    out = [(round(k * length, 6), round((k + 1) * length, 6)) for k in range(n)]
    tail = duration - n * length
    if n >= 1 and tail > EPS and tail >= length - tail_tolerance - EPS:
        out.append((duration - length, duration))
    elif n == 0 and duration >= length - EPS:
        out.append((0.0, round(length, 6)))
    for s, e in out:
        assert -EPS <= s and e <= duration + 1e-6 and abs((e - s) - length) < 1e-6, (s, e, duration, length)
    return out
