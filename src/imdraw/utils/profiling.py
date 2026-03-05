from __future__ import annotations

from contextlib import contextmanager
from time import perf_counter
from typing import Iterator


@contextmanager
def timed() -> Iterator[callable]:
    start = perf_counter()
    out = {"seconds": 0.0}
    try:
        yield out
    finally:
        out["seconds"] = perf_counter() - start

