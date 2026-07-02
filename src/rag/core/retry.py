import time
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


def with_retry(func: Callable[[], T], *, retries: int = 1, delay_seconds: float = 1.0) -> T:
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            return func()
        except Exception as exc:
            last_error = exc
            if attempt >= retries:
                break
            time.sleep(delay_seconds)
    assert last_error is not None
    raise last_error
