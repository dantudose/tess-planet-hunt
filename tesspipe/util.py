"""Small utilities: hard wall-clock timeouts for network-bound stages.

Calibration run 2 hung for 8 h inside a MAST target-pixel-file request that never
returned (2026-11-28). Every network stage now runs under a SIGALRM deadline.
Works in the main thread of a process (the pipeline and each scan worker).
"""
from __future__ import annotations

import contextlib
import signal


class StageTimeout(Exception):
    pass


@contextlib.contextmanager
def deadline(seconds: int, what: str = "stage"):
    """Nesting-aware: an inner deadline never extends or cancels an outer one."""
    import time
    def _handler(signum, frame):
        raise StageTimeout(f"{what} exceeded {seconds}s")
    start = time.monotonic()
    prev_remaining = signal.alarm(0)            # outer alarm (0 = none)
    old = signal.signal(signal.SIGALRM, _handler)
    mine = int(seconds)
    if prev_remaining and prev_remaining <= mine:
        # the outer deadline is sooner: keep the outer handler in charge
        signal.signal(signal.SIGALRM, old)
        signal.alarm(prev_remaining)
        try:
            yield
        finally:
            pass
        return
    signal.alarm(mine)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
        if prev_remaining:
            left = prev_remaining - (time.monotonic() - start)
            signal.alarm(max(1, int(left)))


def set_network_timeouts(seconds: int = 120):
    """Per-request socket timeouts for astroquery services (in addition to stage deadlines)."""
    import socket
    socket.setdefaulttimeout(seconds)
    try:
        from astroquery.mast import conf as mconf
        mconf.timeout = seconds
    except Exception:
        pass
    try:
        from astroquery.vizier import conf as vconf
        vconf.timeout = seconds
    except Exception:
        pass


def retry(fn, tries: int = 4, backoff: float = 15.0, what: str = "request", log=print):
    """Call fn() with retries and linear back-off for flaky archive connections.
    StageTimeout is never retried (the stage deadline must win)."""
    import time
    last = None
    for k in range(tries):
        try:
            return fn()
        except StageTimeout:
            raise
        except Exception as ex:
            last = ex
            if k < tries - 1:
                log(f"    {what} failed ({str(ex)[:100]}); retry {k + 1}/{tries - 1} in {backoff * (k + 1):.0f}s")
                time.sleep(backoff * (k + 1))
    raise last
