"""Coarse-grained progress through Python logging."""

import logging


def log_progress(iterable, *, logger, total=None, disable=False):
    """Yield the original items and log periodic updates for long loops."""
    if disable or not logger.isEnabledFor(logging.INFO):
        yield from iterable
        return

    interval = max(1, (total + 9) // 10) if total is not None else 100
    for completed, item in enumerate(iterable, start=1):
        yield item
        if completed == total or completed % interval == 0:
            if total is None:
                logger.info("Processed %d items", completed)
            else:
                logger.info("Processed %d of %d items", completed, total)
