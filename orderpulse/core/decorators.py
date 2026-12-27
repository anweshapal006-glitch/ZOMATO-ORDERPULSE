"""Reusable typed decorators for async retry, latency logging, and TTL caching."""

import asyncio
import functools
import random
import time
from collections.abc import Awaitable, Callable
from typing import Any, ParamSpec, TypeVar

from orderpulse.core.logging import get_logger

P = ParamSpec("P")
R = TypeVar("R")

logger = get_logger(__name__)


def async_retry_with_backoff(
    max_attempts: int = 3,
    base_delay: float = 0.5,
    jitter: bool = True,
    retry_on: tuple[type[Exception], ...] = (asyncio.TimeoutError, ConnectionError),
) -> Callable[[Callable[P, Awaitable[R]]], Callable[P, Awaitable[R]]]:
    """Retry an async function with exponential backoff and optional jitter.

    Args:
        max_attempts: Maximum number of attempts before re-raising.
        base_delay: Initial delay in seconds before the first retry.
        jitter: Whether to add random jitter to the backoff delay.
        retry_on: Tuple of exception types that trigger a retry.

    Returns:
        Decorated async callable with retry logic.
    """

    def decorator(fn: Callable[P, Awaitable[R]]) -> Callable[P, Awaitable[R]]:
        @functools.wraps(fn)
        async def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            for attempt in range(1, max_attempts + 1):
                try:
                    return await fn(*args, **kwargs)
                except retry_on as exc:
                    if attempt == max_attempts:
                        raise
                    delay = base_delay * (2 ** (attempt - 1))
                    if jitter:
                        delay += random.random() * delay
                    logger.warning(
                        "async_retry",
                        fn=fn.__name__,
                        attempt=attempt,
                        delay_s=round(delay, 3),
                        error=str(exc),
                    )
                    await asyncio.sleep(delay)
            raise RuntimeError("unreachable")

        return wrapper

    return decorator


def log_execution_latency(
    fn: Callable[P, Awaitable[R]],
) -> Callable[P, Awaitable[R]]:
    """Log the execution latency in milliseconds of an async function.

    Args:
        fn: Async function to wrap.

    Returns:
        Wrapped async function that logs execution latency.
    """

    @functools.wraps(fn)
    async def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        start = time.perf_counter()
        try:
            return await fn(*args, **kwargs)
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            logger.info(
                "execution_latency",
                fn=fn.__name__,
                latency_ms=round(elapsed_ms, 2),
            )

    return wrapper


def ttl_cache(
    ttl_seconds: int = 300,
) -> Callable[[Callable[P, Awaitable[R]]], Callable[P, Awaitable[R]]]:
    """Cache async function results in memory for ``ttl_seconds``.

    Args:
        ttl_seconds: Time-to-live for cached entries in seconds.

    Returns:
        Decorated async callable with an in-memory TTL cache.
    """

    def decorator(fn: Callable[P, Awaitable[R]]) -> Callable[P, Awaitable[R]]:
        cache: dict[tuple[Any, ...], tuple[float, R]] = {}

        @functools.wraps(fn)
        async def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            key = (args, tuple(sorted(kwargs.items())))
            now = time.monotonic()
            if key in cache:
                ts, val = cache[key]
                if now - ts < ttl_seconds:
                    return val
            result = await fn(*args, **kwargs)
            cache[key] = (now, result)
            return result

        return wrapper

    return decorator
