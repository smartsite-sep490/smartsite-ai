"""Runtime-owned prediction thread, separate from capture and delivery I/O."""

import asyncio
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar, copy_context

_executor: ContextVar[ThreadPoolExecutor | None] = ContextVar("inference_executor", default=None)


@contextmanager
def inference_execution() -> Iterator[None]:
    """Keep provider thread-local CUDA workspaces bounded to one runtime thread."""
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="smartsite-inference") as executor:
        token = _executor.set(executor)
        try:
            yield
        finally:
            _executor.reset(token)


async def run_prediction[T](operation: Callable[[], T]) -> T:
    executor = _executor.get()
    if executor is None:
        return await asyncio.to_thread(operation)
    context = copy_context()
    return await asyncio.get_running_loop().run_in_executor(executor, context.run, operation)
