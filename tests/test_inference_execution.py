import asyncio
import threading
from contextvars import ContextVar

from smartsite_ai.inference.execution import inference_execution, run_prediction


def test_runtime_predictions_share_one_thread_and_preserve_context():
    value = ContextVar("test-value", default="missing")

    async def scenario():
        value.set("camera")
        with inference_execution():
            rows = await asyncio.gather(
                *(run_prediction(lambda: (threading.get_ident(), value.get())) for _ in range(12))
            )
        assert len({row[0] for row in rows}) == 1
        assert {row[1] for row in rows} == {"camera"}
        assert rows[0][0] != threading.get_ident()

    asyncio.run(scenario())


def test_runtime_prediction_thread_is_released_and_restores_outer_scope():
    async def scenario():
        with inference_execution():
            outer = await run_prediction(threading.current_thread)
            with inference_execution():
                inner = await run_prediction(threading.current_thread)
            assert inner is not outer
            assert not inner.is_alive()
            assert await run_prediction(threading.current_thread) is outer
        assert not outer.is_alive()

    asyncio.run(scenario())


def test_prediction_exception_does_not_poison_next_call():
    async def scenario():
        with inference_execution():

            def fail():
                raise MemoryError("synthetic allocation failure")

            try:
                await run_prediction(fail)
            except MemoryError:
                pass
            else:
                raise AssertionError("prediction error was swallowed")
            assert await run_prediction(lambda: 42) == 42

    asyncio.run(scenario())
