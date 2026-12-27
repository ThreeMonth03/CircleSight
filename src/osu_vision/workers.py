"""Worker processes that never outlive the program that started them."""

import os
import threading
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context, parent_process

import cv2
import torch


def _follow_parent() -> None:
    """Leave the terminal's group, and end when the main program is gone.

    Ctrl+C then reaches the main program only, which can save and finish. A
    killed program cannot clean up, so each worker watches for that itself.
    """
    os.setsid()
    parent = parent_process()

    def watch() -> None:
        if parent is not None:
            parent.join()
            os._exit(1)

    threading.Thread(target=watch, daemon=True).start()


def _begin(prepare: Callable | None, given: tuple) -> None:
    _follow_parent()
    # There is a worker for each processor already: more threads only wait.
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if prepare is not None:
        prepare(*given)


def worker_pool(
    workers: int, prepare: Callable | None = None, *given
) -> ProcessPoolExecutor:
    """Processes started afresh, so they inherit no CUDA state.

    Each first calls `prepare` with what is `given`.
    """
    return ProcessPoolExecutor(
        workers,
        mp_context=get_context("spawn"),
        initializer=_begin,
        initargs=(prepare, given),
    )
