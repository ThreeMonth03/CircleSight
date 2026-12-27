"""Workers end with their program and do not get in each other's way."""

import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import torch

from osu_vision.workers import worker_pool

PROGRAM = """
import os, signal
from osu_vision.workers import worker_pool

if __name__ == "__main__":
    with worker_pool(1) as pool:
        print(pool.submit(os.getpid).result(), flush=True)
        os.kill(os.getpid(), signal.SIGKILL)
"""


def running(pid: int) -> bool:
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1]
    except FileNotFoundError:
        return False
    return state.split()[0] != "Z"


def test_workers_end_with_a_killed_program(tmp_path):
    program = tmp_path / "program.py"
    program.write_text(PROGRAM)
    source = Path(__file__).parents[1] / "src"
    result = subprocess.run(
        [sys.executable, program],
        env={**os.environ, "PYTHONPATH": str(source)},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    worker = int(result.stdout)
    for _ in range(100):
        if not running(worker):
            return
        time.sleep(0.05)
    os.kill(worker, 9)
    raise AssertionError("The worker outlived its program")


def test_a_worker_uses_one_thread():
    """Many workers with many threads each would keep each other waiting."""
    with worker_pool(1) as pool:
        assert pool.submit(torch.get_num_threads).result(timeout=60) == 1
        assert pool.submit(cv2.getNumThreads).result(timeout=60) == 1
