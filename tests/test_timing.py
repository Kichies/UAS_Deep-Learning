import torch

from denoise.models.dncnn import DnCNN
from denoise.timing import cpu_inference_time


def test_timing_keys_and_thread_restore():
    before = torch.get_num_threads()
    r = cpu_inference_time(DnCNN(depth=3, width=8), size=(32, 32), threads=1, warmup=1, runs=3)
    assert set(r) == {"median_ms", "p90_ms", "threads", "cpu"} and r["median_ms"] > 0
    assert r["threads"] == 1 and r["p90_ms"] >= r["median_ms"]
    assert isinstance(r["cpu"], str) and r["cpu"]
    assert torch.get_num_threads() == before
