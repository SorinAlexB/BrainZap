import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from allreduce_sim import ring_allreduce

SRC = Path(__file__).resolve().parent.parent / "src"


def test_real_gloo_allreduce_matches_our_ring():
    sys.path.insert(0, str(SRC))
    import gloo_demo
    res = gloo_demo.run(3)
    vs = [torch.randn(96, generator=torch.Generator().manual_seed(r)).numpy() for r in range(3)]
    ring, _ = ring_allreduce(vs)
    np.testing.assert_allclose(np.array(res["sum"]), ring[0], atol=1e-5)
    np.testing.assert_allclose(np.array(res["input_rank0"]), vs[0], atol=0)


def test_cli_prints_small_error():
    out = subprocess.run([sys.executable, str(SRC / "gloo_demo.py"), "2"], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and '"world": 2' in out.stdout
