"""Regression test for `isopleth generate-data --regime gray_scott_2d`."""

import h5py
import numpy as np
from click.testing import CliRunner

from isopleth.cli import main
from isopleth.data.adapters import GRAY_SCOTT_REGIMES


def test_generate_gray_scott_writes_regime_parameters(tmp_path):
    result = CliRunner().invoke(
        main,
        [
            "generate-data",
            "--regime", "gray_scott_2d",
            "--resolution", "16",
            "--trajectories", "6",
            "--steps", "3",
            "--output-dir", str(tmp_path),
        ],
    )
    assert result.exit_code == 0, result.output + repr(result.exception)
    files = list(tmp_path.glob("gray_scott_2d_*.h5"))
    assert len(files) == 1
    regimes = list(GRAY_SCOTT_REGIMES.values())
    with h5py.File(files[0], "r") as h5f:
        assert h5f["states"].shape == (6, 3, 2, 16, 16)
        params = h5f["parameters"][:]
    expected = np.array(
        [[regimes[i % len(regimes)].feed_rate_f, regimes[i % len(regimes)].kill_rate_k] for i in range(6)],
        dtype=np.float32,
    )
    np.testing.assert_allclose(params, expected)
