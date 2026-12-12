"""Regression test: Gray-Scott generation on grids smaller than the perturbation box."""

import h5py
import numpy as np
import pytest
from click.testing import CliRunner

from isopleth.cli import main


@pytest.mark.parametrize("resolution", [1, 2, 3, 4, 7])
def test_generate_gray_scott_small_grid(tmp_path, resolution):
    result = CliRunner().invoke(
        main,
        [
            "generate-data",
            "--regime", "gray_scott_2d",
            "--resolution", str(resolution),
            "--trajectories", "1",
            "--steps", "5",
            "--dt", "0.5",
            "--output-dir", str(tmp_path),
        ],
    )
    assert result.exit_code == 0, result.output + repr(result.exception)
    files = list(tmp_path.glob("gray_scott_2d_*.h5"))
    assert len(files) == 1
    with h5py.File(files[0], "r") as h5f:
        states = h5f["states"][:]
    assert states.shape == (1, 5, 2, resolution, resolution)
    assert np.isfinite(states).all()
    # The initial condition is perturbed away from the homogeneous state.
    assert not np.allclose(states[0, 0, 1], 0.0)
