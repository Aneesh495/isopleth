"""Regression tests for generate-data argument validation."""

import pytest
from click.testing import CliRunner

from isopleth.cli import main


@pytest.mark.parametrize(
    "args, message",
    [
        (["--trajectories", "0"], "positive number of trajectories"),
        (["--trajectories", "-2"], "positive number of trajectories"),
        (["--steps", "0"], "positive number of timesteps"),
        (["--steps", "-1"], "positive number of timesteps"),
        (["--resolution", "0"], "positive spatial resolution"),
        (["--resolution", "-8"], "positive spatial resolution"),
        (["--dt", "0"], "positive finite timestep"),
        (["--dt", "-0.1"], "positive finite timestep"),
        (["--dt", "nan"], "positive finite timestep"),
    ],
)
def test_generate_data_rejects_invalid_arguments(tmp_path, args, message):
    result = CliRunner().invoke(main, ["generate-data", "--output-dir", str(tmp_path), *args])
    assert result.exit_code == 2, result.output + repr(result.exception)
    assert message in result.output
    assert "Traceback" not in result.output
    assert not list(tmp_path.glob("*.h5"))


def test_generate_data_still_writes_a_small_dataset(tmp_path):
    result = CliRunner().invoke(
        main,
        ["generate-data", "--trajectories", "1", "--steps", "2", "--resolution", "16", "--output-dir", str(tmp_path)],
    )
    assert result.exit_code == 0, result.output + repr(result.exception)
    assert list(tmp_path.glob("*.h5"))
