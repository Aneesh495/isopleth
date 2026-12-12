"""Regression tests for inverse argument validation."""

import pytest
from click.testing import CliRunner

from isopleth.cli import main


@pytest.mark.parametrize(
    "args, message",
    [
        (["--fraction", "0"], "sensor fraction"),
        (["--fraction", "-1"], "sensor fraction"),
        (["--fraction", "2"], "sensor fraction"),
        (["--fraction", "nan"], "sensor fraction"),
        (["--steps", "0"], "positive number of optimization steps"),
        (["--steps", "-3"], "positive number of optimization steps"),
        (["--lr", "0"], "positive finite learning rate"),
        (["--lr", "-1"], "positive finite learning rate"),
        (["--n-cells", "1"], "grid size of at least 2"),
        (["--n-cells", "0"], "grid size of at least 2"),
    ],
)
def test_inverse_rejects_invalid_arguments(args, message):
    result = CliRunner().invoke(main, ["inverse", *args])
    assert result.exit_code == 2, result.output + repr(result.exception)
    assert message in result.output
    assert "Traceback" not in result.output


def test_inverse_still_runs_with_valid_arguments():
    result = CliRunner().invoke(main, ["inverse", "--steps", "1", "--n-cells", "16"])
    assert result.exit_code == 0, result.output + repr(result.exception)
    assert "Relative Error:" in result.output
