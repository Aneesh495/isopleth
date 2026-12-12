"""Regression tests for `isopleth rollout` with every supported model."""

import pytest
from click.testing import CliRunner

from isopleth.cli import main


@pytest.mark.parametrize("model", ["mffno", "fno", "unet"])
def test_rollout_completes_for_every_model(model):
    result = CliRunner().invoke(main, ["rollout", "--model", model, "--steps", "3"])
    assert result.exit_code == 0, result.output + repr(result.exception)
    assert "Steps Completed: 3" in result.output
