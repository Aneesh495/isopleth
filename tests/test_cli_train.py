"""Regression tests for `isopleth train` model construction and loss shapes."""

import pytest
from click.testing import CliRunner

from isopleth.cli import main


@pytest.mark.parametrize("model", ["mffno", "fno", "unet", "deeponet", "wno"])
def test_train_runs_for_every_model(model, tmp_path):
    result = CliRunner().invoke(
        main,
        ["train", "--model", model, "--epochs", "1", "--output-dir", str(tmp_path)],
    )
    assert result.exit_code == 0, result.output + repr(result.exception)
    assert (tmp_path / f"{model}_model.pt").exists()
    # A squeezed [B, nx] prediction against a [B, 1, nx] target broadcasts and
    # silently computes the wrong loss.
    assert "different to the input size" not in result.output
