"""Regression tests for train argument validation."""

import pytest
from click.testing import CliRunner

from isopleth.cli import main


@pytest.mark.parametrize(
    "option,value,message",
    [
        ("--epochs", "0", "positive number of epochs"),
        ("--epochs", "-1", "positive number of epochs"),
        ("--batch-size", "0", "positive batch size"),
        ("--batch-size", "-2", "positive batch size"),
        ("--n-cells", "0", "positive grid size"),
        ("--n-cells", "-4", "positive grid size"),
        ("--lr", "-1", "positive finite learning rate"),
        ("--lr", "0", "positive finite learning rate"),
        ("--lr", "nan", "positive finite learning rate"),
    ],
)
def test_train_rejects_invalid_arguments(option, value, message, tmp_path):
    result = CliRunner().invoke(
        main, ["train", "--epochs", "1", option, value, "--output-dir", str(tmp_path)]
    )
    assert result.exit_code == 2, result.output + repr(result.exception)
    assert message in result.output
    assert "Traceback" not in result.output
    assert not list(tmp_path.glob("*_model.pt"))


def test_train_still_runs_with_valid_arguments(tmp_path):
    result = CliRunner().invoke(
        main, ["train", "--epochs", "1", "--n-cells", "16", "--output-dir", str(tmp_path)]
    )
    assert result.exit_code == 0, result.output + repr(result.exception)
    assert (tmp_path / "mffno_model.pt").exists()
