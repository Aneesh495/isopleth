"""Regression test for `isopleth inverse` reporting its relative error."""

from click.testing import CliRunner

from isopleth.cli import main


def test_inverse_reports_relative_error():
    result = CliRunner().invoke(main, ["inverse"])
    assert result.exit_code == 0, result.output + repr(result.exception)
    line = [l for l in result.output.splitlines() if l.startswith("Relative Error:")]
    assert len(line) == 1
    assert float(line[0].split(":")[1]) >= 0.0
