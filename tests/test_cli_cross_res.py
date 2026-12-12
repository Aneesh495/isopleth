"""Regression test for the default `isopleth cross-res` command."""

from click.testing import CliRunner

from isopleth.cli import main


def test_default_cross_res_respects_fine_grid_cfl_limit():
    result = CliRunner().invoke(main, ["cross-res"])
    assert result.exit_code == 0, result.output + repr(result.exception)
    assert "L2 Relative Error:" in result.output
