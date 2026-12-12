"""Regression tests for viewer port validation."""

import pytest
from click.testing import CliRunner

from isopleth.cli import main


@pytest.mark.parametrize("port", ["-1", "65536", "70000"])
def test_viewer_rejects_port_outside_range(port):
    result = CliRunner().invoke(main, ["viewer", "--port", port])
    assert result.exit_code == 2, result.output + repr(result.exception)
    assert "port between 0 and 65535" in result.output
    assert "Traceback" not in result.output
    assert "Starting Isopleth Scientific Viewer" not in result.output
