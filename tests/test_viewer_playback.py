"""Exercise the inline workbench using deterministic data and canvas spies."""

from pathlib import Path
import shutil
import subprocess

import unittest


class ViewerPlaybackTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "Node.js is needed for the workbench script")
    def test_two_dimensional_playback_draws_frame_and_updates_time(self):
        node = shutil.which("node")
        source = Path(__file__).resolve().parents[1] / "src/isopleth/viewer/server.py"
        script = source.read_text(encoding="utf-8").split("<script>", 1)[1].split("</script>", 1)[0]
        harness = """
const assert = require('node:assert/strict');
const vm = require('node:vm');
const script = require('node:fs').readFileSync(0, 'utf8');
const paints = [];
const elements = new Map();
const document = {getElementById(id) {
  if (!elements.has(id)) elements.set(id, {
    innerText: '', clientWidth: 200, clientHeight: 100, handlers: {},
    addEventListener(event, callback) { this.handlers[event] = callback; },
    getContext() { return {
      clearRect() {},
      fillRect(...rect) { paints.push([this.fillStyle, ...rect]); }
    }; }
  });
  return elements.get(id);
}};
document.getElementById('time-display').innerText = 't = 0.000s (Step 0)';
const sandbox = {document, window: {addEventListener() {}}};
vm.runInNewContext(script + `
  payload = {
    system_family: 'shallow water', grid_shape: [2, 2], time_step: .5,
    total_steps: 2, snapshots_1d: null, snapshots_2d: [
      {time: 0, step_index: 0, channel_names: ['depth'],
       predicted_channels: {depth: [[0, 1], [1, 0]]}},
      {time: .5, step_index: 1, channel_names: ['depth'],
       predicted_channels: {depth: [[1, 0], [0, 1]]}}
    ]
  };
  initDashboard();
`, sandbox);
assert.equal(elements.get('time-display').innerText, 't = 0.000s (Step 0)');
assert.equal(paints.length, 4);
assert.notEqual(paints[0][0], paints[1][0]);
elements.get('time-slider').handlers.input({target: {value: '1'}});
assert.equal(elements.get('time-display').innerText, 't = 0.500s (Step 1)');
assert.equal(paints.length, 8);
assert.equal(paints[4][0], paints[1][0]);  // same value, same color across frames
"""
        subprocess.run([node, "-e", harness], input=script, text=True, check=True)
