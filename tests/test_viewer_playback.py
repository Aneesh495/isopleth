"""Exercise the inline workbench using deterministic data and canvas spies."""

import ast
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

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
const browserEvents = {};
const sandbox = {document, window: {addEventListener(name, cb) {browserEvents[name] = cb;}}};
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
const surface = elements.get('waveform-canvas');
surface.clientWidth = 310;
surface.clientHeight = 160;
assert.equal(typeof browserEvents.resize, 'function');
browserEvents.resize();
assert.equal(elements.get('time-display').innerText, 't = 0.500s (Step 1)');
assert.equal(paints.length, 12);
assert.equal(paints[8][0], paints[4][0]);
assert.equal(paints[11][1] + paints[11][3], 310);
assert.equal(paints[11][2] + paints[11][4], 160);

"""
        subprocess.run([node, "-e", harness], input=script, text=True, check=True)

    @unittest.skipUnless(os.environ.get("ISOPLETH_BROWSER"), "set ISOPLETH_BROWSER to run Chromium")
    def test_chromium_redraws_resized_canvas_on_the_selected_frame(self):
        source = Path(__file__).resolve().parents[1] / "src/isopleth/viewer/server.py"
        module = ast.parse(source.read_text(encoding="utf-8"))
        html = next(ast.literal_eval(item.value) for item in module.body
                    if isinstance(item, ast.Assign)
                    and any(isinstance(target, ast.Name) and target.id == "WORKBENCH_HTML"
                            for target in item.targets))
        # Render the actual workbench with an isolated, static payload.
        html = html.replace("</body>", """
<script>
window.fetch = async () => ({json: async () => ({
  system_family: 'browser fixture', grid_shape: [2, 2], time_step: .5,
  total_steps: 2, snapshots_2d: [
    {time: 0, step_index: 0, channel_names: ['depth'],
     predicted_channels: {depth: [[0, 1], [1, 0]]}},
    {time: .5, step_index: 1, channel_names: ['depth'],
     predicted_channels: {depth: [[1, 0], [0, 1]]}}
  ]
})});
window.addEventListener('load', () => setTimeout(() => {
  const slider = document.getElementById('time-slider');
  slider.value = 1;
  slider.dispatchEvent(new Event('input'));
  const canvas = document.getElementById('waveform-canvas');
  canvas.style.width = '137px';
  canvas.style.height = '83px';
  window.dispatchEvent(new Event('resize'));
  const sample = canvas.getContext('2d').getImageData(12, 12, 1, 1).data;
  if (canvas.width === canvas.clientWidth && canvas.height === canvas.clientHeight && sample[0] > sample[2]
      && document.getElementById('time-display').textContent.includes('Step 1')) {
    document.body.dataset.resizeWitness = 'second-frame-redrawn';
  }
}, 0));
</script></body>""")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            page = root / "fixture.html"
            page.write_text(html, encoding="utf-8")
            result = subprocess.run(
                [os.environ["ISOPLETH_BROWSER"], "--headless", "--disable-gpu", "--no-first-run",
                 f"--user-data-dir={root / 'profile'}", "--virtual-time-budget=2000",
                 "--dump-dom", page.as_uri()], capture_output=True, text=True,
                check=True, timeout=45,
            )
        self.assertIn('data-resize-witness="second-frame-redrawn"', result.stdout)
