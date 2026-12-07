"""Exercise the actual release CLI and produced archive."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
MEMBER = "artifacts/evidence_bundle.json"


class PackageReleaseTest(unittest.TestCase):
    def test_selected_bundle_is_the_archived_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            selected = base / "chosen-bundle.json"
            # Distinct valid JSON bytes, with the same evidence data.
            selected.write_bytes((ROOT / MEMBER).read_bytes() + b"\n\n")
            output = base / "dist"
            subprocess.run(
                [sys.executable, str(ROOT / "scripts/package_release.py"),
                 "--bundle", str(selected), "--dist-dir", str(output)],
                cwd=ROOT, check=True, capture_output=True, text=True,
            )
            with tarfile.open(output / "isopleth-v0.1.0.tar.gz") as tar:
                archived = tar.extractfile("isopleth-v0.1.0/" + MEMBER).read()
                manifest = json.load(
                    tar.extractfile("isopleth-v0.1.0/release_manifest.json")
                )
            self.assertEqual(archived, selected.read_bytes())
            self.assertEqual(manifest["files_checksums"][MEMBER],
                             hashlib.sha256(archived).hexdigest())


if __name__ == "__main__":
    unittest.main()
