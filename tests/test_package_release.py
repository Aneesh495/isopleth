"""Exercise the actual release CLI and produced archive."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
MEMBER = "artifacts/evidence_bundle.json"


class PackageReleaseTest(unittest.TestCase):
    def test_invalid_bundle_does_not_leave_output_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "invalid.json"
            bundle.write_text("{}")
            output = Path(tmp) / "not-yet-created"
            result = subprocess.run(
                [sys.executable, str(ROOT / "scripts/package_release.py"),
                 "--bundle", str(bundle), "--dist-dir", str(output)],
                cwd=ROOT, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 1)
            self.assertIn("Evidence bundle verification failed", result.stdout)
            self.assertFalse(output.exists())

    def test_invalid_version_rejected_before_creating_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            for version in ("", " ", "0.1.0/preview", "0.1.0\\preview"):
                with self.subTest(version=version):
                    output = Path(tmp) / "not-created"
                    result = subprocess.run(
                        [sys.executable, str(ROOT / "scripts/package_release.py"),
                         "--version", version, "--dist-dir", str(output)],
                        cwd=ROOT, capture_output=True, text=True,
                    )
                    self.assertEqual(result.returncode, 2)
                    self.assertIn("--version must be", result.stderr)
                    self.assertFalse(output.exists())

    def test_archive_includes_declared_license(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            subprocess.run(
                [sys.executable, str(ROOT / "scripts/package_release.py"),
                 "--dist-dir", str(output)],
                cwd=ROOT, check=True, capture_output=True, text=True,
            )
            with tarfile.open(output / "isopleth-v0.1.0.tar.gz") as archive:
                prefix = "isopleth-v0.1.0/"
                license_text = archive.extractfile(prefix + "LICENSE").read()
                manifest = json.load(archive.extractfile(prefix + "release_manifest.json"))
                self.assertIn(b"Apache License", license_text)
                self.assertEqual(license_text, (ROOT / "LICENSE").read_bytes())
                self.assertEqual(manifest["files_checksums"]["LICENSE"],
                                 hashlib.sha256(license_text).hexdigest())

    def test_fixed_timestamp_produces_identical_archives(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = dict(os.environ, SOURCE_DATE_EPOCH="1720000000")
            releases = []
            for offset in (10, 20):
                bundle = root / f"bundle-{offset}.json"
                bundle.write_bytes((ROOT / MEMBER).read_bytes())
                os.utime(bundle, (offset, offset))
                dist = root / f"release-{offset}"
                subprocess.run(
                    [sys.executable, str(ROOT / "scripts/package_release.py"),
                     "--bundle", str(bundle), "--dist-dir", str(dist)],
                    cwd=ROOT, env=env, check=True, capture_output=True, text=True,
                )
                releases.append((dist / "isopleth-v0.1.0.tar.gz").read_bytes())
            self.assertEqual(*releases)

    def test_output_inside_cataloged_directory_does_not_archive_previous_release(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "docs") as tmp:
            output = Path(tmp)
            env = dict(os.environ, SOURCE_DATE_EPOCH="1720000000")
            cmd = [sys.executable, str(ROOT / "scripts/package_release.py"),
                   "--dist-dir", str(output)]
            archive = output / "isopleth-v0.1.0.tar.gz"
            subprocess.run(cmd, cwd=ROOT, env=env, check=True, capture_output=True)
            initial = archive.read_bytes()
            subprocess.run(cmd, cwd=ROOT, env=env, check=True, capture_output=True)
            with tarfile.open(archive) as tar:
                manifest = json.load(
                    tar.extractfile("isopleth-v0.1.0/release_manifest.json")
                )
            output_prefix = output.relative_to(ROOT).as_posix() + "/"
            self.assertFalse(any(name.startswith(output_prefix)
                                 for name in manifest["files_checksums"]))
            self.assertEqual(archive.read_bytes(), initial)

    def test_packaging_error_keeps_existing_release_files(self):
        from scripts import package_release

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            archive = output / "isopleth-v0.1.0.tar.gz"
            manifest = output / "isopleth-v0.1.0-manifest.json"
            archive.write_bytes(b"previous release archive")
            manifest.write_bytes(b"previous release manifest")
            args = ["package_release.py", "--dist-dir", str(output)]
            with patch.object(sys, "argv", args), patch.object(
                tarfile.TarFile, "add", side_effect=OSError("source disappeared")
            ):
                with self.assertRaisesRegex(OSError, "source disappeared"):
                    package_release.main()
            self.assertEqual(archive.read_bytes(), b"previous release archive")
            self.assertEqual(manifest.read_bytes(), b"previous release manifest")
            self.assertEqual(set(output.iterdir()), {archive, manifest})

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
