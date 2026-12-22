import copy
import json
from pathlib import Path
import unittest

from scripts.verify_evidence import EvidenceBundleVerifier, recompute_bundle_hash

ROOT = Path(__file__).resolve().parents[1]


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        self.bundle = json.loads((ROOT / "artifacts/evidence_bundle.json").read_text())
        self.verifier = EvidenceBundleVerifier()

    def test_checked_in_receipt_is_valid(self):
        self.assertTrue(self.verifier.verify_bundle_data(self.bundle).valid)

    def test_outcome_flags_must_match_totals(self):
        for flag in (False, 1, "true"):
            with self.subTest(flag=flag):
                changed = copy.deepcopy(self.bundle)
                changed["outcomes"][4]["passed"] = flag
                changed["sha256_bundle_digest"] = recompute_bundle_hash(changed)
                self.assertFalse(self.verifier.verify_bundle_data(changed).valid)

    def test_overall_flag_must_match_outcomes(self):
        changed = copy.deepcopy(self.bundle)
        changed["all_passed"] = False
        self.assertFalse(self.verifier.verify_bundle_data(changed).valid)


if __name__ == "__main__":
    unittest.main()
