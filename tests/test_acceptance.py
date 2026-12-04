"""Acceptance must distinguish missing evidence, observed failures and completion."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from acceptance_checks import MANUAL_CHECKS, interaction_evidence, overall_status
from application_config import DEFAULT_CONFIG


class AcceptanceChecks(unittest.TestCase):
    def all_actions(self):
        return interaction_evidence([{"Event": name} for name in ["select_liver", "slice_k", "select_heart", "center_heart",
            "color_heart", "opacity_heart", "toggle_liver", "appearance_saved_appearance_001", "appearance_loaded", "snapshot_manual"]])

    def test_initialization_does_not_prove_interaction(self):
        evidence = interaction_evidence([{"Event": "select_liver"}, {"Event": "snapshot_initial"}])
        self.assertTrue(all(row[1] == "PENDING" for row in evidence))

    def test_unobserved_review_stays_pending(self):
        automatic = [["Test", "Code", "PASS", "Checked"]]
        review = [[key, prompt, "PENDING"] for key, prompt in MANUAL_CHECKS]
        self.assertEqual(overall_status(automatic, self.all_actions(), review), "PENDING")

    def test_complete_evidence_passes(self):
        automatic = [["Test", "Code", "PASS", "Checked"]]
        review = [[key, prompt, "PASS"] for key, prompt in MANUAL_CHECKS]
        self.assertEqual(overall_status(automatic, self.all_actions(), review), "PASS")

    def test_failure_has_priority(self):
        review = [[key, prompt, "PENDING"] for key, prompt in MANUAL_CHECKS]
        review[0][2] = "FAIL"
        self.assertEqual(overall_status([["Code", "Test", "PASS", "Checked"]], self.all_actions(), review), "FAIL")

    def test_unified_entry_routes_configuration_without_launch(self):
        import app
        with patch("application_config.read_config", return_value=dict(DEFAULT_CONFIG)), patch("patient_application.run_application") as run:
            app.main(["--bundle", "latest", "--appearance", "default", "--no-show"])
        self.assertTrue(run.call_args.kwargs["no_show"])
        self.assertIsNone(run.call_args.kwargs["bundle_path"])
        self.assertIsNone(run.call_args.kwargs["appearance_path"])
        self.assertEqual(run.call_args.kwargs["window_size"], [1500, 1000])


if __name__ == "__main__":
    unittest.main()
