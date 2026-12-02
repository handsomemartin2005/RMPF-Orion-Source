import tempfile
import unittest
from pathlib import Path

from experiment_revision.artifact_contract import (
    CONDITIONAL_ARTIFACTS,
    REQUIRED_ARTIFACTS,
    write_checksums,
)


class ArtifactContractTest(unittest.TestCase):
    def test_checksum_manifest_uses_exact_explicit_ordered_allowlist(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in [*REQUIRED_ARTIFACTS, *CONDITIONAL_ARTIFACTS]:
                (root / name).write_text(f"{name}\n", encoding="utf-8")
            manifest = write_checksums(root)
            names = [
                line.split("  ", 1)[1]
                for line in manifest.read_text(encoding="utf-8").splitlines()
            ]
        self.assertEqual(names, [*REQUIRED_ARTIFACTS, *CONDITIONAL_ARTIFACTS])
        self.assertNotIn("checksums.sha256", names)

    def test_checksum_manifest_rejects_unknown_csv_or_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in REQUIRED_ARTIFACTS:
                (root / name).write_text(f"{name}\n", encoding="utf-8")
            (root / "unexpected.csv").write_text("x\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unexpected CSV/JSON"):
                write_checksums(root)


if __name__ == "__main__":
    unittest.main()
