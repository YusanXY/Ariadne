from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

from validate_backend_workspace import validate_backend_workspace  # noqa: E402
from validate_workspace import validate_workspace  # noqa: E402


class Glm52ProfileTest(unittest.TestCase):
    def test_migrated_project_seed_validates(self) -> None:
        workspace = ROOT / "examples" / "glm52"
        self.assertEqual(validate_workspace(workspace), [])
        self.assertEqual(validate_backend_workspace(workspace), [])


if __name__ == "__main__":
    unittest.main()
