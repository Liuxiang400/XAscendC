"""Native ReMe delivery is retired with the Skillbook backend."""
from pathlib import Path
import unittest


class NativeDeliveryRetiredTests(unittest.TestCase):
    def test_module_not_on_assembly_path(self):
        from control_plane import assembly
        source = Path(assembly.__file__).read_text()
        self.assertNotIn("native_delivery", source)
        self.assertNotIn("provision_plugin", source)


if __name__ == "__main__":
    unittest.main()
