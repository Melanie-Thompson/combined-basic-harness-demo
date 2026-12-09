import sys
from pathlib import Path

_harness_dir = str(Path(__file__).parent)
if _harness_dir not in sys.path:
    sys.path.insert(0, _harness_dir)
