"""Entry point: preprocess curated JSONL into NumPy shards.

Usage::

    python scripts/01_preprocess.py --config configs/baseline.yaml
    python scripts/01_preprocess.py --limit 20000 --splits val   # smoke test
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lipnovo.data.preprocess import main  # noqa: E402

if __name__ == "__main__":
    main()
