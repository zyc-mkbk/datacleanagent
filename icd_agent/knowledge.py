"""Backward-compatible reader for older relationship results."""

import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib.terminology.evidence import evidence as evidence

if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="查看早期联合批次的知识记录")
    parser.add_argument("directory", type=Path)
    parser.add_argument("item")
    args = parser.parse_args()
    print(json.dumps(evidence(args.directory, args.item), ensure_ascii=False, indent=2))
