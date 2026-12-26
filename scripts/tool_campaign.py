"""Use this checkout even when the interpreter has a different editable install."""
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))

from autococ import tool_campaign

if __name__ == "__main__":
    if tool_campaign.ROOT != root:
        raise SystemExit("验收源码与入口不匹配")
    raise SystemExit(tool_campaign.main())
