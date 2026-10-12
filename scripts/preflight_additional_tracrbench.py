"""Check the AdditionalTracrBench models and inputs in ``MI_DATA_ROOT``."""

from __future__ import annotations

import json

from mi.data.interpbench import summarize_additional_tracrbench_staging
from mi.utils.paths import get_additional_tracrbench_dir


def main() -> None:
    payload = summarize_additional_tracrbench_staging()
    payload["artifacts_root"] = str(get_additional_tracrbench_dir())
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
