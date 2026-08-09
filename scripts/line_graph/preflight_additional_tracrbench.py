"""Report curated AdditionalTracrBench staging completeness."""

from __future__ import annotations

import json
from pathlib import Path

from mi.data.interpbench import summarize_additional_tracrbench_staging
from mi.utils.paths import (
    get_additional_tracrbench_cases_dir,
    get_additional_tracrbench_dir,
)


def main() -> None:
    payload = summarize_additional_tracrbench_staging()
    payload["artifacts_root"] = str(get_additional_tracrbench_dir())
    payload["case_modules_root"] = str(get_additional_tracrbench_cases_dir())
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
