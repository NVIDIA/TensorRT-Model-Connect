# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Chart-to-table qualification inputs for DePlot using the family's official chart fixture."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

DEFAULT_PROMPT = "Generate underlying data table of the figure below:"
DATA_DIR = Path(__file__).resolve().parents[1] / "tests" / "data"


def records(count: int) -> list[dict]:
    image_bytes = (DATA_DIR / "sales.png").read_bytes()
    encoded = {"$file": {"suffix": ".png", "b64": base64.b64encode(image_bytes).decode()}}
    items = [
        {
            "id": "deplot-sales-chart",
            "request": {
                "image_path": encoded,
                "prompt": DEFAULT_PROMPT,
                "max_new_tokens": 128,
            },
        }
    ]
    return items[:count]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(records(parser.parse_args().count)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
