# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the task lookup against the independent public C and runtime declarations."""

import json
import re
import subprocess
import sys
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().with_name("contracts.py")
ROOT = SCRIPT.parents[3]


def lookup(*args):
    return json.loads(subprocess.check_output([sys.executable, "-B", SCRIPT, "--tasks", *args]))


def source_line(anchor):
    path, line = anchor.split("#L")
    return (ROOT / path).read_text(encoding="utf-8").splitlines()[int(line) - 1]


class TaskInterfacesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = lookup()

    def test_all_shared_tasks_once_in_id_order(self):
        public = {}
        for path in (ROOT / "core/api/include/trtmc").glob("*.h"):
            text = path.read_text(encoding="utf-8").replace("\\\n", "")
            for task in re.findall(r'^#define\s+TRTMC_TASK_\w+\s+"(\w+)"', text, re.M):
                public[task] = path.relative_to(ROOT).as_posix()
        self.assertEqual(
            {r["id"]: r["cHeader"].split("#L")[0] for r in self.rows if r["sdk"]}, public
        )
        runtime = (ROOT / "core/runtime/include/trtmc/task.h").read_text(encoding="utf-8")
        legacy = re.findall(r'\bkTask\s*=\s*"(\w+)"', runtime)
        self.assertEqual([r["id"] for r in self.rows], sorted([*public, *legacy]))

    def test_declarations_and_typed_call_sites(self):
        for row in self.rows:
            with self.subTest(task=row["id"]):
                header = source_line(row["header"])
                example = source_line(row["example"])
                if sdk := row["sdk"]:
                    self.assertEqual(row["name"], "I" + sdk)
                    self.assertIn(sdk, header)  # Includes macro-generated runtime interfaces.
                    self.assertIn(sdk, source_line(row["cppHeader"]))
                    self.assertIn("#define TRTMC_TASK_", source_line(row["cHeader"]))
                    self.assertRegex(example, rf"\.task<(?:trtmc::)?{sdk}>\(")
                else:
                    self.assertIsNone(row["cppHeader"])
                    self.assertIsNone(row["cHeader"])
                    self.assertIn("class " + row["name"] + " ", header)
                    self.assertRegex(
                        example,
                        rf"(?:require_interface|dynamic_cast)<(?:trtmc::)?{row['name']}\*?>\(",
                    )

    def test_filter_by_id_or_interface(self):
        self.assertEqual(
            lookup("to_class_scores"), [r for r in self.rows if "to_class_scores" in r["id"]]
        )
        self.assertEqual([r["id"] for r in lookup("iimageclassification")], ["classification"])
        self.assertEqual(lookup("no_such_task"), [])


if __name__ == "__main__":
    unittest.main()
