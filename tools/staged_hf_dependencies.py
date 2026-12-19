# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import re
from pathlib import Path
from typing import Mapping

ENVIRONMENT_KEY = "TRTMC_GPU_STAGED_DEPENDENCIES"


def staged_hf_dependency_path(
    repo_id: str,
    requested_revision: str | None = None,
    environment: Mapping[str, str] | None = None,
) -> Path | None:
    source = os.environ if environment is None else environment
    payload = source.get(ENVIRONMENT_KEY, "[]")
    try:
        records = json.loads(payload)
    except json.JSONDecodeError as error:
        raise ValueError(f"{ENVIRONMENT_KEY} is not valid JSON") from error
    if not isinstance(records, list):
        raise ValueError(f"{ENVIRONMENT_KEY} must be a list")
    matches = [
        record
        for record in records
        if isinstance(record, dict)
        and record.get("repo_id") == repo_id
        and record.get("requested_revision") == requested_revision
    ]
    if len(matches) > 1:
        raise ValueError(f"{ENVIRONMENT_KEY} contains duplicate entries for {repo_id}")
    if not matches:
        return None
    record = matches[0]
    revision = record.get("resolved_revision")
    snapshot = record.get("path")
    if not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError(f"{ENVIRONMENT_KEY} has no immutable revision for {repo_id}")
    if not isinstance(snapshot, str) or not Path(snapshot).is_dir():
        raise ValueError(f"{ENVIRONMENT_KEY} has no staged snapshot for {repo_id}")
    return Path(snapshot)
