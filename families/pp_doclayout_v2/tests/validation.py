# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent reference checks for PP-DocLayoutV2 outputs."""

import math
from itertools import groupby

# Four FP32 native cases (two documents, both Tasks) on B300A had
# minimum IoU 0.99997 and maximum score error 5.2e-6. Mirroring the
# output boxes or reducing confidence by 0.10 rejected all four cases.
MIN_IOU = 0.90
MAX_SCORE_ERROR = 0.02


def _check_regions(regions):
    for region in regions:
        box = region["box"]
        if len(box) != 4 or not all(math.isfinite(value) for value in box):
            raise ValueError("each box must have four finite coordinates")
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError("each box must have positive area")
        if type(region["label"]) is not int or not 0 <= region["label"] < 25:
            raise ValueError("each class ID must belong to the checkpoint vocabulary")
        if not 0.0 <= region["score"] <= 1.0:
            raise ValueError("each score must be a finite probability")


def _iou(a, b):
    overlap_width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    overlap_height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    overlap = overlap_width * overlap_height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / union


def _match(native, reference):
    edges = [
        [
            position
            for position, expected in enumerate(reference)
            if actual["label"] == expected["label"]
            and abs(actual["score"] - expected["score"]) <= MAX_SCORE_ERROR
            and _iou(actual["box"], expected["box"]) >= MIN_IOU
        ]
        for actual in native
    ]
    claim = {}
    for item in range(len(native)):
        # Search for an augmenting path; a locally best match may consume
        # another detection's only valid partner.
        parent = {}
        queue = [item]
        for candidate in queue:
            for expected in edges[candidate]:
                if expected in parent:
                    continue
                parent[expected] = candidate
                if expected in claim:
                    queue.append(claim[expected])
                else:
                    while True:
                        taken = parent[expected]
                        claim[expected] = taken
                        if taken == item:
                            break
                        expected = next(
                            old
                            for old, source in claim.items()
                            if source == taken and old != expected
                        )
                    break
            else:
                continue
            break
    return [(native[index], reference[expected]) for expected, index in claim.items()]


def _check(name, label, actual, operator, expected):
    passed = {"==": actual == expected, ">=": actual >= expected, "<=": actual <= expected}[
        operator
    ]
    return dict(
        name=name,
        label=label,
        scope="independent_reference",
        actual=actual,
        operator=operator,
        expected=expected,
        passed=passed,
    )


def _match_reading_order(native, reference):
    ranks = [region.get("order") for region in reference]
    if any(type(rank) is not int for rank in ranks) or ranks != sorted(ranks):
        raise ValueError("reference reading ranks must be integers in non-decreasing order")
    if len(native) != len(reference):
        return []
    pairs = []
    offset = 0
    for _, tied in groupby(reference, key=lambda region: region["order"]):
        expected = list(tied)
        end = offset + len(expected)
        actual = native[offset:end]
        # Labels predicted for the same detector query share a reading rank.
        # Keep ranks ordered while matching detections within a tied rank.
        if len(expected) == 1:
            pairs.append((actual[0], expected[0]))
        else:
            pairs.extend(_match(actual, expected))
        offset = end
    return pairs


def compare_regions(native, reference, *, ordered):
    _check_regions(native)
    _check_regions(reference)
    pairs = _match_reading_order(native, reference) if ordered else _match(native, reference)
    return [
        _check("count", "Region count", len(native), "==", len(reference)),
        _check("nonempty", "Document regions", len(native), ">=", 3),
        _check(
            "classes",
            "Matching class IDs",
            sum(a["label"] == b["label"] for a, b in pairs),
            "==",
            len(reference),
        ),
        _check(
            "overlap",
            "Minimum box IoU",
            min((_iou(a["box"], b["box"]) for a, b in pairs), default=0.0),
            ">=",
            MIN_IOU,
        ),
        _check(
            "scores",
            "Maximum confidence error",
            max((abs(a["score"] - b["score"]) for a, b in pairs), default=1.0),
            "<=",
            MAX_SCORE_ERROR,
        ),
    ]
