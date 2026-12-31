# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model-agnostic word masking for JSON manifest and pinned HF-file suites."""

import hashlib
import json

import pytest

from trtmc_aiperf_qual import suites
from trtmc_aiperf_qual.config import ConfigError, Environment


def manifest_source(tmp_path, records, **options):
    path = tmp_path / "records.json"
    path.write_text(json.dumps(records))
    return {
        "kind": "json_manifest", "path": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "mask_field": "sentence", "mask_token": "[hidden]", **options,
    }


def test_masking_is_deterministic_and_preserves_punctuation_and_metadata(tmp_path):
    records = [
        {"id": "one", "sentence": "One, two three four!", "label": 1},
        {"id": "two", "sentence": "  One two, three four five six.  ", "label": 2},
        {"id": "three", "sentence": "Don't stop believing in music.", "label": 3},
    ]
    source = manifest_source(tmp_path, records)
    environment = Environment({"data_root": str(tmp_path)})
    expected = [
        {"id": "one", "sentence": "One, two [hidden] four!", "label": 1},
        {"id": "two", "sentence": "  One two, [hidden] four [hidden] six.  ", "label": 2},
        {"id": "three", "sentence": "Don't stop [hidden] in music.", "label": 3},
    ]
    assert suites._json_manifest_records(source, environment) == expected
    assert suites._json_manifest_records(source, environment) == expected
    assert records[0]["sentence"] == "One, two three four!"


@pytest.mark.parametrize("counts", [[1], [2], [1, 3]])
def test_mask_count_cycle_is_configurable(tmp_path, counts):
    records = [{"sentence": "alpha beta gamma delta epsilon zeta eta theta"} for _ in range(6)]
    source = manifest_source(tmp_path, records, mask_counts=counts, mask_token="<?>")
    masked = suites._json_manifest_records(source, Environment({"data_root": str(tmp_path)}))
    assert [record["sentence"].count("<?>") for record in masked] == [counts[index % len(counts)] for index in range(6)]
    assert all(any(word in record["sentence"] for word in ("alpha", "beta", "gamma")) for record in masked)


def test_too_short_nontext_and_already_masked_records_are_skipped(tmp_path):
    records = [
        {"sentence": "one"}, {"sentence": "one two"}, {"sentence": "123 456!"},
        {"sentence": None}, {}, {"sentence": "one [hidden] two three"},
        {"sentence": "one two three"},
    ]
    source = manifest_source(tmp_path, records)
    masked = suites._json_manifest_records(source, Environment({"data_root": str(tmp_path)}))
    assert masked == [{"id": "6", "sentence": "one [hidden] three"}]


def test_explode_and_ascii_filter_precede_masking_and_character_filter_follows_it(tmp_path, monkeypatch):
    path = tmp_path / "test.jsonl"
    path.write_text(json.dumps({"id": "pair", "a": "Café has three words", "b": "A b c!"}) + "\n")
    monkeypatch.setattr(suites, "_hf_file", lambda source: path)
    source = {
        "kind": "hf_file", "explode": ["a", "b"], "ascii_field": "text",
        "mask_field": "text", "mask_token": "[hidden]", "max_chars_field": "text", "max_chars": 13,
    }
    environment = Environment({})
    masked = suites._json_manifest_records(source, environment)
    assert len(masked) == 1
    assert masked[0]["id"] == "pair:b"
    assert masked[0]["text"] == "A [hidden] c!"
    assert suites._json_manifest_records({**source, "max_chars": 12}, environment) == []


def test_word_masking_is_opt_in_and_language_agnostic(tmp_path):
    records = [{"sentence": "Un café avec du lait."}]
    source = manifest_source(tmp_path, records, mask_token="□")
    environment = Environment({"data_root": str(tmp_path)})
    assert suites._json_manifest_records(source, environment)[0]["sentence"] == "Un café □ du lait."
    plain = {key: value for key, value in source.items() if key not in ("mask_field", "mask_token")}
    assert suites._json_manifest_records(plain, environment)[0]["sentence"] == records[0]["sentence"]


@pytest.mark.parametrize("counts", [[], [0], [-1], [True], [1.5], 2, "1,2"])
def test_invalid_mask_counts_are_configuration_errors(tmp_path, counts):
    source = manifest_source(tmp_path, [], mask_counts=counts)
    with pytest.raises(ConfigError, match="mask_counts"):
        suites._json_manifest_records(source, Environment({"data_root": str(tmp_path)}))


@pytest.mark.parametrize("field", ["", " ", 7])
def test_invalid_mask_field_is_a_configuration_error(tmp_path, field):
    source = manifest_source(tmp_path, [], mask_field=field)
    with pytest.raises(ConfigError, match="mask_field"):
        suites._json_manifest_records(source, Environment({"data_root": str(tmp_path)}))


@pytest.mark.parametrize("token", ["", " ", None, 7])
def test_invalid_mask_token_is_a_configuration_error(tmp_path, token):
    source = manifest_source(tmp_path, [], mask_token=token)
    with pytest.raises(ConfigError, match="mask_token"):
        suites._json_manifest_records(source, Environment({"data_root": str(tmp_path)}))


def test_missing_mask_token_is_a_configuration_error(tmp_path):
    source = manifest_source(tmp_path, [])
    del source["mask_token"]
    with pytest.raises(ConfigError, match="mask_token"):
        suites._json_manifest_records(source, Environment({"data_root": str(tmp_path)}))
