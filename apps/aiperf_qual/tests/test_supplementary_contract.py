# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import yaml

from trtmc_aiperf_qual.config import ConfigError, Environment
from trtmc_aiperf_qual.models import resolve_model


@pytest.fixture
def catalog(tmp_path):
    family = tmp_path / "families" / "sample"
    manifests = family / "tests" / "manifests"
    manifests.mkdir(parents=True)
    for name, precision in (("example", "fp32"), ("example-fp16", "fp16")):
        (manifests / f"{name}.json").write_text(json.dumps({
            "name": name, "hf_id": "sample/example", "family": "sample", "task": "text_continuation",
            "bundle": "example.bundle", "precision": precision, "testcases": [{"prompt": "Hello"}],
        }))
    config = tmp_path / "qualification"
    (config / "models").mkdir(parents=True)
    (config / "tasks.yaml").write_text(yaml.safe_dump({
        "defaults": {"performance": {"suite": "catalog", "measurement": {"requests": 1}}},
        "tasks": {"text_continuation": {}},
    }))
    (family / "reference").mkdir()
    return family, config, Environment({"repo": str(tmp_path)})


def test_resolved_family_check_matches_inline_and_is_inherited(catalog):
    family, config, env = catalog
    check = {"check": "sample_output", "suite": "sample-suite", "gate": {"margin": 0.25}}
    other = {"check": "another_check"}
    model = config / "models" / "example.yaml"
    model.write_text(yaml.safe_dump({"supplementary": [other, check]}))
    inline = [resolve_model(name, env, config) for name in ("example", "example-fp16")]
    (family / "reference" / "check.json").write_text(json.dumps(check))
    model.write_text(yaml.safe_dump({"supplementary": [other, {"family_contract": "reference/check.json"}]}))
    for name, expected in zip(("example", "example-fp16"), inline):
        resolved = resolve_model(name, env, config)
        assert resolved == expected
        assert resolved["supplementary"] == [other, check]


def assert_invalid(catalog, entry):
    _, config, env = catalog
    (config / "models" / "example.yaml").write_text(yaml.safe_dump({"supplementary": [entry]}))
    with pytest.raises(ConfigError, match="family_contract"):
        resolve_model("example", env, config)


@pytest.mark.parametrize("entry", [
    {"family_contract": "reference/../check.json"}, {"family_contract": "reference/missing.json"},
    {"family_contract": "reference/check.py"}, {"family_contract": 17},
    {"family_contract": "reference/check.json", "gate": {}},
])
def test_invalid_family_reference_is_a_configuration_error(catalog, entry):
    assert_invalid(catalog, entry)


@pytest.mark.parametrize("contents", [
    "{", "[]", "{}", '{"check":" "}', '{"check":"sample", "family_contract":"reference/other.json"}',
])
def test_invalid_family_document_is_a_configuration_error(catalog, contents):
    family, _, _ = catalog
    (family / "reference" / "check.json").write_text(contents)
    assert_invalid(catalog, {"family_contract": "reference/check.json"})


def test_reference_cannot_load_a_file_outside_the_family(catalog):
    family, _, _ = catalog
    outside = family.parent / "another.json"
    outside.write_text('{"check":"other"}')
    (family / "reference" / "check.json").symlink_to(outside)
    assert_invalid(catalog, {"family_contract": str(outside)})
    assert_invalid(catalog, {"family_contract": "reference/check.json"})
