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


def test_output_check_replaces_task_grader_and_params_together(catalog):
    family, config, env = catalog
    tasks = config / "tasks.yaml"
    settings = yaml.safe_load(tasks.read_text())
    settings["tasks"]["text_continuation"]["performance"] = {
        "output_grader": "parity_edit_distance", "output_grader_params": {"max_distance": 0.1}
    }
    tasks.write_text(yaml.safe_dump(settings))
    check = {"output_grader": "parity_token_exact", "output_grader_params": {"min_prefix": 3}}
    (family / "reference" / "output.json").write_text(json.dumps(check))
    (config / "models" / "example.yaml").write_text(yaml.safe_dump({
        "performance": {"family_contract": "reference/output.json", "suite": "catalog"},
    }))
    for name in ("example", "example-fp16"):
        policy = resolve_model(name, env, config)["performance"]
        assert policy["output_grader"] == check["output_grader"]
        assert policy["output_grader_params"] == check["output_grader_params"]
        assert "family_contract" not in policy
        assert policy["measurement"] == {"requests": 1}
        assert policy["suite"]["source"]["profile"] == name


@pytest.mark.parametrize("document", [
    [], {}, {"output_grader": " "}, {"output_grader": "grade", "output_grader_params": []},
    {"output_grader": "grade", "output_grader_params": {}, "measurement": {"runs": 0}},
])
def test_invalid_family_output_check(catalog, document):
    family, config, env = catalog
    (family / "reference" / "output.json").write_text(json.dumps(document))
    (config / "models" / "example.yaml").write_text("performance: {family_contract: reference/output.json}")
    with pytest.raises(ConfigError, match="family_contract"):
        resolve_model("example", env, config)


def test_output_check_rejects_cross_family_symlinks_and_mixed_declarations(catalog):
    family, config, env = catalog
    outside = family.parent / "other.json"
    outside.write_text('{"output_grader":"parity_top1","output_grader_params":{}}')
    (family / "reference" / "other.json").symlink_to(outside)
    (family / "reference" / "own.json").write_text(outside.read_text())
    for policy in ({"family_contract": "reference/other.json"},
                   {"family_contract": "reference/own.json", "output_grader": "parity_top1"},
                   {"family_contract": "reference/own.json", "output_grader_params": {}}):
        (config / "models" / "example.yaml").write_text(yaml.safe_dump({"performance": policy}))
        with pytest.raises(ConfigError, match="family_contract"):
            resolve_model("example", env, config)


@pytest.mark.parametrize("kind", ["performance", "supplementary"])
@pytest.mark.parametrize("bad_owner", ["declared", "symlink"])
def test_contract_requires_a_manifest_in_the_declared_family(catalog, kind, bad_owner):
    family, config, env = catalog
    manifest = family / "tests/manifests/example.json"
    if bad_owner == "declared":
        manifest.write_text(json.dumps({**json.loads(manifest.read_text()), "family": "another"}))
    else:
        outside = config / "other-manifest.json"
        manifest.rename(outside)
        manifest.symlink_to(outside)
    ref = {"family_contract": "reference/own.json"}
    if kind == "performance":
        data = {"output_grader": "parity_top1", "output_grader_params": {}}
    else:
        data = {"check": "sample_output"}
    (family / "reference" / "own.json").write_text(json.dumps(data))
    (config / "models/example.yaml").write_text(yaml.safe_dump({
        kind: ref if kind == "performance" else [ref],
    }))
    with pytest.raises(ConfigError, match="family_contract"):
        resolve_model("example", env, config)
