# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for the classification evidence previews."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from families.poolformer.tests import test_e2e


def test_preview_records_the_input_file_and_both_predictions(tmp_path, monkeypatch):
    image_path = tmp_path / "clock.png"
    width, height, pixels = test_e2e._build_test_image(image_path)
    with Image.open(image_path) as image:
        assert image.size == (width, height)
        assert image.tobytes() == pixels

    events = {}
    monkeypatch.setattr(test_e2e, "record_evidence", events.__setitem__)
    test_e2e._record_input_preview(image_path)
    labels = ["wall clock", "stopwatch"]
    test_e2e._record_prediction_preview("native", np.array([4.0, 1.0]), labels)
    test_e2e._record_prediction_preview("reference", np.array([1.0, 4.0]), labels)

    assert events["inputs"]["image"] == image_path
    assert events["inputs"]["prompt"]
    assert events["native"]["text"] == "wall clock (class 0)"
    assert events["reference"]["text"] == "stopwatch (class 1)"


def test_offline_checkpoint_requires_only_the_builder_files(tmp_path, monkeypatch):
    names = {"config.json", "preprocessor_config.json", "model.safetensors"}
    for name in names:
        (tmp_path / name).touch()

    def snapshot_download(**options):
        assert options["local_files_only"] is True
        assert set(options.get("allow_patterns", ())) == names
        return str(tmp_path)

    monkeypatch.delenv("TRTMC_POOLFORMER_MODEL_DIR", raising=False)
    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=snapshot_download)
    )
    _, manifest, _ = test_e2e.CASES["poolformer-s12"]
    assert test_e2e._model_dir(manifest) == tmp_path

    (tmp_path / "model.safetensors").unlink()
    with pytest.raises(AssertionError, match=r"model\.safetensors"):
        test_e2e._model_dir(manifest)


@pytest.mark.parametrize("returncode", [0, 2])
def test_json_consumer_failure_includes_stderr(tmp_path, returncode):
    script = (
        f"import sys; print('specific consumer failure', file=sys.stderr); sys.exit({returncode})"
    )
    with pytest.raises(AssertionError, match="specific consumer failure"):
        test_e2e._run_json([sys.executable, "-c", script], tmp_path, 10)


def test_scoped_e2e_rejects_an_unknown_model():
    options = {"--e2e-model": ["missing-model"]}
    config = SimpleNamespace(args=[str(test_e2e.TEST_ROOT)], getoption=options.get)
    with pytest.raises(pytest.UsageError, match="matched no case"):
        test_e2e._selected_cases(config)
