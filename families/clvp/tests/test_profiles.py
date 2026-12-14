# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from families.clvp.model import _add_profile


class Profile:
    def __init__(self):
        self.shapes = {}

    def __bool__(self):
        return bool(self.shapes)

    def set_shape(self, name, minimum, optimum, maximum):
        self.shapes[name] = minimum, optimum, maximum


def test_profile_accepts_setter_returning_none():
    profile = Profile()
    builder = SimpleNamespace(create_optimization_profile=lambda: profile)
    registered = []

    def add(optimization_profile):
        registered.append(optimization_profile)
        return 0

    config = SimpleNamespace(add_optimization_profile=add)
    shapes = {"text": ((1, 4), (1, 32), (1, 163))}
    _add_profile(builder, config, shapes)
    assert registered == [profile]
    assert profile.shapes == shapes


def test_profile_rejects_registration_failure():
    builder = SimpleNamespace(create_optimization_profile=Profile)
    config = SimpleNamespace(add_optimization_profile=lambda _: -1)
    with pytest.raises(RuntimeError, match="register"):
        _add_profile(builder, config, {"text": ((1, 4), (1, 32), (1, 163))})
