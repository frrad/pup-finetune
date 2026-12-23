# SPDX-License-Identifier: Apache-2.0
#
# Unless explicitly stated otherwise all files in this repository are licensed under the Apache License Version 2.0.
#
# This product includes software developed at Datadog (https://www.datadoghq.com/).
# Copyright 2026-present Datadog, Inc.
"""Live read-only smoke test against Modal Managed Spindle (opt-in via PUP_FINETUNE_LIVE=1)."""

from __future__ import annotations

import os

import pytest

from pup_finetune.providers.modal import ENV_VAR, read_proxy_env_pair
from pup_finetune.providers.modal.provider import ModalProvider
from pup_finetune.runtime import Runtime


@pytest.mark.live
def test_live_modal_preflight() -> None:
    if not (os.environ.get(ENV_VAR) or read_proxy_env_pair()):
        pytest.skip("set MODAL_PROXY_TOKEN (or MODAL_PROXY_KEY/MODAL_PROXY_SECRET) for live test")
    provider = ModalProvider(Runtime())
    profile = provider.resolve_model("qwen4-35b-a3b")
    limit = provider.preflight(profile)
    assert limit is None or limit > 0
