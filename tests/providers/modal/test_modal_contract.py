# SPDX-License-Identifier: Apache-2.0
#
# Unless explicitly stated otherwise all files in this repository are licensed under the Apache License Version 2.0.
#
# This product includes software developed at Datadog (https://www.datadoghq.com/).
# Copyright 2026-present Datadog, Inc.
"""Modal Managed Spindle passes the provider and backend contract suites offline."""

from __future__ import annotations

import pytest

from pup_finetune.providers.base import ModelProfile
from pup_finetune.providers.modal import ENV_VAR
from pup_finetune.providers.modal.backend import ModalBackend
from pup_finetune.providers.modal.client import SampledTokens
from pup_finetune.providers.modal.models import PROFILES
from pup_finetune.providers.modal.provider import ModalProvider
from pup_finetune.rendering.base import Renderer
from pup_finetune.runtime import Runtime
from tests.fakes.modal import FAKE_MODAL_TOKEN, FakeModalCapabilitiesApi, FakeModalTrainingClient
from tests.fakes.tokenizer import FakeChatTokenizer
from tests.providers.contract import BackendContract, ProviderContract


class TestModalBackend(BackendContract):
    @pytest.fixture
    def profile(self) -> ModelProfile:
        return PROFILES[0]

    @pytest.fixture
    def tokenizer(self) -> FakeChatTokenizer:
        return FakeChatTokenizer()

    @pytest.fixture
    def renderer(self, profile: ModelProfile, tokenizer: FakeChatTokenizer) -> Renderer:
        provider = ModalProvider(Runtime(), tokenizer=tokenizer)
        return provider.renderer(profile)

    @pytest.fixture
    def backend(self, renderer: Renderer, tokenizer: FakeChatTokenizer) -> ModalBackend:
        reply = tokenizer.encode("done</think>ok<|im_end|>")
        fake = FakeModalTrainingClient(
            sample_fn=lambda _prompt, _max_tokens, _stop: SampledTokens(
                tokens=tuple(reply), stop_reason="stop"
            )
        )
        return ModalBackend(
            lambda: fake,
            renderer=lambda _profile: renderer,
            sleep=lambda _s: None,
        )


class TestModalProvider(ProviderContract):
    @pytest.fixture
    def provider(self) -> ModalProvider:
        api = FakeModalCapabilitiesApi()
        fake = FakeModalTrainingClient()
        return ModalProvider(
            Runtime(),
            env={ENV_VAR: FAKE_MODAL_TOKEN},
            transport=api.transport(),
            tokenizer=FakeChatTokenizer(),
            training_client=fake.as_factory(),
        )
