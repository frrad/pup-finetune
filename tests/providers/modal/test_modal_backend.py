# SPDX-License-Identifier: Apache-2.0
#
# Unless explicitly stated otherwise all files in this repository are licensed under the Apache License Version 2.0.
#
# This product includes software developed at Datadog (https://www.datadoghq.com/).
# Copyright 2026-present Datadog, Inc.
"""Unit tests for Modal Managed Spindle backend, sampler retries and error mapping."""

from __future__ import annotations

import pytest

from pup_finetune.errors import ExternalError, UsageError
from pup_finetune.providers.base import (
    AdamConfig,
    LoraConfig,
    ProviderAuthError,
    ProviderCapacityError,
    TransientError,
)
from pup_finetune.providers.modal.backend import ModalBackend, eval_metrics, train_metrics
from pup_finetune.providers.modal.client import ForwardOutput, SampledTokens, spindle_error
from pup_finetune.providers.modal.models import PROFILES
from pup_finetune.providers.modal.provider import ModalProvider
from pup_finetune.rendering.tokens import TokenizedExample
from pup_finetune.runtime import Runtime
from tests.fakes.modal import FakeModalTrainingClient
from tests.fakes.tokenizer import FakeChatTokenizer


class _FakeStatusError(Exception):
    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


def test_spindle_error_maps_status_and_capacity() -> None:
    assert isinstance(
        spindle_error(_FakeStatusError("nope", 401), action="step"), ProviderAuthError
    )
    assert isinstance(
        spindle_error(_FakeStatusError("denied", 403), action="step"), ProviderAuthError
    )
    assert isinstance(
        spindle_error(_FakeStatusError("slow down", 429), action="step"), ProviderCapacityError
    )
    assert isinstance(
        spindle_error(RuntimeError("out of capacity"), action="step"), ProviderCapacityError
    )
    assert isinstance(spindle_error(_FakeStatusError("boom", 503), action="step"), TransientError)
    assert isinstance(spindle_error(TimeoutError("timed out"), action="step"), TransientError)
    assert isinstance(spindle_error(RuntimeError("bad payload"), action="step"), ExternalError)


def test_train_and_eval_metrics_computation() -> None:
    batch = [TokenizedExample.from_tokens([1, 2, 3, 4], [0.0, 0.0, 1.0, 1.0])]
    tm = train_metrics(ForwardOutput(metrics={"loss:sum": 4.0}), batch)
    assert tm.loss_sum == 4.0
    assert tm.weight == 2.0
    assert tm.tokens == 3

    em = eval_metrics(ForwardOutput(metrics={}, logprobs=((-0.5, -1.5, -2.0),)), batch)
    assert em.loss_sum == pytest.approx(3.5)
    assert em.weight == 2.0


def test_sampler_retries_transient_errors_and_marks_length_truncation_invalid() -> None:
    tokenizer = FakeChatTokenizer()
    profile = PROFILES[0]
    renderer = ModalProvider(Runtime(), tokenizer=tokenizer).renderer(profile)
    reply = tuple(tokenizer.encode("plan</think>answer<|im_end|>"))
    fake = FakeModalTrainingClient(
        sample_fn=lambda _p, _m, _s: SampledTokens(tokens=reply, stop_reason="length"),
        sample_errors=[TransientError("blip", source="modal")],
    )
    sleeps: list[float] = []
    backend = ModalBackend(
        lambda: fake,
        renderer=lambda _p: renderer,
        sample_attempts=3,
        sample_backoff_s=1.0,
        sleep=sleeps.append,
    )
    with backend.open_session(profile, LoraConfig(rank=8), seed=1, max_seq_len=1024) as session:
        sampler = session.sampler(None)
        gen = sampler.generate([{"role": "user", "content": "hi"}], [], max_tokens=16)
        assert sleeps == [1.0]
        assert gen.stop_reason == "length"
        assert gen.format_valid is False


def test_session_refuses_lora_alpha_and_closes_on_error() -> None:
    tokenizer = FakeChatTokenizer()
    profile = PROFILES[0]
    renderer = ModalProvider(Runtime(), tokenizer=tokenizer).renderer(profile)
    fake = FakeModalTrainingClient()
    backend = ModalBackend(lambda: fake, renderer=lambda _p: renderer)

    with (
        pytest.raises(UsageError, match="--lora-alpha"),
        backend.open_session(profile, LoraConfig(rank=8, alpha=16), seed=1, max_seq_len=1024),
    ):
        pass

    with (
        pytest.raises(RuntimeError, match="boom"),
        backend.open_session(profile, LoraConfig(rank=8), seed=1, max_seq_len=1024) as session,
    ):
        session.optim_step(AdamConfig(learning_rate=1e-4)).result()
        raise RuntimeError("boom")
    assert fake.closed is True
    assert fake.services[0].closed is True
    assert fake.runs[0].closed is True
