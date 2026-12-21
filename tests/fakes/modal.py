# SPDX-License-Identifier: Apache-2.0
#
# Unless explicitly stated otherwise all files in this repository are licensed under the Apache License Version 2.0.
#
# This product includes software developed at Datadog (https://www.datadoghq.com/).
# Copyright 2026-present Datadog, Inc.
"""In-memory fakes for Modal Managed Spindle (HTTP capabilities and Tinker training)."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx

from pup_finetune.errors import ExternalError
from pup_finetune.providers.base import AdamConfig, PendingResult, ProviderAuthError
from pup_finetune.providers.modal.client import (
    ForwardOutput,
    OptimStepOutput,
    SampledTokens,
    ServerModel,
    SpindleRun,
    SpindleService,
    SpindleTraining,
    TokenSampler,
)
from pup_finetune.providers.modal.models import PROFILES
from pup_finetune.rendering.tokens import TokenizedExample

__all__ = [
    "FAKE_MODAL_TOKEN",
    "FakeModalCapabilitiesApi",
    "FakeModalTrainingClient",
]

FAKE_MODAL_TOKEN = "wk-synthetic-0000-test-key.ws-synthetic-0000-test-secret"  # noqa: S105


class _Immediate[T]:
    def __init__(self, value: T | None = None, error: BaseException | None = None) -> None:
        self._value = value
        self._error = error

    def result(self, timeout: float | None = None) -> T:
        if self._error is not None:
            raise self._error
        assert self._value is not None or self._value is None
        return self._value  # type: ignore[return-value]


class FakeModalCapabilitiesApi:
    """In-memory ``GET /api/v1/get_server_capabilities`` behind ``httpx.MockTransport``."""

    def __init__(
        self,
        models: Sequence[ServerModel] | None = None,
        *,
        status: int = 200,
        body: Any = None,
        error: Exception | None = None,
    ) -> None:
        self.models: list[ServerModel] = (
            list(models)
            if models is not None
            else [
                ServerModel(model_name=p.base_model, max_context_length=p.max_seq_len)
                for p in PROFILES
            ]
        )
        self.status = status
        self.body = body
        self.error = error
        self.requests: list[httpx.Request] = []

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        if self.status != 200:
            payload = self.body if self.body is not None else {"detail": f"status {self.status}"}
            if isinstance(payload, str):
                return httpx.Response(self.status, text=payload)
            return httpx.Response(self.status, json=payload)
        if self.body is not None:
            if isinstance(self.body, str):
                return httpx.Response(200, text=self.body)
            return httpx.Response(200, json=self.body)
        return httpx.Response(
            200,
            json={
                "supported_models": [
                    {
                        "model_name": m.model_name,
                        "max_context_length": m.max_context_length,
                    }
                    for m in self.models
                ]
            },
        )


@dataclass
class _StoredCheckpoint:
    kind: str
    uri: str
    base_model: str
    rank: int
    step: int


class _FakeSampler:
    def __init__(
        self,
        *,
        target: str,
        sample_fn: Callable[[Sequence[int], int, Sequence[int]], SampledTokens],
        errors: list[BaseException],
    ) -> None:
        self.target = target
        self._sample_fn = sample_fn
        self._errors = errors
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    def sample(
        self,
        prompt_tokens: Sequence[int],
        *,
        max_tokens: int,
        stop: Sequence[int] = (),
        seed: int | None = None,
    ) -> PendingResult[SampledTokens]:
        self.calls.append(
            {
                "prompt_tokens": list(prompt_tokens),
                "max_tokens": max_tokens,
                "stop": list(stop),
                "seed": seed,
            }
        )
        if self._errors:
            return _Immediate(error=self._errors.pop(0))
        return _Immediate(self._sample_fn(prompt_tokens, max_tokens, stop))

    def close(self) -> None:
        self.closed = True


class _FakeRun:
    def __init__(
        self,
        owner: FakeModalTrainingClient,
        *,
        run_id: str,
        base_model: str,
        rank: int,
        step: int = 0,
    ) -> None:
        self._owner = owner
        self._run_id = run_id
        self.base_model = base_model
        self.rank = rank
        self.step = step
        self.closed = False
        self.lrs: list[float] = []

    @property
    def run_id(self) -> str:
        return self._run_id

    def forward_backward(self, batch: Sequence[TokenizedExample]) -> PendingResult[ForwardOutput]:
        if self._owner.next_error is not None:
            err, self._owner.next_error = self._owner.next_error, None
            return _Immediate(error=err)
        weight = float(sum(sum(ex.weights) for ex in batch))
        tokens = sum(len(ex.input_tokens) for ex in batch)
        mean_loss = max(0.1, 2.0 * math.exp(-0.15 * self.step))
        return _Immediate(
            ForwardOutput(
                metrics={
                    "loss:sum": mean_loss * weight,
                    "response_tokens": weight,
                    "total_tokens:sum": float(tokens),
                }
            )
        )

    def forward(self, batch: Sequence[TokenizedExample]) -> PendingResult[ForwardOutput]:
        if self._owner.next_error is not None:
            err, self._owner.next_error = self._owner.next_error, None
            return _Immediate(error=err)
        mean_loss = max(0.1, 2.0 * math.exp(-0.15 * self.step))
        logprobs = tuple(tuple(-mean_loss for _ in ex.target_tokens) for ex in batch)
        tokens = sum(len(ex.input_tokens) for ex in batch)
        return _Immediate(
            ForwardOutput(metrics={"total_tokens:sum": float(tokens)}, logprobs=logprobs)
        )

    def optim_step(self, adam: AdamConfig) -> PendingResult[OptimStepOutput]:
        if self._owner.next_error is not None:
            err, self._owner.next_error = self._owner.next_error, None
            return _Immediate(error=err)
        self.step += 1
        self.lrs.append(adam.learning_rate)
        return _Immediate(OptimStepOutput(metrics={"lr": adam.learning_rate}))

    def save_state(self, name: str) -> PendingResult[str]:
        uri = f"tinker://{self._run_id}/weights/{name}"
        self._owner.checkpoints[uri] = _StoredCheckpoint(
            kind="training",
            uri=uri,
            base_model=self.base_model,
            rank=self.rank,
            step=self.step,
        )
        return _Immediate(uri)

    def save_weights_for_sampler(self, name: str) -> PendingResult[str]:
        uri = f"tinker://{self._run_id}/sampler_weights/{name}"
        self._owner.checkpoints[uri] = _StoredCheckpoint(
            kind="sampler",
            uri=uri,
            base_model=self.base_model,
            rank=self.rank,
            step=self.step,
        )
        return _Immediate(uri)

    def load_state(self, path: str) -> PendingResult[None]:
        ckpt = self._owner.checkpoints.get(path)
        if ckpt is None:
            return _Immediate(error=ExternalError(f"unknown checkpoint {path!r}", source="modal"))
        self.step = ckpt.step
        return _Immediate(None)

    def close(self) -> None:
        self.closed = True


class _FakeService:
    def __init__(self, owner: FakeModalTrainingClient, session_id: str) -> None:
        self._owner = owner
        self._session_id = session_id
        self.closed = False
        self.runs: list[_FakeRun] = []
        self.samplers: list[_FakeSampler] = []

    @property
    def session_id(self) -> str:
        return self._session_id

    def create_lora_training_client(
        self, base_model: str, rank: int, *, seed: int | None = None
    ) -> SpindleRun:
        if self._owner.open_error is not None:
            err, self._owner.open_error = self._owner.open_error, None
            raise err
        run = _FakeRun(
            self._owner,
            run_id=f"modal-run-{len(self._owner.runs) + 1}",
            base_model=base_model,
            rank=rank,
        )
        self.runs.append(run)
        self._owner.runs.append(run)
        return run

    def create_training_client_from_state_with_optimizer(self, path: str) -> SpindleRun:
        ckpt = self._owner.checkpoints.get(path)
        if ckpt is None:
            raise ExternalError(f"unknown training checkpoint {path!r}", source="modal")
        run = _FakeRun(
            self._owner,
            run_id=f"modal-run-{len(self._owner.runs) + 1}",
            base_model=ckpt.base_model,
            rank=ckpt.rank,
            step=ckpt.step,
        )
        self.runs.append(run)
        self._owner.runs.append(run)
        return run

    def create_sampling_client(
        self, *, base_model: str | None = None, model_path: str | None = None
    ) -> TokenSampler:
        if model_path is not None and model_path not in self._owner.checkpoints:
            raise ExternalError(f"unknown sampler checkpoint {model_path!r}", source="modal")
        target = model_path or base_model or ""
        sampler = _FakeSampler(
            target=target,
            sample_fn=self._owner.sample_fn,
            errors=self._owner.sample_errors,
        )
        self.samplers.append(sampler)
        return sampler

    def close(self) -> None:
        self.closed = True


def _default_sample(
    prompt_tokens: Sequence[int], max_tokens: int, stop: Sequence[int]
) -> SampledTokens:
    # Default completion: emit the first stop token if present, else a short valid reply.
    end = (stop[0],) if stop else ()
    return SampledTokens(tokens=end, stop_reason="stop")


@dataclass
class FakeModalTrainingClient:
    """In-memory :class:`SpindleTraining` for offline tests."""

    sample_fn: Callable[[Sequence[int], int, Sequence[int]], SampledTokens] = _default_sample
    open_error: BaseException | None = None
    next_error: BaseException | None = None
    sample_errors: list[BaseException] = field(default_factory=list)
    checkpoints: dict[str, _StoredCheckpoint] = field(default_factory=dict)
    services: list[_FakeService] = field(default_factory=list)
    runs: list[_FakeRun] = field(default_factory=list)
    closed: bool = False

    def service(self) -> SpindleService:
        if isinstance(self.open_error, ProviderAuthError):
            err, self.open_error = self.open_error, None
            raise err
        svc = _FakeService(self, session_id=f"modal-sess-{len(self.services) + 1}")
        self.services.append(svc)
        return svc

    def close(self) -> None:
        self.closed = True

    def as_factory(self) -> Callable[[Any, str, str], SpindleTraining]:
        def build(_key: Any, _env: str, _url: str) -> SpindleTraining:
            return self

        return build


def capabilities_json(models: Sequence[ServerModel]) -> str:
    return json.dumps(
        {
            "supported_models": [
                {"model_name": m.model_name, "max_context_length": m.max_context_length}
                for m in models
            ]
        }
    )
