# SPDX-License-Identifier: Apache-2.0
#
# Unless explicitly stated otherwise all files in this repository are licensed under the Apache License Version 2.0.
#
# This product includes software developed at Datadog (https://www.datadoghq.com/).
# Copyright 2026-present Datadog, Inc.
"""Training on Modal Managed Spindle: the :class:`~pup_finetune.providers.base.TrainingBackend` seam.

:class:`ModalBackend` opens one Managed Spindle session per
:meth:`~ModalBackend.open_session` and always closes its samplers, run, service and client on
the way out, raising what :func:`~pup_finetune.providers.base.raise_session_failure` picks.

:class:`ModalSession` maps the shared loop's calls onto a
:class:`~pup_finetune.providers.modal.client.SpindleRun`:

- ``forward_backward`` reads ``loss:sum`` (and falls back to batch weights/tokens when absent);
  ``forward`` computes validation loss from per-token logprobs:
  ``loss_sum = -sum(logprob * weight)``.
- Training checkpoints (``save_state``) are resumable in a new session via
  ``create_training_client_from_state_with_optimizer``; sampler checkpoints
  (``save_weights_for_sampler``) are recorded as the run's ``deployable_checkpoint`` (there is
  no separate promotion step).
- :class:`ModalSampler` renders prompts with the profile's renderer, samples greedily up to
  the renderer's stop tokens and parses completions back into OpenAI messages; completions cut
  off at ``max_tokens`` are never ``format_valid``. Only sampling is retried transiently.

Nothing here imports ``tinker``: the backend talks exclusively to
:class:`~pup_finetune.providers.modal.client.SpindleTraining`.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime
from typing import TYPE_CHECKING, Any, Final, Literal

from pup_finetune.errors import ExternalError, UsageError
from pup_finetune.output import info
from pup_finetune.providers.base import (
    AdamConfig,
    CheckpointRef,
    Generation,
    LoraConfig,
    ModelProfile,
    ModelRef,
    PendingResult,
    StepMetrics,
    is_transient,
    raise_session_failure,
)
from pup_finetune.providers.modal import PROVIDER_NAME
from pup_finetune.providers.modal.client import (
    MAX_CHECKPOINT_NAME_LEN,
    SOURCE,
    ForwardOutput,
    SampledTokens,
    SpindleRun,
    SpindleService,
    SpindleTraining,
    TokenSampler,
)
from pup_finetune.rendering.base import ChatMessage, Renderer, ToolSpec
from pup_finetune.rendering.tokens import TokenizedExample

if TYPE_CHECKING:
    from pup_finetune.providers.base import Sampler, TrainingBackend, TrainingSession

__all__ = [
    "DRAIN_TIMEOUT_S",
    "SAMPLE_ATTEMPTS",
    "ModalBackend",
    "ModalSampler",
    "ModalSession",
    "eval_metrics",
    "train_metrics",
]

DRAIN_TIMEOUT_S: Final = 120.0
SAMPLE_ATTEMPTS: Final = 3
SAMPLE_BACKOFF_S: Final = 2.0
SAMPLE_TIMEOUT_S: Final = 600.0

_LOSS_SUM: Final = "loss:sum"
_RESPONSE_TOKENS: Final = "response_tokens"
_TOTAL_TOKENS: Final = "total_tokens:sum"
_LENGTH: Final = "length"


# --- Metrics ------------------------------------------------------------------------------


def train_metrics(output: ForwardOutput, batch: Sequence[TokenizedExample]) -> StepMetrics:
    """The :class:`StepMetrics` of a forward-backward pass over ``batch``."""
    metrics = output.metrics
    if _LOSS_SUM not in metrics:
        raise ExternalError(
            f"Modal reported no {_LOSS_SUM} for a forward-backward pass", source=SOURCE
        )
    weight = metrics.get(_RESPONSE_TOKENS)
    return StepMetrics(
        loss_sum=float(metrics[_LOSS_SUM]),
        weight=float(weight) if weight is not None else _weight(batch),
        tokens=int(metrics.get(_TOTAL_TOKENS, _tokens(batch))),
    )


def eval_metrics(output: ForwardOutput, batch: Sequence[TokenizedExample]) -> StepMetrics:
    """The :class:`StepMetrics` of a forward pass, computed from its per-token logprobs."""
    if len(output.logprobs) != len(batch):
        raise ExternalError(
            f"Modal returned logprobs for {len(output.logprobs)} examples in a batch of "
            f"{len(batch)}",
            source=SOURCE,
        )
    loss_sum = 0.0
    for index, (logprobs, example) in enumerate(zip(output.logprobs, batch, strict=True)):
        if len(logprobs) != len(example.target_tokens):
            raise ExternalError(
                f"Modal returned {len(logprobs)} logprobs for example {index}, which has "
                f"{len(example.target_tokens)} target tokens",
                source=SOURCE,
            )
        loss_sum -= sum(lp * w for lp, w in zip(logprobs, example.weights, strict=True))
    return StepMetrics(
        loss_sum=loss_sum,
        weight=_weight(batch),
        tokens=int(output.metrics.get(_TOTAL_TOKENS, _tokens(batch))),
    )


def _weight(batch: Sequence[TokenizedExample]) -> float:
    return float(sum(sum(example.weights) for example in batch))


def _tokens(batch: Sequence[TokenizedExample]) -> int:
    return sum(len(example.input_tokens) for example in batch)


# --- Pending result tracking --------------------------------------------------------------


class _TrackedPending[T]:
    """Wraps a :class:`PendingResult` and removes itself from the session's in-flight list."""

    def __init__(
        self,
        pending: PendingResult[Any],
        convert: Callable[[Any], T],
        on_done: Callable[[_TrackedPending[Any]], None],
    ) -> None:
        self._pending = pending
        self._convert = convert
        self._on_done = on_done
        self._done = False
        self._lock = threading.Lock()

    def result(self, timeout: float | None = None) -> T:
        try:
            raw = self._pending.result(timeout=timeout)
        finally:
            self._mark_done()
        return self._convert(raw)

    def _mark_done(self) -> None:
        with self._lock:
            if self._done:
                return
            self._done = True
        self._on_done(self)


# --- Sampler ------------------------------------------------------------------------------


class ModalSampler:
    """Generates assistant turns from a base model or sampler checkpoint on Managed Spindle."""

    def __init__(
        self,
        client: TokenSampler,
        renderer: Renderer,
        *,
        attempts: int = SAMPLE_ATTEMPTS,
        backoff_s: float = SAMPLE_BACKOFF_S,
        timeout_s: float = SAMPLE_TIMEOUT_S,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._client = client
        self._renderer = renderer
        self._attempts = max(1, attempts)
        self._backoff_s = backoff_s
        self._timeout_s = timeout_s
        self._sleep = sleep
        self._clock = clock
        self._closed = False
        self._lock = threading.Lock()

    def generate(
        self, messages: list[ChatMessage], tools: list[ToolSpec], *, max_tokens: int
    ) -> Generation:
        if max_tokens <= 0:
            raise UsageError(f"max_tokens must be positive, got {max_tokens}")
        prompt_tokens = self._renderer.generation_prompt_tokens(messages, tools)
        stop_ids = self._renderer.stop_token_ids
        sampled, latency_s = self._sample_with_retries(prompt_tokens, max_tokens, stop_ids)
        parsed = self._renderer.parse_completion(sampled.tokens, tools)
        truncated = sampled.stop_reason == _LENGTH
        return Generation(
            message=parsed.message,
            format_valid=parsed.format_valid and not truncated,
            prompt_tokens=len(prompt_tokens),
            completion_tokens=len(sampled.tokens),
            latency_s=latency_s,
            stop_reason=sampled.stop_reason,
        )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._client.close()

    def _sample_with_retries(
        self, prompt_tokens: Sequence[int], max_tokens: int, stop_ids: Sequence[int]
    ) -> tuple[SampledTokens, float]:
        delay = self._backoff_s
        for attempt in range(1, self._attempts + 1):
            started = self._clock()
            try:
                sampled = self._client.sample(
                    prompt_tokens, max_tokens=max_tokens, stop=stop_ids
                ).result(timeout=self._timeout_s)
                return sampled, max(0.0, self._clock() - started)
            except Exception as exc:
                if not is_transient(exc) or attempt >= self._attempts:
                    raise
                info(
                    f"modal sampling failed ({exc}); retrying ({attempt}/{self._attempts - 1}) "
                    f"in {delay:g}s"
                )
                self._sleep(delay)
                delay *= 2
        raise AssertionError("unreachable")  # pragma: no cover


# --- Session and backend ------------------------------------------------------------------


def _check_session(
    profile: ModelProfile,
    lora: LoraConfig,
    resume_from: CheckpointRef | None,
    *,
    seed: int,
    max_seq_len: int,
    cap: int | None = None,
) -> None:
    if profile.provider != PROVIDER_NAME:
        raise UsageError(f"the modal backend does not train {profile.provider}/{profile.alias}")
    if lora.alpha is not None:
        raise UsageError(
            "--lora-alpha is not supported on modal: Modal Spindle sets the LoRA alpha itself",
            hint="drop --lora-alpha",
        )
    limit = min(profile.max_seq_len, cap) if cap is not None else profile.max_seq_len
    if max_seq_len <= 0 or max_seq_len > limit:
        raise UsageError(
            f"max_seq_len {max_seq_len} is outside 1..{limit} for {profile.alias}",
            hint=f"pass --max-seq-len N with N at most {limit}",
        )
    if resume_from is not None and resume_from.kind != "training":
        raise UsageError(
            f"cannot resume from a {resume_from.kind} checkpoint ({resume_from.name!r})",
            hint="resume requires a training checkpoint",
        )
    if seed < 0:
        raise UsageError(f"seed must be non-negative, got {seed}")


def _check_checkpoint_name(name: str) -> None:
    if not name or len(name) > MAX_CHECKPOINT_NAME_LEN:
        raise ValueError(
            f"checkpoint name {name!r} must be 1..{MAX_CHECKPOINT_NAME_LEN} characters long"
        )


class ModalSession:
    """One live LoRA training session on Modal Managed Spindle."""

    def __init__(
        self,
        service: SpindleService,
        run: SpindleRun,
        profile: ModelProfile,
        renderer: Renderer,
        *,
        sample_attempts: int = SAMPLE_ATTEMPTS,
        sample_backoff_s: float = SAMPLE_BACKOFF_S,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._service = service
        self._run = run
        self._profile = profile
        self._renderer = renderer
        self._sample_attempts = sample_attempts
        self._sample_backoff_s = sample_backoff_s
        self._sleep = sleep
        self._clock = clock
        self._in_flight: list[_TrackedPending[Any]] = []
        self._samplers: list[ModalSampler] = []
        self._lock = threading.Lock()

    @property
    def session_id(self) -> str:
        return self._service.session_id

    def forward_backward(self, batch: Sequence[TokenizedExample]) -> PendingResult[StepMetrics]:
        self._check_batch(batch)
        pending = self._run.forward_backward(batch)
        return self._track(pending, lambda out: train_metrics(out, batch))

    def forward(self, batch: Sequence[TokenizedExample]) -> PendingResult[StepMetrics]:
        self._check_batch(batch)
        pending = self._run.forward(batch)
        return self._track(pending, lambda out: eval_metrics(out, batch))

    def optim_step(self, adam: AdamConfig) -> PendingResult[None]:
        pending = self._run.optim_step(adam)
        return self._track(pending, lambda _: None)

    def save_training_checkpoint(self, name: str, *, epoch: int, step: int) -> CheckpointRef:
        return self._save("training", name, epoch=epoch, step=step)

    def save_sampler_checkpoint(self, name: str, *, epoch: int, step: int) -> CheckpointRef:
        return self._save("sampler", name, epoch=epoch, step=step)

    def load_weights(self, ckpt: CheckpointRef) -> None:
        self._run.load_state(ckpt.uri).result()

    def promote(
        self,
        ckpt: CheckpointRef,
        model_id: str,
        *,
        adopt_since: datetime | None = None,
        on_sending: Callable[[], None] | None = None,
    ) -> ModelRef:
        raise UsageError(
            "Modal Managed Spindle does not promote checkpoints to separate models",
            hint="use the run's deployable_checkpoint directly",
        )

    def sampler(self, ckpt: CheckpointRef | None) -> Sampler:
        if ckpt is not None and ckpt.kind != "sampler":
            raise UsageError(
                f"cannot sample from a {ckpt.kind} checkpoint ({ckpt.name!r})",
                hint="save a sampler checkpoint first",
            )
        token_sampler = (
            self._service.create_sampling_client(model_path=ckpt.uri)
            if ckpt is not None
            else self._service.create_sampling_client(base_model=self._profile.base_model)
        )
        sampler = ModalSampler(
            token_sampler,
            self._renderer,
            attempts=self._sample_attempts,
            backoff_s=self._sample_backoff_s,
            sleep=self._sleep,
            clock=self._clock,
        )
        with self._lock:
            self._samplers.append(sampler)
        return sampler

    # Internals.

    def _save(
        self, kind: Literal["training", "sampler"], name: str, *, epoch: int, step: int
    ) -> CheckpointRef:
        _check_checkpoint_name(name)
        uri = (
            self._run.save_state(name).result()
            if kind == "training"
            else self._run.save_weights_for_sampler(name).result()
        )
        return CheckpointRef(
            kind=kind,
            name=name,
            uri=uri,
            epoch=epoch,
            step=step,
            created_in_session=self.session_id,
        )

    def _check_batch(self, batch: Sequence[TokenizedExample]) -> None:
        if not batch:
            raise UsageError("training batch must not be empty")
        limit = self._profile.max_seq_len
        for index, example in enumerate(batch):
            if len(example.input_tokens) > limit:
                raise UsageError(
                    f"example {index} has {len(example.input_tokens)} tokens, over the "
                    f"{limit}-token context of {self._profile.alias}"
                )

    def _track[T](
        self, pending: PendingResult[Any], convert: Callable[[Any], T]
    ) -> _TrackedPending[T]:
        tracked = _TrackedPending(pending, convert, self._untrack)
        with self._lock:
            self._in_flight.append(tracked)
        return tracked

    def _untrack(self, tracked: _TrackedPending[Any]) -> None:
        with self._lock:
            if tracked in self._in_flight:
                self._in_flight.remove(tracked)

    def _drain(self, timeout_s: float) -> list[BaseException]:
        with self._lock:
            pending = list(self._in_flight)
        errors: list[BaseException] = []
        deadline = self._clock() + timeout_s
        for item in pending:
            remaining = max(0.0, deadline - self._clock())
            try:
                item.result(timeout=remaining)
            except BaseException as exc:
                errors.append(exc)
        return errors

    def _close_samplers(self) -> list[BaseException]:
        with self._lock:
            samplers = list(self._samplers)
            self._samplers.clear()
        errors: list[BaseException] = []
        for sampler in samplers:
            try:
                sampler.close()
            except BaseException as exc:
                errors.append(exc)
        return errors


class ModalBackend:
    """Opens LoRA training sessions on Modal Managed Spindle."""

    def __init__(
        self,
        client_factory: Callable[[], SpindleTraining],
        *,
        renderer: Callable[[ModelProfile], Renderer],
        max_seq_len: int | None = None,
        drain_timeout_s: float = DRAIN_TIMEOUT_S,
        sample_attempts: int = SAMPLE_ATTEMPTS,
        sample_backoff_s: float = SAMPLE_BACKOFF_S,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._client_factory = client_factory
        self._renderer = renderer
        self._max_seq_len = max_seq_len
        self._drain_timeout_s = drain_timeout_s
        self._sample_attempts = sample_attempts
        self._sample_backoff_s = sample_backoff_s
        self._sleep = sleep
        self._clock = clock

    @property
    def max_checkpoint_name_len(self) -> int:
        return MAX_CHECKPOINT_NAME_LEN

    @property
    def supports_resume(self) -> bool:
        return True

    @property
    def supports_promotion(self) -> bool:
        return False

    @contextmanager
    def open_session(
        self,
        profile: ModelProfile,
        lora: LoraConfig,
        *,
        resume_from: CheckpointRef | None = None,
        seed: int,
        max_seq_len: int,
    ) -> Iterator[TrainingSession]:
        _check_session(
            profile,
            lora,
            resume_from,
            seed=seed,
            max_seq_len=max_seq_len,
            cap=self._max_seq_len,
        )
        renderer = self._renderer(profile)
        client = self._client_factory()
        service: SpindleService | None = None
        run: SpindleRun | None = None
        session: ModalSession | None = None
        body_error: BaseException | None = None
        closing_errors: list[BaseException] = []
        try:
            service = client.service()
            if resume_from is not None:
                run = service.create_training_client_from_state_with_optimizer(resume_from.uri)
            else:
                run = service.create_lora_training_client(profile.base_model, lora.rank, seed=seed)
            session = ModalSession(
                service,
                run,
                profile,
                renderer,
                sample_attempts=self._sample_attempts,
                sample_backoff_s=self._sample_backoff_s,
                sleep=self._sleep,
                clock=self._clock,
            )
            yield session
        except BaseException as exc:
            body_error = exc
        finally:
            if session is not None and body_error is None:
                closing_errors.extend(session._drain(self._drain_timeout_s))
            if session is not None:
                closing_errors.extend(session._close_samplers())
            for resource in (run, service, client):
                if resource is not None:
                    try:
                        resource.close()
                    except BaseException as exc:
                        closing_errors.append(exc)
        raise_session_failure(body_error, closing_errors)


if TYPE_CHECKING:

    def _conforms_backend(backend: ModalBackend) -> TrainingBackend:
        return backend
