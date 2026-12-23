# SPDX-License-Identifier: Apache-2.0
#
# Unless explicitly stated otherwise all files in this repository are licensed under the Apache License Version 2.0.
#
# This product includes software developed at Datadog (https://www.datadoghq.com/).
# Copyright 2026-present Datadog, Inc.
"""The Tinker SDK and Managed Spindle HTTP client, behind a small typed interface.

This is the only module in :mod:`pup_finetune.providers.modal` that imports ``tinker``, and
only on first use, so listing providers, ``doctor``, ``auth login`` and ``preflight`` stay
lightweight and work without the SDK installed.

- :func:`fetch_capabilities` reads ``GET /api/v1/get_server_capabilities`` over ``httpx``
  (read-only, no SDK import), used by ``auth login modal`` and :meth:`ModalProvider.preflight`.
- :class:`SpindleTraining` opens a :class:`SpindleService` (one Tinker ``ServiceClient``
  pointed at Managed Spindle with ``Modal-Key``, ``Modal-Secret`` and
  ``Modal-Environment-Name`` headers).
- :class:`SpindleService` creates a :class:`SpindleRun` (one LoRA adapter being trained,
  fresh or resumed from a training checkpoint) and :class:`TokenSampler`\\s.
- :class:`SpindleRun` takes :class:`~pup_finetune.rendering.tokens.TokenizedExample`\\s and
  :class:`~pup_finetune.providers.base.AdamConfig` and returns plain results
  (:class:`ForwardOutput`, :class:`OptimStepOutput`, checkpoint URIs), so its callers never
  see an SDK type.

Every SDK or HTTP failure surfaces as an :class:`~pup_finetune.errors.ExternalError` with
source ``modal`` and a redacted message (see :func:`spindle_error`): no capacity or quota is
:class:`~pup_finetune.providers.base.ProviderCapacityError`, a rejected key or unauthorized
environment :class:`~pup_finetune.providers.base.ProviderAuthError`, and a server error or
dropped connection :class:`~pup_finetune.providers.base.TransientError`.
"""

from __future__ import annotations

import importlib
import inspect
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Final, Protocol

import httpx
from pydantic import SecretStr

from pup_finetune.credentials import login_hint
from pup_finetune.errors import (
    ExternalError,
    FinetuneError,
    UsageError,
    install_hint,
    reinstall_hint,
)
from pup_finetune.http_common import CLIENT_SOURCE, exception_reason
from pup_finetune.providers.base import (
    AdamConfig,
    PendingResult,
    ProviderAuthError,
    ProviderCapacityError,
    TransientError,
)
from pup_finetune.providers.modal import (
    CREDENTIALS,
    DEFAULT_BASE_URL,
    parse_proxy_token,
)
from pup_finetune.redaction import redact
from pup_finetune.rendering.tokens import TokenizedExample

__all__ = [
    "CAPACITY_HINT",
    "INSTALL_HINT",
    "MAX_CHECKPOINT_NAME_LEN",
    "SOURCE",
    "ForwardOutput",
    "OptimStepOutput",
    "SampledTokens",
    "ServerModel",
    "SpindleRun",
    "SpindleService",
    "SpindleTraining",
    "SpindleTrainingClient",
    "TokenSampler",
    "fetch_capabilities",
    "modal_headers",
    "spindle_error",
    "to_adam_params",
    "to_tinker_datum",
]

SOURCE: Final = "modal"
INSTALL_HINT: Final = install_hint("modal")
MAX_CHECKPOINT_NAME_LEN: Final = 64
"""Maximum checkpoint name length enforced before saving on Managed Spindle."""

CAPACITY_HINT: Final = (
    "Modal Managed Spindle has no training or admission capacity for this request right now; "
    "retry later"
)
_PROXY_AUTH_API_KEY: Final = "tml-modal-proxy-auth"
_LOSS_FN: Final = "cross_entropy"
_CAPABILITIES_PATH: Final = "/api/v1/get_server_capabilities"
_HTTP_STATUS: Final = re.compile(r"\bHTTP (\d{3})\b")
_CONNECTION_ERRORS: Final = frozenset({"APIConnectionError", "APITimeoutError", "TransportError"})
_CAPACITY_MARKERS: Final = (
    "out of capacity",
    "at capacity",
    "capacity_exhausted",
    "resource_exhausted",
    "rate limit",
    "too many requests",
    "quota",
    "admission",
)
_DETAIL_LIMIT: Final = 300
_CHAIN_LIMIT: Final = 8
_MAX_CAPABILITIES_BYTES: Final = 4 * 1024 * 1024


# --- Results ------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ServerModel:
    """One model advertised by Managed Spindle's ``get_server_capabilities``."""

    model_name: str
    max_context_length: int | None = None


@dataclass(frozen=True, slots=True)
class ForwardOutput:
    """What a forward or forward-backward pass over a batch returned."""

    metrics: Mapping[str, float]
    logprobs: tuple[tuple[float, ...], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))


@dataclass(frozen=True, slots=True)
class OptimStepOutput:
    """What an optimizer step returned."""

    metrics: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))


@dataclass(frozen=True, slots=True)
class SampledTokens:
    """One sampled completion: its tokens and why sampling stopped (``stop`` or ``length``)."""

    tokens: tuple[int, ...]
    stop_reason: str | None = None


# --- Protocols ----------------------------------------------------------------------------


class TokenSampler(Protocol):
    """Samples token sequences from a base model or a sampler checkpoint."""

    def sample(
        self,
        prompt_tokens: Sequence[int],
        *,
        max_tokens: int,
        stop: Sequence[int] = (),
        seed: int | None = None,
    ) -> PendingResult[SampledTokens]:
        """Sample one greedy completion starting after ``prompt_tokens``."""
        ...

    def close(self) -> None:
        """Release any resources held by the sampler."""
        ...


class SpindleRun(Protocol):
    """One LoRA training client inside a Managed Spindle session."""

    @property
    def run_id(self) -> str:
        """The server's identifier for this training run."""
        ...

    def forward_backward(self, batch: Sequence[TokenizedExample]) -> PendingResult[ForwardOutput]:
        """Compute cross-entropy loss and accumulate gradients over ``batch``."""
        ...

    def forward(self, batch: Sequence[TokenizedExample]) -> PendingResult[ForwardOutput]:
        """Compute forward-only logprobs over ``batch`` without touching gradients."""
        ...

    def optim_step(self, adam: AdamConfig) -> PendingResult[OptimStepOutput]:
        """Apply accumulated gradients with ``adam``."""
        ...

    def save_state(self, name: str) -> PendingResult[str]:
        """Save a resumable training checkpoint (weights + optimizer); returns its URI."""
        ...

    def save_weights_for_sampler(self, name: str) -> PendingResult[str]:
        """Save weights-only sampler checkpoint; returns its URI."""
        ...

    def load_state(self, path: str) -> PendingResult[None]:
        """Load weights from a saved checkpoint URI into this run."""
        ...

    def close(self) -> None:
        """Release client-side resources for this run."""
        ...


class SpindleService(Protocol):
    """One Managed Spindle service client."""

    @property
    def session_id(self) -> str:
        """The session identifier recorded on checkpoints."""
        ...

    def create_lora_training_client(
        self, base_model: str, rank: int, *, seed: int | None = None
    ) -> SpindleRun:
        """Start a new LoRA training run for ``base_model``."""
        ...

    def create_training_client_from_state_with_optimizer(self, path: str) -> SpindleRun:
        """Resume a training run from a saved training checkpoint URI."""
        ...

    def create_sampling_client(
        self, *, base_model: str | None = None, model_path: str | None = None
    ) -> TokenSampler:
        """Open a sampler for ``base_model`` or a saved sampler checkpoint ``model_path``."""
        ...

    def close(self) -> None:
        """Close the service client and its underlying HTTP connections."""
        ...


class SpindleTraining(Protocol):
    """Entry point for Managed Spindle training sessions."""

    def service(self) -> SpindleService:
        """Open a new Managed Spindle service client."""
        ...

    def close(self) -> None:
        """Release any resources owned by this client."""
        ...


# --- Headers and HTTP capabilities --------------------------------------------------------


def modal_headers(api_key: SecretStr, *, environment: str) -> dict[str, str]:
    """The Modal proxy auth and environment headers for Managed Spindle."""
    key, secret = parse_proxy_token(api_key)
    return {
        "Modal-Key": key,
        "Modal-Secret": secret,
        "Modal-Environment-Name": environment,
        "User-Agent": CLIENT_SOURCE,
    }


def fetch_capabilities(
    api_key: SecretStr,
    *,
    environment: str,
    base_url: str = DEFAULT_BASE_URL,
    timeout: float = 30.0,
    transport: httpx.BaseTransport | None = None,
) -> list[ServerModel]:
    """Read the models Managed Spindle serves right now via ``GET /api/v1/get_server_capabilities``.

    Read-only and requires no ``tinker`` import. Raises :class:`ProviderAuthError` on 401/403,
    :class:`ProviderCapacityError` on 429, :class:`TransientError` on 5xx/timeouts/connection
    errors, and :class:`ExternalError` on other failures or malformed answers.
    """
    headers = modal_headers(api_key, environment=environment)
    url = base_url.rstrip("/") + _CAPABILITIES_PATH
    try:
        with httpx.Client(
            timeout=timeout,
            transport=transport,
            follow_redirects=False,
        ) as client:
            response = client.get(url, headers=headers)
    except (httpx.TimeoutException, httpx.TransportError) as exc:
        raise TransientError(
            f"could not reach Modal Managed Spindle: {exception_reason(exc)}",
            source=SOURCE,
        ) from exc

    if response.status_code in (401, 403):
        detail = _response_detail(response)
        raise ProviderAuthError(
            f"HTTP {response.status_code}: {detail}" if detail else f"HTTP {response.status_code}",
            source=SOURCE,
            hint=login_hint(CREDENTIALS),
        )
    if response.status_code == 429:
        detail = _response_detail(response)
        raise ProviderCapacityError(
            f"HTTP 429: {detail}" if detail else "HTTP 429: rate limited",
            source=SOURCE,
            hint=CAPACITY_HINT,
        )
    if response.status_code == 408 or response.status_code >= 500:
        detail = _response_detail(response)
        raise TransientError(
            f"HTTP {response.status_code}: {detail}" if detail else f"HTTP {response.status_code}",
            source=SOURCE,
        )
    if response.status_code != 200:
        detail = _response_detail(response)
        raise ExternalError(
            f"Modal Managed Spindle returned HTTP {response.status_code}"
            + (f": {detail}" if detail else ""),
            source=SOURCE,
        )
    if len(response.content) > _MAX_CAPABILITIES_BYTES:
        raise ExternalError(
            "Modal Managed Spindle capabilities response exceeded size limit", source=SOURCE
        )
    try:
        payload = response.json()
    except ValueError as exc:
        raise ExternalError(
            "Modal Managed Spindle returned non-JSON capabilities", source=SOURCE
        ) from exc
    if not isinstance(payload, Mapping) or not isinstance(payload.get("supported_models"), list):
        raise ExternalError(
            "Modal Managed Spindle capabilities response lacked `supported_models`",
            source=SOURCE,
        )
    models: list[ServerModel] = []
    for item in payload["supported_models"]:
        if not isinstance(item, Mapping):
            continue
        name = item.get("model_name")
        if not isinstance(name, str) or not name.strip():
            continue
        raw_ctx = item.get("max_context_length")
        max_ctx = raw_ctx if isinstance(raw_ctx, int) and not isinstance(raw_ctx, bool) else None
        models.append(ServerModel(model_name=name.strip(), max_context_length=max_ctx))
    return models


def _response_detail(response: httpx.Response) -> str:
    try:
        data = response.json()
        if isinstance(data, Mapping):
            for key in ("detail", "error", "message"):
                val = data.get(key)
                if isinstance(val, str) and val.strip():
                    return redact(val.strip()[:_DETAIL_LIMIT])
    except ValueError:
        pass
    text = response.text.strip()
    return redact(text[:_DETAIL_LIMIT]) if text else ""


# --- SDK loading and error mapping --------------------------------------------------------


def _is_sdk_module(name: str) -> bool:
    return name == "tinker" or name.startswith("tinker.")


def _import_tinker() -> Any:
    try:
        return importlib.import_module("tinker")
    except ModuleNotFoundError as exc:
        missing = exc.name or "tinker"
        if not _is_sdk_module(missing):
            raise UsageError(
                f"the Tinker SDK is installed but cannot be loaded (missing {missing!r})",
                hint=reinstall_hint("modal"),
            ) from exc
        raise UsageError(
            "training on Modal needs the Tinker SDK, which is not installed",
            hint=INSTALL_HINT,
        ) from exc


def _tinker_types() -> Any:
    return _import_tinker().types


def spindle_error(exc: BaseException, *, action: str) -> ExternalError:
    """Map an SDK or transport exception to our provider-neutral error hierarchy."""
    if isinstance(exc, ExternalError):
        return exc
    status = _status_of(exc)
    detail = _detail_of(exc)
    message = f"{action} failed: {detail}" if detail else f"{action} failed"
    if status in (401, 403):
        return ProviderAuthError(message, source=SOURCE, hint=login_hint(CREDENTIALS))
    if status == 429 or _looks_like_capacity(detail):
        return ProviderCapacityError(message, source=SOURCE, hint=CAPACITY_HINT)
    if (
        status == 408
        or (status is not None and status >= 500)
        or isinstance(exc, TimeoutError | ConnectionError)
        or type(exc).__name__ in _CONNECTION_ERRORS
    ):
        return TransientError(message, source=SOURCE)
    return ExternalError(message, source=SOURCE)


def _status_of(exc: BaseException) -> int | None:
    seen: set[int] = set()
    cur: BaseException | None = exc
    for _ in range(_CHAIN_LIMIT):
        if cur is None or id(cur) in seen:
            break
        seen.add(id(cur))
        code = getattr(cur, "status_code", None)
        if isinstance(code, int):
            return code
        match = _HTTP_STATUS.search(str(cur))
        if match is not None:
            return int(match.group(1))
        cur = cur.__cause__ or cur.__context__
    return None


def _detail_of(exc: BaseException) -> str:
    text = redact(" ".join(str(exc).split()))
    return text[:_DETAIL_LIMIT] if text else type(exc).__name__


def _looks_like_capacity(detail: str) -> bool:
    lowered = detail.lower()
    return any(marker in lowered for marker in _CAPACITY_MARKERS)


# --- Converters ---------------------------------------------------------------------------


def to_tinker_datum(example: TokenizedExample) -> Any:
    """Convert a neutral :class:`TokenizedExample` to a ``tinker.types.Datum``."""
    types = _tinker_types()
    return types.Datum(
        model_input=types.ModelInput.from_ints(list(example.input_tokens)),
        loss_fn_inputs={
            "target_tokens": types.TensorData(
                data=list(example.target_tokens),
                dtype="int64",
                shape=[len(example.target_tokens)],
            ),
            "weights": types.TensorData(
                data=list(example.weights),
                dtype="float32",
                shape=[len(example.weights)],
            ),
        },
    )


def to_adam_params(adam: AdamConfig) -> Any:
    """Convert a neutral :class:`AdamConfig` to ``tinker.types.AdamParams``."""
    return _tinker_types().AdamParams(
        learning_rate=adam.learning_rate,
        beta1=adam.beta1,
        beta2=adam.beta2,
        eps=adam.eps,
        weight_decay=adam.weight_decay,
        grad_clip_norm=adam.grad_clip_norm,
    )


def _numeric_metrics(raw: object) -> dict[str, float]:
    if not isinstance(raw, Mapping):
        return {}
    return {
        str(k): float(v)
        for k, v in raw.items()
        if isinstance(v, int | float) and not isinstance(v, bool)
    }


def _extract_logprobs(raw: Any, batch_size: int) -> tuple[tuple[float, ...], ...]:
    outputs = getattr(raw, "loss_fn_outputs", None)
    if not isinstance(outputs, Sequence) or len(outputs) != batch_size:
        count = len(outputs) if isinstance(outputs, Sequence) else "no"
        raise ExternalError(
            f"Modal returned {count} outputs for a batch of {batch_size}",
            source=SOURCE,
        )
    result: list[tuple[float, ...]] = []
    for index, item in enumerate(outputs):
        if not isinstance(item, Mapping) or "logprobs" not in item:
            raise ExternalError(
                f"Modal forward output {index} returned without logprobs",
                source=SOURCE,
            )
        tensor = item["logprobs"]
        data = getattr(tensor, "data", tensor)
        if not isinstance(data, Sequence):
            raise ExternalError(
                f"Modal forward output {index} logprobs were not a sequence",
                source=SOURCE,
            )
        result.append(tuple(float(v) for v in data))
    return tuple(result)


# --- SDK wrappers -------------------------------------------------------------------------


class _MappedFuture[T]:
    """Adapts a Tinker future into :class:`PendingResult` with error mapping."""

    def __init__(self, future: Any, convert: Callable[[Any], T], *, action: str) -> None:
        self._future = future
        self._convert = convert
        self._action = action

    def result(self, timeout: float | None = None) -> T:
        try:
            raw = self._future.result(timeout=timeout)
        except FinetuneError:
            raise
        except Exception as exc:
            raise spindle_error(exc, action=self._action) from exc
        return self._convert(raw)


class _Sampler:
    def __init__(self, sdk: Any) -> None:
        self._sdk = sdk

    def sample(
        self,
        prompt_tokens: Sequence[int],
        *,
        max_tokens: int,
        stop: Sequence[int] = (),
        seed: int | None = None,
    ) -> PendingResult[SampledTokens]:
        types = _tinker_types()
        prompt = types.ModelInput.from_ints(list(prompt_tokens))
        params = types.SamplingParams(
            max_tokens=max_tokens,
            temperature=0.0,
            stop=list(stop) if stop else None,
            seed=seed,
        )
        try:
            future = self._sdk.sample(prompt=prompt, num_samples=1, sampling_params=params)
        except Exception as exc:
            raise spindle_error(exc, action="sampling") from exc
        return _MappedFuture(future, _convert_sample, action="sampling")

    def close(self) -> None:
        close = getattr(self._sdk, "close", None)
        if callable(close):
            close()


def _convert_sample(raw: Any) -> SampledTokens:
    sequences = getattr(raw, "sequences", None)
    if not isinstance(sequences, Sequence) or not sequences:
        raise ExternalError("Modal returned no sampled sequence", source=SOURCE)
    seq = sequences[0]
    tokens = tuple(int(tok) for tok in getattr(seq, "tokens", ()))
    stop_reason = getattr(seq, "stop_reason", None)
    return SampledTokens(
        tokens=tokens,
        stop_reason=str(stop_reason) if stop_reason is not None else None,
    )


class _Run:
    def __init__(self, sdk: Any) -> None:
        self._sdk = sdk
        self._run_id = str(getattr(sdk, "model_id", "") or id(sdk))

    @property
    def run_id(self) -> str:
        return self._run_id

    def forward_backward(self, batch: Sequence[TokenizedExample]) -> PendingResult[ForwardOutput]:
        data = [to_tinker_datum(example) for example in batch]
        try:
            future = self._sdk.forward_backward(data, _LOSS_FN)
        except Exception as exc:
            raise spindle_error(exc, action="forward_backward") from exc
        return _MappedFuture(
            future,
            lambda raw: ForwardOutput(metrics=_numeric_metrics(getattr(raw, "metrics", None))),
            action="forward_backward",
        )

    def forward(self, batch: Sequence[TokenizedExample]) -> PendingResult[ForwardOutput]:
        data = [to_tinker_datum(example) for example in batch]
        size = len(batch)
        try:
            future = self._sdk.forward(data, _LOSS_FN)
        except Exception as exc:
            raise spindle_error(exc, action="forward") from exc
        return _MappedFuture(
            future,
            lambda raw: ForwardOutput(
                metrics=_numeric_metrics(getattr(raw, "metrics", None)),
                logprobs=_extract_logprobs(raw, size),
            ),
            action="forward",
        )

    def optim_step(self, adam: AdamConfig) -> PendingResult[OptimStepOutput]:
        params = to_adam_params(adam)
        try:
            future = self._sdk.optim_step(params)
        except Exception as exc:
            raise spindle_error(exc, action="optim_step") from exc
        return _MappedFuture(
            future,
            lambda raw: OptimStepOutput(metrics=_numeric_metrics(getattr(raw, "metrics", None))),
            action="optim_step",
        )

    def save_state(self, name: str) -> PendingResult[str]:
        try:
            future = self._sdk.save_state(name)
        except Exception as exc:
            raise spindle_error(exc, action="save_state") from exc
        return _MappedFuture(future, _checkpoint_path, action="save_state")

    def save_weights_for_sampler(self, name: str) -> PendingResult[str]:
        try:
            future = self._sdk.save_weights_for_sampler(name)
        except Exception as exc:
            raise spindle_error(exc, action="save_weights_for_sampler") from exc
        return _MappedFuture(future, _checkpoint_path, action="save_weights_for_sampler")

    def load_state(self, path: str) -> PendingResult[None]:
        try:
            future = self._sdk.load_state(path)
        except Exception as exc:
            raise spindle_error(exc, action="load_state") from exc
        return _MappedFuture(future, lambda _: None, action="load_state")

    def close(self) -> None:
        close = getattr(self._sdk, "close", None)
        if callable(close):
            close()


def _checkpoint_path(raw: Any) -> str:
    path = getattr(raw, "path", None)
    if not isinstance(path, str) or not path:
        raise ExternalError("Modal returned no checkpoint path", source=SOURCE)
    return path


def _header_kwarg(service_cls: type[Any]) -> str:
    """``default_headers_overrides`` on newer Tinker, else ``default_headers``."""
    params = inspect.signature(service_cls.__init__).parameters
    return (
        "default_headers_overrides" if "default_headers_overrides" in params else "default_headers"
    )


class _Service:
    def __init__(self, sdk: Any) -> None:
        self._sdk = sdk
        holder = getattr(sdk, "holder", None)
        sid = getattr(holder, "_session_id", None) or getattr(sdk, "session_id", None)
        self._session_id = str(sid) if sid else f"modal-{id(sdk):x}"

    @property
    def session_id(self) -> str:
        return self._session_id

    def create_lora_training_client(
        self, base_model: str, rank: int, *, seed: int | None = None
    ) -> SpindleRun:
        try:
            run = self._sdk.create_lora_training_client(base_model=base_model, rank=rank, seed=seed)
        except Exception as exc:
            raise spindle_error(exc, action="starting training") from exc
        return _Run(run)

    def create_training_client_from_state_with_optimizer(self, path: str) -> SpindleRun:
        try:
            run = self._sdk.create_training_client_from_state_with_optimizer(path)
        except Exception as exc:
            raise spindle_error(exc, action="resuming training") from exc
        return _Run(run)

    def create_sampling_client(
        self, *, base_model: str | None = None, model_path: str | None = None
    ) -> TokenSampler:
        if (base_model is None) == (model_path is None):
            raise UsageError("create_sampling_client needs exactly one of base_model or model_path")
        try:
            if model_path is not None:
                sampler = self._sdk.create_sampling_client(model_path=model_path)
            else:
                sampler = self._sdk.create_sampling_client(base_model=base_model)
        except Exception as exc:
            raise spindle_error(exc, action="opening sampler") from exc
        return _Sampler(sampler)

    def close(self) -> None:
        close = getattr(self._sdk, "close", None)
        if callable(close):
            close()


class SpindleTrainingClient:
    """Real :class:`SpindleTraining` backed by ``tinker.ServiceClient``."""

    def __init__(
        self,
        api_key: SecretStr,
        *,
        environment: str,
        base_url: str = DEFAULT_BASE_URL,
    ) -> None:
        self._headers = modal_headers(api_key, environment=environment)
        self._base_url = base_url.rstrip("/")

    def service(self) -> SpindleService:
        tinker = _import_tinker()
        service_cls = tinker.ServiceClient
        kwargs: dict[str, Any] = {
            "base_url": self._base_url,
            "api_key": _PROXY_AUTH_API_KEY,
            _header_kwarg(service_cls): dict(self._headers),
            # Tinker's default pyqwest transport hangs against Modal's flash-proxy ingress;
            # standard httpx works reliably across all Tinker versions.
            "http_client": httpx.AsyncClient(),
        }
        try:
            sdk = service_cls(**kwargs)
        except Exception as exc:
            raise spindle_error(exc, action="connecting to Modal Managed Spindle") from exc
        return _Service(sdk)

    def close(self) -> None:
        return None
