# SPDX-License-Identifier: Apache-2.0
#
# Unless explicitly stated otherwise all files in this repository are licensed under the Apache License Version 2.0.
#
# This product includes software developed at Datadog (https://www.datadoghq.com/).
# Copyright 2026-present Datadog, Inc.
"""The ``modal`` provider: Managed Spindle model profiles, preflight, rendering and training.

:class:`ModalProvider` serves the Managed Spindle profiles in :mod:`.models`, checks with
Managed Spindle's ``get_server_capabilities`` that a model can be trained right now
(:meth:`ModalProvider.preflight`), renders each profile with its model family's Hugging Face
chat template, and trains through :class:`~.backend.ModalBackend` (:meth:`~ModalProvider.backend`).

Building the provider is cheap: ``transformers`` loads only when a renderer first needs its
tokenizer, and ``tinker`` only when :meth:`~ModalProvider.backend` opens a session. The proxy
token is resolved (``MODAL_PROXY_TOKEN``, OS keychain, or ``MODAL_PROXY_KEY`` /
``MODAL_PROXY_SECRET``) on the first API call or session, never earlier, and is passed to
clients explicitly.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import os
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, Final
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

from pup_finetune import credentials
from pup_finetune.errors import UsageError
from pup_finetune.providers.base import (
    DeploymentRequest,
    DeployOptions,
    Endpoint,
    ModelProfile,
    ModelRef,
    SamplingUsage,
    SmokeTest,
    TrainingUsage,
    find_profile,
    sampling_usage_text,
    training_usage_text,
)
from pup_finetune.providers.modal import (
    DEFAULT_BASE_URL,
    PROVIDER_NAME,
    read_proxy_env_pair,
    resolve_environment,
)
from pup_finetune.providers.modal.models import PROFILES, SHORT_CONTEXT_SLUGS
from pup_finetune.providers.options import parse_options
from pup_finetune.rendering.families import get_family
from pup_finetune.rendering.hf import INSTALL_HINT, ChatTokenizer, HFChatTemplateRenderer
from pup_finetune.runtime import Runtime

if TYPE_CHECKING:
    import httpx

    from pup_finetune.providers.base import Provider
    from pup_finetune.providers.modal.backend import ModalBackend
    from pup_finetune.providers.modal.client import ServerModel, SpindleTraining

__all__ = [
    "MAX_SEQ_LEN",
    "ModalOptions",
    "ModalProvider",
    "TrainingClientFactory",
    "preflight_match",
]

TrainingClientFactory = Callable[[SecretStr, str, str], "SpindleTraining"]
"""Builds the Managed Spindle training client from ``(api_key, environment, base_url)``."""

MAX_SEQ_LEN: Final = max(profile.max_seq_len for profile in PROFILES)
"""The largest training context of any profile: the bound on the ``max_seq_len`` option."""

_DEPLOY_UNAVAILABLE: Final = "deploying on Modal is not available in this version of pup-finetune"
_DEPLOY_HINT: Final = (
    "download the LoRA checkpoint from Spindle or contact Modal Inference for a dedicated endpoint"
)


class ModalOptions(BaseModel):
    """The Modal Managed Spindle provider's options, all optional.

    - ``max_seq_len`` caps the training context below the profile's, in tokens.
    - ``environment`` sets the ``Modal-Environment-Name`` header (defaults to
      ``MODAL_ENVIRONMENT_NAME``, ``MODAL_ENVIRONMENT``, or ``main``).
    - ``base_url`` overrides the Managed Spindle server URL (defaults to
      ``https://spindle.us-east.modal.direct``).
    """

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    max_seq_len: int | None = Field(default=None, ge=1, le=MAX_SEQ_LEN)
    environment: str | None = Field(default=None, min_length=1)
    base_url: str | None = Field(default=None, min_length=1)

    @field_validator("environment")
    @classmethod
    def _strip_environment(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("environment must not be blank")
        return stripped

    @field_validator("base_url")
    @classmethod
    def _validate_base_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip().rstrip("/")
        parts = urlsplit(stripped)
        if parts.scheme not in ("https", "http") or not parts.netloc:
            raise ValueError("base_url must be an http(s) URL")
        return stripped

    @classmethod
    def parse(cls, options: Mapping[str, Any]) -> ModalOptions:
        """Validate ``options``, decoding string values as JSON, or raise :class:`UsageError`."""
        return parse_options(
            cls, options, provider=PROVIDER_NAME, example="max_seq_len=65536 environment=main"
        )


def preflight_match(
    profile: ModelProfile,
    supported: list[ServerModel],
    *,
    requested_max_seq_len: int | None = None,
) -> int | None:
    """Find ``profile`` in Managed Spindle's ``supported`` models and return its context limit.

    Checks ``profile.base_model`` first; if absent and the profile has a shorter-context slug
    in :data:`SHORT_CONTEXT_SLUGS`, checks that slug as well. Raises :class:`UsageError` when
    the server does not serve the model or its context is shorter than
    ``requested_max_seq_len``.
    """
    by_name = {model.model_name.casefold(): model for model in supported}
    candidate = by_name.get(profile.base_model.casefold())
    fallback_limit: int | None = None
    if candidate is None and profile.alias in SHORT_CONTEXT_SLUGS:
        short_slug, short_limit = SHORT_CONTEXT_SLUGS[profile.alias]
        candidate = by_name.get(short_slug.casefold())
        fallback_limit = short_limit
    if candidate is None:
        offered = ", ".join(m.model_name for m in supported) or "none"
        raise UsageError(
            f"Modal Managed Spindle does not currently serve {profile.base_model} "
            f"(available: {offered})",
            hint="check `pup finetune models list --provider modal --check`, or choose another "
            "model",
        )
    limit = (
        candidate.max_context_length if candidate.max_context_length is not None else fallback_limit
    )
    if requested_max_seq_len is not None and limit is not None and limit < requested_max_seq_len:
        raise UsageError(
            f"Modal Managed Spindle serves {candidate.model_name} up to {limit} tokens, "
            f"shorter than the requested max_seq_len of {requested_max_seq_len}",
            hint=f"pass --max-seq-len N with N at most {limit}",
        )
    return limit


class ModalProvider:
    """The ``modal`` provider (Managed Spindle). See the module docstring."""

    def __init__(
        self,
        runtime: Runtime,
        *,
        env: Mapping[str, str] | None = None,
        transport: httpx.BaseTransport | None = None,
        tokenizer: ChatTokenizer | None = None,
        training_client: TrainingClientFactory | None = None,
    ) -> None:
        self.runtime = runtime
        self.options = ModalOptions()
        self._env = env
        self._transport = transport
        self._tokenizer = tokenizer
        self._training_client = training_client
        self._api_key: SecretStr | None = None

    @property
    def name(self) -> str:
        return PROVIDER_NAME

    def models(self) -> list[ModelProfile]:
        return list(PROFILES)

    def resolve_model(self, alias_or_id: str) -> ModelProfile:
        for profile in PROFILES:
            short = SHORT_CONTEXT_SLUGS.get(profile.alias)
            if short is not None and alias_or_id.casefold() == short[0].casefold():
                return profile
        return find_profile(PROFILES, alias_or_id, provider=PROVIDER_NAME)

    def preflight(self, profile: ModelProfile) -> int | None:
        """Confirm with Managed Spindle that ``profile`` is available right now.

        Returns the server's reported context limit (or ``None`` when not reported).
        """
        from pup_finetune.providers.modal.client import fetch_capabilities

        self._own(profile)
        requested = self.options.max_seq_len
        if requested is not None and requested > profile.max_seq_len:
            raise UsageError(
                f"max_seq_len {requested} is over the {profile.max_seq_len}-token context "
                f"of {profile.alias}"
            )
        supported = fetch_capabilities(
            self._key(),
            environment=self._environment(),
            base_url=self._base_url(),
            transport=self._transport,
        )
        return preflight_match(profile, supported, requested_max_seq_len=requested)

    def renderer(self, profile: ModelProfile) -> HFChatTemplateRenderer:
        self._own(profile)
        try:
            family = get_family(profile.renderer)
        except KeyError as exc:
            raise UsageError(
                f"{profile.alias} names unknown renderer {profile.renderer!r}"
            ) from exc
        if self._tokenizer is None and not _transformers_installed():
            raise UsageError(
                "rendering for Modal needs the Hugging Face transformers package, which is "
                "not installed",
                hint=INSTALL_HINT,
            )
        return family.renderer(tokenizer=self._tokenizer)

    def training_profile(self, profile: ModelProfile) -> ModelProfile:
        """``profile`` with its context cut to ``max_seq_len`` (and routed to the shorter-context
        Managed Spindle slug when one fits)."""
        self._own(profile)
        cap = self.options.max_seq_len
        if cap is None or cap == profile.max_seq_len:
            return profile
        if cap > profile.max_seq_len:
            raise UsageError(
                f"the max_seq_len provider option of {cap} is over the "
                f"{profile.max_seq_len}-token context of {profile.alias}",
                hint=f"pass --max-seq-len N with N at most {profile.max_seq_len}",
            )
        base_model = profile.base_model
        short = SHORT_CONTEXT_SLUGS.get(profile.alias)
        if short is not None and cap <= short[1]:
            base_model = short[0]
        return dataclasses.replace(profile, base_model=base_model, max_seq_len=cap)

    def training_billing(self, usage: TrainingUsage) -> str:
        return (
            "Modal Managed Spindle bills training tokens at its own rates, which pup-finetune "
            f"does not know: it trains on {training_usage_text(usage)}"
        )

    def sampling_billing(self, usage: SamplingUsage) -> str:
        return (
            "Modal Managed Spindle bills sampling tokens at its own rates, which pup-finetune "
            f"does not know: {sampling_usage_text(usage)}"
        )

    def backend(self) -> ModalBackend:
        from pup_finetune.providers.modal.backend import ModalBackend

        return ModalBackend(
            self._new_training_client,
            renderer=self.renderer,
            max_seq_len=self.options.max_seq_len,
        )

    def validate_options(self, options: Mapping[str, Any]) -> dict[str, Any]:
        parsed = ModalOptions.parse(options)
        self.options = parsed
        return parsed.model_dump(exclude_unset=True)

    def deploy(
        self,
        model: ModelRef,
        options: DeployOptions,
        *,
        on_creating: Callable[[DeploymentRequest], None] | None = None,
        on_created: Callable[[Endpoint, str], None] | None = None,
    ) -> Endpoint:
        raise UsageError(_DEPLOY_UNAVAILABLE, hint=_DEPLOY_HINT)

    def deployment_name(self, deployment_id: str) -> str | None:
        return None

    def owns_deployment(self, request: DeploymentRequest) -> bool | None:
        raise UsageError(_DEPLOY_UNAVAILABLE, hint=_DEPLOY_HINT)

    def smoke_test(self, endpoint: Endpoint) -> SmokeTest:
        raise UsageError(_DEPLOY_UNAVAILABLE, hint=_DEPLOY_HINT)

    def undeploy(self, endpoint: Endpoint) -> bool:
        raise UsageError(_DEPLOY_UNAVAILABLE, hint=_DEPLOY_HINT)

    # Internals.

    def _own(self, profile: ModelProfile) -> None:
        if profile.provider != PROVIDER_NAME:
            raise UsageError(
                f"the modal provider does not serve {profile.provider}/{profile.alias}"
            )

    def _environ(self) -> Mapping[str, str]:
        return self._env if self._env is not None else os.environ

    def _environment(self) -> str:
        return resolve_environment(self.options.environment, env=self._environ())

    def _base_url(self) -> str:
        return self.options.base_url or DEFAULT_BASE_URL

    def _key(self) -> SecretStr:
        if self._api_key is None:
            env = self._environ()
            try:
                self._api_key = credentials.resolve(PROVIDER_NAME, env=env).value
            except UsageError:
                pair = read_proxy_env_pair(env)
                if pair is None:
                    raise
                self._api_key = SecretStr(pair)
        return self._api_key

    def _new_training_client(self) -> SpindleTraining:
        key = self._key()
        environment = self._environment()
        base_url = self._base_url()
        if self._training_client is not None:
            return self._training_client(key, environment, base_url)
        from pup_finetune.providers.modal.client import SpindleTrainingClient

        return SpindleTrainingClient(key, environment=environment, base_url=base_url)


def _transformers_installed() -> bool:
    try:
        return importlib.util.find_spec("transformers") is not None
    except (ImportError, ValueError):
        return False


if TYPE_CHECKING:

    def _conforms(provider: ModalProvider) -> Provider:
        return provider
