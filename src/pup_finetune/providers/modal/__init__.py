# SPDX-License-Identifier: Apache-2.0
#
# Unless explicitly stated otherwise all files in this repository are licensed under the Apache License Version 2.0.
#
# This product includes software developed at Datadog (https://www.datadoghq.com/).
# Copyright 2026-present Datadog, Inc.
"""Modal: LoRA fine-tuning on Modal Managed Spindle, and the proxy token credential.

Importing this package is cheap and has one effect: it registers the Modal
:class:`~pup_finetune.credentials.CredentialSpec` (``MODAL_PROXY_TOKEN`` in the
``wk-<id>.ws-<secret>`` combined bearer format, then the OS keychain, then, read only, the
``MODAL_PROXY_KEY`` / ``MODAL_PROXY_SECRET`` or ``MODAL_PROXY_TOKEN_ID`` /
``MODAL_PROXY_TOKEN_SECRET`` environment variable pairs), so ``auth login modal``,
``auth status`` and ``doctor`` know about the credential without importing an HTTP client or a
tokenizer. The provider registry imports it.

- :mod:`.models` is the table of supported Managed Spindle model profiles.
- :mod:`.provider` has :class:`~.provider.ModalProvider`, which the registry builds.
- :mod:`.client` wraps the Tinker SDK and Spindle HTTP capabilities (the only module that
  loads ``tinker``).
- :mod:`.backend` trains through it: sessions, checkpoints and samplers.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

from pydantic import SecretStr

from pup_finetune import credentials
from pup_finetune.errors import UsageError
from pup_finetune.redaction import register_secret

if TYPE_CHECKING:
    import httpx

__all__ = [
    "CREDENTIALS",
    "DEFAULT_BASE_URL",
    "DEFAULT_ENVIRONMENT",
    "ENVIRONMENT_ENV_VARS",
    "ENV_VAR",
    "PROVIDER_NAME",
    "PROXY_ENV_PAIRS",
    "parse_proxy_token",
    "read_proxy_env_pair",
    "resolve_environment",
    "validate_key",
]

PROVIDER_NAME: Final = "modal"
ENV_VAR: Final = "MODAL_PROXY_TOKEN"
DEFAULT_BASE_URL: Final = "https://spindle.us-east.modal.direct"
DEFAULT_ENVIRONMENT: Final = "main"
ENVIRONMENT_ENV_VARS: Final[tuple[str, ...]] = ("MODAL_ENVIRONMENT_NAME", "MODAL_ENVIRONMENT")
PROXY_ENV_PAIRS: Final[tuple[tuple[str, str], ...]] = (
    ("MODAL_PROXY_KEY", "MODAL_PROXY_SECRET"),
    ("MODAL_PROXY_TOKEN_ID", "MODAL_PROXY_TOKEN_SECRET"),
)

_PROXY_HINT: Final = (
    "create a Modal proxy token with `modal workspace proxy-tokens create --name spindle` and "
    "format it as `wk-<id>.ws-<secret>`"
)


def parse_proxy_token(token: SecretStr) -> tuple[str, str]:
    """Split a combined Modal proxy token ``wk-<id>.ws-<secret>`` into ``(key, secret)``.

    Registers both halves for redaction. Raises :class:`UsageError` when the token does not
    carry the ``wk-`` / ``ws-`` prefixes separated by ``.``.
    """
    raw = token.get_secret_value().strip()
    register_secret(raw)
    key, sep, secret = raw.partition(".")
    if not sep or not key.startswith("wk-") or not secret.startswith("ws-"):
        raise UsageError(
            "Modal proxy token must have the form `wk-<id>.ws-<secret>`",
            hint=_PROXY_HINT,
        )
    if len(key) <= 3 or len(secret) <= 3 or "." in secret or any(c.isspace() for c in raw):
        raise UsageError(
            "Modal proxy token must have the form `wk-<id>.ws-<secret>`",
            hint=_PROXY_HINT,
        )
    register_secret(key)
    register_secret(secret)
    return key, secret


def read_proxy_env_pair(env: Mapping[str, str] | None = None) -> str | None:
    """Read a Modal proxy token pair from ``MODAL_PROXY_KEY`` / ``MODAL_PROXY_SECRET`` (or
    ``MODAL_PROXY_TOKEN_ID`` / ``MODAL_PROXY_TOKEN_SECRET``) as ``wk-<id>.ws-<secret>``.

    Read-only fallback when ``MODAL_PROXY_TOKEN`` and the OS keychain are unset. Returns
    ``None`` when no pair is set (or only one half is set).
    """
    environ = os.environ if env is None else env
    for key_var, secret_var in PROXY_ENV_PAIRS:
        key = environ.get(key_var, "").strip()
        secret = environ.get(secret_var, "").strip()
        if key and secret:
            combined = f"{key}.{secret}"
            register_secret(key)
            register_secret(secret)
            register_secret(combined)
            return combined
    return None


def resolve_environment(
    explicit: str | None = None, *, env: Mapping[str, str] | None = None
) -> str:
    """The Modal environment name sent in ``Modal-Environment-Name``.

    Uses ``explicit`` if provided, else ``MODAL_ENVIRONMENT_NAME``, else ``MODAL_ENVIRONMENT``,
    else ``main``.
    """
    if explicit is not None:
        stripped = explicit.strip()
        if not stripped:
            raise UsageError("Modal environment name must not be empty")
        return stripped
    environ = os.environ if env is None else env
    for name in ENVIRONMENT_ENV_VARS:
        value = environ.get(name, "").strip()
        if value:
            return value
    return DEFAULT_ENVIRONMENT


def validate_key(
    api_key: SecretStr,
    *,
    environment: str | None = None,
    base_url: str = DEFAULT_BASE_URL,
    transport: httpx.BaseTransport | None = None,
) -> str | None:
    """Check ``api_key`` with one read-only Managed Spindle capabilities call.

    Raises :class:`UsageError` when the token is malformed or Modal rejects it, and
    :class:`~pup_finetune.errors.ExternalError` when Managed Spindle cannot be reached.
    ``transport`` replaces the network, for tests.
    """
    from pup_finetune.providers.base import ProviderAuthError
    from pup_finetune.providers.modal.client import fetch_capabilities

    env_name = resolve_environment(environment)
    try:
        fetch_capabilities(api_key, environment=env_name, base_url=base_url, transport=transport)
    except ProviderAuthError as exc:
        raise UsageError(
            f"Modal rejected the proxy token for environment {env_name!r}: {exc.message}",
            hint=f"{_PROXY_HINT}, and verify that environment {env_name!r} is allowed",
        ) from exc
    return env_name


CREDENTIALS: Final = credentials.CredentialSpec(
    provider=PROVIDER_NAME,
    env_var=ENV_VAR,
    description=(
        "Modal proxy token (`wk-<id>.ws-<secret>`), for training and evaluation on Managed Spindle"
    ),
    needed_for="training and evaluation on modal",
    keychain_account=PROVIDER_NAME,
    config_reader=read_proxy_env_pair,
    other_secret_env=(
        "MODAL_PROXY_KEY",
        "MODAL_PROXY_SECRET",
        "MODAL_PROXY_TOKEN_ID",
        "MODAL_PROXY_TOKEN_SECRET",
    ),
    validator=validate_key,
)

credentials.register(CREDENTIALS)
