# SPDX-License-Identifier: Apache-2.0
#
# Unless explicitly stated otherwise all files in this repository are licensed under the Apache License Version 2.0.
#
# This product includes software developed at Datadog (https://www.datadoghq.com/).
# Copyright 2026-present Datadog, Inc.
"""Unit tests for the Modal Managed Spindle provider: auth, options, preflight, profiles."""

from __future__ import annotations

import httpx
import pytest
from pydantic import SecretStr

from pup_finetune.errors import UsageError
from pup_finetune.providers.base import (
    DeployOptions,
    ModelRef,
    ProviderAuthError,
    ProviderCapacityError,
    SamplingUsage,
    TrainingUsage,
    TransientError,
)
from pup_finetune.providers.modal import (
    DEFAULT_BASE_URL,
    DEFAULT_ENVIRONMENT,
    ENV_VAR,
    parse_proxy_token,
    read_proxy_env_pair,
    resolve_environment,
    validate_key,
)
from pup_finetune.providers.modal.client import ServerModel
from pup_finetune.providers.modal.models import PROFILES
from pup_finetune.providers.modal.provider import ModalOptions, ModalProvider
from pup_finetune.runtime import Runtime
from tests.fakes.modal import FAKE_MODAL_TOKEN, FakeModalCapabilitiesApi
from tests.fakes.tokenizer import FakeChatTokenizer


def test_parse_proxy_token_splits_wk_and_ws() -> None:
    key, secret = parse_proxy_token(SecretStr(FAKE_MODAL_TOKEN))
    assert key == "wk-synthetic-0000-test-key"
    assert secret == "ws-synthetic-0000-test-secret"  # noqa: S105


@pytest.mark.parametrize(
    "bad",
    [
        "not-a-modal-token",
        "ws-reversed.wk-reversed",
        "wk-only.",
        ".ws-only",
        "wk-.ws-abc",
        "wk-abc.ws-",
        "wk-abc.ws-def.extra",
    ],
)
def test_parse_proxy_token_rejects_malformed(bad: str) -> None:
    with pytest.raises(UsageError, match="wk-<id>\\.ws-<secret>"):
        parse_proxy_token(SecretStr(bad))


def test_read_proxy_env_pair_prefers_modal_proxy_key_and_secret() -> None:
    env = {
        "MODAL_PROXY_KEY": "wk-111",
        "MODAL_PROXY_SECRET": "ws-222",
        "MODAL_PROXY_TOKEN_ID": "wk-333",
        "MODAL_PROXY_TOKEN_SECRET": "ws-444",
    }
    assert read_proxy_env_pair(env) == "wk-111.ws-222"


def test_read_proxy_env_pair_falls_back_to_token_id_and_secret() -> None:
    env = {"MODAL_PROXY_TOKEN_ID": "wk-333", "MODAL_PROXY_TOKEN_SECRET": "ws-444"}
    assert read_proxy_env_pair(env) == "wk-333.ws-444"
    assert read_proxy_env_pair({"MODAL_PROXY_KEY": "wk-only"}) is None


def test_resolve_environment_precedence() -> None:
    assert resolve_environment("custom", env={"MODAL_ENVIRONMENT": "other"}) == "custom"
    assert (
        resolve_environment(None, env={"MODAL_ENVIRONMENT_NAME": "a", "MODAL_ENVIRONMENT": "b"})
        == "a"
    )
    assert resolve_environment(None, env={"MODAL_ENVIRONMENT": "b"}) == "b"
    assert resolve_environment(None, env={}) == DEFAULT_ENVIRONMENT
    with pytest.raises(UsageError, match="must not be empty"):
        resolve_environment("   ")


def test_validate_key_sends_modal_headers_and_returns_environment() -> None:
    api = FakeModalCapabilitiesApi()
    account = validate_key(
        SecretStr(FAKE_MODAL_TOKEN), environment="my-env", transport=api.transport()
    )
    assert account == "my-env"
    assert len(api.requests) == 1
    req = api.requests[0]
    assert str(req.url) == f"{DEFAULT_BASE_URL}/api/v1/get_server_capabilities"
    assert req.headers["modal-key"] == "wk-synthetic-0000-test-key"
    assert req.headers["modal-secret"] == "ws-synthetic-0000-test-secret"
    assert req.headers["modal-environment-name"] == "my-env"


def test_validate_key_turns_auth_error_into_usage_error() -> None:
    api = FakeModalCapabilitiesApi(status=403, body={"detail": "environment not authorized"})
    with pytest.raises(UsageError, match="rejected the proxy token"):
        validate_key(SecretStr(FAKE_MODAL_TOKEN), environment="bad-env", transport=api.transport())


def test_preflight_returns_server_limit_and_falls_back_to_short_slug() -> None:
    api = FakeModalCapabilitiesApi(
        models=[ServerModel(model_name="Qwen/Qwen4-35B-A3B", max_context_length=65_536)]
    )
    provider = ModalProvider(
        Runtime(),
        env={"MODAL_PROXY_KEY": "wk-1111111111", "MODAL_PROXY_SECRET": "ws-2222222222"},
        transport=api.transport(),
        tokenizer=FakeChatTokenizer(),
    )
    profile = provider.resolve_model("qwen4-35b-a3b")
    assert provider.preflight(profile) == 65_536


def test_preflight_refuses_missing_model_or_too_short_context() -> None:
    api = FakeModalCapabilitiesApi(
        models=[
            ServerModel(model_name="thinkingmachines/Inkling-2-Small", max_context_length=32_768)
        ]
    )
    provider = ModalProvider(
        Runtime(),
        env={ENV_VAR: FAKE_MODAL_TOKEN},
        transport=api.transport(),
        tokenizer=FakeChatTokenizer(),
    )
    with pytest.raises(UsageError, match="does not currently serve"):
        provider.preflight(provider.resolve_model("qwen4-35b-a3b"))

    provider.validate_options({"max_seq_len": 65_536})
    with pytest.raises(UsageError, match="shorter than the requested max_seq_len"):
        provider.preflight(provider.resolve_model("inkling-2-small"))


@pytest.mark.parametrize(
    ("status", "exc_type"),
    [
        (401, ProviderAuthError),
        (403, ProviderAuthError),
        (429, ProviderCapacityError),
        (503, TransientError),
    ],
)
def test_preflight_maps_http_errors(status: int, exc_type: type[Exception]) -> None:
    api = FakeModalCapabilitiesApi(status=status)
    provider = ModalProvider(Runtime(), env={ENV_VAR: FAKE_MODAL_TOKEN}, transport=api.transport())
    with pytest.raises(exc_type):
        provider.preflight(PROFILES[0])


def test_preflight_maps_connection_error_to_transient() -> None:
    api = FakeModalCapabilitiesApi(error=httpx.ConnectError("down"))
    provider = ModalProvider(Runtime(), env={ENV_VAR: FAKE_MODAL_TOKEN}, transport=api.transport())
    with pytest.raises(TransientError):
        provider.preflight(PROFILES[0])


def test_training_profile_routes_qwen4_to_64k_slug_when_capped() -> None:
    provider = ModalProvider(Runtime(), env={ENV_VAR: FAKE_MODAL_TOKEN})
    profile = provider.resolve_model("Qwen/Qwen4-35B-A3B")
    assert profile.alias == "qwen4-35b-a3b"
    assert profile.base_model == "Qwen/Qwen4-35B-A3B-256k"

    provider.validate_options({"max_seq_len": 65_536})
    cut = provider.training_profile(profile)
    assert cut.max_seq_len == 65_536
    assert cut.base_model == "Qwen/Qwen4-35B-A3B"


def test_options_validation_and_billing_and_deploy_refusal() -> None:
    parsed = ModalOptions.parse(
        {
            "max_seq_len": "32768",
            "environment": '"prod"',
            "base_url": '"https://example.modal.direct/"',
        }
    )
    assert parsed.max_seq_len == 32768
    assert parsed.environment == "prod"
    assert parsed.base_url == "https://example.modal.direct"

    with pytest.raises(UsageError):
        ModalOptions.parse({"base_url": '"not-a-url"'})

    provider = ModalProvider(Runtime(), env={ENV_VAR: FAKE_MODAL_TOKEN})
    assert "Modal Managed Spindle" in provider.training_billing(
        TrainingUsage(tokens_per_epoch=100, epochs=2)
    )
    assert "Modal Managed Spindle" in provider.sampling_billing(
        SamplingUsage(calls=10, max_tokens_per_call=128)
    )

    with pytest.raises(UsageError, match="not available in this version"):
        provider.deploy(
            ModelRef(provider="modal", model_id="m", uri="tinker://r/sampler_weights/e1"),
            DeployOptions(deployment_id="m"),
        )


def test_modal_judge_spec_parsing_and_region_routing() -> None:
    from pup_finetune.judges import parse_judge

    us_west = parse_judge("modal/my-ep.us-west.modal.direct")
    assert us_west.provider == "modal"
    assert us_west.credential == "modal"
    assert us_west.base_url == "https://inference.us-west.modal.direct/v1"
    assert us_west.model == "my-ep.us-west.modal.direct"

    eu = parse_judge("modal/my-ep.eu-west.modal.direct")
    assert eu.base_url == "https://inference.eu-west.modal.direct/v1"

    plain = parse_judge("modal/custom-model")
    assert plain.base_url == "https://inference.us-west.modal.direct/v1"
