# SPDX-License-Identifier: Apache-2.0
#
# Unless explicitly stated otherwise all files in this repository are licensed under the Apache License Version 2.0.
#
# This product includes software developed at Datadog (https://www.datadoghq.com/).
# Copyright 2026-present Datadog, Inc.
"""Judges on any provider: which provider a judge spec names, and the client that serves it.

A judge spec (``--judge-model``, ``--eval-judge-model`` and each ``--judges`` entry) names
its provider by prefix:

- ``anthropic/<model>``, e.g. ``anthropic/claude-opus-5-5``: the Anthropic API, with the
  ``anthropic`` key (or the Anthropic SDK's own login), through the official SDK (the
  ``anthropic`` extra).
- ``openai/<model>``: the OpenAI API, with the ``openai`` key.
- Anything else is a Fireworks model id (e.g. ``accounts/fireworks/models/<model>``):
  Fireworks serverless inference, with the ``fireworks`` key. The default judge is one. An
  alias of :data:`JUDGE_SHORT_NAMES` (``deepseek-v4p1-flash``) stands for the full id, and the
  full id is what a spec resolves to (:attr:`~pup_finetune.inference.JudgeConfig.spec`), so a
  preview prints it and ``triage.json`` and ``evaluation.json`` freeze it: an alias that later
  names another model never changes the judge of an existing directory.

:func:`parse_judge` turns a spec into a :class:`~pup_finetune.inference.JudgeConfig` with
the provider's defaults (:data:`PROVIDERS`: endpoint, credential, whether a temperature is
sent, the token limit, and the reasoning effort; thinking shares the limit on Anthropic's and
OpenAI's current models, so theirs is larger). :func:`open_client` opens the client for a
judge and :func:`open_clients` one client per provider of a council. Nothing here imports a
provider SDK: :mod:`pup_finetune.anthropic_client` is loaded only when an Anthropic judge is
used (:func:`anthropic_client_class`), and :func:`check_available` says before then when its
extra is missing.

**Reasoning effort.** A verdict needs little thinking, so a judge asks for the lowest effort
its model accepts: ``low`` on Anthropic and OpenAI (the lowest their current models take;
OpenAI's GPT-4-era models, :data:`OPENAI_PLAIN_MODELS`, do not reason and refuse the field
with HTTP 400, so they are sent no reasoning effort), and on Fireworks the effort
:data:`FIREWORKS_REASONING` records for the model, as each one answered in October 2026
(DeepSeek V4.1 Flash takes ``none``; GLM-5.3 Flash thinks on every request and refuses
``none``, but ``low`` cuts its thinking to a few tokens). Any other Fireworks model is sent
no reasoning effort, so it thinks as its provider's default does.
"""

from __future__ import annotations

import difflib
import os
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal, cast

from pup_finetune import credentials, providers
from pup_finetune.billing import BillingPart
from pup_finetune.errors import ExternalError, UsageError, install_hint
from pup_finetune.http_common import bearer_key
from pup_finetune.inference import (
    DEFAULT_JUDGE_BASE_URL,
    ChatClient,
    ChatCompleter,
    JudgeConfig,
    JudgeProvider,
)
from pup_finetune.judge_models import JUDGE_SHORT_NAMES, JudgeDefault, resolve_alias
from pup_finetune.providers import Package

if TYPE_CHECKING:
    from pup_finetune.anthropic_client import AnthropicChatClient

__all__ = [
    "FIREWORKS_REASONING",
    "JUDGE_PACKAGES",
    "JUDGE_SHORT_NAMES",
    "OPENAI_PLAIN_MODELS",
    "PROVIDERS",
    "SPEC_FORMS",
    "JudgeProvider",
    "ProviderDefaults",
    "RemoteProvider",
    "anthropic_client_class",
    "billing",
    "check_available",
    "default_judges",
    "destination",
    "login_hint",
    "open_client",
    "open_clients",
    "parse_judge",
    "pick_default",
    "recipient",
    "require_key",
]

RemoteProvider = Literal["fireworks", "anthropic", "openai", "modal"]
"""The providers a judge spec can name."""

UNKNOWN_JUDGE_FORMS: Final = (
    f"an alias ({', '.join(JUDGE_SHORT_NAMES)}), modal/MODEL, anthropic/MODEL, openai/MODEL, or a "
    "Fireworks model id, accounts/<acct>/models/<id>"
)
"""The forms an unknown judge's hint names."""

SPEC_FORMS: Final = (
    f"an alias ({', '.join(JUDGE_SHORT_NAMES)}), modal/<model>, anthropic/<model>, "
    "openai/<model>, or a Fireworks model id such as accounts/fireworks/models/<model>"
)
"""How a judge spec may be written, for help texts and errors."""

ANTHROPIC_INSTALL_HINT: Final = install_hint("anthropic")

JUDGE_PACKAGES: Final[dict[str, Package]] = {
    "anthropic": Package(
        key="sdk",
        label="Anthropic SDK",
        modules=("anthropic", "httpx2"),
        extra="anthropic",
        steps=(),
        needed_for="anthropic/... judges",
    ),
}
"""The optional package the judges of a provider need, by credential name."""


def default_judges(
    table: Sequence[JudgeDefault],
    *,
    env: Mapping[str, str] = os.environ,
    warnings: list[str] | None = None,
) -> tuple[tuple[str, ...], str]:
    """The judges of the first row of ``table`` whose providers all have a credential and
    the package their judges need, and where the default came from, for a preview:
    ``default: Anthropic credential (ANTHROPIC_API_KEY)``.

    Resolving makes no network call: the environment variable, the OS keychain, or the
    Anthropic SDK's own login (:func:`~pup_finetune.credentials.key_source`), and the
    package found, never imported. A keychain that cannot be read, or a malformed key, counts
    as no credential, so the default falls to the next row, as ``doctor``'s readiness does.
    Each malformed key passed over is also a warning, appended to ``warnings``.
    """
    from pup_finetune import credentials

    uninstalled: dict[str, str] = {}
    malformed: dict[str, credentials.KeyMalformed] = {}

    def source(name: str) -> str | None:
        found = credentials.key_source(name, env=env)
        if isinstance(found, credentials.KeyMalformed):
            malformed[name] = found
            return None
        if not isinstance(found, str):
            return None
        package = JUDGE_PACKAGES.get(name)
        if found is not None and package is not None:
            missing = [module for module in package.modules if not providers.installed(module)]
            if missing:
                uninstalled[name] = missing[0]
                return None
        return found

    row, found = pick_default(table, source)
    if warnings is not None:
        for name, key in malformed.items():
            spec = credentials.get_spec(name)
            warnings.append(
                f"the {spec.label} key ({credentials.shown_source(spec, key.source)}) is "
                f"malformed, so no {spec.label} judge is used and the default is "
                f"{' and '.join(row.judges)}; {key.fix}"
            )
    sources = {name: key.source for name, key in malformed.items()}
    return row.judges, _default_source(found, uninstalled, sources)


def pick_default(
    table: Sequence[JudgeDefault], source: Callable[[str], str | None]
) -> tuple[JudgeDefault, dict[str, str | None]]:
    """The first row of ``table`` whose every credential has a ``source`` (where it
    resolves from, ``None`` when it does not or cannot be used), and those sources."""
    for row in table:
        found = {name: source(name) for name in row.needs}
        if all(found.values()):
            return row, found
    raise ValueError("a judge default table ends with a row that needs no credential")


def _default_source(
    found: Mapping[str, str | None], uninstalled: Mapping[str, str], malformed: Mapping[str, str]
) -> str:
    """Where a default came from: the credentials ``found`` (provider to source), and the
    ones passed over in ``uninstalled`` (provider to the package its judges need, which is
    not installed) and ``malformed`` (provider to where its malformed key is)."""
    from pup_finetune import credentials

    parts = []
    for name, where in found.items():
        spec = credentials.get_spec(name)
        parts.append(f"{spec.label} credential ({credentials.shown_source(spec, str(where))})")
    shown = (
        f"default: {' and '.join(parts)}"
        if parts
        else "default: no Anthropic or OpenAI credential found"
        if not uninstalled and not malformed
        else "default: no Anthropic or OpenAI judge available"
    )
    for name, package in uninstalled.items():
        label = credentials.get_spec(name).label
        shown += (
            f"; the {label} credential is not used, as {label} judges need the "
            f"'{package}' package, which is not installed"
        )
    for name, where in malformed.items():
        spec = credentials.get_spec(name)
        shown += (
            f"; the {spec.label} credential is not used, as its key "
            f"({credentials.shown_source(spec, where)}) is malformed"
        )
    return shown


@dataclass(frozen=True, slots=True, kw_only=True)
class ProviderDefaults:
    """What a judge on one provider gets unless told otherwise."""

    name: str
    """How messages name the provider."""
    base_url: str
    credential: str
    temperature: float | None
    """The temperature sent, or ``None`` when the provider's models take none."""
    max_tokens: int
    reasoning_effort: str | None
    """The reasoning effort sent, or ``None`` to send none (the model's default)."""


PROVIDERS: Final[dict[RemoteProvider, ProviderDefaults]] = {
    "fireworks": ProviderDefaults(
        name="Fireworks",
        base_url=DEFAULT_JUDGE_BASE_URL,
        credential="fireworks",
        temperature=0.0,
        max_tokens=512,
        reasoning_effort=None,
    ),
    # Current Claude models think on every request, with thinking counted against
    # max_tokens, and reject sampling parameters.
    "anthropic": ProviderDefaults(
        name="Anthropic",
        base_url="https://api.anthropic.com",
        credential="anthropic",
        temperature=None,
        max_tokens=16000,
        reasoning_effort="low",
    ),
    # Current OpenAI models reason, with reasoning tokens counted against the limit, and
    # take no temperature (see pup_finetune.inference).
    "openai": ProviderDefaults(
        name="OpenAI",
        base_url="https://api.openai.com/v1",
        credential="openai",
        temperature=None,
        max_tokens=16000,
        reasoning_effort="low",
    ),
    # Modal shared inference endpoints (Model APIs): OpenAI-compatible Chat Completions
    # authenticated with the Modal proxy token (`wk-<id>.ws-<secret>`).
    "modal": ProviderDefaults(
        name="Modal",
        base_url="https://inference.us-west.modal.direct/v1",
        credential="modal",
        temperature=0.0,
        max_tokens=4096,
        reasoning_effort="low",
    ),
}

FIREWORKS_REASONING: Final[dict[str, str]] = {
    "accounts/fireworks/models/deepseek-v4p1-flash": "none",
    "accounts/fireworks/models/glm-5p3-flash": "low",
}
"""The lowest reasoning effort each Fireworks model accepts, by model id (see the module
docstring); a model not listed is sent no reasoning effort."""

OPENAI_PLAIN_MODELS: Final = ("gpt-4", "gpt-3.5", "chatgpt-")
"""The prefixes of the OpenAI models that do not reason, which refuse ``reasoning_effort``
("Unrecognized request argument", checked on gpt-4.1-mini and gpt-4o-mini in October 2026)."""

_PREFIXED_PROVIDERS: Final[frozenset[str]] = frozenset({"anthropic", "openai", "modal"})
"""The providers a judge spec names by prefix; any other spec is a Fireworks model id."""

_MODAL_REGION_HOST = ".modal.direct"


def _modal_base_url(model: str, default: str) -> str:
    """Derive ``https://inference.<region>.modal.direct/v1`` when ``model`` is a regional
    Modal endpoint hostname such as ``<ep>.eu-west.modal.direct``, else ``default``."""
    lowered = model.lower()
    if lowered.endswith(_MODAL_REGION_HOST):
        stem = lowered[: -len(_MODAL_REGION_HOST)]
        region = stem.rsplit(".", 1)[-1]
        if region and all(ch.isalnum() or ch == "-" for ch in region):
            return f"https://inference.{region}.modal.direct/v1"
    return default


def parse_judge(spec: str, *, what: str = "judge") -> JudgeConfig:
    """The judge ``spec`` names (see the module docstring), with its provider's defaults.

    ``anthropic/<model>`` and ``openai/<model>`` name those providers (the prefix in any
    case); any other spec with a ``/`` is a Fireworks model id, and a spec without one must
    be an alias of one (:data:`JUDGE_SHORT_NAMES`), resolved to the id, so a mistyped alias is
    never sent to a paid run. The reasoning effort is the lowest the model takes (see the
    module docstring). Raises :class:`UsageError` for an empty spec, an empty model after a
    provider prefix, or an unknown alias (with the closest known one), naming the spec as
    ``what`` (``judge``, or ``compare model`` for ``--compare-model``).
    """
    text = spec.strip()
    if not text:
        raise UsageError(f"the {what} is empty", hint=f"name it as {SPEC_FORMS}")
    prefix, slash, rest = text.partition("/")
    provider: RemoteProvider
    if slash and prefix.lower() in _PREFIXED_PROVIDERS:
        provider, model = cast(RemoteProvider, prefix.lower()), rest.strip()
        if not model:
            raise UsageError(f"the {what} {text!r} has no model after {prefix}/")
    elif slash:
        provider, model = "fireworks", text
    else:
        provider, model = "fireworks", _known_alias(text, what)
    defaults = PROVIDERS[provider]
    base_url = (
        _modal_base_url(model, defaults.base_url) if provider == "modal" else defaults.base_url
    )
    effort = defaults.reasoning_effort
    if provider == "fireworks":
        effort = FIREWORKS_REASONING.get(model)
    elif provider == "openai" and model.lower().startswith(OPENAI_PLAIN_MODELS):
        effort = None
    return JudgeConfig(
        provider=provider,
        model=model,
        base_url=base_url,
        credential=defaults.credential,
        temperature=defaults.temperature,
        max_tokens=defaults.max_tokens,
        reasoning_effort=effort,
    )


def _known_alias(text: str, what: str) -> str:
    """The Fireworks model id the alias ``text`` stands for; raises :class:`UsageError`
    naming the closest alias when it is none (and the spec as ``what``)."""
    if text in JUDGE_SHORT_NAMES:
        return resolve_alias(text)
    close = difflib.get_close_matches(text, list(JUDGE_SHORT_NAMES), n=1)
    mean = f"did you mean {close[0]}? " if close else ""
    raise UsageError(
        f"unknown {what} {text!r}: a {what} without a '/' must be one of the aliases",
        hint=f"{mean}name the {what} as {UNKNOWN_JUDGE_FORMS}",
    )


def _name_and_host(config: JudgeConfig) -> tuple[str, str]:
    host = config.base_url.split("//", 1)[-1].split("/", 1)[0]
    defaults = PROVIDERS.get(cast(RemoteProvider, config.provider))
    return (defaults.name if defaults is not None else config.provider), host


def destination(config: JudgeConfig) -> str:
    """Where ``config``'s judge sends what it judges, e.g. ``Anthropic (api.anthropic.com)``."""
    name, host = _name_and_host(config)
    return f"{name} ({host})"


def recipient(config: JudgeConfig) -> str:
    """``config``'s judge as a ``data_recipients`` entry names it, e.g.
    ``Anthropic api.anthropic.com``."""
    name, host = _name_and_host(config)
    return f"{name} {host}"


def billing(
    config: JudgeConfig, calls: int, *, input_tokens: int | None = None, what: str = "judge"
) -> BillingPart:
    """What ``calls`` calls to ``config``'s model bill, in one sentence for a preview: the
    provider bills per token at its own rates, which pup-finetune does not know.

    ``input_tokens`` is a rough estimate of the tokens the calls send, when known; ``what``
    names the calls (``judge``, or ``compare-model`` for the compare target).
    """
    sent = f", about {input_tokens:,} input tokens in all (approximate)" if input_tokens else ""
    counted = f"{calls:,} calls{sent}, at most {config.max_tokens:,} output tokens each"
    if config.offline:
        model = "compare model" if what == "compare-model" else "judge"
        return BillingPart(
            f"the fake {model} is offline and bills nothing: {counted}", offline=True
        )
    name, _ = _name_and_host(config)
    return BillingPart(
        f"{name} bills each {what} call per token at its own rates, which pup-finetune does "
        f"not know: {counted}",
        offline=False,
    )


def check_available(config: JudgeConfig, *, what: str = "judge") -> None:
    """Raise :class:`UsageError` with an install hint when ``config``'s judge needs a
    package (:data:`JUDGE_PACKAGES`) that is not installed, naming the model as ``what``
    (``judge``, or ``compare model``). Imports nothing."""
    package = JUDGE_PACKAGES.get(config.provider)
    if package is None:
        return
    missing = [module for module in package.modules if not providers.installed(module)]
    if missing:
        raise UsageError(
            f"{_name_and_host(config)[0]} {what}s need the '{missing[0]}' package, which is "
            "not installed",
            hint=package.fix,
        )


def login_hint(credential: str) -> str:
    """How a user signs in to the provider of the ``credential`` a judge uses: our key, or
    for Anthropic the SDK's own login."""
    hint = credentials.login_hint(credentials.get_spec(credential))
    return f"{hint}, or sign in with `ant auth login`" if credential == "anthropic" else hint


def require_key(
    config: JudgeConfig, *, what: str = "judge", warnings: list[str] | None = None
) -> None:
    """Raise the missing key's :class:`UsageError`, with its login hint, when nothing would
    sign ``config``'s model in: no key in the environment or the keychain and, for Anthropic,
    no login of the SDK's own. Offline: no call is made. The fake judge and compare model
    need no key; ``what`` names the model in the message. A key that is there but malformed
    is refused the same way, as opening its client would refuse it. With ``warnings`` (a
    read-only preview, which offers no ``--confirm`` to fail), the error is appended there
    instead."""
    if config.offline:
        return
    found = credentials.key_source(config.credential)
    hint = (
        found.fix if isinstance(found, credentials.KeyMalformed) else login_hint(config.credential)
    )
    if isinstance(found, credentials.KeyUnreadable):
        raise ExternalError(found.detail, hint=found.fix, source="the OS keychain")
    error: UsageError | None = None
    if found is None:
        error = credentials.missing_key_error(
            config.credential, hint=hint, needed_by=f"the {what} {config.spec}"
        )
    elif (key := credentials.lookup(config.credential)) is not None:
        try:
            bearer_key(key.value, label=f"the {config.credential} API key", hint=hint)
        except UsageError as malformed:
            error = malformed
    if error is None:
        return
    if warnings is None:
        raise error
    warnings.append(f"{error.message}: {error.hint}")


def _anthropic_missing(what: str = "judge") -> UsageError:
    return UsageError(
        f"Anthropic {what}s need the 'anthropic' package, which is not installed",
        hint=ANTHROPIC_INSTALL_HINT,
    )


def anthropic_client_class(*, what: str = "judge") -> type[AnthropicChatClient]:
    """:class:`~pup_finetune.anthropic_client.AnthropicChatClient`, imported now; a
    :class:`UsageError` with an install hint naming the model as ``what`` when the
    ``anthropic`` extra is missing."""
    try:
        from pup_finetune.anthropic_client import AnthropicChatClient
    except ModuleNotFoundError as exc:
        if exc.name is not None and exc.name.split(".", 1)[0] in ("anthropic", "httpx2"):
            raise _anthropic_missing(what) from exc
        raise
    return AnthropicChatClient


@contextmanager
def open_client(
    config: JudgeConfig,
    *,
    timeout_s: float | None = None,
    fallbacks: bool = True,
    what: str = "judge",
) -> Iterator[ChatCompleter]:
    """The client for ``config``'s judge, with the key of its credential. Closed on exit.

    Fireworks and OpenAI judges get a :class:`~pup_finetune.inference.ChatClient` (with
    OpenAI's request policy for OpenAI), Anthropic judges an
    :class:`~pup_finetune.anthropic_client.AnthropicChatClient`; ``timeout_s`` replaces the
    client's limit per attempt, and ``fallbacks`` ``False`` turns off Anthropic's
    server-side refusal fallbacks, which answer with another model. Raises
    :class:`UsageError` when no key is configured, or a package the judge needs is missing
    (naming the model as ``what``).
    """
    if config.provider == "anthropic":
        opened = anthropic_client_class(what=what).for_judge(
            config, timeout_s=timeout_s, fallbacks=fallbacks
        )
        with opened as client:
            yield client
        return
    if config.provider not in ("fireworks", "openai", "modal"):
        raise UsageError(f"no client serves {config.provider} judges")
    with ChatClient.for_judge(config, timeout_s=timeout_s) as chat:
        yield chat


@contextmanager
def open_clients(configs: Iterable[JudgeConfig]) -> Iterator[dict[JudgeProvider, ChatCompleter]]:
    """One client per provider of ``configs``, by provider, all opened up front and closed
    together on exit (see :func:`open_client`)."""
    with ExitStack() as stack:
        clients: dict[JudgeProvider, ChatCompleter] = {}
        for config in configs:
            if config.provider not in clients:
                clients[config.provider] = stack.enter_context(open_client(config))
        yield clients
