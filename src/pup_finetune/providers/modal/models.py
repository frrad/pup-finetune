# SPDX-License-Identifier: Apache-2.0
#
# Unless explicitly stated otherwise all files in this repository are licensed under the Apache License Version 2.0.
#
# This product includes software developed at Datadog (https://www.datadoghq.com/).
# Copyright 2026-present Datadog, Inc.
"""Model profiles supported on Modal Managed Spindle.

Each profile's tokenizer and chat template are pinned to a 40-character Hugging Face commit
SHA via its family in :mod:`pup_finetune.rendering.families`.
"""

from __future__ import annotations

from typing import Final

from pup_finetune.providers.base import ModelProfile
from pup_finetune.providers.modal import PROVIDER_NAME
from pup_finetune.rendering.families import (
    DEEPSEEK_V4_1_1017,
    DEEPSEEK_V4_1_1214,
    INKLING_2,
    QWEN4,
)

__all__ = ["PROFILES", "SHORT_CONTEXT_SLUGS"]

PROFILES: Final[tuple[ModelProfile, ...]] = (
    ModelProfile(
        provider=PROVIDER_NAME,
        alias="qwen4-35b-a3b",
        base_model="Qwen/Qwen4-35B-A3B-256k",
        tokenizer_model=QWEN4.tokenizer_model,
        tokenizer_revision=QWEN4.revision,
        renderer=QWEN4.key,
        max_seq_len=262_144,
        default_lora_rank=16,
        supports_reasoning=True,
        notes="Qwen4 35B-A3B MoE on Managed Spindle (64K and 256K context slugs).",
    ),
    ModelProfile(
        provider=PROVIDER_NAME,
        alias="deepseek-v4p1-flash-1214",
        base_model="deepseek-ai/DeepSeek-V4.1-Flash-1214",
        tokenizer_model=DEEPSEEK_V4_1_1214.tokenizer_model,
        tokenizer_revision=DEEPSEEK_V4_1_1214.revision,
        renderer=DEEPSEEK_V4_1_1214.key,
        max_seq_len=131_072,
        default_lora_rank=16,
        supports_reasoning=True,
        notes="DeepSeek-V4.1 Flash (1214) with DSML tool calls on Managed Spindle.",
    ),
    ModelProfile(
        provider=PROVIDER_NAME,
        alias="deepseek-v4p1-flash-1017",
        base_model="deepseek-ai/DeepSeek-V4.1-Flash-1017",
        tokenizer_model=DEEPSEEK_V4_1_1017.tokenizer_model,
        tokenizer_revision=DEEPSEEK_V4_1_1017.revision,
        renderer=DEEPSEEK_V4_1_1017.key,
        max_seq_len=131_072,
        default_lora_rank=16,
        supports_reasoning=True,
        notes="DeepSeek-V4.1 Flash (1017) with DSML tool calls on Managed Spindle.",
    ),
    ModelProfile(
        provider=PROVIDER_NAME,
        alias="inkling-2-small",
        base_model="thinkingmachines/Inkling-2-Small",
        tokenizer_model=INKLING_2.tokenizer_model,
        tokenizer_revision=INKLING_2.revision,
        renderer=INKLING_2.key,
        max_seq_len=131_072,
        default_lora_rank=16,
        supports_reasoning=True,
        notes="Inkling-2 Small with structured JSON tool calls on Managed Spindle.",
    ),
)

SHORT_CONTEXT_SLUGS: Final[dict[str, tuple[str, int]]] = {
    "qwen4-35b-a3b": ("Qwen/Qwen4-35B-A3B", 65_536),
}
"""Profiles that also have a shorter-context Managed Spindle slug: ``alias -> (slug, limit)``.

When a user caps ``--max-seq-len`` to at most ``limit``, or the server only advertises the
shorter slug, the provider routes training and sampling to that slug."""
