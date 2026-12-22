"""Deployment capacity, control policy, and server protocol limits.

Wire-format values shared with the client are in memt_sglang.protocol.
"""

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, fields
from dataclasses import field as data_field

# Tokenizer -> worker control round trip.
CONTROL_TIMEOUT_SECONDS = 180
# Wait for a cancelled or finished request to leave the worker (and its KV).
RETIRE_TIMEOUT_SECONDS = 30
RETIRE_POLL_SECONDS = 0.01
# String arguments of /memt/control (lease, transaction, request ID, file).
MAX_CONTROL_ARGUMENT_LENGTH = 512
# Commit requests per transaction before it must be published or aborted.
MAX_TRANSACTION_RECEIPTS = 1024
# Snapshot file names: [A-Za-z0-9_.-]{1,MAX_SNAPSHOT_NAME_LENGTH}.safetensors.
MAX_SNAPSHOT_NAME_LENGTH = 120
# Largest single SSE event accepted from the native stream.
MAX_SSE_EVENT_BYTES = 16 * 1024 * 1024


def control_timeout_seconds():
    """Deployment timeout; independent of model structure and memory capacity."""
    value = float(
        os.environ.get("MEMT_CONTROL_TIMEOUT_SECONDS", CONTROL_TIMEOUT_SECONDS)
    )
    if not math.isfinite(value) or value <= 0:
        raise ValueError("MEMT_CONTROL_TIMEOUT_SECONDS must be finite and positive")
    return value


@dataclass(frozen=True)
class RuntimeConfig:
    max_sessions_per_rank: int = 1
    # Legacy capacity summand; not a limit on simultaneous open transactions.
    max_inflight_commits_per_rank: int = 1
    min_kv_tokens: int = 1
    max_cpu_state_bytes: int | None = None
    tenant_weights: dict[str, float] = data_field(default_factory=dict)
    age_tau_seconds: float = 60.0
    imr_window_seconds: float = 120.0
    imr_smoothing_count: float = 2.0
    imr_gain: float = 4.0
    imr_power: float = 2.0
    dirty_penalty: float = 0.25
    max_inflight_cleans: int = 1

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name == "tenant_weights":
                if not isinstance(value, dict):
                    raise ValueError("tenant_weights must be an object")
                for tenant, weight in value.items():
                    validate_tenant_id(tenant)
                    if (
                        type(weight) not in (int, float)
                        or not math.isfinite(weight)
                        or weight <= 0
                    ):
                        raise ValueError("Tenant weights must be finite and positive")
                continue
            if field.name in {
                "age_tau_seconds",
                "imr_window_seconds",
                "imr_smoothing_count",
                "imr_gain",
                "imr_power",
                "dirty_penalty",
            }:
                if (
                    type(value) not in (int, float)
                    or not math.isfinite(value)
                    or value < 0
                ):
                    raise ValueError(f"{field.name} must be finite and nonnegative")
                if (
                    field.name in {"age_tau_seconds", "imr_window_seconds"}
                    and value == 0
                ):
                    raise ValueError(f"{field.name} must be positive")
                if field.name == "imr_power" and value < 1:
                    raise ValueError("imr_power must be at least 1")
                continue
            if field.name == "max_inflight_cleans":
                if type(value) is not int or value < 0:
                    raise ValueError(
                        "max_inflight_cleans must be a nonnegative integer"
                    )
                continue
            if field.name == "max_cpu_state_bytes":
                if value is not None and (type(value) is not int or value < 0):
                    raise ValueError(
                        "memt_runtime.max_cpu_state_bytes must be a nonnegative integer"
                    )
                continue
            if type(value) is not int or value < 1:
                raise ValueError(
                    f"memt_runtime.{field.name} must be a positive integer"
                )

    @classmethod
    def from_hf_config(cls, hf_config) -> "RuntimeConfig":
        # SGLang v0.5.16 (fdebc938f7f4d16fe6b9f55dcd9a767cf0899ea1):
        # configs/model_config.py:274-291 keeps the outer HF config;
        # utils/hf_transformers/config.py:256-257 applies a shallow update.
        # Never read runtime fields from memt or from a nested text_config.
        value = (
            hf_config.get("memt_runtime")
            if isinstance(hf_config, Mapping)
            else getattr(hf_config, "memt_runtime", None)
        )
        if not isinstance(value, Mapping):
            raise ValueError("HF config requires a top-level memt_runtime object")
        expected = {field.name for field in fields(cls)}
        optional = expected - {
            "max_sessions_per_rank",
            "max_inflight_commits_per_rank",
            "min_kv_tokens",
        }
        missing = expected - value.keys() - optional
        unknown = value.keys() - expected
        legacy = unknown & {
            "fairness_alpha",
            "active_window_seconds",
            "min_residency_seconds",
        }
        if legacy:
            raise ValueError(
                f"Legacy fairness fields {sorted(legacy)} are unsupported by imr-v1; "
                "remove alpha/H/Q and use age_tau_seconds and imr_window_seconds"
            )
        if missing or unknown:
            raise ValueError(
                "Invalid memt_runtime fields: "
                f"missing={sorted(missing)}, unknown={sorted(unknown, key=str)}"
            )
        values = {**value, "max_cpu_state_bytes": value.get("max_cpu_state_bytes")}
        return cls(**values)


def validate_tenant_id(value):
    if (
        not isinstance(value, str)
        or not value
        or len(value) > 128
        or any(ord(c) < 32 for c in value)
    ):
        raise ValueError(
            "tenant_id must contain 1 to 128 characters without control characters"
        )
    return value
