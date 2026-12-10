from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

from llm.response_cache import OPTION as RESPONSE_CACHE_OPTION, validate_response_cache_option
from llm.tenant_endpoint_policy import normalize_tenant_base_url


ConnectionType = Literal["bifrost", "openai", "openrouter", "litellm"]
CatalogStatus = Literal["idle", "syncing", "ready", "error"]
MatchMethod = Literal["auto", "alias", "unmatched"]
PriceSource = Literal["manual", "provider", "openrouter_ref", "unknown"]

_SLUG = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?\Z")
_CANONICAL_MODEL_ID = re.compile(r"[^/\s]+/[^/\s]+\Z")
_RESERVED_PROVIDER_OPTIONS = frozenset(
    {"legacy_key_source", "legacy_default_model", "system_env_endpoint"}
)
_BASE_URL_REQUIRED_CONNECTION_TYPES = {"bifrost": "Bifrost", "litellm": "LiteLLM"}


def _checked_provider_options(value: dict[str, object]) -> dict[str, object]:
    if _RESERVED_PROVIDER_OPTIONS.intersection(value):
        raise ValueError("provider_options contains reserved keys")
    if RESPONSE_CACHE_OPTION in value:
        validate_response_cache_option(value[RESPONSE_CACHE_OPTION])
    return value


def base_url_requirement_message(connection_type: str) -> str | None:
    provider_name = _BASE_URL_REQUIRED_CONNECTION_TYPES.get(connection_type)
    return (
        f"base_url is required for {provider_name} connections"
        if provider_name
        else None
    )


class ManualModelPrice(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    output: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class TenantLLMConnectionCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    slug: str = Field(min_length=1, max_length=64)
    type: ConnectionType
    base_url: str | None = Field(default=None, max_length=2048)
    api_key: str = Field(min_length=1, max_length=4096)
    priority: int = Field(default=100, strict=True)
    enabled: bool = True
    model_aliases: dict[str, str] = Field(default_factory=dict)
    manual_prices: dict[str, ManualModelPrice] = Field(default_factory=dict)
    provider_options: dict[str, object] = Field(default_factory=dict)

    @field_validator("slug")
    @classmethod
    def validate_slug(cls, value: str) -> str:
        normalized = value.strip().lower()
        if not _SLUG.fullmatch(normalized):
            raise ValueError("slug must contain lowercase letters, digits, and hyphens")
        return normalized

    @field_validator("api_key")
    @classmethod
    def normalize_api_key(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("api_key is required")
        if "***" in value or "•••" in value:
            raise ValueError("masked API keys cannot be submitted")
        return value

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str | None) -> str | None:
        return normalize_tenant_base_url(value)

    @model_validator(mode="after")
    def require_base_url(self, info: ValidationInfo):
        requirement_message = base_url_requirement_message(self.type)
        if (
            requirement_message
            and not self.base_url
            and not (
                self.type == "bifrost"
                and (info.context or {}).get("allow_system_env_bifrost_endpoint")
            )
        ):
            raise ValueError(requirement_message)
        return self

    @field_validator("model_aliases")
    @classmethod
    def validate_aliases(cls, value: dict[str, str]) -> dict[str, str]:
        if any(
            not native
            or native != native.strip()
            or not _CANONICAL_MODEL_ID.fullmatch(canonical)
            for native, canonical in value.items()
        ):
            raise ValueError(
                "aliases require a native ID and canonical vendor/model ID"
            )
        return value

    @field_validator("provider_options")
    @classmethod
    def validate_provider_options(cls, value: dict[str, object]) -> dict[str, object]:
        return _checked_provider_options(value)


class TenantLLMConnectionStatusUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    catalog_status: CatalogStatus | None = None
    catalog_error: str | None = None
    catalog_stale: bool | None = None


class TenantLLMConnectionPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int | None = Field(default=None, ge=1, strict=True)
    type: ConnectionType | None = None
    base_url: str | None = Field(default=None, max_length=2048)
    api_key: str | None = Field(default=None, max_length=4096)
    priority: int | None = Field(default=None, strict=True)
    enabled: bool | None = None
    model_aliases: dict[str, str] | None = None
    manual_prices: dict[str, ManualModelPrice] | None = None
    provider_options: dict[str, object] | None = None

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str | None) -> str | None:
        return normalize_tenant_base_url(value)

    @field_validator("provider_options")
    @classmethod
    def validate_provider_options(
        cls, value: dict[str, object] | None
    ) -> dict[str, object] | None:
        return _checked_provider_options(value) if value is not None else None

    @field_validator("api_key")
    @classmethod
    def reject_masked_key(cls, value: str | None) -> str | None:
        if value is None:
            raise ValueError("api_key cannot be cleared")
        value = value.strip()
        if not value:
            raise ValueError("api_key cannot be cleared")
        if "***" in value or "•••" in value:
            raise ValueError("masked API keys cannot be submitted")
        return value


class TenantLLMCatalogRow(BaseModel):
    model_config = ConfigDict(extra="allow")

    tenant_id: str
    connection_slug: str
    generation: str
    native_model_id: str
    canonical_model_id: str | None = None
    match_method: MatchMethod = "unmatched"
    capabilities: dict[str, bool | None] = Field(default_factory=dict)
    reasoning: dict[str, Any] | None = None
    context_length: int | None = Field(default=None, ge=0)
    provider_input_price: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    provider_output_price: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    openrouter_ref_input_price: float | None = Field(
        default=None, ge=0, allow_inf_nan=False
    )
    openrouter_ref_output_price: float | None = Field(
        default=None, ge=0, allow_inf_nan=False
    )
    input_price: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    input_price_source: PriceSource = "unknown"
    output_price: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    output_price_source: PriceSource = "unknown"

    @field_validator("tenant_id", "connection_slug", "generation", "native_model_id")
    @classmethod
    def validate_identity_parts(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("catalog identity fields cannot be blank")
        return value
