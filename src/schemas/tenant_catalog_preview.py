from pydantic import BaseModel, ConfigDict, Field, field_validator

from llm.tenant_endpoint_policy import normalize_tenant_base_url
from schemas.tenant_llm_connections import ConnectionType, TenantLLMConnectionCreate


class TenantCatalogPreview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: ConnectionType
    base_url: str | None = Field(default=None, max_length=2048)
    api_key: str | None = Field(default=None, max_length=4096)
    tenant_id: str | None = Field(default=None, min_length=1, max_length=128)
    slug: str | None = Field(default=None, min_length=1, max_length=64)
    version: int | None = Field(default=None, ge=1, strict=True)

    @field_validator("base_url")
    @classmethod
    def normalize_url(cls, value):
        return normalize_tenant_base_url(value)

    @field_validator("api_key")
    @classmethod
    def normalize_key(cls, value):
        if value is None:
            raise ValueError("api_key cannot be cleared")
        return TenantLLMConnectionCreate.normalize_api_key(value)

    @field_validator("tenant_id", "slug")
    @classmethod
    def reject_blank_identity(cls, value):
        if value is not None and not value.strip():
            raise ValueError("connection identity cannot be blank")
        return value
