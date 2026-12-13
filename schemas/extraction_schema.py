"""Pydantic v2 schemas for structured document extraction benchmarks."""

from typing import List, Optional
from pydantic import BaseModel, Field, field_validator


class ExtractedLineItem(BaseModel):
    """Represents a single structured line item extracted from text."""

    sku: str = Field(..., min_length=1, description="Item code or SKU identifier")
    description: str = Field(..., min_length=1, description="Short item description")
    quantity: int = Field(..., gt=0, description="Positive integer quantity")
    unit: str = Field(default="pcs", min_length=1, description="Unit of measure")
    unit_price: Optional[float] = Field(
        default=None, ge=0.0, description="Optional unit price in USD"
    )

    @field_validator("sku", "description", "unit")
    @classmethod
    def strip_whitespace(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be empty or whitespace")
        return cleaned


class DocumentExtractionResult(BaseModel):
    """Top-level structured extraction schema enforced by the eval harness."""

    document_id: str = Field(..., min_length=1)
    vendor_name: str = Field(..., min_length=1)
    priority: str = Field(..., pattern="^(low|medium|high)$")
    items: List[ExtractedLineItem] = Field(..., min_length=1)
