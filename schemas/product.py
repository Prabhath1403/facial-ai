"""Pydantic schema for product recommendations."""

from pydantic import BaseModel, Field


class ProductRecommendation(BaseModel):
    id: str
    name: str
    description: str
    price: float
    suitable_for_conditions: list[str] = Field(
        ..., description="List of skin conditions this product is suitable for."
    )
    image_url: str = ""
