from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class ProductVariant(BaseModel):
    variant_id: Optional[int] = None
    variant_price: Optional[float] = None
    variant_shopify_id: Optional[str] = None
    variant_discounted_price: Optional[float] = None
    variant_compare_at_price: Optional[float] = None
    variant_discount_end_date: Optional[str] = None
    variant_quantity: Optional[int] = None
    variant_product_id: Optional[int] = None
    variant_name: Optional[str] = None
    variant_color: Optional[str] = None
    variant_image_url: Optional[str] = None
    variant_option_key_one: Optional[str] = None
    variant_option_value_one: Optional[str] = None
    variant_option_key_two: Optional[str] = None
    variant_option_value_two: Optional[str] = None
    variant_option_key_third: Optional[str] = None
    variant_option_value_third: Optional[str] = None


class ProductImage(BaseModel):
    image_id: Optional[int] = None
    url_low: Optional[str] = None
    url_medium: Optional[str] = None
    url_high: Optional[str] = None
    url: Optional[str] = None
    position: Optional[int] = None


class Product(BaseModel):
    product_id: Optional[int] = None
    product_name: Optional[str] = None
    product_brand: Optional[str] = None
    product_description: Optional[str] = None
    product_shopify_category: Optional[str] = None
    product_custom_category: Optional[str] = None
    product_custom_category_hierarchy: Optional[str] = None
    product_tags: Optional[str] = None
    product_shopify_id: Optional[str] = None
    product_shop_id: Optional[int] = None
    product_image_url: Optional[str] = None
    product_rating: Optional[float] = None
    product_brief_summary: Optional[str] = None
    pp_score: Optional[float] = None
    pp_purchases: Optional[int] = None
    pp_review_count: Optional[int] = None
    shop_name: Optional[str] = None
    store_category_name: Optional[str] = None
    collection_names: Optional[str] = None
    representative_variant_shopify_id: Optional[str] = None
    variant_min_price: Optional[float] = None
    variant_max_price: Optional[float] = None
    similarity_score: Optional[float] = None
    product_variant: List[ProductVariant] = Field(default_factory=list)
    product_gallery: List[ProductImage] = Field(default_factory=list)


class ProductGroup(BaseModel):
    group_label: str
    products: List[Product] = Field(default_factory=list)


class CheckoutContext(BaseModel):
    confirmed: bool = False
    pending_action: Optional[str] = None  # checkout | cancel_checkout


class UnifiedChatRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    session_id: Optional[str] = None
    message: str
    context: CheckoutContext = Field(default_factory=CheckoutContext)


class UnifiedRefreshRequest(BaseModel):
    session_id: str
    top_n: int = 5


class UnifiedResponse(BaseModel):
    status: int = 200
    session_id: str
    reply: str
    action: str = "IDLE"
    products: List[Product] = Field(default_factory=list)
    product_groups: List[ProductGroup] = Field(default_factory=list)
    suggested_questions: List[str] = Field(default_factory=list)
    continue_url: Optional[str] = None
    requires_confirmation: bool = False


class UnifiedRefreshResponse(BaseModel):
    status: int = 200
    session_id: str
    updates: List[Dict[str, Any]] = Field(default_factory=list)
