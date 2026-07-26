"""
Product recommendation service — supports both Supabase database & local catalog.

Features:
  - Automatically queries Supabase REST API if SUPABASE_URL and SUPABASE_KEY are set.
  - Gracefully falls back to the in-memory product catalog if Supabase is unconfigured or unavailable.
  - Returns clean product records formatted for the LLM tool-calling loop.
"""

import logging
import httpx
from dataclasses import dataclass, asdict
from config import settings

logger = logging.getLogger(__name__)


@dataclass
class Product:
    id: str
    name: str
    description: str
    price: float
    suitable_for_conditions: list[str]
    image_url: str = ""


# Fallback in-memory catalog (used if Supabase is not configured)
_MOCK_CATALOG: list[Product] = [
    Product(
        id="prod_001",
        name="Gentle Acne Cleanser",
        description="Salicylic acid 2% face wash for mild to moderate acne.",
        price=14.99,
        suitable_for_conditions=["acne", "blackheads", "pores"],
    ),
    Product(
        id="prod_002",
        name="Rosacea Relief Cream",
        description="Azelaic acid 10% cream to calm redness and inflammation.",
        price=22.50,
        suitable_for_conditions=["rosacea", "redness"],
    ),
    Product(
        id="prod_003",
        name="Eczema Repair Balm",
        description="Colloidal oatmeal intensive moisturiser for dry, irritated skin.",
        price=18.00,
        suitable_for_conditions=["eczema", "dry skin"],
    ),
    Product(
        id="prod_004",
        name="Dark Spot Correcting Serum",
        description="Vitamin C 15% + Niacinamide serum for hyperpigmentation.",
        price=29.99,
        suitable_for_conditions=["dark spots", "hyperpigmentation"],
    ),
    Product(
        id="prod_005",
        name="Anti-Wrinkle Retinol Night Cream",
        description="Retinol 0.5% night cream for fine lines and wrinkles.",
        price=34.99,
        suitable_for_conditions=["wrinkles", "fine lines", "aging"],
    ),
    Product(
        id="prod_006",
        name="Antifungal Skin Treatment",
        description="Clotrimazole 1% topical cream for fungal skin infections.",
        price=11.99,
        suitable_for_conditions=["fungal infections", "tinea", "ringworm", "candidiasis"],
    ),
    Product(
        id="prod_007",
        name="Psoriasis Soothing Lotion",
        description="Coal tar 2% lotion to relieve psoriasis scaling and itching.",
        price=16.50,
        suitable_for_conditions=["psoriasis"],
    ),
    Product(
        id="prod_008",
        name="Vitiligo Concealing Cream",
        description="Buildable coverage cream designed for uneven skin tone from vitiligo.",
        price=19.99,
        suitable_for_conditions=["vitiligo"],
    ),
]


def _search_supabase(condition: str) -> list[dict] | None:
    """Query Supabase PostgREST endpoint for products matching `condition`."""
    url = settings.SUPABASE_URL.rstrip("/")
    key = settings.SUPABASE_KEY
    table = settings.SUPABASE_TABLE or "products"

    if not url or not key:
        return None

    endpoint = f"{url}/rest/v1/{table}"
    headers = {
        "apikey": key,
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }

    try:
        # Query Supabase: fetch all products and filter, or use PostgREST array containment filter
        # PostgREST query: suitable_for_conditions=cs.{"acne"}
        condition_clean = condition.lower().strip()
        params = {
            "select": "*",
            "suitable_for_conditions": f'cs.{{"{condition_clean}"}}'
        }
        response = httpx.get(endpoint, headers=headers, params=params, timeout=5.0)

        if response.status_code == 200:
            data = response.json()
            if data:
                logger.info(f"Supabase returned {len(data)} product(s) for condition '{condition}'.")
                return data

        # Fallback: if exact array match returned 0, try broader fetch
        response_all = httpx.get(endpoint, headers=headers, params={"select": "*"}, timeout=5.0)
        if response_all.status_code == 200:
            all_products = response_all.json()
            matches = [
                p for p in all_products
                if any(
                    condition_clean in str(c).lower()
                    for c in (p.get("suitable_for_conditions") or [])
                ) or condition_clean in p.get("name", "").lower() or condition_clean in p.get("description", "").lower()
            ]
            logger.info(f"Supabase fuzzy match returned {len(matches)} product(s) for condition '{condition}'.")
            return matches

    except Exception as exc:
        logger.warning(f"Failed to query Supabase ({exc}). Falling back to local catalog.")

    return None


def search_products(condition: str, skin_type: str | None = None) -> list[dict]:
    """
    Search product catalog for items suitable for the given skin condition.

    Tries Supabase first if configured; falls back to local catalog if missing/empty.
    """
    # 1. Try Supabase query
    supabase_results = _search_supabase(condition)
    if supabase_results is not None:
        return supabase_results

    # 2. Local fallback search
    condition_lower = condition.lower()
    matches = [
        asdict(p)
        for p in _MOCK_CATALOG
        if any(condition_lower in c.lower() for c in p.suitable_for_conditions)
    ]

    if not matches:
        matches = [
            asdict(p)
            for p in _MOCK_CATALOG
            if any(condition_lower in c.lower() or c.lower() in condition_lower for c in p.suitable_for_conditions)
        ]

    logger.info(f"Local product search for '{condition}' returned {len(matches)} result(s).")
    return matches
