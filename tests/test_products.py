"""Unit tests for the product recommendation service stub."""

import pytest
from services.products import search_products


def test_search_acne_returns_results():
    results = search_products("acne")
    assert len(results) > 0
    assert any("acne" in p["suitable_for_conditions"] for p in results)


def test_search_unknown_condition_returns_empty():
    results = search_products("xyznonexistent")
    assert results == []


def test_search_eczema_returns_results():
    results = search_products("eczema")
    assert len(results) > 0


def test_result_shape():
    results = search_products("acne")
    for p in results:
        assert "id" in p
        assert "name" in p
        assert "description" in p
        assert "price" in p
        assert "suitable_for_conditions" in p


def test_skin_type_param_accepted():
    # skin_type is not used in the stub but should not crash
    results = search_products("acne", skin_type="oily")
    assert isinstance(results, list)
