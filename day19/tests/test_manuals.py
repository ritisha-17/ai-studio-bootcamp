"""Unit tests for `search_manuals` backend logic."""

from __future__ import annotations

import pytest

from mcp_server.manuals import list_manuals, search_manual_sections


def test_list_manuals_returns_sample_documents() -> None:
    catalog = list_manuals(include_day8=False)
    sources = {entry["source"] for entry in catalog}
    assert "opspilot_troubleshooting.md" in sources
    assert "network_and_vpn_guide.md" in sources
    assert "hardware_and_printer_manual.md" in sources
    assert all(entry["section_count"] > 0 for entry in catalog)


def test_search_manuals_valid_vpn_query() -> None:
    result = search_manual_sections("VPN-403 connection failure", max_results=3, include_day8=False)
    assert result["result_count"] >= 1
    assert result["results"][0]["source"] == "network_and_vpn_guide.md"
    assert "vpn" in result["results"][0]["snippet"].lower()
    assert result["results"][0]["score"] > 0


def test_search_manuals_valid_printer_query() -> None:
    result = search_manual_sections("printer paper jam ERR-JAM-01", max_results=2, include_day8=False)
    assert result["result_count"] >= 1
    assert result["results"][0]["source"] == "hardware_and_printer_manual.md"


def test_search_manuals_no_match_does_not_fabricate() -> None:
    result = search_manual_sections("quantum banana spaceship calibration", include_day8=False)
    assert result["result_count"] == 0
    assert result["total_matches"] == 0
    assert result["results"] == []
    assert "No matching sections" in result["message"]


@pytest.mark.parametrize("bad_query", ["", "   ", "\n\t", "???"])
def test_search_manuals_rejects_empty_or_punctuation_queries(bad_query: str) -> None:
    with pytest.raises(ValueError):
        search_manual_sections(bad_query, include_day8=False)


def test_search_manuals_rejects_too_long_query() -> None:
    with pytest.raises(ValueError, match="maximum length"):
        search_manual_sections("a" * 501, include_day8=False)


@pytest.mark.parametrize("bad_limit", [0, -1, 11, True])
def test_search_manuals_rejects_invalid_max_results(bad_limit: int) -> None:
    with pytest.raises(ValueError):
        search_manual_sections("printer", max_results=bad_limit, include_day8=False)


def test_search_manuals_can_optionally_read_day8_chunks() -> None:
    result = search_manual_sections("employee handbook", max_results=3, include_day8=True)
    assert result["result_count"] >= 1
    origins = {item["origin"] for item in result["results"]}
    assert "day8_fixed_chunks" in origins
