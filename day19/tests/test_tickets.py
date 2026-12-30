"""Unit tests for `create_service_ticket` validation and SQLite persistence."""

from __future__ import annotations

from pathlib import Path

import pytest

from mcp_server.tickets import create_ticket, get_ticket, list_tickets


def test_create_ticket_persists_and_returns_id(tmp_path: Path) -> None:
    db_file = tmp_path / "tickets.db"
    created = create_ticket(
        issue_description="Floor 3 printer shows ERR-JAM-01 and stays offline after reboot.",
        category="hardware",
        priority="high",
        requester="Ritisha",
        db_path=db_file,
    )

    assert created["ticket_id"] == "SRV-0001"
    assert created["status"] == "open"
    assert created["category"] == "hardware"
    assert created["priority"] == "high"
    assert "SRV-0001" in created["confirmation"]
    assert db_file.exists()

    stored = get_ticket("SRV-0001", db_path=db_file)
    assert stored is not None
    assert stored["ticket_id"] == "SRV-0001"
    assert stored["requester"] == "Ritisha"
    assert stored["issue_description"] == created["issue_description"]


def test_create_ticket_generates_sequential_ids(tmp_path: Path) -> None:
    db_file = tmp_path / "tickets.db"
    first = create_ticket(
        issue_description="Cannot connect to corporate VPN from home network.",
        category="NETWORK",
        priority="MEDIUM",
        db_path=db_file,
    )
    second = create_ticket(
        issue_description="Conference room B display shows no signal over HDMI.",
        category="facilities",
        priority="low",
        db_path=db_file,
    )

    assert first["ticket_id"] == "SRV-0001"
    assert second["ticket_id"] == "SRV-0002"
    all_rows = list_tickets(db_path=db_file)
    assert len(all_rows) == 2
    assert all_rows[0]["ticket_id"] == "SRV-0002"


def test_create_ticket_missing_or_short_description(tmp_path: Path) -> None:
    db_file = tmp_path / "tickets.db"
    with pytest.raises(ValueError, match="required"):
        create_ticket(issue_description="", category="hardware", db_path=db_file)
    with pytest.raises(ValueError, match="at least"):
        create_ticket(issue_description="Too short", category="hardware", db_path=db_file)


def test_create_ticket_invalid_category_and_priority(tmp_path: Path) -> None:
    db_file = tmp_path / "tickets.db"
    with pytest.raises(ValueError, match="Invalid category"):
        create_ticket(
            issue_description="Valid description of an IT issue.",
            category="spaceship",
            priority="medium",
            db_path=db_file,
        )
    with pytest.raises(ValueError, match="Invalid priority"):
        create_ticket(
            issue_description="Valid description of an IT issue.",
            category="software",
            priority="super-urgent",
            db_path=db_file,
        )


def test_create_ticket_rejects_empty_category(tmp_path: Path) -> None:
    db_file = tmp_path / "tickets.db"
    with pytest.raises(ValueError, match="category is required"):
        create_ticket(
            issue_description="Valid description of a network outage.",
            category="   ",
            priority="high",
            db_path=db_file,
        )
