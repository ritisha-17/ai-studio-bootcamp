# OpsPilot Troubleshooting & Operations Manual

**Document ID:** MAN-OPS-001
**Category:** Operations & Escalation
**Last Updated:** 2026-12-01

## 1. Equipment Complaint Triage

When an operator reports malfunctioning equipment or unexpected downtime:

1. Verify whether the issue affects a single workstation/unit or multiple teams.
2. Check power supply, status indicator lights, and recent maintenance logs.
3. Capture the asset tag, location, and exact error code shown on the control panel.
4. For safety hazards (smoke, burning smell, exposed wiring, water leak near electrical panels), immediately isolate power if safe and create a **critical** priority service ticket.

## 2. Ticket Priority Guidelines

- **critical**: Safety risk, complete production outage, or security breach affecting all users. Response SLA: 15 minutes.
- **high**: Major system degraded, multiple users blocked, or deadline-critical equipment failure. Response SLA: 1 hour.
- **medium**: Single user or non-critical workflow impacted with a temporary workaround available. Response SLA: 4 hours.
- **low**: Cosmetic defects, minor documentation updates, or routine maintenance requests. Response SLA: 24 hours.

## 3. Escalation Procedure

If initial troubleshooting does not resolve the issue within 30 minutes:

- Log a service ticket under the appropriate category (`hardware`, `software`, `network`, `facilities`, `access`, or `other`).
- Attach error messages, steps already attempted, and the affected asset ID.
- Escalate `high` and `critical` tickets to the on-call OpsPilot Duty Engineer.
