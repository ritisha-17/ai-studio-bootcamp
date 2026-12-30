# Network & VPN Connectivity Guide

**Document ID:** MAN-NET-002
**Category:** Network & Security
**Last Updated:** 2026-12-01

## 1. VPN Connection Failures

If the corporate VPN client fails to connect or disconnects repeatedly:

1. Confirm your local Wi-Fi or Ethernet connection works by loading an internal status check or external site.
2. Restart the VPN client and verify that your multi-factor authentication (MFA) prompt was approved.
3. Ensure your system clock is synchronized automatically (a clock skew greater than 2 minutes causes token rejection).
4. Flush the local DNS cache (`ipconfig /flushdns` on Windows or `sudo dscacheutil -flushcache` on macOS) and retry.
5. If authentication fails with error code `VPN-403`, verify that your account is not locked out and submit an `access` or `network` service ticket.

## 2. Slow Office Wi-Fi or Packet Loss

- Disconnect and reconnect to the primary `OpsPilot-Corp` 5 GHz SSID instead of the guest network.
- Run a quick latency check to the local gateway (`ping 192.168.1.1`) and note any packet loss above 2%.
- Move closer to an access point if signal strength is below -70 dBm.
- If multiple desks on the same floor experience drops, create a **high** priority `network` ticket listing the floor number and nearest access point label.

## 3. Password Reset & Access Lockouts

- Self-service password resets are available through the internal Identity Portal.
- After 5 failed login attempts, accounts lock automatically for 15 minutes.
- Never share passwords, API keys, or MFA recovery codes inside service ticket descriptions.
