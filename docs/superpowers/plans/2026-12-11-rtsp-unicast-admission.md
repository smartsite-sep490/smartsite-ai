# Generic RTSP address admission implementation plan

**Goal:** An authenticated camera setup can select a different literal camera IP without per-camera host-file edits.

**Design:** Add an operator-selected `rtsp_address_policy: "UNICAST"` to the existing host manifest. Existing manifests default to `APPROVED_NETWORKS`. UNICAST accepts globally routable, RFC1918, IPv6 ULA and shared-address VPN destinations, with the existing RTSP/RTSPS parser and credential handling. It rejects loopback, link-local/metadata, multicast, unspecified, reserved/documentation and IPv4-mapped IPv6 targets. Exact approved local relay endpoints remain the only loopback exception. This is destination admission, never proof of reachability or Site/Zone authorization.

**Architecture:** Keep one shared SourcePolicy resolution boundary for probe, activation, resume and operator capture. Carry the manifest field into that policy and advertise RTSP capabilities even without a manual CIDR list. No Backend contract, model, database, frontend, dependency or identity changes. Do not set 0.0.0.0/0 or silently change existing host modes.

**Acceptance:** A single opted-in host accepts different private/public/native IPv6 camera addresses and vendor paths; special-purpose destinations, inline credentials, non-RTSP schemes, malformed requests and cross-scope/unauthenticated callers remain denied. Existing default behavior and pinned relay behavior pass unchanged. No live network in unit tests.

- [x] Add policy, manifest and API regression cases; run against unchanged source and observe intended failures.
- [x] Implement the small shared policy change and document the operator opt-in and connectivity limits.
- [x] Run focused tests, lock/sync, Ruff, full deterministic suite and build. Independent review completed; full suite3311 passed/4 expected skips. Stabilized two test-only scheduling assumptions without changing production timeout or assertions.
- [ ] Activate only a separately pinned, tested runtime package with rollback; do not edit installed package bytes. Keep local AI running. Camera acceptance still requires a reachable actual DHCP address.
