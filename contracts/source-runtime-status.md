# Authenticated physical runtime status and recovery

MF05/MF06, issue #500. This additive boundary does not alter existing source
activation/resume responses or grant permissions. Old hosts remain usable with
recovery disabled. The Backend is canonical; merge this contract first, then
vendor exact schema/example bytes from the resulting immutable Main SHA in AI.

A host advertises optional `runtimeStatusSupported: true` only when it supports
`POST /v1/source-control/{siteId}/{cameraExternalId}/runtime-status`. Reuse existing
Bearer service authentication and Site/operator `X-SmartSite-Camera-Id` binding.
No source URL, password, generation secret, PID or raw provider error is returned.

Request and response schemas are `schemas/v1.0/source-runtime-status-request.json`
and `schemas/v1.0/source-runtime-status.json`; examples use the same names under
`examples/v1.0`. The consumer must additionally match source revision and every
camera/generation/session field against its own current persisted assignment.

Only an exactly owned child with known exit, matching encrypted RUNNING registry,
unchanged source revision and no explicit stop intent can return EXITED. Control
restart without attributable ownership, unresolved lease, source replacement or
manual stop cannot become EXITED. RUNNING is liveness evidence, not inference
acceptance. Resources are probed only for EXITED; all other states return
resourcesReady=false/resourceReason=NOT_CHECKED with the configured flag.
Unconfigured or unavailable memory measurement fails closed. READY requires an
explicit reviewed threshold; low memory never issues a generation.

Automatic recovery sends the additive `expectedRuntimeState: "EXITED"` field to
prepare-resume (schema/example `source-runtime-exit-prepare.json`). AI must check
this state and resource readiness atomically under its activation guard before a
new command mutates state. A read-only EXITED observation alone is insufficient:
manual stop could race between reading status and preparing. Existing exact
command reconciliation retains its PREPARED/RUNNING idempotency; legacy Manager
and SOURCE_GAP preparation omit this new field and retain their behavior.

Wrong pins conflict, malformed input is rejected, cross-scope lookup is denied,
and timeout/unavailable is not permission to replace a reader. Backend recovery
is default-off, request-driven, bounded and uses existing generation authority.
Failed startup can have a NULL observation route; only the new guarded physical
EXITED path may renew this exact assigned owner. Explicit LEGACY routes remain
ineligible and existing SOURCE_GAP NULL-route rules are unchanged.

An uncertain automatic prepare/commit remains manual reconciliation in this
release. Its consumed generation/command is never replaced merely because a
viewer retries. No whole-flow or universal-OOM-recovery claim follows from this
protocol or its deterministic tests.
