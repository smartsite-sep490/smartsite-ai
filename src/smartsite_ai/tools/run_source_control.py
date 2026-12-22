"""Explicit source-control host. Running this module never starts an inference model."""

import argparse
import json
import os
import re
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit
from uuid import UUID

import httpx
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationInfo, field_validator

from smartsite_ai.source_activation import SourceActivator
from smartsite_ai.source_control_api import source_control_router
from smartsite_ai.source_control_models import AutomaticRelay, SharedReader, SourcePolicy
from smartsite_ai.source_control_probe import capture_source

GLOBAL_SITE_SCOPE: tuple[str, str] = ("*", "*")


def _is_canonical_uuid(value: str) -> bool:
    try:
        return str(UUID(value)) == value
    except ValueError:
        return False


def _valid_external_id(value: str) -> bool:
    return bool(value.strip()) and value.isprintable() and len(value) <= 128


def has_global_site_scope(scopes: Iterable[tuple[str, str]]) -> bool:
    return GLOBAL_SITE_SCOPE in scopes


def scope_allows_site_wildcard(scopes: Iterable[tuple[str, str]], site_id: str) -> bool:
    return _is_canonical_uuid(site_id) and ((site_id, "*") in scopes or GLOBAL_SITE_SCOPE in scopes)


def scope_allows_camera(
    scopes: Iterable[tuple[str, str]], site_id: str, camera_external_id: str
) -> bool:
    if (
        not _is_canonical_uuid(site_id)
        or camera_external_id == "*"
        or not _valid_external_id(camera_external_id)
    ):
        return False
    return (
        (site_id, camera_external_id) in scopes
        or (site_id, "*") in scopes
        or GLOBAL_SITE_SCOPE in scopes
    )


class ActiveSource(BaseModel):
    model_config = ConfigDict(extra="forbid")
    site_id: str
    camera_external_id: str
    source: SecretStr
    preview_origin: str

    @field_validator("site_id")
    @classmethod
    def validate_site_id(cls, value: str) -> str:
        if not _is_canonical_uuid(value):
            raise ValueError("Active source site_id must be a canonical lowercase UUID")
        return value


class HostManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    host_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,128}$")
    label: str = Field(min_length=1, max_length=128)
    scopes: list[tuple[str, str]] = Field(min_length=1, max_length=128)
    webcams: dict[str, int] = Field(default_factory=dict, max_length=32)
    videos: dict[str, Path] = Field(default_factory=dict, max_length=128)
    networks: tuple[str, ...] = ()
    rtsp_address_policy: Literal["APPROVED_NETWORKS", "UNICAST"] = "APPROVED_NETWORKS"
    local_relay_endpoints: tuple[str, ...] = Field(default=(), max_length=16, repr=False)
    active_sources: list[ActiveSource] = Field(default_factory=list, max_length=16)

    shared_readers: tuple[SharedReader, ...] = Field(default=(), max_length=128, repr=False)

    automatic_relays: tuple[AutomaticRelay, ...] = Field(default=(), max_length=16, repr=False)

    @field_validator("automatic_relays")
    @classmethod
    def validate_relays(
        cls, relays: tuple[AutomaticRelay, ...], info: ValidationInfo
    ) -> tuple[AutomaticRelay, ...]:
        existing = {
            urlsplit(r.endpoint).port: r.endpoint for r in info.data.get("shared_readers", ())
        }
        ports = set()
        devices = set()
        for relay in relays:
            port = urlsplit(relay.endpoint).port or 0
            if (
                port < 1024
                or port in ports
                or relay.device in devices
                or existing.get(port, relay.endpoint) != relay.endpoint
            ):
                raise ValueError("Invalid or duplicate automatic relay")
            ports.add(port)
            devices.add(relay.device)
        return relays

    @field_validator("shared_readers")
    @classmethod
    def validate_readers(
        cls, readers: tuple[SharedReader, ...], info: ValidationInfo
    ) -> tuple[SharedReader, ...]:
        slots = set()
        passwords: set[SecretStr] = set()
        endpoints: dict[int, str] = {}
        scopes = info.data.get("scopes", ())
        for reader in readers:
            slot = (reader.site_id, reader.endpoint)
            port = urlsplit(reader.endpoint).port or 0
            if (
                not _is_canonical_uuid(reader.site_id)
                or not _valid_external_id(reader.camera_external_id)
                or reader.camera_external_id == "*"
                or not re.fullmatch(r"[A-Za-z0-9_-]{32,128}", reader.password.get_secret_value())
                or port < 1024
                or reader.password in passwords
                or endpoints.get(port, reader.endpoint) != reader.endpoint
                or not scope_allows_camera(scopes, reader.site_id, reader.camera_external_id)
                or slot in slots
            ):
                raise ValueError("Invalid or duplicate shared camera binding")
            slots.add(slot)
            passwords.add(reader.password)
            endpoints[port] = reader.endpoint
        return readers

    def source_policy(self) -> SourcePolicy:
        return SourcePolicy(
            self.webcams,
            self.videos,
            self.networks,
            self.local_relay_endpoints,
            self.rtsp_address_policy,
            self.shared_readers,
            self.automatic_relays,
            tuple(self.scopes),
        )

    @field_validator("scopes")
    @classmethod
    def validate_scopes(cls, value: list[tuple[str, str]]) -> list[tuple[str, str]]:
        for site_id, external in value:
            if site_id == "*":
                if external != "*":
                    raise ValueError("Global wildcard scope must be exactly ['*', '*']")
                continue
            if not _is_canonical_uuid(site_id) or not _valid_external_id(external):
                raise ValueError("Host scope must target a canonical Site UUID and camera scope")
        return value


def build_source_control_app(
    manifest: HostManifest,
    token: SecretStr,
    *,
    activator: SourceActivator | None = None,
    owned_source: Callable[[tuple[str, str]], str | None] | None = None,
    preview_service_token: SecretStr | None = None,
) -> FastAPI:
    preview_token = preview_service_token if preview_service_token is not None else token
    raw_preview_token = preview_token.get_secret_value()
    if (
        not 32 <= len(raw_preview_token) <= 4096
        or not raw_preview_token.isascii()
        or any(c.isspace() for c in raw_preview_token)
    ):
        raise ValueError("Invalid server-only preview token")
    for active in manifest.active_sources:
        url = urlsplit(active.preview_origin)
        if (
            url.username
            or url.password
            or url.path not in {"", "/"}
            or url.query
            or url.fragment
            or not (
                url.scheme == "https"
                or (url.scheme == "http" and url.hostname in {"127.0.0.1", "::1"})
            )
        ):
            raise ValueError("Invalid configured preview origin")
        if not scope_allows_camera(manifest.scopes, active.site_id, active.camera_external_id):
            raise ValueError("Active preview must belong to an assigned source scope")
    policy = manifest.source_policy()

    async def probe(source: str, live: bool, scope: tuple[str, str]) -> dict[str, object]:
        matching = [
            a
            for a in manifest.active_sources
            if (
                owned_source((a.site_id, a.camera_external_id))
                if owned_source
                else a.source.get_secret_value()
            )
            == source
        ]
        if not matching:
            return await capture_source(source, live)
        active = next((a for a in matching if (a.site_id, a.camera_external_id) == scope), None)
        if active is None:
            # A physical device already belongs to another capture owner.
            raise RuntimeError("SOURCE_BUSY")
        async with (
            httpx.AsyncClient(timeout=3, follow_redirects=False) as client,
            client.stream(
                "GET",
                active.preview_origin.rstrip("/") + "/v1/realtime/configuration-image",
                params={"cameraExternalId": active.camera_external_id},
                headers={"Authorization": "Bearer " + raw_preview_token},
            ) as response,
        ):
            if (
                response.status_code != 200
                or response.headers.get("content-type", "").split(";")[0] != "application/json"
            ):
                raise RuntimeError("SOURCE_UNAVAILABLE")
            body = bytearray()
            async for chunk in response.aiter_bytes():
                body.extend(chunk)
                if len(body) > 400_000:
                    raise RuntimeError("SOURCE_UNAVAILABLE")
        payload = json.loads(body)
        frame = payload["frame"]
        captured_at = datetime.fromisoformat(frame["capturedAt"])
        age = (datetime.now(UTC) - captured_at).total_seconds()
        if (
            frame.get("cameraExternalId") != scope[1]
            or not 0 <= age <= 5
            or payload.get("sourceKind") != ("LIVE" if live else "REPLAY")
        ):
            raise RuntimeError("SOURCE_UNAVAILABLE")
        return {key: frame[key] for key in ("width", "height", "capturedAt", "imageDataUrl")}

    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
    app.include_router(
        source_control_router(
            host_id=manifest.host_id,
            label=manifest.label,
            scopes=set(manifest.scopes),
            policy=policy,
            service_token=token,
            probe=probe,
            activator=activator,
        )
    )
    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--port", type=int, default=62035)
    args = parser.parse_args()
    # Manifest paths and network policy are operator-owned, never supplied by the browser.
    manifest = HostManifest.model_validate_json(args.manifest.read_bytes())
    token = SecretStr(os.environ["SMARTSITE_AI_SOURCE_CONTROL_TOKEN"])
    app = build_source_control_app(manifest, token)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="error", access_log=False)


if __name__ == "__main__":
    main()
