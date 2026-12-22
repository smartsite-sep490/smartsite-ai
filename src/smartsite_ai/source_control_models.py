"""Source setup boundary: host-approved devices, videos and literal RTSP targets."""

import hmac
import json
import re
import secrets
from dataclasses import dataclass
from ipaddress import ip_address, ip_network
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Literal
from urllib.parse import quote, unquote, urlsplit, urlunsplit
from uuid import UUID, uuid5

from pydantic import BaseModel, ConfigDict, Field, SecretStr

_LOCAL_WEBCAM_RE = re.compile(r"0|[1-9][0-9]*")
_INVALID_PHYSICAL_SOURCE_MSG = "Invalid physical source identity"
_CAMERA_PRIVATE_NETWORKS = tuple(
    ip_network(cidr)
    for cidr in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10", "fc00::/7")
)
_CLOUD_PLATFORM_ADDRESSES = {
    ip_address("100.100.100.200"),
    ip_address("168.63.129.16"),
    ip_address("fd00:ec2::254"),
}


class SourceRejected(ValueError):
    def __init__(self) -> None:
        super().__init__("SOURCE_NOT_ALLOWED")


class SourceDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    kind: Literal["WEBCAM", "RTSP", "VIDEO"]
    deviceId: str | None = Field(default=None, min_length=1, max_length=128)
    assetId: str | None = Field(default=None, min_length=1, max_length=128)
    endpoint: SecretStr | None = None
    username: SecretStr | None = None
    password: SecretStr | None = None


class SharedReader(BaseModel):
    """One host-issued MediaMTX reader. The web client only sees the public alias."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)
    site_id: str
    camera_external_id: str = Field(min_length=1, max_length=128)
    endpoint: str = Field(pattern=r"^rtsp://127\.0\.0\.1:[1-9][0-9]{0,4}/ssfan-[a-z0-9-]{1,48}$")
    password: SecretStr = Field(repr=False)

    @property
    def user(self) -> str:
        return "ss_" + UUID(self.site_id).hex

    def source(self) -> str:
        auth = f"{self.user}:{self.password.get_secret_value()}"
        return self.endpoint.replace("rtsp://", f"rtsp://{auth}@", 1)


class AutomaticRelay(BaseModel):
    """Bind one approved upstream to scoped loopback readers without storing its URL."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)
    endpoint: str = Field(pattern=r"^rtsp://127\.0\.0\.1:[1-9][0-9]{0,4}/ssfan-[a-z0-9-]{1,48}$")
    device: UUID
    key: SecretStr = Field(min_length=64, max_length=64, repr=False)
    tag: str = Field(pattern=r"^[a-f0-9]{64}$", repr=False)

    @staticmethod
    def fingerprint(key: SecretStr, source: str) -> str:
        url = urlsplit(source)
        if not url.username or not url.password or ip_address(url.hostname or "").is_loopback:
            raise SourceRejected()
        data = json.dumps(
            [
                "origin-v1",
                url.scheme,
                str(resolve_physical_resource_id(source, UUID(int=0))),
                url.path,
                url.query,
                unquote(url.username, errors="strict"),
                unquote(url.password, errors="strict"),
            ]
        )
        return hmac.digest(key.get_secret_value().encode(), data.encode(), "sha256").hex()

    @classmethod
    def create(cls, endpoint: str, source: str) -> "AutomaticRelay":
        key = SecretStr(secrets.token_hex(32))
        return cls(
            endpoint=endpoint,
            device=resolve_physical_resource_id(source, UUID(int=0)),
            key=key,
            tag=cls.fingerprint(key, source),
        )

    def matches(self, source: str) -> bool:
        return self.device == resolve_physical_resource_id(
            source, UUID(int=0)
        ) and hmac.compare_digest(self.tag, self.fingerprint(self.key, source))

    def password(self, user: str) -> str:
        payload = json.dumps(["reader-v1", self.endpoint, self.tag, user]).encode()
        return hmac.digest(self.key.get_secret_value().encode(), payload, "sha256").hex()

    def reader_url(self, scope: tuple[str, str]) -> str:
        user = "ss_" + uuid5(self.device, json.dumps(scope)).hex
        return self.endpoint.replace("rtsp://", f"rtsp://{user}:{self.password(user)}@", 1)


@dataclass(frozen=True)
class SourcePolicy:
    webcams: dict[str, int]
    videos: dict[str, Path]
    networks: tuple[str, ...]

    local_relay_endpoints: tuple[str, ...] = ()
    rtsp_address_policy: Literal["APPROVED_NETWORKS", "UNICAST"] = "APPROVED_NETWORKS"

    shared_readers: tuple[SharedReader, ...] = ()

    automatic_relays: tuple[AutomaticRelay, ...] = ()
    scopes: tuple[tuple[str, str], ...] = ()

    def scoped_reader(self, relay: AutomaticRelay, scope: tuple[str, str] | None) -> str:
        from smartsite_ai.tools.run_source_control import scope_allows_camera

        if not scope or not scope_allows_camera(self.scopes, *scope):
            raise SourceRejected()
        for reader in self.shared_readers:
            if (
                reader.endpoint == relay.endpoint
                and (reader.site_id, reader.camera_external_id) == scope
            ):
                return reader.source()
        return relay.reader_url(scope)

    def resolve(self, draft: SourceDraft, scope: tuple[str, str] | None = None) -> str:
        if draft.kind == "RTSP" and draft.endpoint is not None:
            endpoint = draft.endpoint.get_secret_value()
            if endpoint.startswith("rtsp://127.0.0.1:") and "/ssfan-" in endpoint:
                for reader in self.shared_readers:
                    if (
                        (reader.site_id, reader.camera_external_id) == scope
                        and reader.endpoint == endpoint
                        and draft.model_fields_set == {"kind", "endpoint"}
                    ):
                        return reader.source()
                raise SourceRejected()
        fields = draft.model_fields_set - {"kind"}
        if draft.kind == "WEBCAM":
            index = self.webcams.get(draft.deviceId or "")
            if fields != {"deviceId"} or type(index) is not int or not 0 <= index <= 31:
                raise SourceRejected()
            return str(index)
        if draft.kind == "VIDEO":
            path = self.videos.get(draft.assetId or "")
            if (
                fields != {"assetId"}
                or path is None
                or not path.is_absolute()
                or not path.is_file()
            ):
                raise SourceRejected()
            if path.is_symlink() or path.suffix.lower() not in {".mp4", ".mkv", ".avi", ".mov"}:
                raise SourceRejected()
            return str(path)
        if not fields <= {"endpoint", "username", "password"} or draft.endpoint is None:
            raise SourceRejected()
        endpoint = draft.endpoint.get_secret_value()
        if len(endpoint) > 2048 or any(ord(c) <= 32 or ord(c) == 127 for c in endpoint):
            raise SourceRejected()
        try:
            url = urlsplit(endpoint)
            address = ip_address(url.hostname or "")
            if address.is_loopback and url.path.startswith("/ssfan-"):
                raise SourceRejected()
            allowed = any(address in ip_network(net, strict=True) for net in self.networks)
            if self.rtsp_address_policy == "UNICAST":
                allowed = (
                    (address.is_global or any(address in net for net in _CAMERA_PRIVATE_NETWORKS))
                    and not address.is_multicast
                    and not address.is_reserved
                    and address not in _CLOUD_PLATFORM_ADDRESSES
                    and getattr(address, "ipv4_mapped", None) is None
                    and getattr(address, "sixtofour", None) is None
                    and getattr(address, "teredo", None) is None
                )
            if not allowed and endpoint in self.local_relay_endpoints:
                allowed = (
                    fields == {"endpoint"}
                    and url.scheme == "rtsp"
                    and url.hostname == "127.0.0.1"
                    and url.port is not None
                    and not url.query
                    and re.fullmatch(r"/[A-Za-z0-9_-]+", url.path) is not None
                )
            if (
                url.scheme not in {"rtsp", "rtsps"}
                or not allowed
                or url.username is not None
                or url.password is not None
                or url.fragment
                or not url.path
                or address.is_multicast
                or address.is_unspecified
                or address.is_link_local
                or (url.port is not None and not 1 <= url.port <= 65535)
            ):
                raise SourceRejected()
        except (ValueError, TypeError):
            raise SourceRejected() from None
        credentials = ""
        if draft.username is not None or draft.password is not None:
            if draft.username is None or draft.password is None:
                raise SourceRejected()
            user, password = draft.username.get_secret_value(), draft.password.get_secret_value()
            if (
                not user
                or len(user) > 256
                or len(password) > 256
                or any(ord(c) < 32 for c in user + password)
            ):
                raise SourceRejected()
            credentials = quote(user, safe="") + ":" + quote(password, safe="") + "@"
        host = "[" + str(address) + "]" if address.version == 6 else str(address)
        port = ":" + str(url.port) if url.port is not None else ""
        source = urlunsplit((url.scheme, credentials + host + port, url.path, url.query, ""))
        if self.automatic_relays:
            device = resolve_physical_resource_id(source, UUID(int=0))
            for relay in self.automatic_relays:
                if device == relay.device:
                    if not relay.matches(source):
                        raise SourceRejected()
                    return self.scoped_reader(relay, scope)
        return source


def resolve_physical_resource_id(source: str, base_resource_id: UUID) -> UUID:
    """Derive a canonical physical-source lock UUID without credentials or DNS aliases."""
    if (
        not isinstance(base_resource_id, UUID)
        or not isinstance(source, str)
        or not 1 <= len(source) <= 4096
        or any(ord(c) < 32 or ord(c) == 127 for c in source)
    ):
        raise ValueError(_INVALID_PHYSICAL_SOURCE_MSG)

    if _LOCAL_WEBCAM_RE.fullmatch(source) and 0 <= int(source) <= 31:
        return base_resource_id

    if "://" not in source:
        if source.startswith("\\\\") or not (
            PurePosixPath(source).is_absolute() or PureWindowsPath(source).is_absolute()
        ):
            raise ValueError(_INVALID_PHYSICAL_SOURCE_MSG)
        return base_resource_id

    if any(ord(c) <= 32 or ord(c) == 127 for c in source):
        raise ValueError(_INVALID_PHYSICAL_SOURCE_MSG)

    try:
        url = urlsplit(source)
        scheme = url.scheme.lower()
        if scheme not in {"rtsp", "rtsps"} or url.fragment or not url.path:
            raise ValueError(_INVALID_PHYSICAL_SOURCE_MSG)
        address = ip_address(url.hostname or "")
        if address.is_multicast or address.is_unspecified or address.is_link_local:
            raise ValueError(_INVALID_PHYSICAL_SOURCE_MSG)
        port = url.port
        if port is not None and not 1 <= port <= 65535:
            raise ValueError(_INVALID_PHYSICAL_SOURCE_MSG)
    except (ValueError, TypeError):
        raise ValueError(_INVALID_PHYSICAL_SOURCE_MSG) from None

    canonical_address = (
        address.ipv4_mapped if address.version == 6 and address.ipv4_mapped is not None else address
    )
    effective_port = port if port is not None else (322 if scheme == "rtsps" else 554)
    # Only an operator-issued loopback reader may own an independent lease.
    # Neither the physical endpoint nor any ordinary local relay is split by URL.
    if (
        scheme == "rtsp"
        and url.hostname == "127.0.0.1"
        and re.fullmatch(r"/ssfan-[A-Za-z0-9_-]{1,48}", url.path)
        and re.fullmatch(r"ss_[a-f0-9]{32}", url.username or "")
    ):
        return uuid5(base_resource_id, f"relay-reader:{effective_port}:{url.path}:{url.username}")
    return uuid5(base_resource_id, f"rtsp-endpoint:{canonical_address}:{effective_port}")
