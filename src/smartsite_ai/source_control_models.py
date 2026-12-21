"""Source setup boundary: host-approved devices, videos and literal RTSP targets."""

import os
import re
from dataclasses import dataclass
from ipaddress import ip_address, ip_network
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Literal
from urllib.parse import quote, urlsplit, urlunsplit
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


@dataclass(frozen=True)
class SourcePolicy:
    webcams: dict[str, int]
    videos: dict[str, Path]
    networks: tuple[str, ...]

    local_relay_endpoints: tuple[str, ...] = ()
    rtsp_address_policy: Literal["APPROVED_NETWORKS", "UNICAST"] = "APPROVED_NETWORKS"

    def resolve(self, draft: SourceDraft) -> str:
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
        return urlunsplit((url.scheme, credentials + host + port, url.path, url.query, ""))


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
    endpoint = f"{canonical_address}:{effective_port}"
    # Keep the existing lease for the primary and all unconfigured cameras.
    # Only the host operator can enable a second physical channel. Never key
    # ownership on arbitrary paths, query strings, credentials or site IDs.
    secondary = (
        scheme == "rtsp"
        and canonical_address.version == 4
        and url.path == "/stream2"
        and os.environ.get("SMARTSITE_AI_DUAL_RTSP_ENDPOINT") == endpoint
    )
    suffix = ":secondary" if secondary else ""
    return uuid5(base_resource_id, f"rtsp-endpoint:{endpoint}{suffix}")
