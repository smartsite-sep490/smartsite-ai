"""Run one on-demand MediaMTX path with preapproved, read-only Site readers."""

import argparse
import base64
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urlsplit
from uuid import UUID

from smartsite_ai.ingestion.configuration_process_lease import ConfigurationProcessLease
from smartsite_ai.runtime.source_control_child import _require_live_source
from smartsite_ai.source_control_models import SourcePolicy, resolve_physical_resource_id
from smartsite_ai.tools.run_source_control import HostManifest, scope_allows_camera
from smartsite_ai.tools.source_operator import _read_document, load_operator_profile


def relay_settings(host: HostManifest, endpoint: str) -> dict[str, object]:
    readers = [r for r in host.shared_readers if r.endpoint == endpoint]
    if not readers or any(
        not scope_allows_camera(host.scopes, r.site_id, r.camera_external_id) for r in readers
    ):
        raise ValueError("No matching authorized relay group")
    url = urlsplit(endpoint)
    path = url.path[1:]
    users = []
    for reader in readers:
        digest = hashlib.sha256(reader.password.get_secret_value().encode()).digest()
        users.append(
            {
                "user": reader.user,
                "pass": "sha256:" + base64.b64encode(digest).decode(),
                "ips": ["127.0.0.1"],
                "permissions": [{"action": "read", "path": path}],
            }
        )
    return {
        "logLevel": "error",
        "rtspAddress": url.netloc,
        "rtspTransports": ["tcp"],
        "rtmp": False,
        "srt": False,
        "moq": False,
        "hls": False,
        "webrtc": False,
        "api": False,
        "metrics": False,
        "pprof": False,
        "playback": False,
        "authInternalUsers": users,
        "paths": {
            path: {"sourceOnDemand": True, "sourceOnDemandCloseAfter": "5s", "rtspTransport": "tcp"}
        },
    }


def run_relay(binary: Path, host: HostManifest, endpoint: str, upstream: str) -> int:
    config = relay_settings(host, endpoint)
    if not upstream.startswith(("rtsp://", "rtsps://")):
        raise ValueError("RTSP source required")
    # Use the host network policy, without accepting local relays as upstreams.
    _require_live_source(
        upstream, SourcePolicy({}, {}, host.networks, rtsp_address_policy=host.rtsp_address_policy)
    )
    env = {
        k: v
        for k, v in os.environ.items()
        if k.upper() in {"SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP"}
    }
    path = urlsplit(endpoint).path[1:]
    env[f"MTX_PATHS_{path.upper()}_SOURCE"] = upstream
    with tempfile.TemporaryDirectory(prefix="smartsite-relay-") as directory:
        config_path = Path(directory) / "mediamtx.yml"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        # Do not forward native errors containing source URLs to the console.
        with subprocess.Popen(
            [str(binary.resolve(strict=True)), str(config_path)],
            cwd=directory,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ) as proc:
            try:
                return proc.wait()
            finally:
                if proc.poll() is None:
                    proc.terminate()


def serve_profile(binary: Path, profile_path: Path, endpoint: str, upstream: str) -> int:
    """Exclude a parallel direct connection, including aliases of this physical device."""
    profile = load_operator_profile(profile_path)
    host = HostManifest.model_validate_json(_read_document(profile.host_manifest, 65_536))
    capture = json.loads(_read_document(profile.capture_manifest, 16_384))
    lease = ConfigurationProcessLease(
        Path(capture["lockDirectory"]),
        resolve_physical_resource_id(upstream, UUID(capture["resourceId"])),
    )
    lease.acquire()
    try:
        return run_relay(binary, host, endpoint, upstream)
    finally:
        lease.release()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--mediamtx", type=Path, required=True)
    args = parser.parse_args()
    try:
        return serve_profile(
            args.mediamtx,
            args.profile,
            args.endpoint,
            os.environ.pop("SMARTSITE_AI_RELAY_UPSTREAM"),
        )
    except RuntimeError:
        parser.exit(
            1, "Cannot acquire the physical camera. Check existing readers and lock directory.\n"
        )
    except (KeyError, OSError, ValueError, TypeError):
        parser.exit(1, "Check relay binary, approved readers and upstream settings.\n")


if __name__ == "__main__":
    raise SystemExit(main())
