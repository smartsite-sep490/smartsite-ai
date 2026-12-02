"""Permitted synthetic browser worker child for lifecycle and preview tests; no camera/model/DB."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import signal
import threading
import time
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from uuid import UUID

from PIL import Image

from smartsite_ai.integrations.worker_generation import load_worker_generation
from smartsite_ai.runtime.browser_reader_assignment import load_browser_reader_assignment
from smartsite_ai.runtime.manifest import BrowserCameraSource, load_manifest_bytes


class _PreviewServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name == "posix"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--generation-credential-file", type=Path, required=True)
    parser.add_argument("--browser-reader-assignment-file", type=Path, required=True)
    parser.add_argument("--expected-camera-id", type=UUID, required=True)
    parser.add_argument("--expected-outbox", type=Path, required=True)
    parser.add_argument("--preview-port", type=int, required=True)
    args = parser.parse_args(argv)

    forbidden = {
        "DATABASE_URL",
        "TEST_DATABASE_URL",
        "PGPASSWORD",
        "PGUSER",
        "SMARTSITE_AI_SOURCE_CONTROL_TOKEN",
        "SMARTSITE_AI_SOURCE_REGISTRY_KEY",
        "SMARTSITE_AI_SOURCE_RUNTIME_GENERATION",
        "SMARTSITE_AI_SOURCE_RUNTIME_SOURCE",
        "SMARTSITE_AI_SOURCE_RUNTIME_EXPECTED_CONFIGURATION",
    }
    leaked = forbidden.intersection(k.upper() for k in os.environ)
    if leaked:
        raise RuntimeError(f"Forbidden environment variables leaked: {sorted(leaked)}")
    preview_token = os.environ.get("SMARTSITE_AI_PREVIEW_SERVICE_TOKEN")
    if not preview_token or os.environ.get("SMARTSITE_AI_HOST") != "127.0.0.1":
        raise RuntimeError("Missing preview runtime bindings")

    manifest = load_manifest_bytes(args.manifest.read_bytes())
    if len(manifest.cameras) != 1:
        raise RuntimeError("Derived browser manifest must contain exactly one camera")
    entry = manifest.cameras[0]
    if (
        entry.camera_id != args.expected_camera_id
        or not isinstance(entry.source, BrowserCameraSource)
        or not entry.live
        or not entry.assigned_configuration
        or entry.tracked_v17 is None
        or os.path.normcase(os.path.normpath(entry.outbox))
        != os.path.normcase(os.path.normpath(str(args.expected_outbox)))
        or entry.generation_credential_file is None
        or os.path.normcase(os.path.normpath(entry.generation_credential_file))
        != os.path.normcase(os.path.normpath(str(args.generation_credential_file)))
    ):
        raise RuntimeError("Derived browser manifest failed validation")

    credential = load_worker_generation(
        args.generation_credential_file, args.expected_camera_id, now=datetime.now(UTC)
    )
    reader = load_browser_reader_assignment(args.browser_reader_assignment_file)
    if (
        reader.camera_id != args.expected_camera_id
        or reader.site_id != entry.tracked_v17.site_id
        or str(reader.lease_id) != credential.stream_session_id
    ):
        raise RuntimeError("Browser reader assignment mismatch")

    jpeg = io.BytesIO()
    Image.new("RGB", (2, 2), (20, 60, 100)).save(jpeg, format="JPEG")
    image = jpeg.getvalue()
    wrong_gen_marker = args.expected_outbox.parent / "wrong-generation.flag"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args: object) -> None:
            pass

        def do_GET(self) -> None:
            if self.headers.get("Authorization") != "Bearer " + preview_token:
                self.send_error(401)
                return
            parsed = urlsplit(self.path)
            qs = parse_qs(parsed.query)
            if qs.get("cameraExternalId") != [entry.camera_external_id]:
                self.send_error(404)
                return
            frame = {
                "type": "media-frame",
                "mediaVersion": 1,
                "cameraExternalId": entry.camera_external_id,
                "sessionId": credential.stream_session_id,
                "sequenceNumber": "1",
                "capturedAt": datetime.now(UTC).isoformat(),
                "width": 2,
                "height": 2,
                "imageDataUrl": "data:image/jpeg;base64," + base64.b64encode(image).decode(),
                "imageSha256": hashlib.sha256(image).hexdigest(),
            }
            emitted_gen = (
                "00000000-0000-4000-8000-000000000999"
                if wrong_gen_marker.exists()
                else credential.worker_generation_id
            )
            if parsed.path == "/v1/realtime/configuration-image":
                payload = {
                    "schemaVersion": 1,
                    "purpose": "REGION_CONFIGURATION",
                    "sourceKind": "LIVE",
                    "frame": frame,
                }
                raw = json.dumps(payload).encode("utf-8")
                content_type = "application/json"
            elif parsed.path == "/v1/realtime/preview/latest":
                payload = {"sourceKind": "LIVE", "frame": frame}
                raw = json.dumps(payload).encode("utf-8")
                content_type = "application/json"
            elif parsed.path == "/v1/realtime/video-stream":
                raw = (json.dumps(frame, separators=(",", ":")) + "\n").encode("ascii")
                content_type = "application/x-ndjson"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("X-SmartSite-Worker-Generation", emitted_gen)
            self.end_headers()
            self.wfile.write(raw)

    stop = False

    def handle_signal(_signum: int, _frame: object) -> None:
        nonlocal stop
        stop = True

    for name in ("SIGTERM", "SIGINT", "SIGBREAK"):
        num = getattr(signal, name, None)
        if num is not None:
            signal.signal(num, handle_signal)

    server = _PreviewServer(("127.0.0.1", args.preview_port), Handler)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()
    try:
        ready_path = args.expected_outbox.parent / "synthetic-ready.json"
        ready_path.write_text(
            json.dumps(
                {
                    "siteId": str(entry.tracked_v17.site_id),
                    "cameraId": str(entry.camera_id),
                    "cameraExternalId": entry.camera_external_id,
                    "generationId": credential.worker_generation_id,
                    "previewPort": args.preview_port,
                    "modelSpec": manifest.model_spec,
                    "assignedConfiguration": entry.assigned_configuration,
                    "backendUrlPresent": "SMARTSITE_AI_BACKEND_INGESTION_URL" in os.environ,
                    "backendTokenPresent": "SMARTSITE_AI_BACKEND_SERVICE_TOKEN" in os.environ,
                },
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )
        while not stop:
            time.sleep(0.05)
        return 0
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    raise SystemExit(main())
