"""Permitted synthetic source adapter for subprocess ownership tests; no camera/model."""

import base64
import hashlib
import io
import json
import os
import sys
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from uuid import UUID

from PIL import Image

from smartsite_ai.ingestion.configuration_process_lease import ConfigurationProcessLease
from smartsite_ai.source_control_models import resolve_physical_resource_id


def main():
    profile = json.loads(Path(sys.argv[1]).read_text())
    capture = json.loads(Path(profile["captureManifest"]).read_text())
    generation = json.loads(os.environ["SMARTSITE_AI_SOURCE_RUNTIME_GENERATION"])
    source = os.environ.get("SMARTSITE_AI_SOURCE_RUNTIME_SOURCE", "0")
    resource_id = resolve_physical_resource_id(source, UUID(capture["resourceId"]))
    lease = ConfigurationProcessLease(Path(capture["lockDirectory"]), resource_id)
    lease.acquire()
    jpeg = io.BytesIO()
    Image.new("RGB", (2, 2), (40, 80, 120)).save(jpeg, format="JPEG")
    image = jpeg.getvalue()
    stop = Path(profile["stateDirectory"]) / "STOP"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            if (
                self.headers.get("Authorization")
                != "Bearer " + os.environ["SMARTSITE_AI_PREVIEW_SERVICE_TOKEN"]
            ):
                self.send_error(401)
                return
            frame = {
                "cameraExternalId": profile["cameraExternalId"],
                "sessionId": generation["streamSessionId"],
                "sequenceNumber": "1",
                "capturedAt": datetime.now(UTC).isoformat(),
                "width": 2,
                "height": 2,
                "imageDataUrl": "data:image/jpeg;base64," + base64.b64encode(image).decode(),
                "imageSha256": hashlib.sha256(image).hexdigest(),
            }
            payload = {
                "schemaVersion": 1,
                "purpose": "REGION_CONFIGURATION",
                "sourceKind": "LIVE",
                "frame": frame,
            }
            raw = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("X-SmartSite-Worker-Generation", generation["workerGenerationId"])
            self.end_headers()
            self.wfile.write(raw)

    try:
        with HTTPServer(("127.0.0.1", profile["previewPort"]), Handler) as server:
            server.timeout = 0.05
            while not stop.exists():
                server.handle_request()
    finally:
        lease.release()


if __name__ == "__main__":
    main()
