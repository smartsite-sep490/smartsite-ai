"""The common RTSP boundary accepts reachable approved sources without camera-specific code."""

from urllib.parse import unquote, urlsplit

import pytest
from pydantic import SecretStr

from smartsite_ai.source_control_models import SourceDraft, SourcePolicy, SourceRejected


@pytest.mark.parametrize(
    "endpoint",
    [
        "rtsp://192.0.2.10:554/stream1",
        "rtsp://192.0.2.11:8554/Streaming/Channels/101?transportmode=unicast",
        "rtsp://192.0.2.12:554/cam/realmonitor?channel=2&subtype=1",
        "rtsps://[2001:db8::2]:322/channel/2",
    ],
)
def test_distinct_rtsp_paths_and_hosts_share_the_same_connection_boundary(endpoint):
    policy = SourcePolicy(webcams={}, videos={}, networks=("192.0.2.0/24", "2001:db8::/32"))
    username, password = "camera@site", "synthetic:p@ss/#?%"
    draft = SourceDraft(
        kind="RTSP",
        endpoint=SecretStr(endpoint),
        username=SecretStr(username),
        password=SecretStr(password),
    )
    resolved = urlsplit(policy.resolve(draft))
    original = urlsplit(endpoint)
    assert resolved.scheme == original.scheme
    assert resolved.hostname == original.hostname and resolved.port == original.port
    assert resolved.path == original.path and resolved.query == original.query
    assert unquote(resolved.username) == username and unquote(resolved.password) == password
    assert password not in repr(draft)


def test_new_rtsp_camera_does_not_bypass_host_network_policy():
    policy = SourcePolicy(webcams={}, videos={}, networks=("192.0.2.0/24",))
    with pytest.raises(SourceRejected, match="^SOURCE_NOT_ALLOWED$"):
        policy.resolve(
            SourceDraft(kind="RTSP", endpoint=SecretStr("rtsp://198.51.100.1:554/stream1"))
        )
