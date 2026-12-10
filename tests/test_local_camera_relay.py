import pytest
from pydantic import SecretStr

from smartsite_ai.source_control_models import SourceDraft, SourcePolicy, SourceRejected

PIN = "rtsp://127.0.0.1:18554/camera"


def test_only_declared_local_relay_can_be_selected():
    policy = SourcePolicy({}, {}, (), local_relay_endpoints=(PIN,))
    assert policy.resolve(SourceDraft(kind="RTSP", endpoint=SecretStr(PIN))) == PIN
    for unapproved in (
        PIN + "2",
        PIN + "?x",
        PIN.replace("18554", "18555"),
        PIN.replace("127.0.0.1", "localhost"),
        PIN + "/../camera",
    ):
        with pytest.raises(SourceRejected):
            policy.resolve(SourceDraft(kind="RTSP", endpoint=SecretStr(unapproved)))
    with pytest.raises(SourceRejected):
        SourcePolicy({}, {}, ()).resolve(SourceDraft(kind="RTSP", endpoint=SecretStr(PIN)))


@pytest.mark.parametrize(
    "endpoint",
    [
        "rtsp://127.0.0.1/camera",
        "rtsp://127.0.0.1:18554/camera?query",
        "rtsp://192.168.1.43:554/camera",
        "rtsp://127.0.0.1:18554/../camera",
        "http://127.0.0.1:18554/camera",
    ],
)
def test_malformed_or_remote_local_relay_pin_is_unusable(endpoint):
    with pytest.raises(SourceRejected):
        SourcePolicy({}, {}, (), (endpoint,)).resolve(
            SourceDraft(kind="RTSP", endpoint=SecretStr(endpoint))
        )


def test_relay_pin_does_not_allow_credentials_or_change_lan_sources():
    from smartsite_ai.tools.run_source_control import HostManifest

    host = HostManifest(
        host_id="local",
        label="Camera host",
        scopes=[("*", "*")],
        networks=("192.0.2.1/32",),
        local_relay_endpoints=(PIN,),
    )
    policy = host.source_policy()
    with pytest.raises(SourceRejected):
        policy.resolve(
            SourceDraft(
                kind="RTSP",
                endpoint=SecretStr(PIN),
                username=SecretStr("user"),
                password=SecretStr("pass"),
            )
        )
    lan = "rtsp://192.0.2.1:554/stream1"
    assert policy.resolve(SourceDraft(kind="RTSP", endpoint=SecretStr(lan))) == lan
