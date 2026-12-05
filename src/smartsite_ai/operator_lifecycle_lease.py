"""Serialize a control process and explicit offline maintenance of its state."""

from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from smartsite_ai.ingestion.configuration_process_lease import ConfigurationProcessLease


def operator_lifecycle_lease(state_directory: Path) -> ConfigurationProcessLease:
    canonical = str(state_directory.resolve(strict=True))
    resource = uuid5(NAMESPACE_URL, "smartsite-control-state:" + canonical.casefold())
    return ConfigurationProcessLease(state_directory, resource)
