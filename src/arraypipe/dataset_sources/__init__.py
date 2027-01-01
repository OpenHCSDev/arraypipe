"""Dataset source roles, disk/remote workspace sources, and in-place directory sources."""

from __future__ import annotations

from python_introspect.public_api import lazy_exports

__all__ = list(
    lazy_exports(
        globals(),
        {
            ".in_place_directory": (
                "InPlaceDirectoryMetadata",
                "InPlaceDirectorySource",
            ),
            ".source": (
                "BroadStoreSource",
                "DatasetSource",
                "DeclaredFileSource",
                "DiskOnlyDatasetSource",
                "FormatSpecificSource",
                "NoLocalMetadataSourceRole",
                "PreparedWorkspaceSource",
                "RemoteServiceSource",
                "SourceSelectionRole",
            ),
        },
    )
)
