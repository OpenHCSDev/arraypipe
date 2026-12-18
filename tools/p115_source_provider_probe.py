"""Exercise the restored declared-folder source with an actual TIFF record."""

import time
from pathlib import Path

# Use the prepared application checkout's kernel and active microscopy domain.
import openhcs
import arraypipe
import numpy as np
import tifffile
from polystore.base import ensure_storage_registry, storage_registry
from polystore.filemanager import FileManager
from arraypipe.dataset_sources.source import DatasetSource, DeclaredFileSource, PreparedWorkspaceSource
from arraypipe.dataset_sources.source_bindings import NamedSourceBinding
from arraypipe.dataset_sources.source_bindings_config import SourceBindingsConfig
from arraypipe.source.workspace_format import WorkspaceDatasetSource

print('CANDIDATE_KERNEL', arraypipe.__file__, 'APPLICATION', openhcs.__file__, flush=True)
source_type = DeclaredFileSource.require_registered_source()
print('COLD_SOURCE', source_type, flush=True)
ensure_storage_registry()
manager = FileManager(storage_registry)
workspace_source = WorkspaceDatasetSource.create(filemanager=manager)
print('WORKSPACE_SOURCE', type(workspace_source.metadata_handler), workspace_source.source_selection_role(), flush=True)
if workspace_source.source_selection_role() is not PreparedWorkspaceSource:
    raise RuntimeError('The metadata provider changed workspace source selection')
root = Path('/home/ts/.cache/agent-scratch/pi-openhcs-api') / f'declared-source-{time.time_ns()}'
root.mkdir(parents=True)
image = np.arange(64, dtype=np.uint16).reshape(8, 8)
tifffile.imwrite(root / 'plane.tif', image)
source = source_type.create(
    filemanager=manager,
    source_bindings_config=SourceBindingsConfig(bindings=(NamedSourceBinding(alias='DNA'),)),
)
print('DECLARED_SOURCE', source.source_selection_role(), flush=True)
result = source.initialize_workspace(root, manager)
print('INITIALIZED', result, source.metadata_handler.at(result).source_workspace_metadata_document(), flush=True)
if not np.array_equal(tifffile.imread(root / 'plane.tif'), image):
    raise RuntimeError('Workspace materialization changed the source image')
pending = [DatasetSource]
seen = set()
while pending:
    cls = pending.pop()
    if cls in seen:
        continue
    seen.add(cls)
    pending.extend(cls.__subclasses__())
    if 'source_name' in vars(cls):
        print('REGISTERED_ROLE', cls.__qualname__, cls.source_selection_role().__qualname__, flush=True)
print('ROLE_DOMAIN_COUNT', len(seen), flush=True)
