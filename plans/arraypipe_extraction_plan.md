# ArrayPipe Extraction Plan

**Target:** Decompose `OpenHCSDev/openhcs`'s domain-agnostic array-pipeline compiler, axis system, callable contracts, artifact/materialization model, execution/orchestration engine, and headless authoring session into `OpenHCSDev/arraypipe`.

OpenHCS becomes a microscopy specialization on top of `arraypipe`; `personal-model` shares the exact same generic engine underneath for multi-stage data/training/distillation/eval pipelines (alongside the 9 existing generic libraries: `arraybridge`, `formbridge`, `metaclass-registry`, `ObjectState`, `PolyStore`, `pycodify`, `pyqt-reactive`, `python-introspect`, `zmqruntime`).

## Design Principles

1. **Domain modeling, not file shuffling.** Every upward leak where generic pipeline code imports microscopy, viewer, or format modules names a missing generic parent class or mixin. Fix the hierarchy at its owner; never add string dispatch (`IMPL-1`), flags, forwarder services (paper1 Thm 4.6), or `TIME-3` re-export shims.
2. **Multiple parents where capabilities cross.** Domain axes, pipeline steps, callable contracts, artifact types, and execution policies compose orthogonally via multiple inheritance and `KeyedAutoRegistry` / `AutoRegisterMeta` (paper1 Prop 4.2, Cor 4.12).
3. **Strict acyclic boundary.** `arraypipe` NEVER imports `openhcs`, `personal_model`, `microscopes`, `cellprofiler`, `tifffile`, `roifile`, `napari`, `fiji`, `omero`, `cv2`, or `pyqt_gui`. Every extraction batch is checked by NRA's cycle checker (`relocate_module_operation` / `extract_symbol_closure_operation`) across BOTH trees simultaneously.
4. **Zero `TIME-3` shims.** When OpenHCS cuts over to a lifted `arraypipe` layer, NRA deletes the old `openhcs` modules and rewrites every importer across `openhcs/`, `tests/`, and live `benchmark/` atomically in one commit.

---

## Domain Parameterization Contract (OpenHCS vs. `personal-model`)

| Generic `arraypipe` Hook | OpenHCS Specialization (`openhcs.domains.microscopy`) | `personal-model` Specialization (multi-stage training/eval) |
|---|---|---|
| `AxisFamily` + nested `Axis` / `PartitionAxis` (`arraypipe.axes.axis_declarations`) | `Microscopy(AxisFamily)` (`Site`, `Channel`, `ZIndex`, `Timepoint`, `Well(PartitionAxis)`, `payload_spatial_rank=2`) | `PersonalModel(AxisFamily)` (`Stage`, `Band`, `Shard(PartitionAxis)`, `Checkpoint`, `Seed`, `payload_spatial_rank=1`) |
| `DeclaredAxes` (`arraypipe.axes.declared_axes`) | Axis declaration wire payload shared with Napari/Fiji viewers | Axis declaration wire payload shared with evaluation/telemetry viewers |
| `GlobalConfigSection` (`arraypipe.config.config_sections`) | `AnalysisConsolidationConfig`, `PlateMetadataConfig`, microscopy I/O configs | Training/eval/serving/corpus global config sections |
| `PostExecuteHook` (`arraypipe.util.post_execute`) | `AnalysisConsolidation` post-execution hook | Eval report / gallery media / manifest rollup post-execution hooks |
| `OrchestratorState` (`arraypipe.execution.orchestrator_states`) | Dataset/plate orchestrator lifecycle states (`created`..`completed`/`*_failed`) | Stage/run orchestrator lifecycle states (`Stage(DeclaredFamily)` / `ArtifactStage`) |
| `ProgressStream` / `ProgressEvent` / `RuntimeTree` (`arraypipe.progress.*`) | Live execution tree over `subject_id`, `axis_id`, `partition_values` | Live multi-stage training/eval/distillation tree over runs, stages, shards |
| `KeyedAutoRegistry` / `NominalTypeKeyedRegistry` (`arraypipe.registry`) | Microscope handlers, storage backends, payload/ROI handlers | `CorpusFamily`, `StagePart(Command)`, `TrainingDiagnosticCheck`, `DistillStepBase` |
| `FunctionContractAttribute` / `ProcessingPreparation` (`arraypipe.callable.*`) | Array-signature contracts (`stack`/`slice` axes, GPU memory types) | Stage/step callable contracts (tensor/array/dataset transforms, device memory types) |
| `Artifact` / `Materialization` / `Step` / `Pipeline` (Layers 3–5) | Image/ROI/measurement artifacts + `FunctionStep` + `Pipeline` | `GalleryMediaArtifact` / `DatasetManifest` / checkpoint artifacts + `Stage*Step` + stage DAG |

---

## Upward Leaks to Sever in `openhcs/` (Tracked in Lockstep with `@openhcs`)

NRA census over all 24 subpackages of `openhcs/core/` confirmed **zero** imports from `microscopes/`, `interop/`, `pyqt_gui/`, `agent/`, or `mcp/`. Pass 89 (`OpenHCSDev/openhcs#1497`, `75c6e28d2`) already cut `openhcs/core/` external edges `111 -> 50` (`-55%`), severed ALL 4 `domains.microscopy` leaks (`4 -> 0`), and moved `registry`, `declared_axes`, `input_source`, `numba_runtime`, and `orchestrator_states` into `openhcs/core/`. Remaining upward leaks to clear in Pass 90+:

1. **~~4 imports into `openhcs.domains.microscopy`~~** — **DONE in Pass 89 (`75c6e28d2`)!**
2. **Remaining `openhcs.runtime` imports (~30 edges)**:
   - ~~`runtime.viewer.declared_axes.DeclaredAxes`~~ — **DONE in Pass 89 + extracted to `arraypipe.axes.declared_axes` in Layer 1!**
   - `NapariDisplaySettings`, `FijiDisplaySettings`, `ViewerControlResponse`, `ManagedViewerLifecycleMixin`, `OPENHCS_ZMQ_CONFIG` -> move behind generic viewer-sink / transport-config ABCs in `arraypipe`
3. **3 imports into `openhcs.processing.backends.lib_registry`**:
   - `core/callable/function_reference.py:26-27`, `function_step_transport.py:25` (`RegistryService`, `FunctionMetadata`) -> lift generic callable registry core into `arraypipe.lib_registry` / `arraypipe.callable` (Layer 3), leaving microscopy algorithm libraries in `openhcs/processing/backends/`
4. **Domain-named helpers inside generic modules**:
   - `core/payload/runtime_array_values.py:143-149` (`handle_cellprofiler_profile_payload_fields`) -> move hook to CellProfiler/OpenHCS subclass before lifting `runtime_array_values`
   - `core/payload/vfs_protocol.py` (`PlateInputFileDeclaration`/`PlateOutputFileDeclaration`) -> parameterize over `DatasetPathDeclaration`
   - `core/execution/native_threading.py:44-46` (`cv2.setNumThreads`) -> expose extensible thread-cap callback registry so OpenHCS registers `cv2` without `arraypipe` importing OpenCV

---

## Bottom-Up Extraction Layers (NRA Cross-Repo `relocate_module_operation` Batches)

Every layer is strictly acyclic against all layers below it and verified with `nra` across both repos.

### Layer 1 — Zero-Leak Core Kernel (44 modules, ~7,128 lines) — **MERGED (`OpenHCSDev/arraypipe#1`, `47dad80`)**
Dependencies: `{numpy, arraybridge, formbridge, metaclass-registry, polystore, python-introspect, zmqruntime}` ONLY.

- `arraypipe.registry` (`openhcs.core.registry`)
- `arraypipe.util.{jsonable, numpy_jsonable, stated_types, path_pattern_matching, lazy_gpu_imports, numba_runtime, post_execute}`
- `arraypipe.axes.{alias_property, axis_declarations, axis_boundaries, component_filters, component_set, declared_axes}`
- `arraypipe.config.{config_sections, input_source, partition_filter}`
- `arraypipe.execution.orchestrator_states` (`OrchestratorState` + all 8 lifecycle states)
- `arraypipe.orchestrator.cancellation`
- `arraypipe.artifacts.{streaming, sidecars}`
- `arraypipe.materialization.constants`
- `arraypipe.callable.{function_contract_metadata, processing_preparation, variable_component_stack_requirement}`
- `arraypipe.components.component_values`
- `arraypipe.dataset_sources.{discovery, dataset_roots}`
- `arraypipe.equivalence.arrays`
- `arraypipe.payload.{field_spec, payload_axes, runtime_identifier}`
- `arraypipe.pipeline.{annotation_checks, import_statement_extractor}`
- `arraypipe.progress.{types, projection, execution_runtime_projection, registry, runtime_tree_nodes, runtime_tree_statuses, runtime_tree}`
- `arraypipe.source.{common_runtime_value, source_path_identity, workspace_path_lookup}`

### Layer 2 — Generic Payload Values, VFS Contracts, Execution State, Debug View Models & Source Metadata (12 modules, ~2,794 lines) — **MERGING NOW (`OpenHCSDev/arraypipe#2`)**
- `arraypipe.debug.debug_view_models`
- `arraypipe.execution.{execution_state, manager_execution_state, native_threading}` (`NativeThreadConfigurer(KeyedAutoRegistry)` hook severs `cv2` so OpenHCS registers OpenCV and `personal-model` registers PyTorch cleanly)
- `arraypipe.payload.{runtime_array_values, runtime_slice_memory, runtime_stack_cache, vfs_protocol}` (`DatasetInputFile*`/`DatasetOutputFile*`, `profile_payload_shape`)
- `arraypipe.callable.callable_request_binding`
- `arraypipe.source.{source_metadata, source_metadata_filters, source_metadata_records}` (`MetadataSource`/`SourceFilterSubject`/`SourceFilterMatchType` folded onto `KeyedAutoRegistry`, `shorthand_clause`)
- Leave microscopy-specific modules in `openhcs/` (`plate/*`, `object_labels/*`, `measurements/*`, `roi_*`, `openhcs_metadata_document`, `synthetic_plate_generation`, `image_mask_domain`, `source_tile_geometry`).

### Layer 3 — Generic Callable Registry, Function Contracts & References (~20 modules)
- Lift generic `FunctionMetadata`, `RegistryService`, `FunctionReference`, `FunctionPattern`, and callable resolution/validation from `openhcs/core/callable/` + `openhcs/processing/backends/lib_registry/` into `arraypipe.callable.*` and `arraypipe.lib_registry.*`.
- Microscopy libraries (`skimage`, `cupy`, `pyclesperanto`, `cellprofiler`, `ashlar`, `basicpy`) register into `arraypipe`'s registry from `openhcs/processing/backends/`.

### Layer 4 — Generic Artifacts, Artifact Store, Materialization & Serialization (~30 modules)
- Once `@openhcs` severs the 3 `AnalysisConsolidationConfig` leaks (`payloads.py`, `contracts.py`, `persistence.py`):
- Lift generic `core/artifacts/`, `core/artifact_store/`, `core/materialization/`, and generic `serialization/` primitives into `arraypipe`.
- OpenHCS registers microscopy artifact payload families (images, ROIs, consolidated CSV/Excel measurements) via `arraypipe` ABCs.

### Layer 5 — Dataflow Compiler, Steps, Pipeline, Context, Orchestrator & Debug (~60 modules)
- Once `runtime.viewer` and `runtime.zmq.zmq_config` leaks sit behind generic viewer-sink and transport-config ABCs:
- Lift `core/config/` (generic `PipelineConfig`, `GlobalPipelineConfig`, `VFSConfig`, `StepWellFilterConfig` -> `StepPartitionFilterConfig`), `core/steps/` (`AbstractStep`, `FunctionStep`), `core/pipeline/` (compiler passes, `PipelinePathPlanner`, `MemoryTypePlanner`, `StepPlan`), `core/context/`, `core/execution/`, `core/orchestrator/`, and `core/debug/`.

### Layer 6 — Headless Authoring Session & `personal-model` Adoption
- Lift domain-agnostic headless session/authoring primitives from `openhcs/authoring/session/` into `arraypipe.session`.
- Wire `personal-model` to inherit `arraypipe.axes.AxisFamily`, `arraypipe.registry.KeyedAutoRegistry`, `arraypipe.constants.OrchestratorState`, `arraypipe.progress.*`, and `arraypipe.pipeline.*` for its multi-stage training/distillation/eval engine.
