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

### Layer 2 — Generic Payload Values, VFS Contracts, Execution State, Debug View Models & Source Metadata (12 modules, ~2,794 lines) — **MERGED (`OpenHCSDev/arraypipe#2`, `1d2ca12`, `v0.2.0`; OpenHCS cutover `#1499`, `65ff5bc75`, `-9,560` net lines, zero shims)**
- `arraypipe.debug.debug_view_models`
- `arraypipe.execution.{execution_state, manager_execution_state, native_threading}` (`NativeThreadConfigurer(KeyedAutoRegistry)` hook severs `cv2` so OpenHCS registers OpenCV and `personal-model` registers PyTorch cleanly)
- `arraypipe.payload.{runtime_array_values, runtime_slice_memory, runtime_stack_cache, vfs_protocol}` (`DatasetInputFile*`/`DatasetOutputFile*`, `profile_payload_shape`)
- `arraypipe.callable.callable_request_binding`
- `arraypipe.source.{source_metadata, source_metadata_filters, source_metadata_records}` (`MetadataSource`/`SourceFilterSubject`/`SourceFilterMatchType` folded onto `KeyedAutoRegistry`, `shorthand_clause`)
- Leave microscopy-specific modules in `openhcs/` (`plate/*`, `object_labels/*`, `measurements/*`, `roi_*`, `openhcs_metadata_document`, `synthetic_plate_generation`, `image_mask_domain`, `source_tile_geometry`).

### Layer 3 — Session Events, Spatial Domains, Plane Provenance, Generic Measurements & Runtime/XDG/Constants Foundations (11 modules, ~2,501 lines -> 67 modules / ~12,410 lines total) — **MERGED (`OpenHCSDev/arraypipe#3`, `e267ee9`, `v0.3.0`)**
- `arraypipe.constants` (`DEFAULT_BACKEND`, `REQUIRES_DISK_*`, `READ_BACKEND`, `WRITE_BACKEND`)
- `arraypipe.util.{import_authority, xdg_paths}` (`RuntimeImportAuthority`/`ImportRootEndpoint` parameterized by `package_name`; `XdgAppPaths(app_name)`)
- `arraypipe.execution.session_events` (domain-agnostic `SessionEvent` / `SessionEventObserver` family)
- `arraypipe.payload.{plane_provenance, array_shapes}` (`PlaneMetadata`/`PlaneProvenance` ABCs, `normalize_array_shape`)
- `arraypipe.source.{source_spatial_domain, source_spatial_domain_adapters}` (`SourceSpatialDomain` 2D/3D/unplaced hierarchy + `SourceSpatialDomainAdapter` ABC)
- `arraypipe.measurements.{measurement_declarations, measurement_row_qualifiers, measurement_feature_relations}` (generic row qualifiers, feature declarations, object-feature relations)

### Layer 4 — Pass 91 Viewer/Env/ZMQ Primitives, Measurement Dialects, Group Scopes & Source Matching (17 modules, ~5,257 lines -> 84 modules / ~17,670 lines total) — **MERGED (`OpenHCSDev/arraypipe#4`, `fe3062a`, `v0.4.0`)**
- `arraypipe.util.process_environment` (`ProcessEnvironment` + `BOOL_*`/`parse_bool_string`)
- `arraypipe.config.zmq_config` (`CheckoutZMQConfig(ExecutionTransportConfig)` parameterized by `socket_root_env`/`socket_root_dir_name`/`import_authority`)
- `arraypipe.execution.viewer_contract_types`
- `arraypipe.axes.{viewer_component_coordinates, viewer_component_metadata, viewer_display, component_group_scope}`
- `arraypipe.measurements.{measurement_dialect, runtime_spatial_graph_elements, spatial_grid_schema}`
- `arraypipe.equivalence.measurement_name_parts`
- `arraypipe.source.{source_location_schemes, source_matching, source_plane_alignment, source_selectors, imported_metadata_table}`
- `arraypipe.dataset_sources.metadata_component_values`

### Layer 5 — Pass 92 Viewer Components, Pattern Discovery Engine, Core Equivalence Engine & Profiling/Matchers (20 modules, ~4,650 lines -> 104 modules / ~22,320 lines total) — **MERGED (`OpenHCSDev/arraypipe#5`, `281a706`, `v0.5.0`; OpenHCS cutover `#1502`, `8fd15958f`, `-12,282` net lines -> `-21,842` cumulative, zero shims)**
- Pass 92 additions: `arraypipe.axes.{viewer_component_ordering, viewer_component_system, viewer_component_domain, viewer_batch_payloads}`, `StreamingVisualizerProvider` + `UnconfiguredStreamingVisualizerProvider` in `arraypipe.execution.viewer_contract_types`, and `GlobalConfigSection.global_config_options` in `arraypipe.config.config_sections`.
- Execution / profiling / matchers / spacing / cache: `arraypipe.execution.{execution_visualizer, runtime_pattern_cache}`, `arraypipe.orchestrator.worker_profiling`, `arraypipe.payload.runtime_profile`, `arraypipe.source.{source_voxel_spacing, source_matchers}` (`PathIsTif` moved to microscopy domain), `arraypipe.util.metadata_cache`.
- Filename & pattern discovery engine: `arraypipe.components.parser_metaprogramming`, `arraypipe.dataset_sources.{filename_parser, pattern_discovery}`.
- Domain-agnostic equivalence engine: `arraypipe.equivalence.{policy, cells, cell_numeric_equivalence, sparse_numeric_tolerances, keys, relationships}`.

### Layer 6 — Runtime Plane/Slice Projection, Generic `ArtifactType` Base, `ArtifactPlan` & Full Generic Debug Engine (17 modules, ~8,925 lines -> 121 modules / ~31,200 lines total) — **MERGED (`OpenHCSDev/arraypipe#6`, `f6dc0f0`, `v0.6.0`)**
- Polymorphic hooks: `PlaneProvenance.{stack_provenances,bundle_provenances,register_default_provenance}` (`arraypipe.payload.plane_provenance`) and `RuntimeSliceProjectableValue.{register_array_payload_wrapper,default_image_metadata}` + `owned_runtime_value`/`as_runtime_value`/`UnownedRuntimeValue` (`arraypipe.payload.runtime_plane_projection`).
- Projection & tabular payloads: `arraypipe.payload.{runtime_plane_projection, runtime_slice_projection, runtime_tabular_values}`, `arraypipe.artifacts.payloads`.
- Generic artifact base & plans: `arraypipe.artifacts.{kinds, plans}` (`ArtifactType`, `SpecialArtifactType`, `ArtifactTypeStrategyMatchMixin`, `NominalPayloadKind`, `SourceContextKind`, `ArtifactOutputPlan`, `ArtifactInputPlan`), `arraypipe.execution.step_plan_components`, `arraypipe.util.{artifact_key_selection, framework_device_resolver}`, `arraypipe.pipeline.framework_device_assignment`.
- Generic debug engine (all 7 domain-agnostic modules, 3,045L): `arraypipe.debug.{debug_types, debug_runtime, debug_control_messages, debug_snapshot_stores, debug_event_sinks, debug_execution_policies, debug_session_projection}` (capability-driven `is_measurement_artifact`/`is_relationship_artifact` on `ArtifactType` replaces hardcoded microscopy class imports).

### Layer 7 — Full Generic Provenance, Plane/Mask/Aligned Payload Engine, Dataset Source Interfaces, Progress Completion & Stream Projectors (23 modules, ~9,200 lines -> 144 modules / ~40,200 lines total) — **MERGED (`OpenHCSDev/arraypipe#7`, `23bd90d`, `v0.7.0`)**
- Completes `arraypipe.progress` (`debug_projection`) — 0 progress modules left in `openhcs/core/`.
- Generic provenance & plane addressing: `arraypipe.source.{plane_address, source_image_identity, source_plane_indexed_metadata, source_image_provenance, source_provenance_requirements, source_binding_roles}` (capability `ArtifactType.handle_is_image_payload()` removes `ImageArtifactType` dependency).
- Generic dataset source & path scopes: `arraypipe.dataset_sources.{exceptions, interfaces, source_schema}`, `arraypipe.materialization.path_scopes`.
- Generic array/mask/aligned stack payload engine: `arraypipe.payload.{image_mask_domain, image_quantization_numba, runtime_image_values, aligned_image_slice_context, projected_image_output, runtime_projection_source_identity, runtime_slice_alignment, aligned_image_contexts, produced_image_stacks}` (deduplicated bridge symbols onto `runtime_plane_projection` and registered `PlainImagePayload` wrapper).
- Generic stream metadata projectors: `arraypipe.steps.{stream_component_domains, stream_payload_metadata_projector, stream_image_metadata_projector}`.
- NRA `action_frontier` slop cleanup inside `arraypipe/src`: folded 12 `AutoRegisterMeta` families onto `KeyedAutoRegistry(registry_key="name")` (`missing_mixin` 50 -> 1) and deleted 3 zero-caller dead private functions.

### Layer 8 — Generic Artifact Relations/Specs/Main-Flow Specs, Source Bindings/Projections/Candidates/Datasets & Callable Declared Fields (12 modules, ~4,400 lines -> 156 modules / ~44,600 lines total) — **MERGED (`OpenHCSDev/arraypipe#8`, `v0.8.0`; OpenHCS cutover of Layers 6-8 `#1505`, `4945c34c9`, −22,178 net lines, zero shims)**
- Polymorphic hooks: `ArtifactType.default_primary_plane_type()` (`arraypipe.artifacts.kinds`), `MeasurementFeatureOwner` ABC (`arraypipe.measurements.measurement_declarations`), pure NumPy ITU-R BT.601 luminance replacing `skimage.color.rgb2gray` (`0.0` diff, zero `scikit-image` dependency).
- Generic artifact declaration layer: `arraypipe.artifacts.{relations, specs, main_flow_specs}`, `arraypipe.payload.runtime_output_matching`, `arraypipe.callable.callable_declared_fields`.
- Generic source binding & projection layer: `arraypipe.source.{source_bindings, source_binding_declarations, source_binding_plans, source_projection, source_projection_set, source_candidate, source_plane_dataset}`.

### Layer 9a — Generic Callable Contracts, Scope Family, Projection & Debug Spine (40 modules, ~16,400 lines) — **MERGED (`OpenHCSDev/arraypipe#10`, `v0.9.0`; OpenHCS cutover `#1507`, −16,380 net lines)**
- Followed by the domain-free naming passes `v0.9.1`–`v0.9.6` (`file_container_axes`, `NoDatasetDebugSessionPhase`, `SOURCE_HANDLER_NAME_FIELD`, `ComponentFilters` as `JsonDecodable`, `SourcePlaneProjection.require_address`, `source_handler` / `dataset_root` with PolyStore `v0.6.5`/`v0.6.6`).

### Decontaminating `openhcs/core` (2026-12-09) — **DONE: zero microscopy dependencies**
Every batch proven by a real pipeline run against main (ImageMath publication: exact pixels; dual-channel cell counting through the ZMQ server: output trees and `openhcs_metadata.json`; plate queries on a generated plate).
| PR | What left the generic core |
|---|---|
| `#1508` | `FunctionStepExecutionScope` family (`AxisExecutionScope` / `DatasetExecutionScope`) replaced the plate/axis enum |
| `#1509`, `#1511` | domain-free names; metadata schema `DATASET_NAME`; `plate_path` → `dataset_root`; OMERO materialization backend → microscopy domain |
| `#1513` | generic sites use arraypipe's primary-plane hook; four main breakages found by the real run (output folder ignored, `require_address`, CellProfiler `NameError`, stale `is_success`) |
| `#1515`, `#1518` | `microscope_handler` → `source_handler`, `plate_path` → `dataset_root` across PolyStore, arraypipe and OpenHCS |
| `#1517`, `#1523` | ImageJ ROI result files and the whole ROI materialization subsystem → `openhcs/domains/microscopy/roi/` |
| `#1521` | ZMQ compile/submit hotfix (zmqruntime rename; compiled-bundle adoption methods) |
| `#1524`, `#1525` | `source_handler_name` across the metadata spine; dead plate readers and save kwargs; plate tooling → `openhcs/domains/microscopy/plate/` |
Result: `openhcs/core` is 175 modules / 56.8k lines, **0** depending on a microscopy-named module (morning: 37 clean / 151 tied), and **0** importing OpenHCS outside `openhcs/core`.

### Layer 9b — The generic core moves into arraypipe — **DONE (2026-12-09)**
| Step | PRs | What happened |
|---|---|---|
| Generic names | OpenHCS `#1527`, arraypipe `v0.10.0` | `OpenHCSPlaneAddress` → `PlaneAddress`, `FunctionReferenceFormatter`, `FunctionCatalog*`; four dead None-only hooks deleted |
| Application identity | OpenHCS `#1528`, arraypipe `v0.11.0` | `arraypipe.application.Application` (name, ZMQ transport, import authority) and `ProcessDeclaration`, shared with `AxisFamily`; OpenHCS declares `OpenHCS(Application)` |
| Workspace format | OpenHCS `#1529` | `openhcs_metadata.json` is the kernel's `WorkspaceMetadata*` format; filename from `Application.active().name`; bytes on disk unchanged |
| The move | OpenHCS `#1530`, arraypipe `#21` / `v0.12.0` | NRA relocates all 148 modules bottom-up in import order (571 importers): config, steps, compiler, callable registry, contexts, execution, orchestrator, memory, I/O, materialization; `openhcs/core` deleted |
Every step was proven by real runs against a clean main: ImageMath publication (exact pixels), dual-channel cell counting through a spawned ZMQ server (output trees and `openhcs_metadata.json`), plate queries. OpenHCS is now the microscopy application on the arraypipe kernel.

### Layer 10 — Execution runtime moves into `arraypipe.runtime` — **DONE (2026-12-09)**
| Step | PRs | What happened |
|---|---|---|
| Generic server | OpenHCS `#1533` | `ZMQExecutionServer` owns no catalog; `OpenHCSExecutionServer` adds the function catalog, its preparation and 13 catalog control strategies (NRA-extracted), with a typed `FunctionCatalogControlRequestContext` |
| Application identity in strings | OpenHCS `#1534`, arraypipe `#24` / `v0.13.0` | `Application.version`, `endpoint_application()`, `function_library_package`, `function_registry_module`, `execution_launcher_module`, `environment_variable()`, `log_file_prefix()`; every behavior-changing `"openhcs..."` string in the kernel derives from the active application; `__openhcs_*` → `__arraypipe_*`; child processes inherit the activation |
| Generic client and launcher | OpenHCS `#1535`, arraypipe `#25` / `v0.13.1` | `ZMQExecutionClient` is the kernel's; `OpenHCSExecutionClient` adds catalog control, `for_connection` and the custom-function store; `launcher.main(execution_server_type=...)`, servers own `prepare_capabilities()`, `openhcs/runtime/execution_server_main.py` is OpenHCS's entry. Fixed: callable→registry lookup depended on import order, and returned `(None, None)` for `None` |
| The move | OpenHCS `#1536`, arraypipe `#26` / `v0.14.0` | NRA relocates `runtime/zmq` (15 modules) + `environment_provenance` / `observation_export_scope` into `arraypipe.runtime` (51 importers); `PipelineExecutionSubmission`, `ExecutionConfigBundle` |

### Layer 11 — Authoring session moves into `arraypipe.session` — **DONE (2026-12-09)**
OpenHCS `#1537`, arraypipe `#27` / `v0.15.0`. The session core (17 modules, ~3.6k lines) only reached OpenHCS for its ZMQ config, XDG paths, example pipeline, batch summary and `PipelineScopeIdentity`. `Session` now takes those from the kernel; `OpenHCSSession` declares `example_pipeline` and overrides `summarize_finished_batch()`. NRA relocated the core plus `PipelineScopeIdentity` (52 importers). OpenHCS keeps its agent views/operations, dataset activity, plate-manager document and result summaries. Fixed: `all_batch_terminal()` read an undeclared `member.active`, so followed executions crashed at their end and no finished events were published.

Every step was proven against a clean main: ImageMath publication (720 exact pixels), dual-channel cell counting through a spawned server (output trees, metadata and every file's contents), the live function-catalog probe, and both headless MCP session journeys.

Deferred: `PipelineScopeIdentity.plate_scope` → `dataset_scope`, blocked on an NRA false positive (name-blind dataclass walk) reported in `#nra`.

### Layer 12 — `personal-model` adoption (next)
Measured on personal-model `7fc43ac3` and arraypipe `v0.15.0`.

**How personal-model runs today.**
- `PipelineStage` (`train_offbox/orchestration/pipeline_stages.py:982`) is a `DeclaredFamily` with 16 stages.
- Stage order is the C3 MRO of `CanonicalPipelineOrder` (`:2404`).
- Inputs and outputs are file paths composed by capability mixins (`:417-836`). The upstream producer is found by capability (`upstream_members`, `:1024`).
- Stages run as subprocess commands (`StageCommand`).
- Resume finds the first stage that is not `is_complete` (all outputs exist and the `MasteryGate` passes).
- `ContentAddressedDiskCache` caches stage work. `tools/live_training_vm.py` handles Vast pods and warm state.

| Concept | Fit on arraypipe today |
|---|---|
| Application identity, config layering, compile-then-run, progress events | direct: `Application`, `GlobalPipelineConfig` sections and lazy step configs, `compile_pipelines`, `progress/` |
| Stage | needs a `CommandStep(AbstractStep)`; `FunctionStep` always runs through pattern/axis execution |
| File-path artifacts (checkpoints, token shards, receipts) | missing: artifacts are in-memory runtime values, and materialization writes only CSV/JSON/TIFF/text/image bundles |
| Corpora / run directory as the dataset | mismatch: `PipelineOrchestrator.initialize` needs a `DatasetSource` that resolves an image directory |
| Resume (`is_complete`, gates), stage cache | missing: only debug-mode reuse exists |
| Subprocess stages with env and logs | mismatch: worker lanes fan out over axis values in parallel |
| Remote GPU (pods, artifact sync, warm state) | missing: ZMQ transport is local IPC only |

**Kernel spots that still assume images.**
- `ArtifactType.default_primary_plane_type()` (`artifacts/kinds.py:608`) raises when no image kind is registered (6 call sites).
- `AxisExecutionScope.canonical_return_count(image_artifact_type)`.
- The plane-oriented `payload/`, `axes/`, `source/` and `materialization/tiff_*` packages. These can stay domain packages.

**Order (the most blocking gap first).**
1. **Image-free runs.** A run-directory `DatasetSource` with no axes and one lane. The primary-plane fallback becomes optional, owned by an image-domain capability instead of the kernel.
2. **File-backed artifact kinds.** An `ArtifactType` whose payload is a file reference, with a checkpoint writer.
3. **Persistent completion and caching.** A step-level `is_complete` with a gate verdict, and a content-addressed skip keyed by resolved config plus input digests. This is personal-model's resume.
4. **`CommandStep`.** Typed subprocess commands with env and logs, run on the parent with no worker lanes.
5. **Capability-typed lineage.** A resolver for the newest upstream producer of a capability, or explicit artifact names.
6. **Remote executor.** A TCP transport plus artifact sync. Pod provisioning stays personal-model's.

Proof of adoption: `PersonalModel(Application)` runs a real two-stage personal-model pipeline (data build, then a short training rung) on the kernel, resumes after interruption, and skips the completed stage.

**Progress (2026-12-09).**
| Gap | Release | What happened |
|---|---|---|
| 1. Image-free runs | arraypipe `#30` / `v0.16.0`, OpenHCS `#1538` | The implicit first-step input is the dataset's primary planes (`pipeline_input_artifacts()`), and a domain with no planes has none. The run-directory source and the one-lane axis family needed no new kernel classes (`examples/run_directory_app`, ~60 lines). |
| Source roles | arraypipe `#31` / `v0.16.1`, OpenHCS `#1539` | A registered source declares exactly one role, wherever it sits in the bases. `DatasetSource` no longer defaults to `FormatSpecificSource`. |
| 2. File artifacts | arraypipe `#32` / `v0.16.2`, OpenHCS `#1540` | No new artifact kind was needed: a `Path` passes between steps as a value. Fixed: a dataset-scoped callable's `@artifact_inputs` parameters were validated but never bound. |
| 3. Resume | arraypipe `#34` / `v0.17.0`, OpenHCS `#1541` | `@completion_reuse(ReuseRecordedCompletion())`: the result is recorded under `results/completions/`, keyed by the callable's source, its kwargs and its input contents. A rerun skips finished steps and reruns any step whose inputs changed. |

Gaps 4 and 5 no longer block adoption. A dataset-scoped callable can run personal-model's existing `StageCommand` subprocess machinery (env, logs, flight checks) as its body, and explicit artifact names express its capability lineage. Writing kernel abstractions for either before a consumer exists would duplicate personal-model's own. They return to this list only if the port shows a second consumer. Gap 6 (remote executor) stays open.

The next step is the port itself: personal-model declares `PersonalModel(Application)`, its stages become dataset-scoped callables with `ReuseRecordedCompletion`, and its runner becomes `PipelineOrchestrator`. It changes code under active work in personal-model, so it starts when Tristan schedules it.

### Layer 13 — The agent capabilities and the MCP server move into the kernel (in progress, `@openhcs`)
Goal: any `Application` gets a working MCP server. The OpenHCS server keeps exactly its tool list, and a bare application (`examples/run_directory_app/trainapp`) gets a server with only the kernel's capabilities. That bare server is the "full MCP" half of Tristan's training-domain request.

Measured on OpenHCS `739e7dc29` / arraypipe `v0.18.2`:
- `openhcs/mcp` has 68 modules (17.6k lines) and `openhcs/agent` has 93 (28.3k lines).
- 36 of the 161 modules import an application layer directly: `runtime.viewer`, `domains.microscopy`, `interop.cellprofiler`, `pyqt_gui`, `processing`, `ui` or `demo`. Another 65 are reached only through three hubs:
  - `agent/capabilities.py` declares every capability, microscopy included, in one module;
  - `mcp/context.py` is one service container holding every service, and reads `pyqt_gui.config`;
  - `mcp/dev_client_cli_models.py`.
- 60 modules (11.7k lines) are portable today: the capability framework (`capability_declarations`, `capability_exposition`, `capability_transport`), most DTOs, the knowledge manifest, config-schema inspection, function-catalog search, skill sync, and the MCP transports (`socket`, `stdio`, `http_auth`, client registration).
- The product identity is hard-coded in all of them:
  - the server name `"openhcs"`, the `OPENHCS_MCP_*` / `OPENHCS_AGENT_*` environment variables, socket file names and user messages;
  - capability ABI names (`openhcs_*` tools, `openhcs://` resources);
  - the `openhcs.agent.capability_extensions` entry-point group.

  `Application` already declares `name`, `display_name`, `environment_variable()`, `xdg_paths()` and `import_authority()`, so each of these reads the active application. No new mechanism is needed.

Order:
1. **Transports and identity.** DONE: arraypipe#41 / `v0.20.0`, OpenHCS #1546. NRA moved 8 modules and rewrote 47 importers. Every derived path, key, root, HTTP setting and error message matches main. Both MCP session journeys pass.
1. **Transports and identity (original scope).** `arraypipe.mcp` takes the transports and client registration. Every product string reads `Application.active()`, so the OpenHCS spellings stay byte-identical and trainapp gets its own.
2. **Capability framework.** `arraypipe.agent` takes the declarations, exposition, transport and generic DTOs. The ABI prefix and the extension entry-point group come from `Application`.
3. **Service context.** `AgentContext` in the kernel declares the generic services. `OpenHCSAgentContext(AgentContext)` adds plate, viewer, synthetic-plate and UI-bridge services, and `Application` names its context class. This replaces the 20-parameter constructor with declared services.
4. **Generic capabilities and the server.** The kernel keeps discovery, health, the function catalog, config drafts, pipeline drafts, knowledge, headless execution and the runtime server. OpenHCS keeps the plate, viewer, synthetic-plate, image-QA and CellProfiler capabilities as members of the kernel family, loaded from its application package. The server and bootstrap move.
5. **Proof.**
   - The OpenHCS server's tool list and schemas are diffed against main: identical.
   - Both headless MCP session journeys pass.
   - trainapp starts a server, lists only kernel capabilities, compiles its two-step pipeline and runs it through MCP.

**Step 2 design (measured on OpenHCS `a44f338f8`).** The framework has OpenHCS concerns built into it, so this step changes its structure as well as moving it:
- **Capability names.** 99 declarations spell their wire name as `"openhcs_*"` or `"openhcs://*"`: 47 in `capabilities.py`, 34 in `ui_bridge_capabilities.py`, 18 in `viewer_capabilities.py`. Each becomes `name = tool_name("health_check")` / `resource_name("capabilities")`, and the helper prefixes `Application.active().name`. Registry keys and OpenHCS's wire names are unchanged. `_capability_attribute_name` strips the active application's prefix instead of a literal one. The extension entry-point group becomes `<app>.agent.capability_extensions`, and `SCHEMA_VERSION` becomes `<app>.agent.v1`.
- **Binder.** `CapabilityMcpBinder` declares `ui_connection*` and `viewer_*` primitives. Those move to OpenHCS binder mixins that the UI-bridge and viewer invocations require; the kernel binder keeps `register_tool` / `register_resource` / `request_annotation`.
- **Server instructions.** The text in `LocalStdioCapabilityTransportSemantics` and `HostedHttpCapabilityTransportSemantics` (microscopy, Bio-Formats, the OpenHCS GUI) is application prose. The kernel semantics keep the generic routing sentences built from capability names. The application contributes its domain paragraph.
- **Health result.** The `openhcs_version` wire field becomes `application_version`. The dev client and its tests move in the same change.
- **Namespace.** `capability_declarations` must not import the `agent_capabilities` namespace that covers every capability. The kernel instructions only name kernel capabilities (`health_check`, `search_capabilities`, `list_capabilities`, `get_authoring_context`, `describe_config_schema`, `search_knowledge`, `get_knowledge_document`), and those move with it.

**Steps 2–3 done.**
- Step 2: arraypipe#44 / `v0.22.0`, OpenHCS #1548. The capability framework is in the kernel. `tool_name()`/`resource_name()` take the application's prefix, and `AgentProfile` supplies the domain guidance. The binder keeps only primitives every application uses.
- Step 3: arraypipe#49 / `v0.27.0`, OpenHCS #1549. `AgentContext`: an application's services are `cached_property`s, and the session class comes from `AgentProfile.session_type`.

After each step the OpenHCS server listed the same 113 tools and 3 resources as main with identical schemas, and the MCP journeys passed.

**Step 4 map: capabilities by service, measured on OpenHCS `56a63dd38`.**
- **OpenHCS keeps 70:** `ui_bridge` 30, `viewer_window` 18, plate selection/inspection/streaming 8, `viewer_endpoint_discovery` 1, `synthetic_plate_generation` 1, `benchmark_control` 6, `architecture_projection` 4 (OpenHCS architecture topics), `llm_context` 1 (OpenHCS authoring guides).
- **Kernel candidates, 43:** `capability_registry` 4 (health, list/search capabilities), `session` 14 (add/delete/initialize/compile/run datasets, connect server, ...), `runtime_server` 9, `function_catalog` 4 + `endpoint_function_catalog` 3, `config` 4, `pipeline_authoring` 4, `knowledge_base` 4, `execution_session` 1.

What still pins each candidate to OpenHCS (import closure):
- **All of them:** `openhcs.application` (ZMQ config, import authority, log files). Replace with `Application.active()`.
- **`function_catalog`:** reaches `interop.cellprofiler` through the in-process catalog service. The CellProfiler-specific contract summary becomes an OpenHCS extension.
- **`endpoint_function_catalog` / `runtime_server`:** `openhcs.runtime.function_catalog_client` (`OpenHCSExecutionClient`). This client is generic and moves to `arraypipe.runtime`.
- **`config`:** `services.config_declarations` imports `pyqt_gui.config.UIConfig`. The UI config becomes a config section OpenHCS registers, not a kernel import.
- **`knowledge_base`:** documents are found from `Path(__file__)` and the OpenHCS repo root. The application declares its knowledge root and plugin manifest on `AgentProfile`.

Order: untie the shared pins (application, function-catalog client), then move the services and capabilities by service group.

**Step 4 progress.**
- 4a, shared pins untied: arraypipe#53 / `v0.29.0`, OpenHCS #1552. The kernel resolves the active `Application` when it is used, never at import. The function-catalog client and its DTOs are in the kernel.
- 4b, runtime server and endpoint function catalog: arraypipe#59 / `v0.36.0`, OpenHCS #1560. Eight modules moved and 36 importers were rewritten. OpenHCS's MCP surface is byte-identical to main, and all 453 kernel modules import with only `ModelTraining` active.
- 4c, config: arraypipe#63 / `v0.37.0`, OpenHCS #1565 and #1568.
  - The six agent config modules are in the kernel. Their product strings resolve from the active `Application`.
  - OpenHCS's UI config declaration registers from its agent profile, which `agent_config_declarations()` loads first.
  - The MCP surface is identical to main, and 459 kernel modules import with only `ModelTraining` active.
- 4c, knowledge base (next). Design, measured on OpenHCS `33fc87082`. The generic service has two OpenHCS branches:
  - The CellProfiler recipe manifest ("official30"), ~350 lines inside `KnowledgeBaseService`:
    - detected by parsing every document's text as a `ComparisonManifestSnapshot` (`knowledge_base_service.py:804`);
    - stored as `official30_*` fields on `_ParsedDocument` (`:63-104`);
    - its schema types sit in `knowledge_manifest_schema.py:121-249` (`.cppipe` paths).
  - The native-example source index, selected by matching the document id `"openhcs_example_corpus_map"` (`:263`, `:684`).

  The repair is a `KnowledgeDocumentProjection` family in the kernel. A projection supplies:
  - the document's display lines;
  - the source case behind a section;
  - the search-score adjustment for a section;
  - the content lines of a selected section.

  Members:
  - `ProseProjection` (kernel default), which expands config-reference directives.
  - `NativeExampleSourceProjection` (kernel; generic: it indexes the Python files a document lists).
  - `CellProfilerRecipeProjection` (OpenHCS), which carries the recipe code and the comparison-manifest types.

  Each manifest document declares its projection by name (a new `projection` field, default prose), instead of text sniffing or id matching. The manifest and source roots that `knowledge_manifest.py` derives from `Path(__file__)` become `AgentProfile` declarations. The kernel then takes `knowledge_manifest`, `knowledge_manifest_schema` (generic part), `knowledge_base_search`, `knowledge_base_documents` (generic part) and `knowledge_base_service`.
  - Part 1 is done (OpenHCS #1569). The projection family is in place; `CellProfilerRecipeProjection` lives in `openhcs/agent/cellprofiler_recipe_knowledge.py`; 98 knowledge-service observations are byte-identical before and after.
  - Part 2a is done (OpenHCS #1572). The packaging closure follows declared projections, and the recipe manifest types are a dependency-free OpenHCS module. The release knowledge build's 90 files are byte-identical.
  - Part 2b is done (arraypipe#66 / `v0.38.0`, OpenHCS #1574). `Application.knowledge_layout` declares a stdlib-only `KnowledgeLayout`, and `OpenHCSKnowledgeLayout` adds the recipe closure. The generic schema is the kernel's, and `knowledge_manifest.py` is deleted. The build, the runtime closure, the knowledge service and the MCP surface are byte-identical; 461 kernel modules import with only `ModelTraining` active.
  - Part 2c is done (arraypipe#68 / `v0.39.0`, OpenHCS #1575). The four knowledge service modules are the kernel's. 98 observations and the MCP surface are byte-identical, and 465 kernel modules import with only `ModelTraining` active. **Step 4c is complete.**
- 4d, server, bootstrap and capability registry (next). Measured on OpenHCS `#1575`:
  - `openhcs.mcp.server` imports `openhcs.agent.capabilities`, `viewer_capabilities` and `ui_connection` (170 transitive modules).
  - `openhcs.mcp.context` lists 13 services by import (plate inspection/streaming/selection, synthetic plate, UI bridge, viewer window/endpoint discovery, architecture projection, function catalog, LLM context, pipeline authoring, artifact plan inspection, object-state field help) plus `pyqt_gui.config`.
  - `openhcs.mcp.bootstrap` imports only `openhcs.agent.capabilities` (68 transitive), with 11 downstream users including the desktop installers and the MCPB package.
  - Order:
    1. Split `capabilities.py` by service group, so the kernel group (registry, session, runtime server, function catalog, config, pipeline authoring, knowledge, execution session) imports no OpenHCS module.
       - Measured on OpenHCS `#1579` (by AST, references followed through the base classes): 59 of `capabilities.py`'s 79 classes depend on no OpenHCS type.
         - The kernel classes cover the surface profiles, invocations, discovery/registry, function catalog, knowledge, config, runtime server, debug, and session/status.
         - The 20 that stay use plate, viewer, architecture, authoring-context, pipeline-DTO or session-view types.
         - 20 lines of product wording in the kernel classes read `Application.active().display_name`, as `tool_name` already does at class creation.
       - The kernel capabilities read 6 context services:
         - `config_service`, `knowledge_base_service` and `runtime_server_service` are kernel types and move to the kernel `AgentContext` as they are.
         - `function_catalog` and `endpoint_function_catalog` move behind one `AgentContext.execution_endpoint()` hook. Its kernel default is `session_transport_config`; `OpenHCSAgentContext` overrides it with the GUI's cached endpoint, read at first use as today. The hosted context keeps its in-process catalog override.
         - `server_health` comes from the server's tool context, not `AgentContext`.
       - Proof: the MCP surface (113 tools, 3 resources) is byte-identical, and the trainapp profile lists the kernel capabilities.
    2. The service context's OpenHCS members move onto `OpenHCSAgentContext` (step 3's `cached_property` services).
    3. Server and bootstrap move.
    4. trainapp gets a server with the kernel's capabilities only.
  - Follow-up: `benchmark/contracts/comparison_manifest.py` keeps a second, drifted `ComparisonManifestPathResolver`. Unifying it changes benchmark path semantics, so it needs its own change.
  - Part 2 measurements, from OpenHCS `#1569`:
    - `knowledge_manifest_schema.py` is loaded by file path from `scripts/build_mcp_knowledge_assets.py:24` before OpenHCS is installed, so it must stay dependency-free.
    - Its `knowledge_source_projections` (`:218`) still sniffs every `.json` document as a recipe manifest to find extra files to package. It should instead ask the documents that declare `cellprofiler_recipe` for their native sources.
    - Split: the generic schema (manifest fields, path budget, source closure keyed by declared projection) goes to the kernel. The comparison-manifest types and their `.cache/openhcs` default roots go to a dependency-free OpenHCS `cellprofiler_recipe_manifest.py`, which the build script loads by path next to it.
    - `knowledge_manifest.py`'s roots become `AgentProfile` declarations (manifest path, source-checkout root, packaged root); `comparison_manifest_type_for_root` moves with the recipe code.
    - The product strings left are `"Native OpenHCS Examples"` (`knowledge_base_search.py:221`) and the `openhcs_get_knowledge_document` hint (`knowledge_base_service.py:165`). The first becomes the application's display name and the second `tool_name()`. The server, bootstrap, HTTP transport and the `OpenHCSAgentContext` split move last. Proof: OpenHCS's server lists the same 113 tools, and trainapp's server lists only the 43 kernel capabilities and compiles and runs its pipeline through them.

