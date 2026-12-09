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

### Layer 8 — Generic Artifact Relations/Specs/Main-Flow Specs, Source Bindings/Projections/Candidates/Datasets & Callable Declared Fields (12 modules, ~4,400 lines -> 156 modules / ~44,600 lines total) — **MERGING NOW (`OpenHCSDev/arraypipe#8`, `v0.8.0`)**
- Polymorphic hooks: `ArtifactType.default_primary_plane_type()` (`arraypipe.artifacts.kinds`), `MeasurementFeatureOwner` ABC (`arraypipe.measurements.measurement_declarations`), pure NumPy ITU-R BT.601 luminance replacing `skimage.color.rgb2gray` (`0.0` diff, zero `scikit-image` dependency).
- Generic artifact declaration layer: `arraypipe.artifacts.{relations, specs, main_flow_specs}`, `arraypipe.payload.runtime_output_matching`, `arraypipe.callable.callable_declared_fields`.
- Generic source binding & projection layer: `arraypipe.source.{source_bindings, source_binding_declarations, source_binding_plans, source_projection, source_projection_set, source_candidate, source_plane_dataset}`.

### Layer 9 — Post-Pass-93 Generic Config, Steps, Pipeline Compiler, Callable Registry, Orchestrator & `personal-model` Adoption
- Pass 93 (`28f19c396`) hit `REMAINING_CORE_OUTSIDE_IMPORTS=0` and `CORE_NAPARI_FIJI_REFS=0` across `openhcs/core/`! After cutting OpenHCS over to `arraypipe v0.8.0` (evicting ~50 modules / -22,000+ net lines -> -44,000+ cumulative), extract generic `PipelineConfig`/`GlobalPipelineConfig`, `streaming_config_*`, `AbstractStep`, generic `core/callable/` registry, `core/orchestrator/`, and wire a real `personal-model` specialization on top of `arraypipe`.

### Layer 5 — Dataflow Compiler, Steps, Pipeline, Context, Orchestrator & Debug (~60 modules)
- Once `runtime.viewer` and `runtime.zmq.zmq_config` leaks sit behind generic viewer-sink and transport-config ABCs:
- Lift `core/config/` (generic `PipelineConfig`, `GlobalPipelineConfig`, `VFSConfig`, `StepWellFilterConfig` -> `StepPartitionFilterConfig`), `core/steps/` (`AbstractStep`, `FunctionStep`), `core/pipeline/` (compiler passes, `PipelinePathPlanner`, `MemoryTypePlanner`, `StepPlan`), `core/context/`, `core/execution/`, `core/orchestrator/`, and `core/debug/`.

### Layer 6 — Headless Authoring Session & `personal-model` Adoption
- Lift domain-agnostic headless session/authoring primitives from `openhcs/authoring/session/` into `arraypipe.session`.
- Wire `personal-model` to inherit `arraypipe.axes.AxisFamily`, `arraypipe.registry.KeyedAutoRegistry`, `arraypipe.constants.OrchestratorState`, `arraypipe.progress.*`, and `arraypipe.pipeline.*` for its multi-stage training/distillation/eval engine.
