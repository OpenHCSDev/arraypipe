Explanation: Four-Layer Kernel and Process Inheritance
======================================================

ArrayPipe separates domain-blind compilation and execution from UI toolkits, array storage backends, and model-training math across four enforced package layers tested in ``tests/test_layer_boundaries.py``.

Layer Responsibilities
----------------------

1. **L1 Kernel** (``application``, ``axes``, ``callable``, ``components``, ``config``, ``context``, ``dataset_sources``, ``execution``, ``pipeline``, ``registry``, ``steps``, ``util``): owns process-level declarations, axis algebra, compilation, and execution contracts without importing Qt, MCP, or heavy array runtimes.
2. **L2 Shell** (``agent``, ``authoring``, ``desktop``, ``mcp``, ``qt``, ``runtime``, ``session``): exposes the kernel over ZMQ execution servers, ``formbridge`` UI bridges, ``FastMCP`` stdio and resident socket servers, and PySide6 ``ArrayPipeQtApp`` Studio windows.
3. **L3 Array** (``array_artifacts``, ``array_callable``, ``array_pipeline``, ``array_steps``, ``backends``, ``io``, ``materialization``, ``measurements``, ``memory``, ``microscopy``, ``orchestrator``, ``payload``, ``source``, ``storage``, ``tables``): implements N-dimensional plane, ROI, and PolyStore array pipelines.
4. **L4 Model Training** (``model_training``): provides pure zero-``Any`` calibrated learning, forgetting-curve scheduling, and run-directory stages independent of L3 microscopy modules.

Subprocess Application Inheritance
----------------------------------

A kernel module never hardcodes the name of a downstream application. Instead, :class:`~arraypipe.application.Application` subclasses :class:`~arraypipe.util.process_declaration.ProcessDeclaration`. Calling ``MyApp.activate()`` records ``module:ClassName`` in ``ARRAYPIPE_APPLICATION``, and ``src/arraypipe/__init__.py`` calls ``Application.inherit()`` before any submodule loads. Every spawned ZMQ worker, viewer, and ``python -m arraypipe.mcp`` server inherits the exact active application automatically.
