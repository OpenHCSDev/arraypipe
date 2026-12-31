How-To: Smoke-Test Installed MCP and Qt Studio Wheels
=====================================================

ArrayPipe ships two wheel-origin acceptance drivers so every downstream application verifies its packaged MCP server and PySide6 Studio GUI without duplicating harness scripts.

Verify Headless MCP Protocol and Knowledge Surfaces
---------------------------------------------------

Run ``python -m arraypipe.mcp.installed_smoke`` from an isolated working directory outside your source checkout, or wire it into ``[tool.release-ops.harness]`` in ``pyproject.toml``:

.. code-block:: python

   from pathlib import Path
   from arraypipe.mcp.installed_smoke import (
       activate_smoke_application,
       build_parser,
   )
   from arraypipe.mcp.kernel_smoke_app import ArrayPipeKernelSmokeApp

   parser = build_parser()
   parsed = parser.parse_args(["--forbid-import-root", str(Path("/tmp/source-checkout"))])
   app_cls = activate_smoke_application("arraypipe.mcp.kernel_smoke_app:ArrayPipeKernelSmokeApp")
   assert app_cls is ArrayPipeKernelSmokeApp
   assert parsed.forbid_import_root == Path("/tmp/source-checkout")

Downstream applications pass ``--app <package_or_module:AppClass>`` (for example ``--app openhcs`` or ``--app dqdock.arraypipe_app:DQDockApplication``). The verifier spawns fresh stdio MCP subprocesses on both ``desktop`` and ``full`` capability surfaces, checks ``McpServerHealthResult`` import authority and version parity, verifies every listed tool declares an output schema, validates ``headless_execution`` capability discovery, and reads every declared knowledge document.

Verify Painted Qt Studio Readiness and Live UI Bridge Control
-------------------------------------------------------------

For desktop applications subclassing :class:`~arraypipe.qt.app.ArrayPipeQtApp`, run ``python -m arraypipe.qt.installed_smoke`` under Xvfb or a native display:

.. code-block:: python

   from arraypipe.qt.installed_smoke import INSTALLED_GUI_SMOKE_TIMING, resolve_qt_app_class

   qt_cls = resolve_qt_app_class("arraypipe.qt.app:ArrayPipeQtApp")
   assert qt_cls.__name__ == "ArrayPipeQtApp"
   assert INSTALLED_GUI_SMOKE_TIMING.operation_timeout_seconds == 600.0

The Studio probe allocates isolated ZMQ execution and UI bridge port pairs, waits for ``MainWindowStartupReadiness`` to observe an actual post-initialization paint event, verifies the ZMQ function catalog and execution server log, drives ``ui-smoke`` and ``ShowDatasetCode`` through ``McpDevClient``, retains SHA-256-verified PNG screenshots of the live windows, and asserts clean descriptor removal on exit.
