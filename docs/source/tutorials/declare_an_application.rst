Tutorial: Declare and Activate an ArrayPipe Application
=======================================================

In this tutorial you will declare a domain application on top of ArrayPipe, bind its runtime import authority and ZMQ execution transport, activate it in the current process, and construct a typed pipeline configuration.

Step 1: Declare the Import Authority and ZMQ Transport
------------------------------------------------------

Every child worker, execution server, and MCP subprocess verifies that it imported the same package root as the parent process through :class:`~arraypipe.util.import_authority.RuntimeImportAuthority` on :class:`~arraypipe.config.zmq_config.CheckoutZMQConfig`:

.. code-block:: python

   from dataclasses import dataclass
   from typing import ClassVar
   from zmqruntime.config import NonBlankString
   from arraypipe.application import Application, SourceCheckout
   from arraypipe.mcp.kernel_smoke_app import ArrayPipeSmokeAxisFamily
   from arraypipe.config.zmq_config import CheckoutZMQConfig
   from arraypipe.util.import_authority import RuntimeImportAuthority

   class DemoImportAuthority(RuntimeImportAuthority):
       package_name: ClassVar[str] = "arraypipe"

   @dataclass(frozen=True, slots=True)
   class DemoZMQConfig(CheckoutZMQConfig):
       ipc_socket_prefix: NonBlankString = "demo-zmq"
       app_name: NonBlankString = "demo_app"
       socket_root_env: ClassVar[str] = "DEMO_APP_SOCKET_ROOT"
       socket_root_dir_name: ClassVar[str] = ".demo_app"
       import_authority: ClassVar[type[RuntimeImportAuthority]] = DemoImportAuthority

   class DemoApp(Application):
       name = "demo_app"
       display_name = "Demo App"
       version = "0.1.0"
       distribution = SourceCheckout()
       zmq_config = DemoZMQConfig()
       mcp_module_name = "arraypipe.mcp"
       function_library_package = "arraypipe.mcp"
       native_function_package = "arraypipe.mcp"
       # execution_launcher_module defaults to "arraypipe.runtime.zmq.function_catalog_server"

   DemoApp.activate()
   ArrayPipeSmokeAxisFamily.activate()
   assert Application.active() is DemoApp
   assert DemoApp.qualified_name("health_check") == "demo_app_health_check"

Step 2: Inspect Pipeline and Studio Configuration Roots
-------------------------------------------------------

Once an application is active, :class:`~arraypipe.config.pipeline_config.GlobalPipelineConfig`, :class:`~arraypipe.config.pipeline_config.PipelineConfig`, and :class:`~arraypipe.qt.config.BaseUIConfig` bind automatically to the active application's XDG paths and ZMQ transport:

.. code-block:: python

   from arraypipe.config.pipeline_config import GlobalPipelineConfig, PipelineConfig

   global_cfg = GlobalPipelineConfig()
   pipeline_cfg = PipelineConfig()
   assert global_cfg.num_workers >= 1
   assert pipeline_cfg is not None
