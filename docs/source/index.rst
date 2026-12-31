ArrayPipe Documentation
=======================

ArrayPipe compiles, executes, inspects, and edits multi-step pipelines over N-dimensional arrays and run directories with declared axes. Domain applications such as OpenHCS, Personal Model, and DQDock declare an :class:`~arraypipe.application.Application` subclass while sharing one compiler, ZMQ execution transport, PySide6 Studio shell, and MCP agent surface.

.. toctree::
   :maxdepth: 2
   :caption: Diataxis Quadrants

   tutorials/declare_an_application
   how_to/smoke_test_studio_and_mcp
   explanation/four_layer_architecture
   reference/kernel_and_agent_contracts
