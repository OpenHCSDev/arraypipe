"""Standalone ArrayPipe kernel application declaration for wheel smoke and Sphinx docs."""

from __future__ import annotations

from importlib.metadata import distribution

from arraypipe.application import Application, InstalledDistribution
from arraypipe.axes.axis_declarations import Axis, AxisFamily, LabelValued, PartitionAxis


class ArrayPipeSmokeAxisFamily(AxisFamily):
    """Minimal axis family activated during standalone ArrayPipe kernel smoke checks."""

    payload_spatial_rank = 0

    class SmokeLane(PartitionAxis, Axis, LabelValued):
        name = "lane"


class ArrayPipeKernelSmokeApp(Application):
    """Default kernel application activated when smoke-testing ArrayPipe standalone."""

    name = "arraypipe"
    display_name = "ArrayPipe"
    version = distribution("arraypipe").version
    distribution = InstalledDistribution("arraypipe")
    mcp_module_name = "arraypipe.mcp"
    function_library_package = "arraypipe.mcp"
    native_function_package = "arraypipe.mcp"


def activate_default_kernel_smoke() -> type[Application]:
    """Activate ArrayPipeKernelSmokeApp and ArrayPipeSmokeAxisFamily for standalone kernel runs."""
    ArrayPipeKernelSmokeApp.activate()
    if not AxisFamily.active_or_none():
        ArrayPipeSmokeAxisFamily.activate()
    return ArrayPipeKernelSmokeApp


if not Application.active_or_none():
    activate_default_kernel_smoke()
