"""
Custom Function Manager Dialog.

Provides GUI interface for managing custom functions (list, create, edit, delete).
Automatically refreshes when custom functions change via signals.
"""

from types import FunctionType

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QListWidgetItem,
    QVBoxLayout,
    QHBoxLayout,
    QListWidget,
    QPushButton,
    QGroupBox,
    QLabel,
    QMessageBox,
)
from arraypipe.callable.custom_function_sources import ValidationError
from arraypipe.array_callable.custom_functions import CustomFunctionManager
from arraypipe.qt.custom_functions.signals import custom_function_signals
from pyqt_reactive.theming import ColorScheme
from pyqt_reactive.widgets.editors.simple_code_editor import CodeEditorDialog
from pyqt_reactive.widgets.shared import BaseManagedWindow
from arraybridge import MemoryType


class CustomFunctionManagerDialog(BaseManagedWindow):
    """
    Dialog for managing custom functions.

    Features:
        - List all custom functions
        - Create new functions
        - Edit existing functions
        - Delete functions
        - Automatic refresh via signals
    """

    def __init__(self, parent=None):
        """
        Initialize custom function manager dialog.

        Args:
            parent: Parent widget
        """
        super().__init__(parent)
        self.setWindowTitle("Custom Function Manager")
        self.resize(700, 500)

        # Initialize manager and color scheme
        self.manager = CustomFunctionManager()
        self.color_scheme = ColorScheme()

        # Setup UI first (widgets must exist before signal connection)
        self._setup_ui()

        # Connect to global signals for automatic refresh AFTER UI setup
        # Use singleton signal instance, not manager instance signals
        custom_function_signals.functions_changed.connect(self._refresh_function_list)

        # Initial population
        self._populate_function_list()

    def _setup_ui(self):
        """Setup UI components."""
        layout = QVBoxLayout(self)

        # Function list
        list_group = QGroupBox("Custom Functions")
        list_layout = QVBoxLayout(list_group)

        self.function_list = QListWidget()
        self.function_list.itemSelectionChanged.connect(self._on_selection_changed)
        list_layout.addWidget(self.function_list)

        layout.addWidget(list_group)

        # Function details
        details_group = QGroupBox("Function Details")
        details_layout = QVBoxLayout(details_group)

        self.name_label = QLabel("Name: ")
        self.backend_label = QLabel("Backend: ")
        self.file_label = QLabel("File: ")
        self.status_label = QLabel("Status: ")
        self.status_label.setWordWrap(True)

        details_layout.addWidget(self.name_label)
        details_layout.addWidget(self.backend_label)
        details_layout.addWidget(self.file_label)
        details_layout.addWidget(self.status_label)

        layout.addWidget(details_group)

        # Action buttons
        button_layout = QHBoxLayout()

        self.create_btn = QPushButton("Create New")
        self.create_btn.clicked.connect(self._on_create_clicked)
        button_layout.addWidget(self.create_btn)

        self.edit_btn = QPushButton("Edit")
        self.edit_btn.clicked.connect(self._on_edit_clicked)
        self.edit_btn.setEnabled(False)
        button_layout.addWidget(self.edit_btn)

        self.delete_btn = QPushButton("Delete")
        self.delete_btn.clicked.connect(self._on_delete_clicked)
        self.delete_btn.setEnabled(False)
        button_layout.addWidget(self.delete_btn)

        button_layout.addStretch()

        self.close_btn = QPushButton("Close")
        self.close_btn.clicked.connect(self.accept)
        button_layout.addWidget(self.close_btn)

        layout.addLayout(button_layout)

    def _populate_function_list(self):
        """Populate function list from manager."""
        self.function_list.clear()

        functions = self.manager.list_custom_functions()
        for func_info in functions:
            item = QListWidgetItem(func_info.list_label)
            item.setData(Qt.ItemDataRole.UserRole, func_info)
            self.function_list.addItem(item)

        if not functions:
            self.function_list.addItem("(No custom functions)")

    def _selected_function(self):
        """The listed source of the selected row; the empty-list row has none."""
        selected_items = self.function_list.selectedItems()
        if not selected_items:
            return None
        return selected_items[0].data(Qt.ItemDataRole.UserRole)

    def _refresh_function_list(self):
        """Refresh function list when functions change."""
        self._populate_function_list()
        self._clear_details()

    def _on_selection_changed(self):
        """Handle function selection change."""
        func_info = self._selected_function()
        if func_info is None:
            self.edit_btn.setEnabled(False)
            self.delete_btn.setEnabled(False)
            self._clear_details()
            return

        self.edit_btn.setEnabled(True)
        self.delete_btn.setEnabled(True)

        self.name_label.setText(f"Name: {func_info.name}")
        self.backend_label.setText(f"Backend: {func_info.backend_label}")
        self.file_label.setText(f"File: {func_info.file_path.name}")
        self.status_label.setText(f"Status: {func_info.status}")

    def _clear_details(self):
        """Clear function details display."""
        self.name_label.setText("Name: ")
        self.backend_label.setText("Backend: ")
        self.file_label.setText("File: ")
        self.status_label.setText("Status: ")

    @classmethod
    def prompt_create_custom_function(
        cls,
        parent,
        manager: CustomFunctionManager | None = None,
    ) -> bool:
        """Open the custom-function editor to create and register a new function."""
        code = cls._prompt_function_code(
            parent=parent,
            initial_content=get_default_template(),
            title="Create Custom Function",
        )
        if code is None:
            return False

        target_manager = manager if manager is not None else CustomFunctionManager()
        try:
            functions = target_manager.register_from_code(code)
            func_names = ", ".join(f.__name__ for f in functions)
            QMessageBox.information(
                parent,
                "Success",
                f"Function(s) '{func_names}' registered successfully!",
            )
            return True
        except ValidationError as e:
            QMessageBox.critical(
                parent,
                "Validation Failed",
                f"Function code validation failed:\n\n{e}",
            )
            return False

    @staticmethod
    def _prompt_function_code(*, parent, initial_content: str, title: str) -> str | None:
        editor = CodeEditorDialog(
            parent=parent,
            initial_content=initial_content,
            title=title,
            declaration_type=FunctionType,
        )
        if not editor.exec():
            return None
        return editor.get_content()

    def _on_create_clicked(self):
        """Handle create new function button click."""
        self.prompt_create_custom_function(self, manager=self.manager)

    def _on_edit_clicked(self):
        """Handle edit function button click."""
        func_info = self._selected_function()
        if func_info is None:
            return

        func_name = func_info.name

        try:
            code = self.manager.get_function_code(func_name)
        except ValueError as e:
            QMessageBox.warning(self, "Function Not Found", str(e))
            return

        new_code = self._prompt_function_code(
            parent=self,
            initial_content=code,
            title=f"Edit Custom Function: {func_name}",
        )
        if new_code is None:
            return

        try:
            new_name = self.manager.update_custom_function(func_name, new_code)
            QMessageBox.information(
                self,
                "Success",
                f"Function updated successfully!\n"
                f"{'Function renamed to: ' + new_name if new_name != func_name else ''}",
            )
        except ValidationError as e:
            QMessageBox.critical(
                self,
                "Validation Failed",
                f"Function code validation failed:\n\n{e}\n\n"
                f"Original function '{func_name}' was not modified.",
            )
        except ValueError as e:
            QMessageBox.warning(self, "Function Not Found", str(e))

    def _on_delete_clicked(self):
        """Handle delete function button click."""
        func_info = self._selected_function()
        if func_info is None:
            return

        func_name = func_info.name

        # Confirm deletion
        reply = QMessageBox.question(
            self,
            "Confirm Deletion",
            f"Are you sure you want to delete function '{func_name}'?\n\n"
            "This will remove the source file from disk.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )

        if reply == QMessageBox.StandardButton.Yes:
            success = self.manager.delete_custom_function(func_name)
            if success:
                QMessageBox.information(
                    self, "Deleted", f"Function '{func_name}' deleted successfully."
                )
                # List will auto-refresh via signal
            else:
                QMessageBox.warning(
                    self, "Not Found", f"Function '{func_name}' file not found."
                )


AVAILABLE_MEMORY_TYPES = tuple(memory_type.value for memory_type in MemoryType)

# Available template categories
AVAILABLE_TEMPLATE_CATEGORIES = ["processing", "analysis"]


def get_default_template() -> str:
    """Get the default custom function template (numpy backend)."""
    return NUMPY_TEMPLATE


NUMPY_TEMPLATE = """from arraypipe.memory import numpy
import numpy as np

# =============================================================================
# MEMORY DECORATORS - Choose ONE based on your compute backend:
#
#   @numpy         - CPU processing (default, always available)
#   @cupy          - NVIDIA GPU via CuPy (requires CUDA)
#   @torch         - PyTorch tensors (CPU or GPU)
#   @tensorflow    - TensorFlow tensors
#   @jax           - JAX arrays (CPU/GPU/TPU)
#   @pyclesperanto - GPU via OpenCL (AMD/NVIDIA/Intel)
#
# Import: from arraypipe.memory import numpy, cupy, torch, ...
# =============================================================================

@numpy
def my_custom_function(image, scale: float = 1.0, offset: float = 0.0):
    \"\"\"
    Custom array processing function.

    Args:
        image: Input array as 3D stack (C, Y, X)
        scale: Scaling factor to multiply values
        offset: Offset to add after scaling

    Returns:
        Processed array (C, Y, X)
    \"\"\"
    processed = image * scale + offset
    return processed


# =============================================================================
# ANALYSIS OUTPUTS - To produce structured data (CSVs, measurements, etc.):
#
# 1. Import the typed artifact declaration and row container:
#
#    from dataclasses import dataclass
#    from arraypipe.array_artifacts.payload_kinds import MeasurementsArtifactType
#    from arraypipe.array_artifacts.payload_relations import ArtifactMeasurementSubjectRelation
#    from arraypipe.artifacts.specs import ArtifactSpec
#    from arraypipe.measurements.measurement_row_materialization import DataclassMeasurementColumnarRows
#    from arraypipe.callable.function_contracts import artifact_outputs
#    from arraypipe.materialization import csv_only
#
# 2. Declare the semantic output and derive its columns from the row dataclass:
#
#    @dataclass(frozen=True)
#    class IntensityMeasurement:
#        slice_index: int
#        mean: float
#        std: float
#
#    @numpy
#    @artifact_outputs(
#        ArtifactSpec(
#            "measurements",
#            MeasurementsArtifactType,
#            materialization=csv_only(),
#            relations=(ArtifactMeasurementSubjectRelation(),),
#        )
#    )
#    def analyze_intensity(image, threshold: float = 0.5):
#        results = []
#        for i, slice_data in enumerate(image):
#            results.append(IntensityMeasurement(
#                slice_index=i,
#                mean=float(np.mean(slice_data)),
#                std=float(np.std(slice_data)),
#            ))
#        return image, DataclassMeasurementColumnarRows(
#            results,
#            row_type=IntensityMeasurement,
#        )
#
# =============================================================================
"""


