"""
Step Parameter Editor Widget for PySide6 GUI.

Mirrors the Textual TUI StepParameterEditorWidget with type hint-based form generation.
Handles FunctionStep parameter editing with nested dataclass support.
"""
from __future__ import annotations

import dataclasses
import logging
from collections.abc import Callable
from functools import partial
from typing import Union, get_args, get_origin

from formbridge.forms.layout_constants import CURRENT_LAYOUT
from formbridge.forms.parameter_type_utils import ParameterTypeUtils
from formbridge.services.code_editor_form_updater import CodeEditorFormUpdater
from formbridge.services.window_code_document import (
    WindowCodeDocumentDriver,
    use_external_code_editor,
)
from objectstate.object_state import ObjectStateRegistry
from pyqt_reactive.forms.parameter_form_manager import (
    FormManagerConfig,
    ParameterFormManager,
)
from pyqt_reactive.services.parameter_ops_service import ParameterOpsService
from pyqt_reactive.theming import ColorScheme, WidgetTheme
from pyqt_reactive.widgets.editors.simple_code_editor import SimpleCodeEditorService
from pyqt_reactive.widgets.shared import (
    FormWindowActionHeader,
    HeaderAction,
    HeaderActionGroup,
)
from pyqt_reactive.widgets.shared.config_hierarchy_tree import (
    ConfigHierarchyTreeHelper,
)
from pyqt_reactive.widgets.shared.detachable_action_bar import DetachableActionBar
from pyqt_reactive.widgets.shared.scope_style_applier import (
    apply_scope_color_scheme_to_widget_tree,
)
from pyqt_reactive.widgets.shared.scrollable_form_body import (
    create_scrollable_form_body,
)
from pyqt_reactive.widgets.shared.scrollable_form_mixin import ScrollableFormMixin
from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import (
    QLabel,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)
from python_introspect import SignatureAnalyzer

from arraypipe.config.pipeline_config import PipelineConfig
from arraypipe.dataset_sources.source_bindings_config import SourceBindingsConfig
from arraypipe.qt.widgets.source_bindings_editor import SourceBindingsEditorWidget
from arraypipe.source.source_binding_context import SourceBindingContext
from arraypipe.steps.abstract import AbstractStep
from arraypipe.array_steps.function_step import FunctionStep
from arraypipe.array_callable.function_step_document import FunctionStepDocument
from formbridge.services.window_code_document import (
    PYTHON_MIME_TYPE,
    WindowCodeDocument,
)
from objectstate import patch_lazy_constructors

from dataclasses import dataclass
from objectstate import ObjectState


@dataclass(frozen=True, slots=True)
class StepEditorStateRequest:
    """Required ObjectState lookup for opening a step editor."""

    scope_id: str | None

    def resolve(self) -> ObjectState:
        if self.scope_id is None:
            raise RuntimeError(
                "Step editing requires a scope_id. "
                "Register the step's ObjectState before opening an edit session."
            )

        state = ObjectStateRegistry.get_by_scope(self.scope_id)
        if state is None:
            raise RuntimeError(
                f"ObjectState not found for scope_id={self.scope_id}. "
                "Register the step's ObjectState before opening an edit session. "
                f"Registry has: {[s.scope_id for s in ObjectStateRegistry.get_all()]}"
            )
        return state


logger = logging.getLogger(__name__)



class FunctionStepCodeDocumentDriver(WindowCodeDocumentDriver):
    """Read and apply a live FunctionStep through its Python document."""

    def __init__(
        self,
        *,
        title: str,
        current_step: Callable[[], FunctionStep],
        apply_step: Callable[[FunctionStep], None],
        before_read: Callable[[], None] | None = None,
        before_apply: Callable[[], None] | None = None,
    ) -> None:
        self._title = title
        self._current_step = current_step
        self._apply_step = apply_step
        self._before_read = before_read
        self._before_apply = before_apply

    def read_document(self, clean: bool = True) -> WindowCodeDocument:
        if self._before_read is not None:
            self._before_read()
        document = FunctionStepDocument.from_value(self._current_step())
        return WindowCodeDocument(
            title=self._title,
            source=document.render(
                clean_mode=clean,
            ),
            mime_type=PYTHON_MIME_TYPE,
            declaration_type=FunctionStep,
        )

    def validate_source(self, source: str) -> None:
        self._step_from_source(source)

    def apply_source(self, source: str) -> None:
        if self._before_apply is not None:
            self._before_apply()
        self._apply_step(self._step_from_source(source))

    @staticmethod
    def _step_from_source(source: str) -> FunctionStep:
        with patch_lazy_constructors():
            return FunctionStepDocument.from_validated_source(source).step

class StepParameterEditorWidget(ScrollableFormMixin, QWidget):
    """
    Step parameter editor using dynamic form generation.

    Mirrors Textual TUI implementation - builds forms based on FunctionStep
    constructor signature with nested dataclass support.

    Inherits from ScrollableFormMixin to provide scroll-to-section functionality.
    """

    # Signals
    step_parameter_changed = Signal()

    def get_action_buttons(self) -> QWidget | None:
        """Return externally renderable actions when this widget owns no header."""
        return self._action_buttons_container.external_widget(
            render_header=self._render_header
        )

    def showEvent(self, event):
        """Override showEvent to apply initial enabled styling when widget becomes visible."""
        super().showEvent(event)

    def __init__(
        self,
        step: FunctionStep,
        service_adapter=None,
        color_scheme: ColorScheme | None = None,
        parent=None,
        pipeline_config=None,
        scope_id: str | None = None,
        step_index: int | None = None,
        scope_accent_color=None,
        render_header: bool = True,
        button_style: str | None = None,
        source_bindings: SourceBindingsConfig | None = None,
        source_binding_context: SourceBindingContext | None = None,
        before_mutation: Callable[[], None] | None = None,
    ):
        super().__init__(parent)

        # Initialize color scheme
        self.theme = WidgetTheme.from_optional(color_scheme)
        self._render_header = render_header
        self._button_style = button_style  # Store centralized button style

        self.header_label: QLabel | None = None

        self.step = step
        self.service_adapter = service_adapter
        self.pipeline_config = (
            pipeline_config  # Store pipeline config for context hierarchy
        )
        self.scope_id = scope_id  # Store scope_id for cross-window update scoping
        self.step_index = step_index  # Step position index for tree registry
        self.source_bindings = source_bindings
        self.source_binding_context = source_binding_context
        self._before_mutation = before_mutation

        self.header_label: QLabel | None = None

        # Create action buttons container (always, for external access)
        self._action_buttons_container = DetachableActionBar(
            object_name="step_action_buttons_container"
        )

        code_btn = QPushButton("Code")
        code_btn.setMaximumWidth(60)
        code_btn.setFixedHeight(CURRENT_LAYOUT.button_height)
        code_btn.setStyleSheet(self._get_button_style())
        code_btn.clicked.connect(self.view_step_code)
        self._action_buttons_container.add_button(code_btn)

        # ObjectState MUST be registered by PipelineEditorWidget when step was added.
        logger.debug(
            "🔍 STEP_EDITOR: Looking up ObjectState for scope_id=%s",
            self.scope_id,
        )
        registered_states = ObjectStateRegistry.get_all()
        logger.debug(
            "🔍 STEP_EDITOR: Registry has %d scopes",
            len(registered_states),
        )
        self.state = StepEditorStateRequest(self.scope_id).resolve()

        logger.debug(
            "🔍 STEP_EDITOR: Using REGISTERED ObjectState, params=%s",
            list(self.state.parameters.keys()),
        )
        state_values = self.state.get_current_values()

        # Analyze AbstractStep signature to get all inherited parameters (mirrors Textual TUI)
        # Auto-detection correctly identifies constructors and includes all parameters
        param_info = SignatureAnalyzer.analyze(AbstractStep.__init__)

        # Get current parameter values from ObjectState, the editor model.
        parameter_types = {}
        self._step_level_configs = {}

        for name, info in param_info.items():
            # All AbstractStep parameters are relevant for editing
            # ParameterFormManager will automatically route lazy dataclass parameters to LazyDataclassEditor
            if name not in state_values:
                raise RuntimeError(
                    f"ObjectState for scope_id={self.scope_id} is missing "
                    f"step parameter {name!r}"
                )
            current_value = state_values[name]

            # CRITICAL FIX: For lazy dataclass parameters, leave current_value as None
            # This allows the UI to show placeholders and use lazy resolution properly
            if current_value is None and self._is_optional_lazy_dataclass_in_pipeline(
                info.param_type, name
            ):
                # Don't create concrete instances - leave as None for placeholder resolution
                # The UI will handle lazy resolution and show appropriate placeholders
                # Mark this as a step-level config for special handling
                self._step_level_configs[name] = True

            parameter_types[name] = info.param_type

        # Track dataclass-backed parameters for the hierarchy tree
        self._tree_dataclass_params = self._collect_dataclass_parameters(
            parameter_types
        )
        self.tree_helper = ConfigHierarchyTreeHelper()

        # SIMPLIFIED: Create parameter form manager using dual-axis resolution

        # CRITICAL FIX: Use pipeline_config as context_obj (parent for inheritance)
        # The step is the overlay (what's being edited), not the parent context
        # Context hierarchy: GlobalPipelineConfig (thread-local) -> PipelineConfig (context_obj) -> Step (overlay)
        config = FormManagerConfig(
            parent=self,  # Pass self as parent widget
            color_scheme=self.theme.scheme,  # Pass color scheme for consistent theming
            use_scroll_area=False,  # Step editor manages its own scroll area
            scope_accent_color=scope_accent_color,  # Pass scope accent color from parent window
            scope_step_index=self.step_index,  # Align scope styling with pipeline order
            before_mutation=self._before_mutation,
        )

        self.form_manager = ParameterFormManager(
            state=self.state,  # ObjectState (MODEL) from registry
            config=config,  # Pass configuration object
        )
        self._code_document_driver = FunctionStepCodeDocumentDriver(
            title=f"Edit Step: {self.step.name}",
            current_step=self._current_step_for_code_document,
            apply_step=self._apply_step_from_code_document,
            before_read=self._refresh_code_document_context,
            before_apply=self._before_mutation,
        )
        self.hierarchy_tree = None
        self.content_splitter = None

        self.setup_ui()
        self.apply_source_bindings_preview_context()
        self.setup_connections()

        # Ensure placeholders pick up live context (e.g., PipelineConfig edits) after registration.
        QTimer.singleShot(
            0,
            lambda: ParameterOpsService().refresh_with_live_context(self.form_manager),
        )

        logger.debug(
            "Step parameter editor initialized for step: %s",
            self.step.name,
        )

    def apply_scope_color_scheme(self, scheme) -> None:
        apply_scope_color_scheme_to_widget_tree(self.form_manager, scheme)

    def use_pipeline_config(self, pipeline_config) -> None:
        """Resolve inherited placeholders against a replaced pipeline config."""
        self.pipeline_config = pipeline_config

        def retarget(form_manager) -> None:
            form_manager.context_obj = pipeline_config
            for nested_manager in form_manager.nested_managers.values():
                retarget(nested_manager)

        retarget(self.form_manager)
        ObjectStateRegistry.increment_token()

    def code_document_driver(self) -> WindowCodeDocumentDriver:
        """Return this step editor's pycodified code-mode document driver."""
        return self._code_document_driver

    def apply_source_bindings_preview_context(self) -> None:
        """Pass pipeline source-binding context to source-binding editors."""

        source_bindings = (
            self.source_binding_context.source_bindings
            if self.source_binding_context is not None
            else self.source_bindings
        )
        if source_bindings is None:
            return
        for widget in self.findChildren(SourceBindingsEditorWidget):
            view_source_bindings, step_bindings = widget.resolved_view_inputs(
                source_bindings
            )
            if self.source_binding_context is not None:
                inventory = self.source_binding_context.inventory(step_bindings)
            else:
                inventory = None
            widget.set_preview_context(
                source_bindings=view_source_bindings,
                inventory=inventory,
            )

    def _is_optional_lazy_dataclass_in_pipeline(self, param_type, param_name):
        """
        Check if parameter is an optional lazy dataclass that exists in PipelineConfig.

        This enables automatic step-level config creation for any parameter that:
        1. Is Optional[SomeDataclass]
        2. SomeDataclass exists as a field type in PipelineConfig (type-based matching)
        3. The dataclass has lazy resolution capabilities

        No manual mappings needed - uses type-based discovery.
        """

        # Check if parameter is Optional[dataclass]
        if not ParameterTypeUtils.is_optional_dataclass(param_type):
            return False

        # Get the inner dataclass type
        inner_type = ParameterTypeUtils.get_optional_inner_type(param_type)

        # Find if this type exists as a field in PipelineConfig (type-based matching)
        pipeline_field_name = self._find_pipeline_field_by_type(inner_type)
        if not pipeline_field_name:
            return False

        # Check if the dataclass has lazy resolution capabilities
        try:
            test_instance = inner_type()
        except (TypeError, ValueError):
            return False

        instance_members = set(dir(test_instance))
        return {
            "_resolve_field_value",
            "_lazy_resolution_config",
        }.issubset(instance_members)

    def _find_pipeline_field_by_type(self, target_type):
        """
        Find the field in PipelineConfig that matches the target type.

        This is type-based discovery - no manual mappings needed.
        """
        for field in dataclasses.fields(PipelineConfig):
            # Use string comparison to handle type identity issues
            if str(field.type) == str(target_type):
                return field.name
        return None

    def _collect_dataclass_parameters(self, parameter_types):
        """Return dataclass-based parameters for building the hierarchy tree."""
        dataclass_params = {}
        for field_name, param_type in parameter_types.items():
            obj_type = self._extract_dataclass_from_param_type(param_type)
            if obj_type is not None:
                dataclass_params[field_name] = obj_type

        return dataclass_params

    def _extract_dataclass_from_param_type(self, param_type):
        """Resolve the concrete dataclass type from the annotated parameter."""
        resolved_type = param_type

        origin = get_origin(param_type)

        if origin is Union:
            args = [arg for arg in get_args(param_type) if arg is not type(None)]
            if len(args) == 1:
                resolved_type = args[0]

        if resolved_type is None or isinstance(resolved_type, str):
            return None

        if dataclasses.is_dataclass(resolved_type):
            return resolved_type

        return None

    def _create_configuration_tree(self) -> QTreeWidget | None:
        """Create and populate the configuration hierarchy tree."""
        if not self._tree_dataclass_params:
            return None

        return self.tree_helper.create_tree_from_mapping(
            dataclass_params=self._tree_dataclass_params,
            form_manager=self.form_manager,
            state=self.state,
            strip_config_suffix=True,
            on_item_double_clicked=self._on_tree_item_double_clicked,
        )

    def _on_tree_item_double_clicked(self, item: QTreeWidgetItem, column: int):
        """Scroll to the associated form section when a tree item is activated."""
        self.tree_helper.activate_item(
            item,
            scroll_to_section=self._scroll_to_section,
            field_for_class=partial(
                self.tree_helper.field_for_class_in_mapping,
                self._tree_dataclass_params,
            ),
        )

    # _scroll_to_section is provided by ScrollableFormMixin

    def setup_ui(self):
        """Setup the user interface (matches FunctionListEditorWidget structure)."""
        # Main layout directly on self (like FunctionListEditorWidget)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        # Header with controls (only if render_header=True)
        if self._render_header:
            header_widget = FormWindowActionHeader(
                title_text="Step Parameters",
                title_color=self.theme.scheme.to_hex(self.theme.scheme.text_accent),
                action_groups=[
                    HeaderActionGroup(
                        "group_step_actions",
                        [HeaderAction("actions", self._action_buttons_container)],
                    ),
                ],
                stay_priority=["group_step_actions"],
                right_aligned_group_ids=["group_step_actions"],
                parent=self,
            )
            self.header_label = header_widget.header_label
            layout.addWidget(header_widget)

        hierarchy_tree = self._create_configuration_tree()
        body_parts = create_scrollable_form_body(
            form_widget=self.form_manager,
            tree_widget=hierarchy_tree,
            tree_initial_size=280,
            form_initial_size=720,
            parent=self,
        )
        self.scroll_area = body_parts.scroll_area
        self.hierarchy_tree = hierarchy_tree
        self.content_splitter = body_parts.splitter
        self.splitter_helper = body_parts.splitter_helper
        layout.addWidget(body_parts.body_widget, 1)

        # Apply tree widget styling (matches config window)
        self.setStyleSheet(self.theme.scheme.styles.generate_tree_widget_style())

    def _get_button_style(self) -> str:
        """Get consistent button styling."""
        if self._button_style:
            return self.theme.scheme.styles.require_config_button_style(
                self._button_style
            )

        return f"""
            QPushButton {{
                background-color: {self.theme.scheme.to_hex(self.theme.scheme.input_bg)};
                color: white;
                border: none;
                border-radius: 3px;
                padding: 6px 12px;
                font-size: 11px;
            }}
            QPushButton:hover {{
                background-color: {self.theme.scheme.to_hex(self.theme.scheme.button_hover_bg)};
            }}
            QPushButton:pressed {{
                background-color: {self.theme.scheme.to_hex(self.theme.scheme.button_pressed_bg)};
            }}
        """

    def setup_connections(self):
        """Setup signal/slot connections."""
        # Connect form manager parameter changes
        self.form_manager.parameter_changed.connect(self._handle_parameter_change)

    def _handle_parameter_change(self, param_name: str, value):
        """Handle parameter change from form manager (mirrors Textual TUI).

        Args:
            param_name: Full path like "FunctionStep.processing_config.group_by" or "FunctionStep.name"
            value: New value
        """
        del value
        self.step = self.state.to_object()
        logger.debug("Synchronized step from ObjectState after %s", param_name)
        self.step_parameter_changed.emit()

    def update_step(self, step: FunctionStep):
        """Update the step and refresh the form."""
        self.step = step

        CodeEditorFormUpdater.update_form_from_instance(
            self.form_manager,
            step,
            broadcast_callback=None,
        )
        self.step = self.state.to_object()

        logger.debug(
            "Updated step parameter editor for step: %s",
            self.step.name,
        )

    def view_step_code(self):
        """View the complete FunctionStep as Python code."""
        try:
            document = self._code_document_driver.read_document()
            editor_service = SimpleCodeEditorService(self)

            editor_service.edit_code(
                initial_content=document.source,
                title=document.title,
                callback=self._handle_edited_step_code,
                use_external=use_external_code_editor(),
                declaration_type=document.declaration_type,
                code_data={"clean_mode": True},
            )

        except Exception as e:
            logger.error(f"Failed to open step code editor: {e}")
            if self.service_adapter:
                self.service_adapter.show_error_dialog(
                    f"Failed to open code editor: {e!s}"
                )
            raise

    def _handle_edited_step_code(self, edited_code: str) -> None:
        """Handle the edited step code from code editor."""
        self._code_document_driver.apply_source(edited_code)
        logger.info("Updated step from code editor: %s", self.step.name)

    def _refresh_code_document_context(self) -> None:
        """Refresh live context before rendering this step as source."""
        ParameterOpsService().refresh_with_live_context(self.form_manager)

    def _current_step_for_code_document(self) -> FunctionStep:
        """Read the shared state, including the function-pattern tab's edits."""
        return self.state.to_object()

    def _apply_step_from_code_document(self, new_step: FunctionStep) -> None:
        """Apply through the form's state writer; tab observers refresh from it."""
        self.update_step(new_step)
        self.step_parameter_changed.emit()
