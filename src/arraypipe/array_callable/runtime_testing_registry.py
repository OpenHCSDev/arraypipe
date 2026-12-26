"""Runtime-probing function registry base for third-party array libraries."""

from __future__ import annotations

import inspect
import logging
from collections.abc import Callable as CallableABC
from functools import wraps
from typing import (
    Any,
    Callable,
    ClassVar,
    Dict,
    List,
    Tuple,
    get_args,
    get_origin,
    get_type_hints,
)

import numpy as np
from arraybridge import MemoryContractAttribute, wrap_dtype_preserving_callable
from arraybridge.types import MemoryType
from python_introspect import SignatureAnalyzer, is_union_type, resolve_annotated

from arraypipe.axes.axis_declarations import AxisFamily
from arraypipe.array_callable.processing_contracts import ContractProbe, ProcessingContract
from arraypipe.array_callable.unified_registry import (
    FunctionMetadata,
    LibraryRegistryBase,
    _set_registry_runtime_parameter_exclusions,
)
from arraypipe.payload.runtime_array_values import array_geometry, is_array_payload
from arraypipe.payload.runtime_output_matching import split_runtime_output

logger = logging.getLogger(__name__)


class RuntimeTestingRegistryBase(LibraryRegistryBase):
    """Extended ABC for libraries classified by runtime array probing.

    Adds runtime testing methods for libraries that do not declare explicit
    processing contracts and need behavioral classification through probing.
    """

    @staticmethod
    def probe_spatial_rank() -> int:
        """Spatial rank of the active axis family's payloads."""
        return AxisFamily.active().payload_spatial_rank

    # Keep probe arrays small so expensive default kernels still classify fast
    # without altering behavioral rank classification.
    PROBE_STACK_DEPTH = 3
    PROBE_PLANE_EDGE = 8

    def create_test_arrays(self) -> Tuple[Any, Any]:
        """Return (stack probe, plane probe) at the active family's spatial rank."""
        plane_shape = (self.PROBE_PLANE_EDGE,) * self.probe_spatial_rank()
        dtype = self._get_float_dtype()
        return (
            self._create_array((self.PROBE_STACK_DEPTH, *plane_shape), dtype),
            self._create_array(plane_shape, dtype),
        )

    def _create_array(self, shape: Tuple[int, ...], dtype):
        """Create a NumPy test array with specified shape and dtype."""
        return np.asarray(np.random.rand(*shape), dtype=dtype)

    def _get_float_dtype(self):
        """Get the appropriate float dtype for this library."""
        return self.FLOAT_DTYPE

    # ===== CORE BEHAVIOR CONTRACT =====
    def classify_function_behavior(
        self,
        func: Callable,
    ) -> Tuple[type[ProcessingContract] | None, bool]:
        """Return the contract whose declaration explains the probe outcome."""
        spatial_rank = self.probe_spatial_rank()
        test_3d, test_2d = self.create_test_arrays()

        def test_function(test_array: Any) -> int | None:
            """Test one array call and return its spatial main-flow output rank."""
            try:
                result = func(test_array)
            except Exception as exc:
                logger.debug(
                    "Runtime probe rejected %r: %s",
                    func,
                    exc,
                )
                return None
            main_output = self._main_array_output(result)
            if main_output is None:
                return None
            rank = array_geometry(main_output).ndim
            return rank if rank >= spatial_rank else None

        stack_rank = test_function(test_3d)
        plane_rank = test_function(test_2d)
        contract = ProcessingContract.for_probe(
            ContractProbe(
                works_on_stack=stack_rank is not None,
                works_on_plane=plane_rank is not None,
                stack_result_rank=stack_rank,
                spatial_rank=spatial_rank,
            )
        )
        return contract, contract is not None

    @staticmethod
    def _main_array_output(result: Any) -> Any | None:
        """Return the primary array result accepted by processing contracts."""
        try:
            positional, _ = split_runtime_output(result)
        except ValueError:
            return None
        if not is_array_payload(positional):
            return None
        return positional

    def runtime_owned_parameter_names(
        self,
        func: Callable[..., Any],
    ) -> tuple[str, ...]:
        """Keep non-authorable library controls at their declared defaults.

        Runtime-discovered libraries commonly expose callbacks, opaque values,
        and callable deprecation sentinels that cannot be authored faithfully by
        a parameter editor. The shared runtime-tested declaration family owns
        that projection for every such library.
        """
        signature = inspect.signature(func)
        return tuple(
            parameter_name
            for parameter_name, parameter_info in SignatureAnalyzer.analyze(
                func,
                skip_first_param=False,
            ).items()
            if not self._annotation_has_authored_value(parameter_info.param_type)
            or self._has_callable_default(signature.parameters[parameter_name])
        )

    @classmethod
    def _annotation_has_authored_value(cls, annotation: object) -> bool:
        """Return whether an inferred annotation contains an editable value."""
        resolved = resolve_annotated(annotation)
        if is_union_type(resolved):
            return any(
                member is not type(None) and cls._annotation_has_authored_value(member)
                for member in get_args(resolved)
            )
        return resolved is not Any and get_origin(resolved) is not CallableABC

    @staticmethod
    def _has_callable_default(parameter: inspect.Parameter) -> bool:
        """Return whether a callable object is serving as a library default."""
        return parameter.default is not inspect.Parameter.empty and callable(
            parameter.default
        )

    def create_library_adapter(
        self, original_func: Callable, contract: type[ProcessingContract]
    ) -> Callable:
        """Create adapter with library-specific processing only."""
        del contract
        func_name = original_func.__name__

        logger.debug(
            "CREATE LIBRARY ADAPTER: %s from %s",
            func_name,
            original_func.__module__,
        )

        original_sig = inspect.signature(original_func)

        arraybridge_wrapped_func = original_func
        if self.MEMORY_TYPE is not None:
            mem_type = MemoryType(self.MEMORY_TYPE)
            arraybridge_wrapped_func = wrap_dtype_preserving_callable(
                original_func,
                mem_type,
            )

        def adapter(array, *args, **kwargs):
            processed_array = self._preprocess_input(array, func_name)
            result = arraybridge_wrapped_func(processed_array, *args, **kwargs)
            return self._postprocess_output(result, array, func_name)

        wrapped_adapter: Any = wraps(original_func)(adapter)
        wrapped_adapter.__signature__ = original_sig
        wrapped_adapter.__annotations__ = inspect.get_annotations(
            original_func,
            eval_str=False,
        ).copy()

        self._enhance_annotations_from_docstring(wrapped_adapter, original_func)

        if self.MEMORY_TYPE is not None:
            for attribute in MemoryContractAttribute:
                attribute.write(wrapped_adapter, self.MEMORY_TYPE)

        _set_registry_runtime_parameter_exclusions(
            wrapped_adapter,
            original_sig,
            self.runtime_owned_parameter_names(wrapped_adapter),
            source=original_func,
        )

        return wrapped_adapter

    def _enhance_annotations_from_docstring(
        self, wrapped_func: Callable, original_func: Callable
    ) -> None:
        """Project generic signature analysis onto an unannotated library wrapper."""
        inferred = SignatureAnalyzer.analyze(
            original_func,
            skip_first_param=False,
        )
        wrapped_func.__annotations__.update(
            {
                parameter_name: parameter_info.param_type
                for parameter_name, parameter_info in inferred.items()
                if parameter_name not in wrapped_func.__annotations__
                and parameter_info.param_type is not Any
            }
        )

    def _preprocess_input(self, array, func_name: str):
        """Preprocess input array; default passes through unchanged."""
        return array

    def _postprocess_output(self, result, original_array, func_name: str):
        """Postprocess output result; default passes through unchanged."""
        return result

    # ===== BASIC FILTERING =====
    def should_include_function(self, func: Callable, func_name: str) -> bool:
        """Single method for all filtering logic (exclusions, signature, etc.)."""
        if func_name.startswith("_"):
            return False

        if func_name.lower() in self.EXCLUSIONS:
            return False

        if inspect.isclass(func):
            return False

        if not callable(func):
            return False

        sig = inspect.signature(func)
        params = list(sig.parameters.values())
        if not params:
            return False

        if not self._validate_type_hints(func, func_name):
            return False

        return self._check_first_parameter(params[0], func_name)

    def _validate_type_hints(self, func: Callable, func_name: str) -> bool:
        """Validate that function type hints can be resolved."""
        if not (
            inspect.isfunction(func)
            or inspect.ismethod(func)
            or inspect.isclass(func)
        ):
            return True
        try:
            get_type_hints(func)
            return True
        except NameError as e:
            logger.warning(
                f"Skipping function '{func_name}' due to unresolvable type hints: {e}"
            )
            return False

    _ARRAY_PARAM_NAMES: ClassVar[frozenset[str]] = frozenset(
        {"image", "input", "array", "img"}
    )

    def _check_first_parameter(self, first_param, func_name: str) -> bool:
        """Check if first parameter meets library-specific criteria."""
        del func_name
        return first_param.name.lower() in self._ARRAY_PARAM_NAMES

    # ===== RUNTIME TESTING IMPLEMENTATION =====
    def _discover_functions_in_modules(
        self, modules: List[tuple[str, Any]]
    ) -> Dict[str, FunctionMetadata]:
        """Discover and classify all library functions with runtime testing."""
        functions = {}
        logger.info(f"Starting function discovery for {self.library_name}")
        logger.info(
            f"Scanning {len(modules)} modules: {[name for name, _ in modules]}"
        )

        total_tested = 0
        total_accepted = 0

        for module_name, module in modules:
            logger.info(f"  Analyzing {module_name} ({module})...")
            module_tested = 0
            module_accepted = 0

            for name, func in inspect.getmembers(module):
                if name.startswith("_"):
                    continue
                full_path = self._get_full_function_path(module, name, module_name)

                if not self.should_include_function(func, name):
                    rejection_reason = self._get_rejection_reason(func, name)
                    if rejection_reason != "private":
                        logger.debug(f"    Skipping {full_path}: {rejection_reason}")
                    continue

                module_tested += 1
                total_tested += 1

                contract, is_valid = self.classify_function_behavior(func)
                logger.debug(f"    Testing {full_path}")
                logger.debug(
                    "       Classification: %s",
                    contract.__name__ if contract is not None else None,
                )

                if not is_valid or contract is None:
                    logger.debug("       Rejected: Invalid classification")
                    continue

                doc = inspect.getdoc(func)
                doc_lines = doc.splitlines() if doc is not None else ()
                first_line_doc = doc_lines[0] if doc_lines else ""
                module_path = func.__module__
                if module_path is None:
                    module_path = ""
                func_name = self._generate_function_name(name, module_name)

                adapted_func = self.create_library_adapter(func, contract)
                final_func = self.apply_contract_wrapper(adapted_func, contract)

                metadata = FunctionMetadata(
                    name=func_name,
                    func=final_func,
                    contract=contract,
                    registry=self,
                    module=module_path,
                    doc=first_line_doc,
                    tags=self._generate_tags(name),
                    original_name=name,
                    memory_type=self.get_memory_type(),
                )

                functions[func_name] = metadata
                module_accepted += 1
                total_accepted += 1
                logger.debug(f"       Accepted as '{func_name}'")

            logger.debug(
                f"  Module {module_name}: {module_accepted}/{module_tested} functions accepted"
            )

        logger.info(
            f"Discovery complete: {total_accepted}/{total_tested} functions accepted"
        )
        return functions

    def _get_full_function_path(self, module, func_name: str, module_name: str) -> str:
        """Generate full module path for logging."""
        if module_name == "main":
            return f"{self.library_name}.{func_name}"
        module_str = str(module)
        if "'" in module_str:
            clean_path = module_str.split("'")[1]
            return f"{clean_path}.{func_name}"
        return f"{module_name}.{func_name}"

    def _get_rejection_reason(self, func: Callable, func_name: str) -> str:
        """Get detailed reason why a function was rejected."""
        if func_name.startswith("_"):
            return "private"

        if func_name.lower() in self.EXCLUSIONS:
            return "excluded"

        if inspect.isclass(func):
            return "is class/type"

        if not callable(func):
            return "not callable"

        sig = inspect.signature(func)
        params = list(sig.parameters.values())
        if not params:
            return "no parameters (not pure function)"

        return "unknown"

    # ===== CUSTOMIZATION HOOKS =====
    def _generate_function_name(self, name: str, module_name: str) -> str:
        """Generate function name. Override in subclasses for custom naming."""
        return name

    def _generate_tags(self, func_name: str) -> List[str]:
        """Generate tags using library name."""
        del func_name
        return [self.library_name] if self.library_name else []
