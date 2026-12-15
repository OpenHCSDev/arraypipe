"""A compiled invocation keeps the application that owns its execution request."""
from abc import ABC, abstractmethod
from dataclasses import dataclass

from python_introspect import project_dataclass

from arraypipe.array_pipeline.compiled_execution import CompiledExecutionBundle
from arraypipe.orchestrator.bundle_execution import BundleExecutionControls, BundleExecutionRequest
from arraypipe.orchestrator.bundle_execution_results import BundleExecutionResults


class CompiledInvocation(ABC):
    """Compiled facts plus the factory for this invocation's runtime resources."""

    execution_bundle: CompiledExecutionBundle

    @abstractmethod
    def create_request(self, controls: BundleExecutionControls) -> BundleExecutionRequest: ...

    def publish_result(self, results: BundleExecutionResults) -> BundleExecutionResults:
        """Validate and return the result after the caller's resources close."""
        results.require_success_for(self.execution_bundle.axis_ids)
        return results


@dataclass(frozen=True)
class CompiledBundleInvocation(CompiledInvocation):
    """The kernel's ordinary compiled invocation, with no application resources."""

    execution_bundle: CompiledExecutionBundle

    def create_request(self, controls: BundleExecutionControls) -> BundleExecutionRequest:
        return project_dataclass(
            BundleExecutionRequest, controls, execution_bundle=self.execution_bundle,
        )
