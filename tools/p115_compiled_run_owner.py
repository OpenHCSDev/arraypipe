"""Own the required retained compile/run lifecycle on its existing client."""

import argparse
import ast
import textwrap
from pathlib import Path

from nominal_refactor_advisor.codemod import (
    CodemodPlanDocument, CodemodPlanSequence, GitModuleSource, PatchTargetOperation,
    RefactorRecipe, SourceRewriteTarget, SourceTextReplacement, run_codemod,
)
from nominal_refactor_advisor.refactors.expression_pattern import ReplaceExpressionPatternOperation


RUN_RECORD = '''@dataclass(frozen=True)
class ZMQCompiledPipelineRun:
    """Completed compile and execution records for the exact retained artifact."""

    compile_artifact_id: str
    execution_id: str
    request: ZMQExecutionRequestBuilder
    compile_record: ExecutionRecord
    execution_record: ExecutionRecord
    completion_observed_at: float

    @property
    def results_summary(self) -> Mapping[str, object]:
        return dict(self.execution_record.results_summary or {})

    @property
    def output_dataset(self) -> ExecutionOutputSummary:
        return ExecutionOutputSummary.from_results_summary(self.results_summary)


'''


class ClientMethodNames(ast.NodeTransformer):
    def visit_Name(self, node: ast.Name) -> ast.Name:
        replacements = {'client': 'self', 'phase_scope': 'phase_context'}
        return ast.copy_location(ast.Name(id=replacements.get(node.id, node.id), ctx=node.ctx), node)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--consumer-root', type=Path, required=True)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    relative = 'src/arraypipe/runtime/zmq/zmq_execution_client.py'
    target = root / relative
    source = target.read_text()
    client, = (node for node in ast.parse(source).body
               if isinstance(node, ast.ClassDef) and node.name == 'ZMQExecutionClient')
    old_client = ast.get_source_segment(source, client)
    archive = GitModuleSource(str(root), '948c2a0', relative).parsed_module()
    method, = (node for node in archive.module.body
               if isinstance(node, ast.FunctionDef) and node.name == 'run_compiled_pipeline')
    method.args.args[0] = ast.arg(arg='self')
    method.args.kw_defaults = [None]
    method.args.kwonlyargs[0].annotation = ast.parse(
        'Callable[[ZMQPipelineRunPhase], AbstractContextManager[None]]', mode='eval',
    ).body
    method.body = [node for node in method.body
                   if not (isinstance(node, ast.FunctionDef) and node.name == 'phase_scope')]
    method.body[0] = ast.Expr(value=ast.Constant(
        value='Compile and execute the exact retained artifact, observing all four phases.',
    ))
    method = ClientMethodNames().visit(method)
    ast.fix_missing_locations(method)
    method_source = textwrap.indent(ast.unparse(method), '    ')
    prepare = PatchTargetOperation(
        target=SourceRewriteTarget(file_path=str(target)),
        rationale='No current provider retains both completed compile/execution records, request identity, completion time and typed dataset projection. Add that actual result record beside its client; import the verified current protocol and summary owners, not a compatibility module.',
        replacements=(
            SourceTextReplacement('from contextlib import contextmanager',
                                  'from contextlib import AbstractContextManager, contextmanager'),
            SourceTextReplacement('    ExecutionClient,\n',
                                  '    ExecutionClient,\n    ExecutionSubmissionResponse,\n    ExecutionWaitResult,\n'),
            SourceTextReplacement('    ExecuteRequest,\n', '    ExecuteRequest,\n    ExecutionRecord,\n'),
            SourceTextReplacement('from arraypipe.runtime.zmq.zmq_execution_submission import ZMQValue',
                                  'from arraypipe.runtime.zmq.zmq_execution_submission import ZMQValue\nfrom arraypipe.execution.execution_state import ExecutionOutputSummary'),
            SourceTextReplacement('class ZMQExecutionClient(', RUN_RECORD + 'class ZMQExecutionClient('),
        ),
    )
    owner = PatchTargetOperation(
        target=SourceRewriteTarget(file_path=str(target), qualname='ZMQExecutionClient'),
        rationale='The existing client owns all four submission/wait phases. Preserve the immutable algorithm, accepted/completed ID checks, retained compile ID, wait cadence, phase order and timestamp; consume its supplied phase observer directly instead of a None-selecting closure or global forwarding function. The sole caller already supplies the observer.',
        replacements=(SourceTextReplacement(old_client, old_client + '\n\n' + method_source),),
    )
    consumer = args.consumer_root / 'benchmark/openhcs_measured_run.py'
    caller = ReplaceExpressionPatternOperation(
        pattern_source='run_compiled_pipeline($CLIENT, $SUBMISSION, phase_context=$OBSERVER)',
        replacement_source='$CLIENT.run_compiled_pipeline($SUBMISSION, phase_context=$OBSERVER)',
        file_paths=(str(consumer),),
        rationale='The real measured-run caller now invokes the client-owned lifecycle directly; native import pruning removes the retired global function. The actual client receiver, submission and phase callback retain their argument order and values.',
    )
    plan = CodemodPlanSequence.compose(tuple(
        CodemodPlanDocument(recipes=(RefactorRecipe(recipe_id=name, operations=(operation,)),))
        for name, operation in (('compiled-run-record', prepare),
                                ('compiled-run-client', owner), ('compiled-run-caller', caller))
    ))
    result = run_codemod(plan, paths=(root / 'src', consumer), auto_context=False,
                         apply=args.apply, max_seconds=180)
    print(result, flush=True)
    print(result.unified_diff(), flush=True)
    if not result.is_clean:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
