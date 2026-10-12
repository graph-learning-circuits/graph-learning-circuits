"""Build the evaluation split and its grouped 5-fold cross-validation from the benchmark programs.

Cases related to a held-out case are excluded from cross-validation.
Primitive tags record the RASP operations that each program uses.
"""

from __future__ import annotations

import ast
import copy
import functools
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from mi.data.exact_circuit_classes import (
    CircuitCase,
    ExactCircuitClass,
    build_exact_circuit_classes,
    exact_class_group_ids,
    find_unlabeled_isomorphic_matches,
)
from mi.data.interpbench import (
    ADDITIONAL_TRACRBENCH_CASE_ID_TO_TASK_NAME,
    ADDITIONAL_TRACRBENCH_CASE_IDS,
    canonical_interpbench_case_ids,
    canonical_interpbench_case_ids_by_source,
    case_sort_key,
    list_interpbench_case_ids_on_disk,
    load_additional_tracrbench_program_source,
    resolve_interpbench_case_source,
)
from mi.data.interpbench_behavior_distance import (
    BEHAVIOR_DISTANCE_FAMILY_WISE_ALPHA,
    BEHAVIOR_DISTANCE_PROTOCOL_VERSION,
    BEHAVIOR_DISTANCE_SAMPLE_SIZE,
    BEHAVIOR_DISTANCE_STABILITY_PREFIX_SIZE,
    BehaviorDistanceReport,
    BehaviorPairDistance,
    build_behavior_distance_report,
)
from mi.utils.paths import get_repo_root
from mi.utils.progress import progress_stage
from mi.utils.structural_splits import structural_split_paths

SOURCE_LABELS = {
    "original": "InterpBench",
    "new": "ATB",
}

_ORDER_COMPARISONS = {"LT", "LEQ", "GT", "GEQ"}
STRUCTURAL_SPLIT_CANONICALIZER_VERSION = 3
STRUCTURAL_SPLIT_SPEC_VERSION = 4
STRUCTURAL_SPLIT_RECORD_VERSION = 4
FOLD_ASSIGNMENT_BEHAVIOR_BALANCED = "behavior_weighted_balance"


def _sha256_short(payload: str) -> str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def is_non_rasp_interpbench_case(case_id: str) -> bool:
    """Return whether a case is the IOI case, which has no RASP program."""
    return "ioi" in str(case_id).lower()


def _is_original_case(case_id: str) -> bool:
    return resolve_interpbench_case_source(str(case_id)) == "original"


def _original_case_path(case_id: str) -> Path:
    return (
        get_repo_root()
        / "submodules"
        / "interpbench"
        / "circuits_benchmark"
        / "benchmark"
        / "cases"
        / f"case_{case_id}.py"
    )


def _resolve_interpbench_module_path(module_name: str) -> Path | None:
    if not module_name.startswith("circuits_benchmark."):
        return None
    module_rel = module_name.replace(".", "/")
    root = get_repo_root() / "submodules" / "interpbench"
    py_path = root / f"{module_rel}.py"
    if py_path.exists():
        return py_path
    init_path = root / module_rel / "__init__.py"
    if init_path.exists():
        return init_path
    return None


def _strip_docstring(statements: Sequence[ast.stmt]) -> list[ast.stmt]:
    if not statements:
        return []
    first = statements[0]
    if (
        isinstance(first, ast.Expr)
        and isinstance(first.value, ast.Constant)
        and isinstance(first.value.value, str)
    ):
        return list(statements[1:])
    return list(statements)


def _top_level_function_map(module_ast: ast.Module) -> dict[str, ast.FunctionDef]:
    return {
        node.name: node for node in module_ast.body if isinstance(node, ast.FunctionDef)
    }


def _resolve_imported_function_defs(
    module_ast: ast.Module,
) -> dict[str, tuple[Path, ast.FunctionDef]]:
    resolved: dict[str, tuple[Path, ast.FunctionDef]] = {}
    for node in module_ast.body:
        if not isinstance(node, ast.ImportFrom):
            continue
        if node.level != 0 or node.module is None:
            continue
        module_path = _resolve_interpbench_module_path(node.module)
        if module_path is None or not module_path.exists():
            continue
        imported_ast = ast.parse(module_path.read_text(encoding="utf-8"))
        imported_functions = _top_level_function_map(imported_ast)
        for alias in node.names:
            function_def = imported_functions.get(alias.name)
            if function_def is None:
                continue
            resolved[alias.asname or alias.name] = (module_path, function_def)
    return resolved


def _called_name_ids(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Call) and isinstance(child.func, ast.Name):
            names.add(child.func.id)
    return names


@dataclass(frozen=True)
class ProgramSourceBundle:
    """Source of the function that builds the RASP program of a case and of every function it calls."""

    case_id: str
    source: str
    root_path: str
    main_function_name: str
    functions: tuple[tuple[str, ast.FunctionDef], ...]
    support_key: str


def _collect_reachable_functions(
    *,
    function_name: str,
    function_def: ast.FunctionDef,
    module_key: str,
    local_functions: Mapping[str, ast.FunctionDef],
    imported_functions: Mapping[str, tuple[Path, ast.FunctionDef]],
    seen: set[str] | None = None,
) -> dict[str, ast.FunctionDef]:
    seen_keys = set() if seen is None else seen
    key = f"{module_key}:{function_name}"
    if key in seen_keys:
        return {}
    seen_keys.add(key)
    resolved = {key: function_def}
    for called_name in sorted(_called_name_ids(function_def), key=str):
        if called_name in local_functions:
            resolved.update(
                _collect_reachable_functions(
                    function_name=called_name,
                    function_def=local_functions[called_name],
                    module_key=module_key,
                    local_functions=local_functions,
                    imported_functions=imported_functions,
                    seen=seen_keys,
                )
            )
            continue
        imported = imported_functions.get(called_name)
        if imported is None:
            continue
        imported_path, imported_function = imported
        imported_ast = ast.parse(imported_path.read_text(encoding="utf-8"))
        resolved.update(
            _collect_reachable_functions(
                function_name=imported_function.name,
                function_def=imported_function,
                module_key=str(imported_path),
                local_functions=_top_level_function_map(imported_ast),
                imported_functions=_resolve_imported_function_defs(imported_ast),
                seen=seen_keys,
            )
        )
    return resolved


def _support_signature(case_module: ast.Module, *, case_id: str) -> str:
    class_name = f"Case{case_id}"
    for node in case_module.body:
        if not isinstance(node, ast.ClassDef) or node.name != class_name:
            continue
        parts: list[str] = []
        for method_name in ("get_vocab", "get_max_seq_len", "get_min_seq_len"):
            method = next(
                (
                    child
                    for child in node.body
                    if isinstance(child, ast.FunctionDef) and child.name == method_name
                ),
                None,
            )
            if method is None:
                continue
            method_copy = copy.deepcopy(method)
            method_copy.decorator_list = []
            method_copy.returns = None
            method_copy.type_comment = None
            method_copy.body = _strip_docstring(method_copy.body)
            parts.append(
                ast.dump(
                    ast.fix_missing_locations(method_copy),
                    annotate_fields=False,
                    include_attributes=False,
                )
            )
        return "\n".join(parts)
    return ""


def _load_original_bundle(case_id: str) -> ProgramSourceBundle:
    case_path = _original_case_path(case_id)
    module_ast = ast.parse(case_path.read_text(encoding="utf-8"))
    class_name = f"Case{case_id}"
    class_node = next(
        node
        for node in module_ast.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    get_program = next(
        child
        for child in class_node.body
        if isinstance(child, ast.FunctionDef) and child.name == "get_program"
    )
    reachable = _collect_reachable_functions(
        function_name="get_program",
        function_def=get_program,
        module_key=str(case_path),
        local_functions=_top_level_function_map(module_ast),
        imported_functions=_resolve_imported_function_defs(module_ast),
    )
    functions = tuple(
        (
            key.split(":", maxsplit=1)[1],
            copy.deepcopy(function_def),
        )
        for key, function_def in sorted(reachable.items(), key=lambda item: item[0])
    )
    return ProgramSourceBundle(
        case_id=str(case_id),
        source="original",
        root_path=str(case_path),
        main_function_name="get_program",
        functions=functions,
        support_key=_support_signature(module_ast, case_id=str(case_id)),
    )


def _load_atb_bundle(case_id: str) -> ProgramSourceBundle:
    task_name = ADDITIONAL_TRACRBENCH_CASE_ID_TO_TASK_NAME[str(case_id)]
    program_source = load_additional_tracrbench_program_source(str(case_id))
    module_ast = ast.parse(program_source)
    local_functions = _top_level_function_map(module_ast)
    root_function = local_functions[task_name]
    reachable = _collect_reachable_functions(
        function_name=task_name,
        function_def=root_function,
        module_key=f"tracrbench:{task_name}",
        local_functions=local_functions,
        imported_functions={},
    )
    functions = tuple(
        (
            key.split(":", maxsplit=1)[1],
            copy.deepcopy(function_def),
        )
        for key, function_def in sorted(reachable.items(), key=lambda item: item[0])
    )
    return ProgramSourceBundle(
        case_id=str(case_id),
        source="new",
        root_path=f"courtney:{task_name}",
        main_function_name=task_name,
        functions=functions,
        support_key="",
    )


def load_program_source_bundle(case_id: str) -> ProgramSourceBundle:
    """Load the source of the RASP program of a case and of every function it calls."""
    if _is_original_case(case_id):
        return _load_original_bundle(str(case_id))
    return _load_atb_bundle(str(case_id))


def _copy_name(node: ast.Name, identifier: str) -> ast.Name:
    """Return a copy of ``node`` with a new identifier and the same source location and context."""
    return ast.copy_location(
        ast.Name(id=identifier, ctx=copy.deepcopy(node.ctx)),
        node,
    )


def _full_attr_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _full_attr_name(node.value)
        if parent is None:
            return None
        return f"{parent}.{node.attr}"
    return None


def _is_rasp_call(node: ast.AST, attr: str) -> bool:
    return isinstance(node, ast.Call) and _full_attr_name(node.func) == f"rasp.{attr}"


def _is_named_call(node: ast.Call) -> bool:
    return (
        isinstance(node.func, ast.Attribute)
        and node.func.attr == "named"
        and len(node.args) == 1
        and not node.keywords
    )


def _expr_kind(node: ast.AST | None) -> str:
    if node is None:
        return "DERIVED"
    attr = _full_attr_name(node)
    if attr == "rasp.tokens":
        return "TOKENS"
    if attr == "rasp.indices":
        return "INDICES"
    return "DERIVED"


def _comparison_class(node: ast.AST) -> str:
    attr = _full_attr_name(node)
    if attr == "rasp.Comparison.EQ":
        return "EQ"
    if attr is not None and attr.split(".")[-1] in _ORDER_COMPARISONS:
        return "ORDER"
    if attr == "rasp.Comparison.TRUE":
        return "ALL"
    return "CUSTOM"


def _is_identity_lambda(lambda_node: ast.Lambda) -> bool:
    if len(lambda_node.args.args) != 1:
        return False
    arg_name = lambda_node.args.args[0].arg
    return isinstance(lambda_node.body, ast.Name) and lambda_node.body.id == arg_name


def _uses_any_name(node: ast.AST, names: set[str]) -> bool:
    return any(
        isinstance(child, ast.Name) and child.id in names for child in ast.walk(node)
    )


def _is_arithmetic_expr(node: ast.AST) -> bool:
    arithmetic_nodes = (
        ast.BinOp,
        ast.UnaryOp,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.FloorDiv,
        ast.Mod,
        ast.Pow,
        ast.USub,
        ast.UAdd,
    )
    return any(isinstance(child, arithmetic_nodes) for child in ast.walk(node))


def _is_predicate_expr(node: ast.AST) -> bool:
    predicate_nodes = (ast.Compare, ast.BoolOp, ast.And, ast.Or, ast.Not)
    return any(isinstance(child, predicate_nodes) for child in ast.walk(node))


def _classify_lambda_node(
    node: ast.AST,
    *,
    arity: int,
    left_kind: str | None,
    right_kind: str | None,
) -> str:
    if not isinstance(node, ast.Lambda):
        return "CUSTOM"
    if len(node.args.args) != arity:
        return "CUSTOM"
    arg_names = {arg.arg for arg in node.args.args}
    if arity == 1:
        if not _uses_any_name(node.body, arg_names):
            return "CONST"
        if _is_identity_lambda(node):
            return "IDENTITY"
        if _is_predicate_expr(node.body):
            return "UNARY_PRED"
        if _is_arithmetic_expr(node.body):
            return "UNARY_ARITH"
        return "CUSTOM"
    if isinstance(node.body, ast.IfExp):
        return "INDEX_ROUTING" if "INDICES" in {left_kind, right_kind} else "COND"
    if "INDICES" in {left_kind, right_kind}:
        return "INDEX_ROUTING"
    if _is_predicate_expr(node.body):
        return "BINARY_PRED"
    if _is_arithmetic_expr(node.body):
        return "BINARY_ARITH"
    return "CUSTOM"


class _CanonicalTransformer(ast.NodeTransformer):
    def __init__(
        self,
        *,
        function_name_map: Mapping[str, str],
        skeleton_mode: bool,
    ) -> None:
        self._function_name_map = dict(function_name_map)
        self._skeleton_mode = bool(skeleton_mode)
        self._scope_stack: list[dict[str, str]] = []
        self._arg_counts: list[int] = []

    def _scope(self) -> dict[str, str]:
        return self._scope_stack[-1]

    def _next_arg_name(self) -> str:
        count = self._arg_counts[-1]
        self._arg_counts[-1] = count + 1
        return f"arg{count}"

    def _next_local_name(self) -> str:
        scope = self._scope()
        next_index = sum(1 for value in scope.values() if value.startswith("v"))
        return f"v{next_index}"

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        function_copy = copy.deepcopy(node)
        function_copy.decorator_list = []
        function_copy.returns = None
        function_copy.type_comment = None
        function_copy.name = self._function_name_map.get(node.name, "fn")
        self._scope_stack.append({})
        self._arg_counts.append(0)
        function_copy.args = self.visit(function_copy.args)
        function_copy.body = [
            self.visit(statement) for statement in _strip_docstring(function_copy.body)
        ]
        self._arg_counts.pop()
        self._scope_stack.pop()
        return function_copy

    def visit_arguments(self, node: ast.arguments) -> ast.AST:
        arguments_copy = copy.deepcopy(node)
        arguments_copy.posonlyargs = [
            self.visit(arg) for arg in arguments_copy.posonlyargs
        ]
        arguments_copy.args = [self.visit(arg) for arg in arguments_copy.args]
        arguments_copy.kwonlyargs = [
            self.visit(arg) for arg in arguments_copy.kwonlyargs
        ]
        if arguments_copy.vararg is not None:
            arguments_copy.vararg = self.visit(arguments_copy.vararg)
        if arguments_copy.kwarg is not None:
            arguments_copy.kwarg = self.visit(arguments_copy.kwarg)
        arguments_copy.defaults = [
            self.visit(default) for default in arguments_copy.defaults
        ]
        arguments_copy.kw_defaults = [
            None if default is None else self.visit(default)
            for default in arguments_copy.kw_defaults
        ]
        return arguments_copy

    def visit_arg(self, node: ast.arg) -> ast.AST:
        arg_copy = copy.deepcopy(node)
        mapped = self._next_arg_name()
        self._scope()[node.arg] = mapped
        arg_copy.arg = mapped
        arg_copy.annotation = None
        return arg_copy

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if not self._scope_stack:
            return node
        if node.id in self._function_name_map:
            return _copy_name(node, self._function_name_map[node.id])
        scope = self._scope()
        if isinstance(node.ctx, ast.Store):
            if node.id not in scope:
                scope[node.id] = self._next_local_name()
            return _copy_name(node, scope[node.id])
        if node.id in scope:
            return _copy_name(node, scope[node.id])
        return node

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if isinstance(node.value, str):
            return ast.copy_location(ast.Constant(value="STR"), node)
        if isinstance(node.value, (int, float, complex)):
            return ast.copy_location(ast.Constant(value=0), node)
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        call_copy = self.generic_visit(copy.deepcopy(node))
        if _is_named_call(call_copy):
            assert isinstance(call_copy.func, ast.Attribute)
            return ast.copy_location(call_copy.func.value, call_copy)
        if not self._skeleton_mode:
            return call_copy
        if _is_rasp_call(call_copy, "Map") and call_copy.args:
            call_copy.args[0] = ast.Constant(
                value=_classify_lambda_node(
                    call_copy.args[0],
                    arity=1,
                    left_kind=None,
                    right_kind=None,
                )
            )
            return call_copy
        if _is_rasp_call(call_copy, "SequenceMap") and len(call_copy.args) >= 3:
            left_kind = _expr_kind(call_copy.args[1])
            right_kind = _expr_kind(call_copy.args[2])
            call_copy.args[0] = ast.Constant(
                value=_classify_lambda_node(
                    call_copy.args[0],
                    arity=2,
                    left_kind=left_kind,
                    right_kind=right_kind,
                )
            )
            return call_copy
        if _is_rasp_call(call_copy, "LinearSequenceMap"):
            call_copy.func = ast.Attribute(
                value=ast.Name(id="rasp", ctx=ast.Load()),
                attr="SequenceMap",
                ctx=ast.Load(),
            )
            if len(call_copy.args) >= 2:
                call_copy.args = [
                    ast.Constant(value="BINARY_ARITH"),
                    call_copy.args[0],
                    call_copy.args[1],
                ]
            return call_copy
        if _is_rasp_call(call_copy, "Select") and len(call_copy.args) >= 3:
            call_copy.args[2] = ast.Constant(value=_comparison_class(call_copy.args[2]))
            return call_copy
        return call_copy


def _function_name_map(bundle: ProgramSourceBundle) -> dict[str, str]:
    mapping = {bundle.main_function_name: "root"}
    helper_names = sorted(
        function_name
        for function_name, _function in bundle.functions
        if function_name != bundle.main_function_name
    )
    for index, function_name in enumerate(helper_names):
        mapping[function_name] = f"helper{index}"
    return mapping


def _normalized_function_dump(
    function: ast.FunctionDef,
    *,
    function_name_map: Mapping[str, str],
    skeleton_mode: bool,
) -> str:
    transformed = _CanonicalTransformer(
        function_name_map=function_name_map,
        skeleton_mode=skeleton_mode,
    ).visit(copy.deepcopy(function))
    return ast.dump(
        ast.fix_missing_locations(transformed),
        annotate_fields=False,
        include_attributes=False,
    )


def _template_key(bundle: ProgramSourceBundle) -> str:
    name_map = _function_name_map(bundle)
    return "\n".join(
        _normalized_function_dump(
            function,
            function_name_map=name_map,
            skeleton_mode=False,
        )
        for _function_name, function in bundle.functions
    )


def _skeleton_key(bundle: ProgramSourceBundle) -> str:
    name_map = _function_name_map(bundle)
    return "\n".join(
        _normalized_function_dump(
            function,
            function_name_map=name_map,
            skeleton_mode=True,
        )
        for _function_name, function in bundle.functions
    )


def _helper_hashes(bundle: ProgramSourceBundle) -> tuple[str, ...]:
    name_map = _function_name_map(bundle)
    hashes = []
    for function_name, function in bundle.functions:
        if function_name == bundle.main_function_name:
            continue
        hashes.append(
            _sha256_short(
                _normalized_function_dump(
                    function,
                    function_name_map=name_map,
                    skeleton_mode=False,
                )
            )
        )
    return tuple(sorted(hashes))


class _PrimitiveCollector(ast.NodeVisitor):
    def __init__(self) -> None:
        self.tags: list[str] = []

    def visit_Call(self, node: ast.Call) -> None:
        if _is_rasp_call(node, "Select") and len(node.args) >= 3:
            self.tags.append(
                f"SELECT({_expr_kind(node.args[0])},{_expr_kind(node.args[1])},{_comparison_class(node.args[2])})"
            )
        elif _is_rasp_call(node, "Aggregate"):
            self.tags.append("AGGREGATE")
        elif _is_rasp_call(node, "SelectorWidth"):
            self.tags.append("SELECTOR_WIDTH")
        elif _is_rasp_call(node, "Map") and len(node.args) >= 2:
            self.tags.append(
                "MAP("
                f"{_expr_kind(node.args[1])},"
                f"{_classify_lambda_node(node.args[0], arity=1, left_kind=None, right_kind=None)}"
                ")"
            )
        elif _is_rasp_call(node, "SequenceMap") and len(node.args) >= 3:
            left_kind = _expr_kind(node.args[1])
            right_kind = _expr_kind(node.args[2])
            self.tags.append(
                "SEQUENCEMAP("
                f"{left_kind},"
                f"{right_kind},"
                f"{_classify_lambda_node(node.args[0], arity=2, left_kind=left_kind, right_kind=right_kind)}"
                ")"
            )
        elif _is_rasp_call(node, "LinearSequenceMap") and len(node.args) >= 2:
            self.tags.append(
                f"SEQUENCEMAP({_expr_kind(node.args[0])},{_expr_kind(node.args[1])},BINARY_ARITH)"
            )
        self.generic_visit(node)


def _primitive_tags(bundle: ProgramSourceBundle) -> tuple[str, ...]:
    collector = _PrimitiveCollector()
    for _function_name, function in bundle.functions:
        collector.visit(function)
    return tuple(collector.tags)


def _strip_named_expr(node: ast.AST) -> ast.AST:
    current = node
    while isinstance(current, ast.Call) and _is_named_call(current):
        assert isinstance(current.func, ast.Attribute)
        current = current.func.value
    return current


def _infer_root_operator(bundle: ProgramSourceBundle) -> str:
    function_lookup = dict(bundle.functions)
    root_function = function_lookup.get(bundle.main_function_name)
    if root_function is None:
        return ""
    assignments: dict[str, ast.AST] = {}
    statements = _strip_docstring(root_function.body)
    for statement in statements:
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
            target = statement.targets[0]
            if isinstance(target, ast.Name):
                assignments[target.id] = statement.value
        elif isinstance(statement, ast.AnnAssign) and isinstance(
            statement.target, ast.Name
        ):
            assignments[statement.target.id] = statement.value
        elif isinstance(statement, ast.Return):
            current = _strip_named_expr(statement.value)
            while isinstance(current, ast.Name) and current.id in assignments:
                current = _strip_named_expr(assignments[current.id])
            if isinstance(current, ast.Call):
                attr = _full_attr_name(current.func)
                if attr is not None and attr.startswith("rasp."):
                    return attr.split(".")[-1]
                if isinstance(current.func, ast.Name):
                    return current.func.id
                if isinstance(current.func, ast.Attribute):
                    return current.func.attr
            if isinstance(current, ast.Name):
                return current.id
            return current.__class__.__name__
    return ""


@dataclass(frozen=True)
class ProgramCaseAnalysis:
    """Static analysis of the RASP program of one case."""

    case_id: str
    source: str
    template_hash: str
    template_key: str
    skeleton_hash: str
    skeleton_key: str
    primitive_tags: tuple[str, ...]
    support_hash: str
    support_key: str
    helper_hashes: tuple[str, ...]
    helper_names: tuple[str, ...]
    main_function_name: str
    root_path: str
    root_operator: str = ""
    is_map_only: bool = False

    @property
    def source_label(self) -> str:
        return SOURCE_LABELS[self.source]

    @property
    def primitive_set(self) -> tuple[str, ...]:
        return tuple(sorted(set(self.primitive_tags)))

    @property
    def source_path(self) -> str:
        return self.root_path


def analyze_interpbench_case(case_id: str) -> ProgramCaseAnalysis:
    bundle = load_program_source_bundle(str(case_id))
    primitive_tags = _primitive_tags(bundle)
    return ProgramCaseAnalysis(
        case_id=str(case_id),
        source=bundle.source,
        template_hash=_sha256_short(_template_key(bundle)),
        template_key=_template_key(bundle),
        skeleton_hash=_sha256_short(_skeleton_key(bundle)),
        skeleton_key=_skeleton_key(bundle),
        primitive_tags=primitive_tags,
        support_hash=_sha256_short(bundle.support_key) if bundle.support_key else "",
        support_key=bundle.support_key,
        helper_hashes=_helper_hashes(bundle),
        helper_names=tuple(
            sorted(
                function_name
                for function_name, _function in bundle.functions
                if function_name != bundle.main_function_name
            )
        ),
        main_function_name=bundle.main_function_name,
        root_path=bundle.root_path,
        root_operator=_infer_root_operator(bundle),
        is_map_only=bool(primitive_tags)
        and all(primitive_tag.startswith("MAP(") for primitive_tag in primitive_tags),
    )


def analyze_interpbench_cases(case_ids: Sequence[str]) -> list[ProgramCaseAnalysis]:
    """Analyze each case in ``case_ids`` in order."""
    return [analyze_interpbench_case(case_id) for case_id in case_ids]


def template_groups(
    analyses: Sequence[ProgramCaseAnalysis],
) -> dict[str, tuple[str, ...]]:
    """Group case IDs by the hash of their normalized program template."""
    grouped: dict[str, list[str]] = defaultdict(list)
    for analysis in analyses:
        grouped[analysis.template_hash].append(analysis.case_id)
    return {
        template_hash: tuple(sorted(case_ids, key=case_sort_key))
        for template_hash, case_ids in grouped.items()
    }


def skeleton_groups(
    analyses: Sequence[ProgramCaseAnalysis],
) -> dict[str, tuple[str, ...]]:
    """Group case IDs by the hash of their program skeleton.

    A skeleton replaces the lambdas and comparisons of a program template with coarse classes.
    """
    grouped: dict[str, list[str]] = defaultdict(list)
    for analysis in analyses:
        grouped[analysis.skeleton_hash].append(analysis.case_id)
    return {
        skeleton_hash: tuple(sorted(case_ids, key=case_sort_key))
        for skeleton_hash, case_ids in grouped.items()
    }


class _UnionFind:
    def __init__(self, items: Iterable[str]) -> None:
        self.parent = {item: item for item in items}

    def find(self, item: str) -> str:
        parent = self.parent[item]
        if parent != item:
            parent = self.find(parent)
            self.parent[item] = parent
        return parent

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def build_leakage_group_ids(
    analyses: Sequence[ProgramCaseAnalysis],
    *,
    case_to_exact_circuit_class: Mapping[str, str],
    role_preserving_isomorphic_exact_class_pairs: Sequence[tuple[str, str]] = (),
    certified_behavior_pairs: Sequence[tuple[str, str]] = (),
) -> dict[str, str]:
    """Map each case ID to the representative case ID of its group of related cases.

    Two cases are related when any of the following holds:

    - Their programs have the same template or the same skeleton.
    - Their behavior is proven equivalent.
    - Their labeled circuits are identical.
    - Their circuits are isomorphic with matching node roles.

    The groups are the connected components of this relation.
    """
    case_ids = [analysis.case_id for analysis in analyses]
    uf = _UnionFind(case_ids)
    for members in template_groups(analyses).values():
        if members:
            leader = members[0]
            for other in members[1:]:
                uf.union(leader, other)
    for members in skeleton_groups(analyses).values():
        if members:
            leader = members[0]
            for other in members[1:]:
                uf.union(leader, other)
    for left_case_id, right_case_id in certified_behavior_pairs:
        if left_case_id not in uf.parent or right_case_id not in uf.parent:
            raise KeyError(
                "A pair of cases with proven equal behavior references a case outside the split: "
                f"{left_case_id!r}, {right_case_id!r}."
            )
        uf.union(left_case_id, right_case_id)
    by_exact: dict[str, list[str]] = defaultdict(list)
    for case_id in case_ids:
        by_exact[str(case_to_exact_circuit_class[case_id])].append(case_id)
    for members in by_exact.values():
        ordered = sorted(members, key=case_sort_key)
        leader = ordered[0]
        for other in ordered[1:]:
            uf.union(leader, other)
    for (
        left_exact_class,
        right_exact_class,
    ) in role_preserving_isomorphic_exact_class_pairs:
        left_members = sorted(
            by_exact.get(str(left_exact_class), []),
            key=case_sort_key,
        )
        right_members = sorted(
            by_exact.get(str(right_exact_class), []),
            key=case_sort_key,
        )
        if not left_members or not right_members:
            continue
        uf.union(left_members[0], right_members[0])
    components: dict[str, list[str]] = defaultdict(list)
    for case_id in case_ids:
        components[uf.find(case_id)].append(case_id)
    case_to_group: dict[str, str] = {}
    for members in components.values():
        representative = sorted(members, key=case_sort_key)[0]
        for case_id in members:
            case_to_group[case_id] = representative
    return case_to_group


@dataclass(frozen=True)
class StructuralProgramFold:
    """One fold of grouped cross-validation."""

    fold_index: int
    train_case_ids: tuple[str, ...]
    val_case_ids: tuple[str, ...]
    train_group_ids: tuple[str, ...]
    val_group_ids: tuple[str, ...]
    diagnostics: dict[str, object]

    def to_dict(self) -> dict[str, object]:
        return {
            "fold_index": int(self.fold_index),
            "train_case_ids": list(self.train_case_ids),
            "val_case_ids": list(self.val_case_ids),
            "train_group_ids": list(self.train_group_ids),
            "val_group_ids": list(self.val_group_ids),
            "diagnostics": dict(self.diagnostics),
        }


@dataclass(frozen=True)
class StructuralProgramSplitManifest:
    """Held-out cases and grouped cross-validation folds of the evaluation split."""

    benchmark: str
    version: int
    n_folds: int
    trainval_case_ids: tuple[str, ...]
    test_case_ids: tuple[str, ...]
    excluded_case_ids: tuple[str, ...]
    held_out_skeleton_ids: tuple[str, ...]
    case_to_template_group: dict[str, str]
    case_to_skeleton_group: dict[str, str]
    case_to_exact_circuit_class: dict[str, str]
    case_to_behavior_group: dict[str, str]
    case_to_leakage_group: dict[str, str]
    case_to_primitive_seen: dict[str, bool]
    hard_link_edges: tuple[dict[str, str], ...]
    behavior_distance: dict[str, object]
    folds: tuple[StructuralProgramFold, ...]
    diagnostics: dict[str, object]
    dropped_case_ids: tuple[str, ...] = ()
    dropped_case_reason: str = ""
    split_identity_sha256: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "benchmark": self.benchmark,
            "version": int(self.version),
            "n_folds": int(self.n_folds),
            "trainval_case_ids": list(self.trainval_case_ids),
            "test_case_ids": list(self.test_case_ids),
            "excluded_case_ids": list(self.excluded_case_ids),
            "dropped_case_ids": list(self.dropped_case_ids),
            "dropped_case_reason": self.dropped_case_reason,
            "held_out_skeleton_ids": list(self.held_out_skeleton_ids),
            "case_to_template_group": dict(self.case_to_template_group),
            "case_to_skeleton_group": dict(self.case_to_skeleton_group),
            "case_to_exact_circuit_class": dict(self.case_to_exact_circuit_class),
            "case_to_behavior_group": dict(self.case_to_behavior_group),
            "case_to_leakage_group": dict(self.case_to_leakage_group),
            "case_to_primitive_seen": dict(self.case_to_primitive_seen),
            "hard_link_edges": [dict(edge) for edge in self.hard_link_edges],
            "behavior_distance": dict(self.behavior_distance),
            "folds": [fold.to_dict() for fold in self.folds],
            "split_identity_sha256": self.split_identity_sha256,
            "diagnostics": dict(self.diagnostics),
        }


def _source_counts(
    case_ids: Sequence[str],
    analyses_by_case: Mapping[str, ProgramCaseAnalysis],
) -> dict[str, int]:
    counts = {"original": 0, "new": 0}
    for case_id in case_ids:
        counts[analyses_by_case[case_id].source] += 1
    return counts


def _mean(values: Sequence[int]) -> float:
    if not values:
        return 0.0
    return float(sum(values)) / float(len(values))


def _fold_diagnostics(
    *,
    train_case_ids: Sequence[str],
    val_case_ids: Sequence[str],
    train_group_ids: Sequence[str],
    val_group_ids: Sequence[str],
    analyses_by_case: Mapping[str, ProgramCaseAnalysis],
) -> dict[str, object]:
    train_lengths = [
        len(analyses_by_case[case_id].primitive_tags) for case_id in train_case_ids
    ]
    val_lengths = [
        len(analyses_by_case[case_id].primitive_tags) for case_id in val_case_ids
    ]
    return {
        "n_train_leakage_groups": len(train_group_ids),
        "n_val_leakage_groups": len(val_group_ids),
        "n_train_cases": len(train_case_ids),
        "n_val_cases": len(val_case_ids),
        "train_source_counts": _source_counts(train_case_ids, analyses_by_case),
        "val_source_counts": _source_counts(val_case_ids, analyses_by_case),
        "train_primitive_count_mean": _mean(train_lengths),
        "val_primitive_count_mean": _mean(val_lengths),
    }


def _primitive_seen_flags(
    *,
    analyses: Sequence[ProgramCaseAnalysis],
    trainval_case_ids: Sequence[str],
    case_to_leakage_group: Mapping[str, str],
    min_support_groups: int,
) -> dict[str, bool]:
    """Return, for each case, whether every primitive of the case occurs in at least ``min_support_groups`` groups of cross-validation cases."""
    analyses_by_case = {analysis.case_id: analysis for analysis in analyses}
    primitive_support: dict[str, set[str]] = defaultdict(set)
    for case_id in trainval_case_ids:
        group_id = case_to_leakage_group[case_id]
        for primitive in analyses_by_case[case_id].primitive_set:
            primitive_support[primitive].add(group_id)
    seen_primitives = {
        primitive
        for primitive, groups in primitive_support.items()
        if len(groups) >= int(min_support_groups)
    }
    return {
        analysis.case_id: bool(set(analysis.primitive_set))
        and set(analysis.primitive_set) <= seen_primitives
        for analysis in analyses
    }


def _normalize_case_id_sequence(case_ids: Sequence[object]) -> tuple[str, ...]:
    return tuple(
        sorted(
            {str(case_id).strip() for case_id in case_ids if str(case_id).strip()},
            key=case_sort_key,
        )
    )


def structural_program_split_record_identity_sha256(
    record: Mapping[str, object],
) -> str:
    """Return the SHA-256 identifier of a split record, computed without its ``split_identity_sha256`` field."""
    payload = dict(record)
    payload.pop("split_identity_sha256", None)
    canonical_payload = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(canonical_payload).hexdigest()


def _validated_split_spec(
    split_spec: Mapping[str, object],
) -> tuple[dict[str, object], tuple[str, ...], tuple[str, ...]]:
    payload = dict(split_spec)
    expected_fields = {
        "name",
        "version",
        "benchmark",
        "canonicalizer_version",
        "n_folds",
        "min_primitive_support_groups",
        "fold_assignment",
        "held_out_case_ids",
        "dropped_case_ids",
        "dropped_case_reason",
        "behavior_distance",
        "notes",
    }
    if set(payload) != expected_fields:
        missing = sorted(expected_fields - set(payload))
        extra = sorted(set(payload) - expected_fields)
        raise ValueError(
            f"Split specification has the wrong fields: missing={missing}, extra={extra}."
        )
    if int(payload.get("version", 0)) != STRUCTURAL_SPLIT_SPEC_VERSION:
        raise ValueError(
            f"Expected split specification version {STRUCTURAL_SPLIT_SPEC_VERSION}."
        )
    if payload.get("benchmark") != "interpbench":
        raise ValueError("Split specification benchmark must be 'interpbench'.")
    if (
        int(payload.get("canonicalizer_version", 0))
        != STRUCTURAL_SPLIT_CANONICALIZER_VERSION
    ):
        raise ValueError(
            "Split specification canonicalizer_version does not match the code."
        )
    if int(payload.get("n_folds", 0)) != 5:
        raise ValueError("Expected n_folds to be 5.")
    min_support_groups = payload.get("min_primitive_support_groups")
    if (
        isinstance(min_support_groups, bool)
        or not isinstance(min_support_groups, int)
        or min_support_groups <= 0
    ):
        raise ValueError("min_primitive_support_groups must be a positive integer.")
    raw_held_out = payload.get("held_out_case_ids")
    if not isinstance(raw_held_out, Sequence) or isinstance(raw_held_out, (str, bytes)):
        raise TypeError("Split specification held_out_case_ids must be a sequence.")
    held_out_case_ids = _normalize_case_id_sequence(raw_held_out)
    if len(held_out_case_ids) != 16:
        raise ValueError("Expected exactly 16 held-out cases.")
    original_case_ids, additional_case_ids = canonical_interpbench_case_ids_by_source(
        include_ioi=False
    )
    canonical_case_ids = {*original_case_ids, *additional_case_ids}
    if payload.get("fold_assignment") != {
        "strategy": FOLD_ASSIGNMENT_BEHAVIOR_BALANCED,
        "reference": "",
        "reference_fold_case_ids": [[], [], [], [], []],
    }:
        raise ValueError(
            f"Expected fold_assignment strategy {FOLD_ASSIGNMENT_BEHAVIOR_BALANCED!r} without a reference split."
        )
    unknown_held_out = sorted(
        set(held_out_case_ids) - canonical_case_ids,
        key=case_sort_key,
    )
    if unknown_held_out:
        raise ValueError(
            "Every held-out case must be a known InterpBench or "
            f"AdditionalTracrBench case, got {unknown_held_out}."
        )
    behavior = payload.get("behavior_distance")
    if not isinstance(behavior, Mapping):
        raise TypeError("Split specification must define behavior_distance.")
    expected_behavior = {
        "protocol_version": BEHAVIOR_DISTANCE_PROTOCOL_VERSION,
        "sample_size": BEHAVIOR_DISTANCE_SAMPLE_SIZE,
        "stability_prefix_size": BEHAVIOR_DISTANCE_STABILITY_PREFIX_SIZE,
        "family_wise_alpha": BEHAVIOR_DISTANCE_FAMILY_WISE_ALPHA,
    }
    for key, expected in expected_behavior.items():
        if behavior.get(key) != expected:
            raise ValueError(
                f"Split specification behavior_distance.{key} must equal {expected!r}."
            )
    seed = behavior.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(
            "Split specification behavior_distance.seed must be an integer."
        )
    raw_dropped = payload.get("dropped_case_ids")
    if not isinstance(raw_dropped, Sequence) or isinstance(raw_dropped, (str, bytes)):
        raise TypeError("Split specification dropped_case_ids must be a sequence.")
    dropped_case_ids = _normalize_case_id_sequence(raw_dropped)
    unknown_dropped = sorted(
        set(dropped_case_ids) - canonical_case_ids, key=case_sort_key
    )
    if unknown_dropped:
        raise ValueError(
            "Every dropped case must be a known InterpBench or "
            f"AdditionalTracrBench case, got {unknown_dropped}."
        )
    dropped_held_out = sorted(
        set(dropped_case_ids) & set(held_out_case_ids),
        key=case_sort_key,
    )
    if dropped_held_out:
        raise ValueError(
            f"A held-out evaluation case cannot be dropped, got {dropped_held_out}."
        )
    dropped_reason = payload.get("dropped_case_reason")
    if not isinstance(dropped_reason, str):
        raise TypeError("Split specification dropped_case_reason must be a string.")
    if bool(dropped_case_ids) != bool(dropped_reason.strip()):
        raise ValueError(
            "dropped_case_ids and dropped_case_reason must either both be empty "
            "or both be set."
        )
    return payload, held_out_case_ids, dropped_case_ids


def retained_case_ids(dropped_case_ids: Sequence[str] = ()) -> tuple[str, ...]:
    """Return the InterpBench and AdditionalTracrBench case IDs other than the IOI case and ``dropped_case_ids``."""
    original_case_ids, additional_case_ids = canonical_interpbench_case_ids_by_source(
        include_ioi=False
    )
    dropped = {str(case_id) for case_id in dropped_case_ids}
    return tuple(
        case_id
        for case_id in (*original_case_ids, *additional_case_ids)
        if case_id not in dropped
    )


def _ordered_pair_id(left_case_id: str, right_case_id: str) -> str:
    left, right = sorted((str(left_case_id), str(right_case_id)), key=case_sort_key)
    return f"{left}|{right}"


def _certified_behavior_pairs(
    report: BehaviorDistanceReport,
) -> tuple[tuple[str, str], ...]:
    return tuple(
        (pair.left_case_id, pair.right_case_id)
        for pair in report.pairs.values()
        if pair.certified_zero
    )


def _behavior_group_ids(
    case_ids: Sequence[str],
    certified_pairs: Sequence[tuple[str, str]],
) -> dict[str, str]:
    uf = _UnionFind(case_ids)
    for left_case_id, right_case_id in certified_pairs:
        uf.union(left_case_id, right_case_id)
    components: dict[str, list[str]] = defaultdict(list)
    for case_id in case_ids:
        components[uf.find(case_id)].append(case_id)
    result: dict[str, str] = {}
    for members in components.values():
        representative = min(members, key=case_sort_key)
        for case_id in members:
            result[case_id] = representative
    return result


def _hard_link_edges(
    *,
    analyses: Sequence[ProgramCaseAnalysis],
    case_to_exact_circuit_class: Mapping[str, str],
    role_preserving_isomorphic_exact_class_pairs: Sequence[tuple[str, str]],
    certified_behavior_pairs: Sequence[tuple[str, str]],
) -> tuple[dict[str, str], ...]:
    edges: set[tuple[str, str, str]] = set()

    def add_group(relation: str, members: Sequence[str]) -> None:
        ordered = sorted(set(members), key=case_sort_key)
        if not ordered:
            return
        for other in ordered[1:]:
            edges.add((relation, ordered[0], other))

    for members in template_groups(analyses).values():
        add_group("source_template", members)
    for members in skeleton_groups(analyses).values():
        add_group("source_skeleton", members)
    exact_members: dict[str, list[str]] = defaultdict(list)
    for case_id, exact_class_id in case_to_exact_circuit_class.items():
        exact_members[str(exact_class_id)].append(case_id)
    for members in exact_members.values():
        add_group("exact_promoted_circuit", members)
    for (
        left_exact_class,
        right_exact_class,
    ) in role_preserving_isomorphic_exact_class_pairs:
        left_members = sorted(exact_members[str(left_exact_class)], key=case_sort_key)
        right_members = sorted(exact_members[str(right_exact_class)], key=case_sort_key)
        edges.add(
            ("role_preserving_circuit_isomorphism", left_members[0], right_members[0])
        )
    for left_case_id, right_case_id in certified_behavior_pairs:
        left, right = sorted((left_case_id, right_case_id), key=case_sort_key)
        edges.add(("certified_behavior_zero", left, right))
    return tuple(
        {
            "relation": relation,
            "left_case_id": left_case_id,
            "right_case_id": right_case_id,
        }
        for relation, left_case_id, right_case_id in sorted(
            edges,
            key=lambda edge: (
                edge[0],
                case_sort_key(edge[1]),
                case_sort_key(edge[2]),
            ),
        )
    )


def _pair_similarity(
    pairs: Mapping[str, BehaviorPairDistance],
    left_case_id: str,
    right_case_id: str,
) -> float:
    if left_case_id == right_case_id:
        return 1.0
    return float(pairs[_ordered_pair_id(left_case_id, right_case_id)].similarity)


def _assign_leakage_groups_to_folds(
    *,
    trainval_groups: Mapping[str, Sequence[str]],
    behavior_pairs: Mapping[str, BehaviorPairDistance],
    n_folds: int,
) -> tuple[tuple[str, ...], ...]:
    trainval_case_ids = tuple(
        sorted(
            {case_id for members in trainval_groups.values() for case_id in members},
            key=case_sort_key,
        )
    )
    if len(trainval_groups) < n_folds:
        raise ValueError(
            f"Cannot build {n_folds} folds from {len(trainval_groups)} "
            "groups of related cases."
        )
    group_soft_weight = {
        group_id: sum(
            _pair_similarity(behavior_pairs, left_case_id, right_case_id)
            for left_case_id in sorted(trainval_groups[group_id], key=case_sort_key)
            for right_case_id in trainval_case_ids
            if right_case_id not in trainval_groups[group_id]
        )
        for group_id in trainval_groups
    }
    ordered_group_ids = sorted(
        trainval_groups,
        key=lambda group_id: (
            -len(trainval_groups[group_id]),
            -group_soft_weight[group_id],
            case_sort_key(group_id),
        ),
    )
    fold_groups: list[list[str]] = [[] for _ in range(n_folds)]
    fold_cases: list[list[str]] = [[] for _ in range(n_folds)]
    for group_id in ordered_group_ids:
        group_cases = sorted(trainval_groups[group_id], key=case_sort_key)

        def candidate_key(fold_index: int) -> tuple[float, ...]:
            projected_counts = [len(cases) for cases in fold_cases]
            projected_counts[fold_index] += len(group_cases)
            within_similarity = sum(
                _pair_similarity(behavior_pairs, left_case_id, right_case_id)
                for left_case_id in group_cases
                for right_case_id in fold_cases[fold_index]
            )
            return (
                float(max(projected_counts) - min(projected_counts)),
                float(projected_counts[fold_index]),
                -within_similarity,
                float(len(fold_groups[fold_index])),
                float(fold_index),
            )

        selected_fold = min(range(n_folds), key=candidate_key)
        fold_groups[selected_fold].append(group_id)
        fold_cases[selected_fold].extend(group_cases)
    return tuple(
        tuple(sorted(group_ids, key=case_sort_key)) for group_ids in fold_groups
    )


def _folds_from_group_assignment(
    *,
    fold_group_ids: Sequence[Sequence[str]],
    trainval_groups: Mapping[str, Sequence[str]],
    analyses_by_case: Mapping[str, ProgramCaseAnalysis],
) -> tuple[StructuralProgramFold, ...]:
    folds: list[StructuralProgramFold] = []
    for fold_index, val_group_ids in enumerate(fold_group_ids):
        train_group_ids = tuple(
            sorted(
                {
                    group_id
                    for other_index, group_ids in enumerate(fold_group_ids)
                    if other_index != fold_index
                    for group_id in group_ids
                },
                key=case_sort_key,
            )
        )
        val_group_ids_tuple = tuple(sorted(val_group_ids, key=case_sort_key))
        val_case_ids = tuple(
            sorted(
                [
                    case_id
                    for group_id in val_group_ids_tuple
                    for case_id in trainval_groups[group_id]
                ],
                key=case_sort_key,
            )
        )
        train_case_ids = tuple(
            sorted(
                [
                    case_id
                    for group_id in train_group_ids
                    for case_id in trainval_groups[group_id]
                ],
                key=case_sort_key,
            )
        )
        folds.append(
            StructuralProgramFold(
                fold_index=fold_index,
                train_case_ids=train_case_ids,
                val_case_ids=val_case_ids,
                train_group_ids=train_group_ids,
                val_group_ids=val_group_ids_tuple,
                diagnostics=_fold_diagnostics(
                    train_case_ids=train_case_ids,
                    val_case_ids=val_case_ids,
                    train_group_ids=train_group_ids,
                    val_group_ids=val_group_ids_tuple,
                    analyses_by_case=analyses_by_case,
                ),
            )
        )
    return tuple(folds)


def build_structural_program_split_manifest(
    analyses: Sequence[ProgramCaseAnalysis],
    *,
    exact_classes: Sequence[ExactCircuitClass],
    split_spec: Mapping[str, object],
    behavior_distance_report: BehaviorDistanceReport,
) -> StructuralProgramSplitManifest:
    """Build the held-out cases and grouped cross-validation folds from precomputed analyses."""
    (
        resolved_split_spec,
        test_case_ids,
        dropped_case_ids,
    ) = _validated_split_spec(split_spec)
    dropped_case_reason = str(resolved_split_spec.get("dropped_case_reason", ""))
    expected_case_ids = retained_case_ids(dropped_case_ids)
    expected_case_set = set(expected_case_ids)
    n_expected_cases = len(expected_case_ids)
    analysis_case_ids = [analysis.case_id for analysis in analyses]
    if (
        len(analysis_case_ids) != n_expected_cases
        or len(set(analysis_case_ids)) != n_expected_cases
        or set(analysis_case_ids) != expected_case_set
    ):
        raise ValueError(
            "Expected program analyses for the 114 InterpBench and AdditionalTracrBench "
            "cases minus the "
            f"{len(dropped_case_ids)} dropped cases."
        )
    analyses_by_case = {analysis.case_id: analysis for analysis in analyses}
    if set(behavior_distance_report.cases) != expected_case_set:
        raise ValueError(
            "Behavior distance report does not cover exactly the cases that are not dropped."
        )
    expected_pair_count = n_expected_cases * (n_expected_cases - 1) // 2
    if (
        len(behavior_distance_report.pairs) != expected_pair_count
        or len(behavior_distance_report.prefix_pairs) != expected_pair_count
    ):
        raise ValueError(
            "Expected the behavior distance report to contain "
            f"{expected_pair_count} case pairs."
        )
    behavior_spec = resolved_split_spec["behavior_distance"]
    assert isinstance(behavior_spec, Mapping)
    if (
        behavior_distance_report.seed != int(behavior_spec["seed"])
        or behavior_distance_report.sample_size != BEHAVIOR_DISTANCE_SAMPLE_SIZE
        or behavior_distance_report.stability_prefix_size
        != BEHAVIOR_DISTANCE_STABILITY_PREFIX_SIZE
        or behavior_distance_report.family_wise_alpha
        != BEHAVIOR_DISTANCE_FAMILY_WISE_ALPHA
    ):
        raise ValueError(
            "Behavior distance report does not match the split specification."
        )

    case_to_template_group = {
        analysis.case_id: analysis.template_hash for analysis in analyses
    }
    case_to_skeleton_group = {
        analysis.case_id: analysis.skeleton_hash for analysis in analyses
    }
    held_out_skeleton_ids = tuple(
        sorted({case_to_skeleton_group[case_id] for case_id in test_case_ids})
    )
    case_to_exact_circuit_class = exact_class_group_ids(exact_classes)
    if set(case_to_exact_circuit_class) != expected_case_set:
        raise ValueError(
            "Exact circuit classes do not cover exactly the cases that are not dropped."
        )
    unlabeled_isomorphic_matches = find_unlabeled_isomorphic_matches(exact_classes)
    role_preserving_pairs = tuple(
        sorted(
            {
                tuple(
                    sorted(
                        (
                            str(match.left_representative),
                            str(match.right_representative),
                        ),
                        key=case_sort_key,
                    )
                )
                for match in unlabeled_isomorphic_matches
                if match.role_preserving_isomorphic
            },
            key=lambda pair: (case_sort_key(pair[0]), case_sort_key(pair[1])),
        )
    )
    certified_behavior_pairs = _certified_behavior_pairs(behavior_distance_report)
    case_to_behavior_group = _behavior_group_ids(
        analysis_case_ids,
        certified_behavior_pairs,
    )
    case_to_leakage_group = build_leakage_group_ids(
        analyses,
        case_to_exact_circuit_class=case_to_exact_circuit_class,
        role_preserving_isomorphic_exact_class_pairs=role_preserving_pairs,
        certified_behavior_pairs=certified_behavior_pairs,
    )
    hard_link_edges = _hard_link_edges(
        analyses=analyses,
        case_to_exact_circuit_class=case_to_exact_circuit_class,
        role_preserving_isomorphic_exact_class_pairs=role_preserving_pairs,
        certified_behavior_pairs=certified_behavior_pairs,
    )

    held_out_leakage_group_ids = {
        case_to_leakage_group[case_id] for case_id in test_case_ids
    }
    excluded_case_ids = tuple(
        sorted(
            [
                case_id
                for case_id in expected_case_ids
                if case_id not in test_case_ids
                and case_to_leakage_group[case_id] in held_out_leakage_group_ids
            ],
            key=case_sort_key,
        )
    )
    trainval_case_ids = tuple(
        case_id
        for case_id in expected_case_ids
        if case_id not in test_case_ids and case_id not in excluded_case_ids
    )
    if not trainval_case_ids:
        raise ValueError(
            "Excluding cases related to held-out cases removed every cross-validation case."
        )
    trainval_groups: dict[str, list[str]] = defaultdict(list)
    for case_id in trainval_case_ids:
        trainval_groups[case_to_leakage_group[case_id]].append(case_id)

    full_assignment = _assign_leakage_groups_to_folds(
        trainval_groups=trainval_groups,
        behavior_pairs=behavior_distance_report.pairs,
        n_folds=5,
    )
    prefix_assignment = _assign_leakage_groups_to_folds(
        trainval_groups=trainval_groups,
        behavior_pairs=behavior_distance_report.prefix_pairs,
        n_folds=5,
    )
    if prefix_assignment != full_assignment:
        raise RuntimeError(
            "Fold assignment differs between the first 4,096 and all 8,192 "
            "behavior samples. Increase the sample size."
        )
    fold_assignment_stability = {
        "applicable": True,
        "prefix_sample_count": BEHAVIOR_DISTANCE_STABILITY_PREFIX_SIZE,
        "full_sample_count": BEHAVIOR_DISTANCE_SAMPLE_SIZE,
        "ordered_group_membership_equal": True,
        "ordered_fold_group_ids": [list(group_ids) for group_ids in full_assignment],
    }
    folds = _folds_from_group_assignment(
        fold_group_ids=full_assignment,
        trainval_groups=trainval_groups,
        analyses_by_case=analyses_by_case,
    )
    min_support_groups = int(resolved_split_spec.get("min_primitive_support_groups", 2))
    case_to_primitive_seen = _primitive_seen_flags(
        analyses=analyses,
        trainval_case_ids=trainval_case_ids,
        case_to_leakage_group=case_to_leakage_group,
        min_support_groups=min_support_groups,
    )
    behavior_groups: dict[str, list[str]] = defaultdict(list)
    for case_id, group_id in case_to_behavior_group.items():
        behavior_groups[group_id].append(case_id)
    behaviorally_equivalent_case_groups = [
        sorted(members, key=case_sort_key)
        for members in behavior_groups.values()
        if len(members) > 1
    ]
    behaviorally_equivalent_case_groups.sort(
        key=lambda members: tuple(case_sort_key(case_id) for case_id in members)
    )
    behavior_record = behavior_distance_report.to_dict()
    diagnostics = {
        "protocol": "fixed_held_out_plus_behavior_weighted_five_fold_cv",
        "identity_schema": "interpbench_corrected_program_split/v4",
        "split_spec_name": str(resolved_split_spec.get("name", "")),
        "split_spec_version": int(resolved_split_spec.get("version", 0)),
        "split_spec_sha256": hashlib.sha256(
            json.dumps(
                resolved_split_spec,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest(),
        "canonicalizer_version": STRUCTURAL_SPLIT_CANONICALIZER_VERSION,
        "n_cases": n_expected_cases,
        "n_published_original_cases": sum(
            1 for case_id in expected_case_ids if _is_original_case(case_id)
        ),
        "n_courtney_cases": sum(
            1 for case_id in expected_case_ids if not _is_original_case(case_id)
        ),
        "n_dropped_cases": len(dropped_case_ids),
        "n_trainval_cases": len(trainval_case_ids),
        "n_test_cases": len(test_case_ids),
        "n_excluded_cases": len(excluded_case_ids),
        "n_exact_circuit_classes": len(exact_classes),
        "n_role_preserving_isomorphic_exact_class_pairs": len(role_preserving_pairs),
        "n_certified_behavior_zero_pairs": len(certified_behavior_pairs),
        "behaviorally_equivalent_case_groups": behaviorally_equivalent_case_groups,
        "held_out_test_leakage_group_ids": sorted(
            held_out_leakage_group_ids,
            key=case_sort_key,
        ),
        "role_preserving_isomorphic_exact_class_pairs": [
            list(pair) for pair in role_preserving_pairs
        ],
        "fold_assignment_stability": fold_assignment_stability,
        "fold_assignment_continuity": {
            "strategy": FOLD_ASSIGNMENT_BEHAVIOR_BALANCED,
            "reference": "",
            "reference_case_count": 0,
            "reference_trainval_case_count": 0,
            "reference_preserved_case_ids": [],
            "reference_moved_cases": [],
            "reference_non_trainval_case_ids": [],
            "new_trainval_case_ids": list(trainval_case_ids),
        },
        "fold_val_group_counts": [len(group_ids) for group_ids in full_assignment],
        "fold_val_case_counts": [len(fold.val_case_ids) for fold in folds],
        "trainval_source_counts": _source_counts(trainval_case_ids, analyses_by_case),
        "test_source_counts": _source_counts(test_case_ids, analyses_by_case),
        "excluded_source_counts": _source_counts(excluded_case_ids, analyses_by_case),
    }
    manifest = StructuralProgramSplitManifest(
        benchmark="interpbench",
        version=STRUCTURAL_SPLIT_RECORD_VERSION,
        n_folds=5,
        trainval_case_ids=trainval_case_ids,
        test_case_ids=test_case_ids,
        excluded_case_ids=excluded_case_ids,
        held_out_skeleton_ids=held_out_skeleton_ids,
        case_to_template_group=case_to_template_group,
        case_to_skeleton_group=case_to_skeleton_group,
        case_to_exact_circuit_class=case_to_exact_circuit_class,
        case_to_behavior_group=case_to_behavior_group,
        case_to_leakage_group=case_to_leakage_group,
        case_to_primitive_seen=case_to_primitive_seen,
        hard_link_edges=hard_link_edges,
        behavior_distance=behavior_record,
        folds=folds,
        diagnostics=diagnostics,
        dropped_case_ids=dropped_case_ids,
        dropped_case_reason=dropped_case_reason,
    )
    return replace(
        manifest,
        split_identity_sha256=structural_program_split_record_identity_sha256(
            manifest.to_dict()
        ),
    )


def _record_case_tuple(record: Mapping[str, object], key: str) -> tuple[str, ...]:
    raw = record.get(key)
    if not isinstance(raw, list) or any(not isinstance(value, str) for value in raw):
        raise TypeError(f"Split record {key} must be a list of strings.")
    values = tuple(raw)
    if len(values) != len(set(values)) or values != tuple(
        sorted(values, key=case_sort_key)
    ):
        raise ValueError(f"Split record {key} must be unique and in case list order.")
    return values


def _record_string_map(
    record: Mapping[str, object],
    key: str,
    *,
    expected_case_ids: set[str],
) -> dict[str, str]:
    raw = record.get(key)
    if not isinstance(raw, Mapping):
        raise TypeError(f"Split record {key} must be a mapping.")
    result = dict(raw)
    if set(result) != expected_case_ids or any(
        not isinstance(case_id, str) or not isinstance(value, str)
        for case_id, value in result.items()
    ):
        raise ValueError(
            f"Split record {key} must map every case that is not dropped to a string."
        )
    return result


def validate_structural_program_split_record(
    record: Mapping[str, object],
    *,
    split_spec: Mapping[str, object] | None = None,
) -> StructuralProgramSplitManifest:
    """Validate a split record against the split specification and return it as a manifest.

    The partitions must be disjoint and cover the cases that are not dropped.
    Together with the dropped cases, they must cover all cases.
    The held-out and dropped cases must match the specification.
    Each cross-validation case must be validation data in exactly one fold, and no fold may split a group of related cases.
    The SHA-256 identifiers of the record and the specification must match, and so must ``canonicalizer_version``.
    The function does not recompute the groups or the behavior distances.
    """
    expected_keys = {
        "benchmark",
        "version",
        "n_folds",
        "trainval_case_ids",
        "test_case_ids",
        "excluded_case_ids",
        "dropped_case_ids",
        "dropped_case_reason",
        "held_out_skeleton_ids",
        "case_to_template_group",
        "case_to_skeleton_group",
        "case_to_exact_circuit_class",
        "case_to_behavior_group",
        "case_to_leakage_group",
        "case_to_primitive_seen",
        "hard_link_edges",
        "behavior_distance",
        "folds",
        "split_identity_sha256",
        "diagnostics",
    }
    if set(record) != expected_keys:
        missing = sorted(expected_keys - set(record))
        extra = sorted(set(record) - expected_keys)
        raise ValueError(
            f"Split record has the wrong fields: missing={missing}, extra={extra}."
        )
    if (
        record.get("benchmark") != "interpbench"
        or record.get("version") != STRUCTURAL_SPLIT_RECORD_VERSION
        or record.get("n_folds") != 5
    ):
        raise ValueError(
            "Split record must be InterpBench version "
            f"{STRUCTURAL_SPLIT_RECORD_VERSION} with five folds."
        )

    trainval_case_ids = _record_case_tuple(record, "trainval_case_ids")
    test_case_ids = _record_case_tuple(record, "test_case_ids")
    excluded_case_ids = _record_case_tuple(record, "excluded_case_ids")
    dropped_case_ids = _record_case_tuple(record, "dropped_case_ids")
    dropped_case_reason = record.get("dropped_case_reason")
    if not isinstance(dropped_case_reason, str):
        raise TypeError("Split record dropped_case_reason must be a string.")
    (
        resolved_split_spec,
        expected_test_case_ids,
        expected_dropped_case_ids,
    ) = _validated_split_spec(
        load_structural_split_spec() if split_spec is None else split_spec
    )
    if dropped_case_ids != expected_dropped_case_ids:
        raise ValueError("Split record dropped cases differ from the specification.")
    original_case_ids, additional_case_ids = canonical_interpbench_case_ids_by_source(
        include_ioi=False
    )
    canonical_case_set = {*original_case_ids, *additional_case_ids}
    expected_case_ids = retained_case_ids(dropped_case_ids)
    expected_case_set = set(expected_case_ids)
    partitions = (set(trainval_case_ids), set(test_case_ids), set(excluded_case_ids))
    if any(
        left & right
        for index, left in enumerate(partitions)
        for right in partitions[index + 1 :]
    ):
        raise ValueError(
            "The cross-validation, held-out, and excluded case sets overlap."
        )
    dropped_case_set = set(dropped_case_ids)
    if dropped_case_set & set().union(*partitions):
        raise ValueError(
            "A dropped case cannot also be a cross-validation, held-out, or excluded case."
        )
    if set().union(*partitions) != expected_case_set:
        raise ValueError(
            "Split record partitions do not cover exactly the cases that are not dropped."
        )
    if dropped_case_set | set().union(*partitions) != canonical_case_set:
        raise ValueError(
            "Split record partitions plus dropped cases do not cover the case list."
        )
    if test_case_ids != expected_test_case_ids:
        raise ValueError("Split record held-out cases differ from the specification.")

    case_to_template_group = _record_string_map(
        record, "case_to_template_group", expected_case_ids=expected_case_set
    )
    case_to_skeleton_group = _record_string_map(
        record, "case_to_skeleton_group", expected_case_ids=expected_case_set
    )
    case_to_exact_circuit_class = _record_string_map(
        record, "case_to_exact_circuit_class", expected_case_ids=expected_case_set
    )
    case_to_behavior_group = _record_string_map(
        record, "case_to_behavior_group", expected_case_ids=expected_case_set
    )
    case_to_leakage_group = _record_string_map(
        record, "case_to_leakage_group", expected_case_ids=expected_case_set
    )
    raw_primitive_seen = record.get("case_to_primitive_seen")
    if not isinstance(raw_primitive_seen, Mapping):
        raise TypeError("Split record case_to_primitive_seen must be a mapping.")
    case_to_primitive_seen = dict(raw_primitive_seen)
    if set(case_to_primitive_seen) != expected_case_set or any(
        not isinstance(value, bool) for value in case_to_primitive_seen.values()
    ):
        raise ValueError(
            "Split record must contain one Boolean primitive flag per case."
        )

    raw_held_out_skeleton_ids = record.get("held_out_skeleton_ids")
    if not isinstance(raw_held_out_skeleton_ids, list) or any(
        not isinstance(value, str) for value in raw_held_out_skeleton_ids
    ):
        raise TypeError("Split record held_out_skeleton_ids must be strings.")
    held_out_skeleton_ids = tuple(raw_held_out_skeleton_ids)

    raw_folds = record.get("folds")
    if not isinstance(raw_folds, list) or len(raw_folds) != 5:
        raise ValueError("Split record must contain exactly five folds.")
    folds: list[StructuralProgramFold] = []
    val_occurrences: Counter[str] = Counter()
    trainval_set = set(trainval_case_ids)
    trainval_group_ids = {
        case_to_leakage_group[case_id] for case_id in trainval_case_ids
    }
    for expected_index, raw_fold in enumerate(raw_folds):
        if not isinstance(raw_fold, Mapping):
            raise TypeError("Every fold must be a mapping.")
        if set(raw_fold) != {
            "fold_index",
            "train_case_ids",
            "val_case_ids",
            "train_group_ids",
            "val_group_ids",
            "diagnostics",
        }:
            raise ValueError("Fold has the wrong fields.")
        if raw_fold.get("fold_index") != expected_index:
            raise ValueError("Fold indices must be ordered zero through four.")
        train_ids = _record_case_tuple(raw_fold, "train_case_ids")
        val_ids = _record_case_tuple(raw_fold, "val_case_ids")
        train_groups = _record_case_tuple(raw_fold, "train_group_ids")
        val_groups = _record_case_tuple(raw_fold, "val_group_ids")
        if (
            set(train_ids) & set(val_ids)
            or set(train_ids) | set(val_ids) != trainval_set
        ):
            raise ValueError("Fold does not partition the cross-validation cases.")
        expected_val_groups = {case_to_leakage_group[case_id] for case_id in val_ids}
        expected_train_groups = {
            case_to_leakage_group[case_id] for case_id in train_ids
        }
        if (
            set(val_groups) != expected_val_groups
            or set(train_groups) != expected_train_groups
            or set(val_groups) & set(train_groups)
            or set(val_groups) | set(train_groups) != trainval_group_ids
        ):
            raise ValueError("Fold splits or mislabels a group of related cases.")
        val_occurrences.update(val_ids)
        fold_diagnostics = raw_fold.get("diagnostics")
        if not isinstance(fold_diagnostics, Mapping):
            raise TypeError("The fold's diagnostics field must be a mapping.")
        folds.append(
            StructuralProgramFold(
                fold_index=expected_index,
                train_case_ids=train_ids,
                val_case_ids=val_ids,
                train_group_ids=train_groups,
                val_group_ids=val_groups,
                diagnostics=dict(fold_diagnostics),
            )
        )
    if set(val_occurrences) != trainval_set or any(
        count != 1 for count in val_occurrences.values()
    ):
        raise ValueError(
            "Every cross-validation case must be validation data in exactly one fold."
        )

    behavior_distance = record.get("behavior_distance")
    hard_link_edges = record.get("hard_link_edges")
    diagnostics = record.get("diagnostics")
    split_identity = record.get("split_identity_sha256")
    if (
        not isinstance(behavior_distance, Mapping)
        or not isinstance(hard_link_edges, list)
        or any(not isinstance(edge, Mapping) for edge in hard_link_edges)
        or not isinstance(diagnostics, Mapping)
        or not isinstance(split_identity, str)
    ):
        raise TypeError(
            "Split record must contain behavior_distance, hard_link_edges, "
            "diagnostics, and split_identity_sha256."
        )
    expected_identity = structural_program_split_record_identity_sha256(record)
    if split_identity != expected_identity:
        raise ValueError(
            "Split record split_identity_sha256 does not match its contents."
        )
    expected_split_spec_sha256 = hashlib.sha256(
        json.dumps(
            resolved_split_spec,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    if (
        diagnostics.get("identity_schema") != "interpbench_corrected_program_split/v4"
        or diagnostics.get("split_spec_name")
        != str(resolved_split_spec.get("name", ""))
        or diagnostics.get("split_spec_version") != STRUCTURAL_SPLIT_SPEC_VERSION
        or diagnostics.get("split_spec_sha256") != expected_split_spec_sha256
        or diagnostics.get("canonicalizer_version")
        != STRUCTURAL_SPLIT_CANONICALIZER_VERSION
    ):
        raise ValueError(
            "Split record was not built from the current split specification "
            "and canonicalizer_version."
        )
    return StructuralProgramSplitManifest(
        benchmark="interpbench",
        version=STRUCTURAL_SPLIT_RECORD_VERSION,
        n_folds=5,
        trainval_case_ids=trainval_case_ids,
        test_case_ids=test_case_ids,
        excluded_case_ids=excluded_case_ids,
        held_out_skeleton_ids=held_out_skeleton_ids,
        case_to_template_group=case_to_template_group,
        case_to_skeleton_group=case_to_skeleton_group,
        case_to_exact_circuit_class=case_to_exact_circuit_class,
        case_to_behavior_group=case_to_behavior_group,
        case_to_leakage_group=case_to_leakage_group,
        case_to_primitive_seen=case_to_primitive_seen,
        hard_link_edges=tuple(dict(edge) for edge in hard_link_edges),
        behavior_distance=dict(behavior_distance),
        folds=tuple(folds),
        diagnostics=dict(diagnostics),
        dropped_case_ids=dropped_case_ids,
        dropped_case_reason=dropped_case_reason,
        split_identity_sha256=split_identity,
    )


def _load_official_ground_truth_circuit_cases(
    case_ids: Sequence[str],
) -> list[CircuitCase]:
    """Build the ground-truth circuit of each case with InterpBench's evaluation code."""
    from mi.data.interpbench import load_interpbench_task
    from mi.data.interpbench_case_adapter import load_interpbench_benchmark_case
    from mi.evaluation.official_interpbench_api import (
        load_official_interpbench_structural_api,
    )
    from mi.evaluation.official_interpbench_evaluation import (
        build_official_interpbench_ground_truth_circuits,
    )

    api = load_official_interpbench_structural_api()
    result: list[CircuitCase] = []
    for case_id in sorted({str(case_id) for case_id in case_ids}, key=case_sort_key):
        task = load_interpbench_task(case_id, device="cpu")
        benchmark_case = load_interpbench_benchmark_case(
            case_id,
            task=task,
        )
        get_correspondence = getattr(benchmark_case, "get_correspondence", None)
        get_ll_gt_circuit = getattr(benchmark_case, "get_ll_gt_circuit", None)
        if not callable(get_correspondence) or not callable(get_ll_gt_circuit):
            raise TypeError(
                f"Case {case_id!r} lacks get_correspondence or get_ll_gt_circuit, "
                "which InterpBench's evaluation requires."
            )
        full_circuit, gt_circuit = build_official_interpbench_ground_truth_circuits(
            case=benchmark_case,
            ll_model=task.model,
            hl_ll_corr=get_correspondence(same_size=False),
            api=api,
        )
        prepared_full = api.prepare_circuit_for_evaluation(full_circuit)
        prepared_gt = api.prepare_circuit_for_evaluation(gt_circuit)
        if not set(prepared_gt.edges).issubset(set(prepared_full.edges)):
            raise ValueError(
                f"Ground-truth circuit of case {case_id!r} has edges outside its full circuit."
            )
        source = resolve_interpbench_case_source(case_id)
        program_name = (
            ADDITIONAL_TRACRBENCH_CASE_ID_TO_TASK_NAME[case_id]
            if source == "courtney"
            else f"case_{case_id}"
        )
        result.append(
            CircuitCase(
                case_id=case_id,
                source="new" if source == "courtney" else "original",
                program_name=program_name,
                edges=tuple(
                    sorted((str(left), str(right)) for left, right in prepared_gt.edges)
                ),
                nodes=tuple(sorted(str(node) for node in prepared_gt.nodes)),
            )
        )
    return result


@functools.lru_cache(maxsize=4)
def _build_staged_structural_program_split_manifest_cached(
    *,
    split_spec_json: str,
    function_identity: tuple[int, ...],
) -> StructuralProgramSplitManifest:
    del function_identity
    split_spec = json.loads(split_spec_json)
    _, held_out_case_ids, dropped_case_ids = _validated_split_spec(split_spec)
    del held_out_case_ids
    # Dropped cases are removed before any analysis.
    case_ids = retained_case_ids(dropped_case_ids)
    with progress_stage(
        "Evaluation split: ground-truth circuits",
        details=f"n_cases={len(case_ids)}",
    ):
        circuit_cases = _load_official_ground_truth_circuit_cases(case_ids)
    with progress_stage(
        "Evaluation split: exact circuit classes",
        details=f"n_cases={len(circuit_cases)}",
    ):
        exact_classes = build_exact_circuit_classes(circuit_cases)
    with progress_stage(
        "Evaluation split: program analyses",
        details=f"n_cases={len(case_ids)}",
    ):
        analyses = analyze_interpbench_cases(case_ids)
    behavior_spec = split_spec["behavior_distance"]
    assert isinstance(behavior_spec, Mapping)
    with progress_stage(
        "Evaluation split: behavior distances",
        details=f"n_cases={len(case_ids)} samples={BEHAVIOR_DISTANCE_SAMPLE_SIZE}",
    ):
        behavior_report = build_behavior_distance_report(
            case_ids,
            seed=int(behavior_spec["seed"]),
        )
    return build_structural_program_split_manifest(
        analyses,
        exact_classes=exact_classes,
        split_spec=split_spec,
        behavior_distance_report=behavior_report,
    )


def build_staged_structural_program_split_manifest() -> StructuralProgramSplitManifest:
    """Build the evaluation split from its specification by analyzing every case that is not dropped."""
    resolved_split_spec = load_structural_split_spec()
    _validated_split_spec(resolved_split_spec)
    return _build_staged_structural_program_split_manifest_cached(
        split_spec_json=json.dumps(
            resolved_split_spec,
            sort_keys=True,
            separators=(",", ":"),
        ),
        function_identity=(
            id(canonical_interpbench_case_ids_by_source),
            id(load_additional_tracrbench_program_source),
            id(_load_official_ground_truth_circuit_cases),
            id(build_exact_circuit_classes),
            id(analyze_interpbench_cases),
            id(build_behavior_distance_report),
            id(build_structural_program_split_manifest),
        ),
    )


def default_staged_structural_case_bank_ids(
    *,
    include_ioi: bool = False,
) -> list[str]:
    """Return the cross-validation and held-out case IDs in case list order.

    With ``include_ioi``, the list also contains the IOI case if its model files are present.
    """
    ordered_case_ids = canonical_interpbench_case_ids(include_ioi=include_ioi)
    ordered_case_ids.extend(ADDITIONAL_TRACRBENCH_CASE_IDS)
    staged_ioi_case_ids = (
        {
            case_id
            for case_id in list_interpbench_case_ids_on_disk(include_ioi=True)
            if is_non_rasp_interpbench_case(case_id)
        }
        if include_ioi
        else set()
    )
    manifest = load_structural_program_split_record()
    maintained_case_ids = set(manifest.trainval_case_ids) | set(manifest.test_case_ids)
    return [
        case_id
        for case_id in ordered_case_ids
        if case_id in maintained_case_ids
        or (
            include_ioi
            and is_non_rasp_interpbench_case(case_id)
            and case_id in staged_ioi_case_ids
        )
    ]


def load_structural_split_spec(split_name: str | None = None) -> dict[str, object]:
    """Load the specification of the evaluation split."""
    resolved, _record_path = structural_split_paths(split_name)
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Expected split specification {resolved} to decode to a dict.")
    canonicalizer_version = int(
        payload.get("canonicalizer_version", STRUCTURAL_SPLIT_CANONICALIZER_VERSION)
    )
    if canonicalizer_version != STRUCTURAL_SPLIT_CANONICALIZER_VERSION:
        raise ValueError(
            f"Split specification {resolved} has canonicalizer_version "
            f"{canonicalizer_version}, but the code expects "
            f"{STRUCTURAL_SPLIT_CANONICALIZER_VERSION}."
        )
    return payload


def load_structural_program_split_record(
    split_name: str | None = None,
) -> StructuralProgramSplitManifest:
    """Load the split record and validate it against its specification."""
    _spec_path, resolved = structural_split_paths(split_name)
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"No split record found at {resolved}. Build it with "
            "scripts/inspect_structural_split.py --build-record."
        ) from exc
    if not isinstance(payload, Mapping):
        raise TypeError(f"Expected split record {resolved} to decode to a mapping.")
    return validate_structural_program_split_record(
        payload, split_spec=load_structural_split_spec(split_name)
    )


def heldout_case_ids(split_name: str | None = None) -> tuple[str, ...]:
    """Return the held-out case IDs of the split record in order."""
    record = load_structural_program_split_record(split_name)
    return tuple(str(case_id) for case_id in record.test_case_ids)
