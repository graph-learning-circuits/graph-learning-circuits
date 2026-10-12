from __future__ import annotations

from mi.data.exact_circuit_classes import (
    CircuitCase,
    build_exact_circuit_classes,
    exact_class_group_ids,
)


def make_case(
    case_id: str,
    source: str,
    program_name: str,
    edges: list[tuple[str, str]],
    *,
    nodes: list[str] | None = None,
) -> CircuitCase:
    inferred_nodes = sorted({node for edge in edges for node in edge})
    if nodes is not None:
        inferred_nodes = sorted(nodes)
    return CircuitCase(
        case_id=case_id,
        source=source,
        program_name=program_name,
        edges=tuple(sorted(edges)),
        nodes=tuple(inferred_nodes),
    )


def test_build_exact_circuit_classes_requires_exact_node_and_edge_equality():
    base = make_case(
        "1",
        "original",
        "square-root",
        [("hook_embed", "blocks.0.hook_mlp_in")],
        nodes=["hook_embed", "blocks.0.hook_mlp_in"],
    )
    duplicate = make_case(
        "2",
        "new",
        "make_first_element",
        [("hook_embed", "blocks.0.hook_mlp_in")],
        nodes=["hook_embed", "blocks.0.hook_mlp_in"],
    )
    extra_isolated = make_case(
        "3",
        "original",
        "square-root-with-extra-node",
        [("hook_embed", "blocks.0.hook_mlp_in")],
        nodes=["hook_embed", "blocks.0.hook_mlp_in", "blocks.0.hook_mlp_out"],
    )

    exact_classes = build_exact_circuit_classes([base, duplicate, extra_isolated])

    assert len(exact_classes) == 2
    assert [member.case_id for member in exact_classes[0].members] == ["1", "2"]
    assert [member.case_id for member in exact_classes[1].members] == ["3"]


def test_exact_class_group_ids_maps_members_to_representatives():
    exact_classes = build_exact_circuit_classes(
        [
            make_case("10", "original", "a", [("n1", "n2")]),
            make_case("11", "new", "b", [("n1", "n2")]),
            make_case("12", "original", "c", [("m1", "m2")]),
        ]
    )

    assert exact_class_group_ids(exact_classes) == {
        "10": "10",
        "11": "10",
        "12": "12",
    }
