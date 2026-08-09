"""Constants for official InterpBench runtime artifacts."""

from __future__ import annotations

import re
from typing import Mapping


OFFICIAL_RUNNER_ENTRYPOINT = "run_using_model_loader"
DEFAULT_INTERPBENCH_EVAL_CONTRACT = "paper_16"
OFFICIAL_INTERPBENCH_CASE_SCHEMA_VERSION = 2
OFFICIAL_INTERPBENCH_RUNTIME_OVERLAY_ENV = "MI_INTERPBENCH_RUNTIME_OVERLAY"
OFFICIAL_INTERPBENCH_RUNTIME_OVERLAY_PACKAGES: Mapping[str, str] = {
    "torchtyping": "0.1.5",
    "typeguard": "2.13.3",
}
OFFICIAL_INTERPBENCH_DEPENDENCY_GITLINKS: Mapping[str, str] = {
    "submodules/acdc": "78560d76a2b70010f0d55be27828b190adbb5b81",
    "submodules/auto-circuit": "0b74956bbe472cf961deb8ae0ef574f725daca96",
    "submodules/iit": "ed44cbfa255b543bb2d4da3d193ae97c9715c4f7",
    "submodules/interpbench": "220791e4a9cd29957ed5edfa445e7c09152d7298",
    "submodules/tracr": "98f4910e3966805c83d80eb087c7a4e3328171c6",
}
OFFICIAL_INTERPBENCH_MODEL_REPOSITORY = "cybershiptrooper/InterpBench"
OFFICIAL_INTERPBENCH_HUB_CLIENT_VERSION = "0.26.3"
OFFICIAL_INTERPBENCH_MODEL_REVISION = (
    "a1242a84f8a4d07d1be9a8f5ec710415198016b2"
)
OFFICIAL_INTERPBENCH_MODEL_FILES: Mapping[str, str] = {
    "model": "ll_model.pth",
    "config": "ll_model_cfg.pkl",
}
OFFICIAL_INTERPBENCH_MODEL_SHA256_BY_CASE: Mapping[
    str, Mapping[str, str]
] = {
    "3": {
        "model": "9547de7c5791385319478ab1cdad900ea2e7de6496219b635c9f06ab11f5ae44",
        "config": "cbb826d37f9983a082dc667cbe0c4e01929815a77d18ff934327f6cf54c35e6c",
    },
    "4": {
        "model": "1fba759b76781b164f700c5107b30d84dcc09b6c167943c143382e6a0514febe",
        "config": "0ea875b100ba7c7d262e7b387c4f9fae70d2581aeb09ae768977cc54972a9c12",
    },
    "8": {
        "model": "ddb4db579c13e1bf510ead6a01c343582eedff2f1d799f4d733d72f5f9da50ab",
        "config": "db76917a80935813594508b1d79b7a0836a20daf67e263161432430b095fd111",
    },
    "11": {
        "model": "a41cb79a8e02c54fdc55b604a45511145587db2a2d7b68e2712f4cb00e98682c",
        "config": "a8e5809cf449449c4551be0b5808e9d5886ea09f79c7eb0403bf2432bc5c3148",
    },
    "13": {
        "model": "ef7e1c8effd58e4fdb7c05e6a0117048ef32ef0eb82ec2ee2b727e32ac164f79",
        "config": "12e9924e5c037c5866059ec5b4f59311e6a8d9c15481600cf7b8d119d7830856",
    },
    "18": {
        "model": "3c91d2a8f711a06a751e83c74b5832ef145faef15b58e2c4e4de7da2ba88878b",
        "config": "7ebb30c87093f0b87f9e08a103ad651aeacc3098e6d04f2fa546f4319c7eb9a7",
    },
    "19": {
        "model": "6d8369ae29947464bd222023f62f45e6bc4575684e82a3e0ca91b1a1602c46e4",
        "config": "ec7cf21b18f4d89acee932d53fa4850ac823391a9e6803aa1d2df33407737510",
    },
    "20": {
        "model": "297adf5288ab9679ae415b9e266c53184599d873c9988db4f3e4609b9639576c",
        "config": "7658e835f3b4f2a85514e32f2f8631afd4082bcacc4b815fc6a839ab5d305f01",
    },
    "21": {
        "model": "42e739d16ee075d148c5b8a65b71422da53b90a32d706821708240c75124e4af",
        "config": "0199972dece30ed03433dd2e1cb712e7e718d94ff3cd4e2ca9c662253dc9f495",
    },
    "26": {
        "model": "a9b59dc52ca9646686fd655e023eaad45a957ae04ed286931b1ccc33ec69eebb",
        "config": "deffea39e4d8138964caedbe894d912025ba88a04e1c18ef53c3f64a34150bc7",
    },
    "29": {
        "model": "cd88584809cd73dd104886f5ed9e3a76af24b6e945bfb11296771f3be64a8b1e",
        "config": "edc9a895cfc4e1b4ea0c31a60acb7042d470c0ffa13659c65c982f2edfee1d07",
    },
    "33": {
        "model": "8646ac414b144961c078e16a3ebfb4f393c8323e06d803cb64fe4d73d7fc8712",
        "config": "552f3270651c907ede2338d58c36747ed12723e58dd8c622e608db76658532a1",
    },
    "34": {
        "model": "cfbf4094c62a29e588341763153650e352b9dc76e45d2804bca1cf793bff317a",
        "config": "41d7778ce1e44bbfa4c8a607a3f76ca9cfbe06419ae792eaa6fa34c25b275d90",
    },
    "35": {
        "model": "1b84a5b9e947617463f821faebfe8e4fbd8a129dd1e317918baa91961e0740e5",
        "config": "6d3e53bb777b82632cac202937ec2e4367da4b3a6b392a9bc80b12e98ed583c9",
    },
    "36": {
        "model": "0e7c6eb4c74b337978e60b5eb1170a5bea692d41e29c8f2403e55bcca12a4a05",
        "config": "70360b9de5ceec3793501df3819049456d4e717a73bc00a55c93fbfbc7b91b94",
    },
    "37": {
        "model": "b9cf6eba297d324ccc3058a78b3fb6ed43c4d6138aa34d6becada590b5c33248",
        "config": "a9bd9945b2b6abd900dcb97ef71dee66366b6e8edd0c1ec319ae946c3b789389",
    },
}
OFFICIAL_INTERPBENCH_MODEL_CACHE_POLICY: Mapping[str, object] = {
    "name": "pre_materialized_pinned_revision",
    "prematerialization_in_reported_runtime": False,
    "timed_hub_access": "local_files_only",
    "network_access_during_timed_call": False,
}
OFFICIAL_BASELINE_METHOD_LABELS: Mapping[str, str] = {
    "eap": "EAP",
    "eap_ig": "EAP-IG",
    "acdc": "ACDC",
    "subnetwork_probing_nodewise": "Subnetwork Probing (nodewise)",
    "subnetwork_probing_edgewise": "Subnetwork Probing (edgewise)",
}
OFFICIAL_BASELINE_REPORTED_VARIANTS: Mapping[str, str] = {
    "eap": "eap",
    "eap_ig": "eap_ig",
    "acdc": "acdc",
    "subnetwork_probing_nodewise": "nodewise",
    "subnetwork_probing_edgewise": "edgewise",
}
OFFICIAL_RUNNER_CLASS_BY_METHOD: Mapping[str, str] = {
    "eap": "EAPRunner",
    "eap_ig": "EAPRunner",
    "acdc": "ACDCRunner",
    "subnetwork_probing_nodewise": "SPRunner",
    "subnetwork_probing_edgewise": "SPRunner",
}
OFFICIAL_RUNNER_CONFIG_CLASS_BY_METHOD: Mapping[str, str] = {
    "eap": "EAPConfig",
    "eap_ig": "EAPConfig",
    "acdc": "ACDCConfig",
    "subnetwork_probing_nodewise": "SPConfig",
    "subnetwork_probing_edgewise": "SPConfig",
}
SUPPORTED_OFFICIAL_BASELINE_METHODS = tuple(OFFICIAL_BASELINE_METHOD_LABELS)


def require_clean_official_source_checkout(
    source_checkout: object,
    *,
    context: str,
) -> None:
    """Require clean commit, submodule, and source-digest provenance."""
    if not isinstance(source_checkout, Mapping):
        raise ValueError(f"{context} lacks source-checkout provenance.")
    git = source_checkout.get("git")
    if not isinstance(git, Mapping):
        raise ValueError(f"{context} lacks source-checkout provenance.")
    commit = str(git.get("commit", ""))
    if (
        git.get("available") is not True
        or git.get("dirty") is not False
        or git.get("worktree_scope") != "whole_superproject"
        or git.get("untracked_files") != "all"
        or git.get("submodule_status_available") is not True
        or re.fullmatch(r"[0-9a-f]{40}", commit) is None
    ):
        raise ValueError(f"{context} lacks clean source-checkout provenance.")
    source_tree_digest = source_checkout.get("source_tree_digest")
    if not isinstance(source_tree_digest, Mapping) or re.fullmatch(
        r"[0-9a-f]{64}", str(source_tree_digest.get("sha256", ""))
    ) is None:
        raise ValueError(f"{context} lacks source-tree digest provenance.")
    dependency_worktrees = source_checkout.get(
        "official_interpbench_dependency_worktrees"
    )
    if not isinstance(dependency_worktrees, Mapping) or set(
        dependency_worktrees
    ) != set(OFFICIAL_INTERPBENCH_DEPENDENCY_GITLINKS):
        raise ValueError(
            f"{context} lacks exact initialized official InterpBench dependency "
            "worktrees."
        )
    for path, expected_gitlink in OFFICIAL_INTERPBENCH_DEPENDENCY_GITLINKS.items():
        observed = dependency_worktrees.get(path)
        if not isinstance(observed, Mapping) or dict(observed) != {
            "gitlink": expected_gitlink,
            "checkout_commit": expected_gitlink,
            "dirty": False,
            "initialized": True,
        }:
            raise ValueError(
                f"{context} lacks exact initialized official InterpBench dependency "
                f"worktree {path!r}."
            )
