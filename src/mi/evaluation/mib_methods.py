"""MIB-circuit-track attribution and warm-start helpers.

This module wraps the attribution code used for warm-start caching and exposes
the conversion helpers needed to map EAP-IG-inputs scores into the benchmark's
auto-circuit and native masking formats.
"""

from __future__ import annotations

import contextlib
import time
from functools import partial
from typing import TYPE_CHECKING, Dict, Optional, Tuple

import torch
from torch import Tensor

from mi.utils.progress import (
    progress_log,
    progress_logging_enabled,
    progress_stage,
    safe_len,
)

if TYPE_CHECKING:
    from eap.graph import Graph as EAPGraph
    from transformer_lens import HookedTransformer

# =============================================================================
# EAP Methods
# =============================================================================


def _patch_eap_device(model):
    """Redirect EAP's hardcoded ``device='cuda'`` allocations to the model's device.

    EAP writes the literal string into its ``torch.zeros`` calls, which
    resolves to the current device rather than to wherever the model sits.
    """
    import eap.attribute as attr_module
    import eap.utils as utils_module

    device = next(model.parameters()).device

    original_zeros = torch.zeros

    def patched_zeros(*args, device=None, **kwargs):
        if device == 'cuda' or device == torch.device('cuda'):
            device = next(model.parameters()).device
        return original_zeros(*args, device=device, **kwargs)

    return original_zeros, patched_zeros


def _patch_eap_tokenize_plus(model):
    """Teach EAP's tokenize_plus helper to accept pre-tokenized tensor batches."""
    import eap.attribute as attr_module
    import eap.evaluate as eval_module
    import eap.utils as utils_module
    from transformer_lens.utils import get_attention_mask

    original_utils_tokenize_plus = utils_module.tokenize_plus
    original_attr_tokenize_plus = getattr(attr_module, "tokenize_plus", None)
    original_eval_tokenize_plus = getattr(eval_module, "tokenize_plus", None)

    def patched_tokenize_plus(model, inputs, max_length=None):
        if torch.is_tensor(inputs) or (
            isinstance(inputs, list) and len(inputs) > 0 and torch.is_tensor(inputs[0])
        ):
            tokens = inputs if torch.is_tensor(inputs) else torch.stack(inputs)
            tokens = tokens.to(next(model.parameters()).device)
            attention_mask = get_attention_mask(model.tokenizer, tokens, prepend_bos=False)
            input_lengths = attention_mask.sum(1)
            n_pos = attention_mask.size(1)
            return tokens, attention_mask, input_lengths, n_pos
        return original_utils_tokenize_plus(model, inputs, max_length=max_length)

    utils_module.tokenize_plus = patched_tokenize_plus
    if original_attr_tokenize_plus is not None:
        attr_module.tokenize_plus = patched_tokenize_plus
    if original_eval_tokenize_plus is not None:
        eval_module.tokenize_plus = patched_tokenize_plus

    return (
        original_utils_tokenize_plus,
        original_attr_tokenize_plus,
        original_eval_tokenize_plus,
    )


def _patch_eap_make_hooks_and_matrices(model):
    """Teach EAP's hook accumulator to handle TransformerLens model parallelism."""
    import eap.attribute as attr_module
    import eap.evaluate as eval_module
    import eap.utils as utils_module
    from einops import einsum

    original_utils_make_hooks_and_matrices = utils_module.make_hooks_and_matrices
    original_attr_make_hooks_and_matrices = getattr(attr_module, "make_hooks_and_matrices", None)
    original_eval_make_hooks_and_matrices = getattr(eval_module, "make_hooks_and_matrices", None)

    def patched_make_hooks_and_matrices(model, graph, batch_size: int, n_pos: int, scores):
        separate_activations = model.cfg.use_normalization_before_and_after and scores is None
        if separate_activations:
            activation_difference = torch.zeros(
                (2, batch_size, n_pos, graph.n_forward, model.cfg.d_model),
                device=model.cfg.device,
                dtype=model.cfg.dtype,
            )
        else:
            activation_difference = torch.zeros(
                (batch_size, n_pos, graph.n_forward, model.cfg.d_model),
                device=model.cfg.device,
                dtype=model.cfg.dtype,
            )

        fwd_hooks_clean = []
        fwd_hooks_corrupted = []
        bwd_hooks = []

        def activation_hook(index, activations, hook, add: bool = True):
            acts = activations.detach()
            try:
                if separate_activations:
                    slot = activation_difference[0 if add else 1, :, :, index]
                    if acts.device != slot.device:
                        acts = acts.to(slot.device)
                    slot += acts
                else:
                    slot = activation_difference[:, :, index]
                    if acts.device != slot.device:
                        acts = acts.to(slot.device)
                    if add:
                        slot += acts
                    else:
                        slot -= acts
            except RuntimeError as e:
                print(hook.name, slot.size(), acts.size(), slot.device, acts.device)
                raise e

        def gradient_hook(prev_index, bwd_index, gradients: torch.Tensor, hook):
            grads = gradients.detach()
            try:
                if grads.ndim == 3:
                    grads = grads.unsqueeze(2)
                if grads.device != activation_difference.device:
                    grads = grads.to(activation_difference.device)
                s = einsum(
                    activation_difference[:, :, :prev_index],
                    grads,
                    "batch pos forward hidden, batch pos backward hidden -> forward backward",
                )
                s = s.squeeze(1)
                if scores.device != s.device:
                    s = s.to(scores.device)
                scores[:prev_index, bwd_index] += s
            except RuntimeError as e:
                print(
                    hook.name,
                    activation_difference.size(),
                    activation_difference.device,
                    grads.size(),
                    grads.device,
                )
                raise e

        node = graph.nodes["input"]
        fwd_index = graph.forward_index(node)
        fwd_hooks_corrupted.append((node.out_hook, partial(activation_hook, fwd_index)))
        fwd_hooks_clean.append((node.out_hook, partial(activation_hook, fwd_index, add=False)))

        for layer in range(graph.cfg["n_layers"]):
            node = graph.nodes[f"a{layer}.h0"]
            fwd_index = graph.forward_index(node)
            fwd_hooks_corrupted.append((node.out_hook, partial(activation_hook, fwd_index)))
            fwd_hooks_clean.append((node.out_hook, partial(activation_hook, fwd_index, add=False)))
            prev_index = graph.prev_index(node)
            for i, letter in enumerate("qkv"):
                bwd_index = graph.backward_index(node, qkv=letter)
                bwd_hooks.append((node.qkv_inputs[i], partial(gradient_hook, prev_index, bwd_index)))

            node = graph.nodes[f"m{layer}"]
            fwd_index = graph.forward_index(node)
            bwd_index = graph.backward_index(node)
            prev_index = graph.prev_index(node)
            fwd_hooks_corrupted.append((node.out_hook, partial(activation_hook, fwd_index)))
            fwd_hooks_clean.append((node.out_hook, partial(activation_hook, fwd_index, add=False)))
            bwd_hooks.append((node.in_hook, partial(gradient_hook, prev_index, bwd_index)))

        node = graph.nodes["logits"]
        prev_index = graph.prev_index(node)
        bwd_index = graph.backward_index(node)
        bwd_hooks.append((node.in_hook, partial(gradient_hook, prev_index, bwd_index)))

        return (fwd_hooks_corrupted, fwd_hooks_clean, bwd_hooks), activation_difference

    utils_module.make_hooks_and_matrices = patched_make_hooks_and_matrices
    if original_attr_make_hooks_and_matrices is not None:
        attr_module.make_hooks_and_matrices = patched_make_hooks_and_matrices
    if original_eval_make_hooks_and_matrices is not None:
        eval_module.make_hooks_and_matrices = patched_make_hooks_and_matrices

    return (
        original_utils_make_hooks_and_matrices,
        original_attr_make_hooks_and_matrices,
        original_eval_make_hooks_and_matrices,
    )


def _align_tensor_like(value: Tensor, reference: Tensor) -> Tensor:
    """Align one tensor to another tensor's device and dtype."""
    if value.device != reference.device or value.dtype != reference.dtype:
        return value.to(device=reference.device, dtype=reference.dtype)
    return value


def _patch_eap_evaluate_graph(model):
    """Teach EAP's held-out evaluator to align hook updates on sharded models."""
    import eap.evaluate as eval_module

    original_eval_evaluate_graph = eval_module.evaluate_graph

    def _module_device(module) -> torch.device:
        try:
            return next(module.parameters()).device
        except StopIteration:
            return torch.device(model.cfg.device)

    def patched_evaluate_graph(
        model,
        graph,
        dataloader,
        metrics,
        quiet=False,
        intervention='patching',
        intervention_dataloader=None,
        skip_clean=True,
    ):
        assert model.cfg.use_attn_result, (
            "Model must be configured to use attention result "
            "(model.cfg.use_attn_result)"
        )
        if model.cfg.n_key_value_heads is not None:
            assert model.cfg.ungroup_grouped_query_attention, (
                "Model must be configured to ungroup grouped attention "
                "(model.cfg.ungroup_grouped_attention)"
            )

        assert intervention in ['patching', 'zero', 'mean', 'mean-positional'], (
            f"Invalid intervention: {intervention}"
        )

        if 'mean' in intervention:
            assert intervention_dataloader is not None, (
                "Intervention dataloader must be provided for mean interventions"
            )
            per_position = 'positional' in intervention
            means = eval_module.compute_mean_activations(
                model,
                graph,
                intervention_dataloader,
                per_position=per_position,
            )
            means = means.unsqueeze(0)
            if not per_position:
                means = means.unsqueeze(0)

        graph.prune()

        in_graph_matrix = graph.in_graph.to(device=model.cfg.device, dtype=model.cfg.dtype)

        if graph.neurons_in_graph is not None:
            neuron_matrix = graph.neurons_in_graph.to(
                device=model.cfg.device,
                dtype=model.cfg.dtype,
            )
            node_fully_in_graph = (neuron_matrix.sum(-1) == model.cfg.d_model).to(model.cfg.dtype)
            in_graph_matrix = eval_module.einsum(
                in_graph_matrix,
                node_fully_in_graph,
                'forward backward, forward -> forward backward',
            )
        else:
            neuron_matrix = None

        in_graph_matrix = 1 - in_graph_matrix
        if neuron_matrix is not None:
            neuron_matrix = 1 - neuron_matrix

        if model.cfg.use_normalization_before_and_after:
            attention_head_mask = torch.zeros(
                (graph.n_forward, model.cfg.n_layers),
                device=model.cfg.device,
                dtype=model.cfg.dtype,
            )
            for node in graph.nodes.values():
                if isinstance(node, eval_module.AttentionNode):
                    attention_head_mask[graph.forward_index(node), node.layer] = 1

            non_attention_head_mask = 1 - attention_head_mask.any(-1).to(dtype=model.cfg.dtype)
            attention_biases = torch.stack(
                [block.attn.b_O.to(model.cfg.device) for block in model.blocks]
            )

        def make_input_construction_hook(activation_matrix, in_graph_vector, neuron_matrix):
            def input_construction_hook(activations, hook):
                if model.cfg.use_normalization_before_and_after:
                    activation_differences = activation_matrix[0] - activation_matrix[1]

                    clean_attention_results = eval_module.einsum(
                        activation_matrix[1, :, :, :len(in_graph_vector)],
                        attention_head_mask[:len(in_graph_vector)],
                        'batch pos previous hidden, previous layer -> batch pos layer hidden',
                    )

                    if neuron_matrix is not None:
                        non_attention_update = eval_module.einsum(
                            activation_differences[:, :, :len(in_graph_vector)],
                            neuron_matrix[:len(in_graph_vector)],
                            in_graph_vector,
                            non_attention_head_mask[:len(in_graph_vector)],
                            (
                                'batch pos previous hidden, previous hidden, '
                                'previous ..., previous -> batch pos ... hidden'
                            ),
                        )
                        corrupted_attention_difference = eval_module.einsum(
                            activation_differences[:, :, :len(in_graph_vector)],
                            neuron_matrix[:len(in_graph_vector)],
                            in_graph_vector,
                            attention_head_mask[:len(in_graph_vector)],
                            (
                                'batch pos previous hidden, previous hidden, '
                                'previous ..., previous layer -> batch pos ... layer hidden'
                            ),
                        )
                    else:
                        non_attention_update = eval_module.einsum(
                            activation_differences[:, :, :len(in_graph_vector)],
                            in_graph_vector,
                            non_attention_head_mask[:len(in_graph_vector)],
                            (
                                'batch pos previous hidden, previous ..., '
                                'previous -> batch pos ... hidden'
                            ),
                        )
                        corrupted_attention_difference = eval_module.einsum(
                            activation_differences[:, :, :len(in_graph_vector)],
                            in_graph_vector,
                            attention_head_mask[:len(in_graph_vector)],
                            (
                                'batch pos previous hidden, previous ..., '
                                'previous layer -> batch pos ... layer hidden'
                            ),
                        )

                    if in_graph_vector.ndim == 2:
                        corrupted_attention_results = (
                            clean_attention_results.unsqueeze(2)
                            + corrupted_attention_difference
                        )
                        clean_attention_results += attention_biases.unsqueeze(0).unsqueeze(0)
                        corrupted_attention_results += (
                            attention_biases.unsqueeze(0).unsqueeze(0).unsqueeze(0)
                        )
                    else:
                        corrupted_attention_results = (
                            clean_attention_results + corrupted_attention_difference
                        )
                        clean_attention_results += attention_biases.unsqueeze(0).unsqueeze(0)
                        corrupted_attention_results += attention_biases.unsqueeze(0).unsqueeze(0)

                    update = non_attention_update
                    valid_layers = attention_head_mask[:len(in_graph_vector)].any(0)
                    for i, valid_layer in enumerate(valid_layers):
                        if not valid_layer:
                            break
                        block_device = _module_device(model.blocks[i].ln1_post)
                        if in_graph_vector.ndim == 2:
                            clean_slice = clean_attention_results[:, :, None, i]
                            corrupt_slice = corrupted_attention_results[:, :, :, i]
                        else:
                            clean_slice = clean_attention_results[:, :, i]
                            corrupt_slice = corrupted_attention_results[:, :, i]
                        if clean_slice.device != block_device:
                            clean_slice = clean_slice.to(device=block_device)
                        if corrupt_slice.device != block_device:
                            corrupt_slice = corrupt_slice.to(device=block_device)
                        clean_delta = model.blocks[i].ln1_post(clean_slice)
                        corrupt_delta = model.blocks[i].ln1_post(corrupt_slice)
                        clean_delta = _align_tensor_like(clean_delta, update)
                        corrupt_delta = _align_tensor_like(corrupt_delta, update)
                        update -= clean_delta
                        update += corrupt_delta
                else:
                    activation_differences = activation_matrix
                    if neuron_matrix is not None:
                        update = eval_module.einsum(
                            activation_differences[:, :, :len(in_graph_vector)],
                            neuron_matrix[:len(in_graph_vector)],
                            in_graph_vector,
                            (
                                'batch pos previous hidden, previous hidden, '
                                'previous ... -> batch pos ... hidden'
                            ),
                        )
                    else:
                        update = eval_module.einsum(
                            activation_differences[:, :, :len(in_graph_vector)],
                            in_graph_vector,
                            'batch pos previous hidden, previous ... -> batch pos ... hidden',
                        )
                activations += _align_tensor_like(update, activations)
                return activations

            return input_construction_hook

        def make_input_construction_hooks(activation_differences, in_graph_matrix, neuron_matrix):
            input_construction_hooks = []
            for layer in range(model.cfg.n_layers):
                if (
                    any(
                        graph.nodes[f'a{layer}.h{head}'].in_graph
                        for head in range(model.cfg.n_heads)
                    )
                    and not (
                        neuron_matrix is None
                        and all(
                            parent_edge.in_graph
                            for head in range(model.cfg.n_heads)
                            for parent_edge in graph.nodes[f'a{layer}.h{head}'].parent_edges
                        )
                    )
                ):
                    for i, letter in enumerate('qkv'):
                        node = graph.nodes[f'a{layer}.h0']
                        prev_index = graph.prev_index(node)
                        bwd_index = graph.backward_index(node, qkv=letter, attn_slice=True)
                        input_cons_hook = make_input_construction_hook(
                            activation_differences,
                            in_graph_matrix[:prev_index, bwd_index],
                            neuron_matrix,
                        )
                        input_construction_hooks.append((node.qkv_inputs[i], input_cons_hook))

                if (
                    graph.nodes[f'm{layer}'].in_graph
                    and not (
                        neuron_matrix is None
                        and all(
                            parent_edge.in_graph
                            for parent_edge in graph.nodes[f'm{layer}'].parent_edges
                        )
                    )
                ):
                    node = graph.nodes[f'm{layer}']
                    prev_index = graph.prev_index(node)
                    bwd_index = graph.backward_index(node)
                    input_cons_hook = make_input_construction_hook(
                        activation_differences,
                        in_graph_matrix[:prev_index, bwd_index],
                        neuron_matrix,
                    )
                    input_construction_hooks.append((node.in_hook, input_cons_hook))

            if not (
                neuron_matrix is None
                and all(parent_edge.in_graph for parent_edge in graph.nodes['logits'].parent_edges)
            ):
                node = graph.nodes['logits']
                fwd_index = graph.prev_index(node)
                bwd_index = graph.backward_index(node)
                input_cons_hook = make_input_construction_hook(
                    activation_differences,
                    in_graph_matrix[:fwd_index, bwd_index],
                    neuron_matrix,
                )
                input_construction_hooks.append((node.in_hook, input_cons_hook))

            return input_construction_hooks

        if not isinstance(metrics, list):
            metrics = [metrics]
        results = [[] for _ in metrics]

        dataloader = dataloader if quiet else eval_module.tqdm(dataloader)
        for clean, corrupted, label in dataloader:
            clean_tokens, attention_mask, input_lengths, n_pos = eval_module.tokenize_plus(
                model,
                clean,
            )
            corrupted_tokens, _, _, _ = eval_module.tokenize_plus(model, corrupted)

            (fwd_hooks_corrupted, fwd_hooks_clean, _), activation_difference = (
                eval_module.make_hooks_and_matrices(model, graph, len(clean), n_pos, None)
            )

            input_construction_hooks = make_input_construction_hooks(
                activation_difference,
                in_graph_matrix,
                neuron_matrix,
            )
            with torch.inference_mode():
                if intervention == 'patching':
                    with model.hooks(fwd_hooks_corrupted):
                        corrupted_logits = model(corrupted_tokens, attention_mask=attention_mask)
                else:
                    if 'mean' in intervention:
                        activation_difference += means

                clean_logits = None if skip_clean else model(
                    clean_tokens,
                    attention_mask=attention_mask,
                )

                with model.hooks(fwd_hooks_clean + input_construction_hooks):
                    logits = model(clean_tokens, attention_mask=attention_mask)

            for i, metric in enumerate(metrics):
                r = metric(logits, clean_logits, input_lengths, label).cpu()
                if len(r.size()) == 0:
                    r = r.unsqueeze(0)
                results[i].append(r)

        results = [torch.cat(rs) for rs in results]
        if len(results) == 1:
            results = results[0]
        return results

    eval_module.evaluate_graph = patched_evaluate_graph
    return original_eval_evaluate_graph


@contextlib.contextmanager
def patched_eap_runtime(model: "HookedTransformer", *, patch_backward: bool = False):
    """Patch EAP runtime helpers for model-parallel TransformerLens execution."""
    nnsight_backward = None
    original_backward = None
    if patch_backward:
        try:
            import nnsight

            patched = torch.Tensor.backward
            if hasattr(patched, "__closure__") and patched.__closure__:
                for cell in patched.__closure__:
                    content = cell.cell_contents
                    if callable(content) and content is not patched:
                        original_backward = content
                        break
            if original_backward is not None:
                nnsight_backward = patched
                torch.Tensor.backward = original_backward
        except (ImportError, ValueError):
            pass

    original_zeros, patched_zeros = _patch_eap_device(model)
    torch.zeros = patched_zeros
    (
        original_utils_tokenize_plus,
        original_attr_tokenize_plus,
        original_eval_tokenize_plus,
    ) = _patch_eap_tokenize_plus(model)
    (
        original_utils_make_hooks_and_matrices,
        original_attr_make_hooks_and_matrices,
        original_eval_make_hooks_and_matrices,
    ) = _patch_eap_make_hooks_and_matrices(model)
    original_eval_evaluate_graph = _patch_eap_evaluate_graph(model)

    try:
        yield
    finally:
        torch.zeros = original_zeros
        import eap.attribute as attr_module
        import eap.evaluate as eval_module
        import eap.utils as utils_module

        utils_module.tokenize_plus = original_utils_tokenize_plus
        utils_module.make_hooks_and_matrices = original_utils_make_hooks_and_matrices
        if original_attr_tokenize_plus is not None:
            attr_module.tokenize_plus = original_attr_tokenize_plus
        if original_attr_make_hooks_and_matrices is not None:
            attr_module.make_hooks_and_matrices = original_attr_make_hooks_and_matrices
        if original_eval_tokenize_plus is not None:
            eval_module.tokenize_plus = original_eval_tokenize_plus
        if original_eval_make_hooks_and_matrices is not None:
            eval_module.make_hooks_and_matrices = original_eval_make_hooks_and_matrices
        eval_module.evaluate_graph = original_eval_evaluate_graph
        if nnsight_backward is not None:
            torch.Tensor.backward = nnsight_backward


class _TupleDataLoaderAdapter:
    """Adapter preserving ``len()`` while yielding EAP-compatible tuples."""

    def __init__(self, dataloader, model: Optional["HookedTransformer"] = None):
        self.dataloader = dataloader
        self.model = model

    def __len__(self) -> int:
        return len(self.dataloader)

    def __iter__(self):
        for batch in self.dataloader:
            if hasattr(batch, "clean") and hasattr(batch, "corrupt") and hasattr(batch, "answers"):
                clean = batch.clean
                corrupt = batch.corrupt
                labels = batch.answers
                wrong_answers = getattr(batch, "wrong_answers", None)
                if torch.is_tensor(wrong_answers) or isinstance(wrong_answers, (list, tuple)):
                    answers = batch.answers
                    if not isinstance(answers, torch.Tensor):
                        answers = torch.stack([answer.reshape(-1) for answer in answers])
                    if not isinstance(wrong_answers, torch.Tensor):
                        wrong_answers = torch.stack([wrong.reshape(-1) for wrong in wrong_answers])
                    answers = answers.reshape(answers.shape[0], -1)
                    wrong_answers = wrong_answers.reshape(wrong_answers.shape[0], -1)
                    labels = torch.cat([answers, wrong_answers], dim=-1)
                yield (clean, corrupt, labels)
            else:
                yield batch


def wrap_dataloader_as_tuples(dataloader, model: Optional["HookedTransformer"] = None):
    """Yield ``(clean, corrupt, answers)`` triples for EAP's ``attribute()``.

    EAP unpacks each batch into three names, which auto-circuit's
    ``PromptPairBatch`` dataclass does not support.
    A dataloader that already yields plain triples passes through untouched.
    ``len()`` survives the wrapping when the input exposes it.
    """
    return _TupleDataLoaderAdapter(dataloader, model=model)


def run_eap_method(
    model: "HookedTransformer",
    eap_graph: "EAPGraph",
    dataloader,
    method: str,
) -> Tensor:
    """Run ``"EAP"`` or ``"EAP-IG-inputs"`` and return ``[n_forward, n_backward]``.

    Attribution is against MIB's KL metric, patching ablation, and ten
    integration steps for the IG variant.
    ``eap_graph`` is scored in place; the returned tensor is a clone.
    Raises ``ValueError`` on any other method name.
    """
    supported_methods = {"EAP", "EAP-IG-inputs"}
    if method not in supported_methods:
        raise ValueError(
            f"Unsupported attribution method: {method}. "
            f"Supported methods: {sorted(supported_methods)}"
        )

    from eap.attribute import attribute

    show_progress = progress_logging_enabled()
    eap_dataloader = wrap_dataloader_as_tuples(dataloader, model=model)
    n_batches = safe_len(eap_dataloader)
    detail_parts = [
        f"method={method}",
        f"edges={len(eap_graph.edges)}",
        f"forward={eap_graph.n_forward}",
        f"backward={eap_graph.n_backward}",
    ]
    if n_batches is not None:
        detail_parts.append(f"batches={n_batches}")

    with patched_eap_runtime(model, patch_backward=True):
        from MIB_circuit_track.metrics import get_metric
        kl_metric = get_metric("kl", task=None)

        progress_log("EAP setup: " + " ".join(detail_parts))
        start = time.perf_counter()
        with progress_stage("EAP attribution", details=" ".join(detail_parts)):
            attribute(
                model=model,
                graph=eap_graph,
                dataloader=eap_dataloader,
                metric=kl_metric,
                method=method,
                intervention="patching",
                ig_steps=10 if "IG" in method else None,
                quiet=not show_progress,
            )
        elapsed = time.perf_counter() - start
        progress_log(
            f"EAP attribution summary: method={method} elapsed={elapsed:.1f}s "
            f"score_shape={tuple(eap_graph.scores.shape)}"
        )
        return eap_graph.scores.clone()


# =============================================================================
# Node Name Mapping (auto-circuit <-> EAP)
# =============================================================================


def autocircuit_to_eap_node_name(ac_name: str) -> Tuple[Optional[str], Optional[str]]:
    """Return ``(EAP node name, qkv)``, or ``(None, None)`` when unmappable.

    Accepts both auto-circuit spellings and the feature bank's cached ones::

        Resid Start, input                     -> input
        Resid End, resid_post, logits          -> logits
        A{l}.{h}, a{l}.h{h}                    -> a{l}.h{h}
        A{l}.{h}.Q, a{l}.h{h}.q                -> a{l}.h{h}, q
        MLP {l}, m{l}, m{l}.in, m{l}.out       -> m{l}

    ``Resid Post {layer}`` has no EAP counterpart, and falls through to the
    null pair along with any name that matches nothing above.
    Both the MLP input and output hooks collapse onto EAP's single MLP node.
    """
    import re

    if ac_name == "Resid Start":
        return "input", None
    if ac_name == "Resid End":
        return "logits", None
    if ac_name == "input":
        return "input", None
    if ac_name in {"logits", "resid_post"}:
        return "logits", None

    attn_qkv_match = re.match(r"A(\d+)\.(\d+)\.([QKV])", ac_name)
    if attn_qkv_match:
        layer, head, qkv = attn_qkv_match.groups()
        return f"a{layer}.h{head}", qkv.lower()

    cached_attn_qkv_match = re.match(r"a(\d+)\.h(\d+)\.([qkv])$", ac_name)
    if cached_attn_qkv_match:
        layer, head, qkv = cached_attn_qkv_match.groups()
        return f"a{layer}.h{head}", qkv

    attn_match = re.match(r"A(\d+)\.(\d+)$", ac_name)
    if attn_match:
        layer, head = attn_match.groups()
        return f"a{layer}.h{head}", None

    cached_attn_match = re.match(r"a(\d+)\.h(\d+)$", ac_name)
    if cached_attn_match:
        layer, head = cached_attn_match.groups()
        return f"a{layer}.h{head}", None

    mlp_match = re.match(r"MLP (\d+)", ac_name)
    if mlp_match:
        layer = mlp_match.group(1)
        return f"m{layer}", None

    cached_mlp_match = re.match(r"m(\d+)(?:\.(?:in|out))?$", ac_name)
    if cached_mlp_match:
        layer = cached_mlp_match.group(1)
        return f"m{layer}", None

    return None, None


def autocircuit_edge_to_mib_name(edge: "Edge") -> str:
    """Spell one auto-circuit edge the way MIB names it.

    MIB spells an edge ``{src}->{dest}`` and carries the destination's QKV role
    in angle brackets, so ``Resid Start -> A0.1.Q`` becomes
    ``input->a0.h1<q>``.
    An endpoint with no EAP counterpart keeps its auto-circuit name, which
    yields a key MIB will not recognize.
    """
    def _node_to_mib(ac_name: str) -> str:
        eap_name, qkv = autocircuit_to_eap_node_name(ac_name)
        if eap_name is None:
            return ac_name
        if qkv is not None:
            return f"{eap_name}<{qkv}>"
        return eap_name

    return f"{_node_to_mib(edge.src.name)}->{_node_to_mib(edge.dest.name)}"


def _mib_edge_name_to_key(edge_name: str) -> Tuple[str, str]:
    """Convert a MIB edge string into the tuple key used by warm-start helpers."""
    from edge_pruning.importance_scores.scores_to_logalphas import (
        edgekey_split,
        node_name_to_reader_name,
    )

    writer_raw, reader_raw = edgekey_split(edge_name)
    return node_name_to_reader_name(writer_raw), node_name_to_reader_name(reader_raw)


def _eap_scores_to_raw_attr_score_dict(
    eap_scores_matrix: Tensor,
    eap_graph: "EAPGraph",
) -> Dict[str, Dict[str, float]]:
    """Convert an EAP score matrix to MIB's raw warm-start JSON-like dict format."""
    result: Dict[str, Dict[str, float]] = {}

    for edge_name, edge in eap_graph.edges.items():
        src_idx = eap_graph.forward_index(edge.parent)
        if edge.qkv is not None:
            dst_idx = eap_graph.backward_index(edge.child, qkv=edge.qkv)
        else:
            dst_idx = eap_graph.backward_index(edge.child)

        if isinstance(src_idx, slice):
            src_idx = src_idx.start
        if isinstance(dst_idx, slice):
            dst_idx = dst_idx.start

        if src_idx < eap_scores_matrix.shape[0] and dst_idx < eap_scores_matrix.shape[1]:
            result[edge_name] = {"score": float(eap_scores_matrix[src_idx, dst_idx].item())}

    return result


def _mib_style_log_alpha_map(
    raw_attr_score_dict: Dict[str, Dict[str, float]],
    start_edge_sparsity: float = 0.90,
    signs_from_eap: bool = False,
) -> Dict[Tuple[str, str], float]:
    """Apply mib-circuit-track's warm-start transform to raw edge attribution scores."""
    from edge_pruning.importance_scores.scores_to_logalphas import (
        HardConcreteParams,
        WarmstartOptions,
        parse_edge_scores_from_json,
        scores_to_log_alphas,
    )

    score_map = parse_edge_scores_from_json(raw_attr_score_dict)
    opts = WarmstartOptions(
        mode="signed" if signs_from_eap else "absolute",
        epsilon_mix=0.03,
        start_edge_sp=start_edge_sparsity,
        per_layer=True,
        tau_init=0.25,
        protected_reader_prefixes=("a0.", "m0.", "resid_post"),
        boost_delta=0.15,
    )
    return scores_to_log_alphas(score_map, opts=opts, hc_params=HardConcreteParams())


def eap_scores_to_autocircuit_warmstart_logits(
    eap_scores_matrix: Tensor,
    graph_data,
    eap_graph: "EAPGraph",
    start_edge_sparsity: float = 0.90,
    signs_from_eap: bool = False,
) -> Tensor:
    """Turn attribution scores into log_alpha warm-starts, in auto-circuit edge order.

    The per-layer rank-normalized transform is the upstream edge-pruning one.
    It diverges in one respect that cannot be avoided from this side:
    auto-circuit has no separate token and position embedding edges, so both
    stay collapsed into ``input->...``.
    Edges the transform does not reach keep the default initialization.
    """
    from mi.importance.training.loss_utils import compute_init_log_alpha

    raw_attr_score_dict = _eap_scores_to_raw_attr_score_dict(eap_scores_matrix, eap_graph)
    log_alpha_map = _mib_style_log_alpha_map(
        raw_attr_score_dict,
        start_edge_sparsity=start_edge_sparsity,
        signs_from_eap=signs_from_eap,
    )

    default_init = compute_init_log_alpha(0.9)
    flat_log_alpha = torch.full(
        (graph_data.num_edges,),
        default_init,
        device=eap_scores_matrix.device,
        dtype=eap_scores_matrix.dtype,
    )

    for edge, idx in graph_data.edge_to_idx.items():
        key = _mib_edge_name_to_key(autocircuit_edge_to_mib_name(edge))
        if key in log_alpha_map:
            flat_log_alpha[idx] = log_alpha_map[key]

    return flat_log_alpha


def build_node_to_edge_mapping(
    eap_graph: "EAPGraph",
    graph_data,
) -> Tuple[Dict[int, int], Dict[str, int]]:
    """Return ``(PyG index -> EAP index, EAP name -> EAP index)``.

    PyG nodes with no EAP counterpart are absent from the first map.
    """
    eap_name_to_idx = {}
    for node_name, node in eap_graph.nodes.items():
        eap_idx = eap_graph.forward_index(node)
        if isinstance(eap_idx, slice):
            eap_idx = eap_idx.start
        eap_name_to_idx[node_name] = eap_idx

    pyg_to_eap = {}
    for pyg_idx, name in enumerate(graph_data.node_names):
        if name in eap_name_to_idx:
            pyg_to_eap[pyg_idx] = eap_name_to_idx[name]

    return pyg_to_eap, eap_name_to_idx


def populate_eap_graph_scores(
    eap_graph: "EAPGraph",
    eap_scores_matrix: Tensor,
    graph_data,
) -> None:
    """Write scores from an ``[n_forward, n_backward]`` matrix into ``eap_graph``.

    Edges whose endpoints do not map across, or whose indices fall outside the
    matrix, are left at whatever score the graph already carried.
    """
    for edge, idx in graph_data.edge_to_idx.items():
        src_eap_name, src_qkv = autocircuit_to_eap_node_name(edge.src.name)
        dest_eap_name, dest_qkv = autocircuit_to_eap_node_name(edge.dest.name)

        if src_eap_name is None or dest_eap_name is None:
            continue

        src_node = eap_graph.nodes.get(src_eap_name)
        dest_node = eap_graph.nodes.get(dest_eap_name)

        if src_node is not None and dest_node is not None:
            src_idx = eap_graph.forward_index(src_node)
            dst_idx = eap_graph.backward_index(dest_node, qkv=dest_qkv)

            if isinstance(src_idx, slice):
                src_idx = src_idx.start
            if isinstance(dst_idx, slice):
                dst_idx = dst_idx.start

            if src_idx < eap_scores_matrix.shape[0] and dst_idx < eap_scores_matrix.shape[1]:
                score = eap_scores_matrix[src_idx, dst_idx].item()

                edge_name = f"{src_eap_name}->{dest_eap_name}"
                if dest_qkv:
                    edge_name = f"{edge_name}<{dest_qkv}>"
                if edge_name in eap_graph.edges:
                    eap_graph.edges[edge_name].score = score


def copy_eap_graph(eap_graph: "EAPGraph") -> "EAPGraph":
    """Rebuild an EAP graph from its config rather than copying it.

    ``deepcopy`` cannot be used: nodes hold a reference back to the graph, and
    the resulting cycle raises ``AttributeError`` on ``InputNode``.
    Only the scores carry over; every other tensor is fresh.
    """
    from eap.graph import Graph as EAPGraph

    graph_copy = EAPGraph.from_model(
        dict(eap_graph.cfg),
        node_scores=eap_graph.nodes_scores is not None,
        neuron_level=eap_graph.neurons_in_graph is not None,
    )

    if eap_graph.scores is not None:
        graph_copy.scores = eap_graph.scores.clone()

    return graph_copy


def eap_scores_to_graph(
    eap_scores_matrix: Tensor,
    graph_data,
    eap_graph: "EAPGraph",
) -> "EAPGraph":
    """Return a scored copy, leaving the template ``eap_graph`` untouched."""
    graph_copy = copy_eap_graph(eap_graph)
    populate_eap_graph_scores(graph_copy, eap_scores_matrix, graph_data)
    return graph_copy


def eap_scores_to_flat_edges(
    eap_scores_matrix: Tensor,
    graph_data,
    eap_graph: "EAPGraph",
) -> Tensor:
    """Flatten an ``[n_forward, n_backward]`` matrix into ``graph_data`` edge order.

    Edges with no EAP counterpart score zero, which is indistinguishable from
    a genuine zero attribution.
    """
    n_edges = graph_data.num_edges
    flat_scores = torch.zeros(n_edges, device=eap_scores_matrix.device)

    for edge, idx in graph_data.edge_to_idx.items():
        src_eap_name, src_qkv = autocircuit_to_eap_node_name(edge.src.name)
        dest_eap_name, dest_qkv = autocircuit_to_eap_node_name(edge.dest.name)

        if src_eap_name is None or dest_eap_name is None:
            continue

        src_node = eap_graph.nodes.get(src_eap_name)
        dest_node = eap_graph.nodes.get(dest_eap_name)

        if src_node is not None and dest_node is not None:
            src_idx = eap_graph.forward_index(src_node)
            dst_idx = eap_graph.backward_index(dest_node, qkv=dest_qkv)

            # Some nodes index a whole span; take its first position.
            if isinstance(src_idx, slice):
                src_idx = src_idx.start
            if isinstance(dst_idx, slice):
                dst_idx = dst_idx.start

            if src_idx < eap_scores_matrix.shape[0] and dst_idx < eap_scores_matrix.shape[1]:
                flat_scores[idx] = eap_scores_matrix[src_idx, dst_idx]

    return flat_scores
