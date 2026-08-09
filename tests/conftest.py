"""Shared fixtures, plus the sys.path and cache-directory setup that has to run before
any test module is imported.
"""

import os
import sys
from pathlib import Path

# Test modules are imported during collection, so this runs at module load time rather
# than in pytest_configure.
# The project root and src go in at position 0: several submodules ship their own
# scripts/ package (mib-circuit-track does), and appending them keeps this repository's
# scripts/ the one that resolves.
_repo_root = Path(__file__).resolve().parent.parent
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))  # For scripts/ imports
if str(_repo_root / "src") not in sys.path:
    sys.path.insert(0, str(_repo_root / "src"))  # For mi.* imports
if str(_repo_root / "submodules" / "auto-circuit") not in sys.path:
    sys.path.append(str(_repo_root / "submodules" / "auto-circuit"))
if str(_repo_root / "submodules" / "tracr") not in sys.path:
    sys.path.append(str(_repo_root / "submodules" / "tracr"))
if str(_repo_root / "submodules" / "mib-circuit-track") not in sys.path:
    sys.path.append(str(_repo_root / "submodules" / "mib-circuit-track"))
if str(_repo_root / "submodules" / "mib-circuit-track" / "EAP-IG" / "src") not in sys.path:
    sys.path.append(str(_repo_root / "submodules" / "mib-circuit-track" / "EAP-IG" / "src"))

import mi.compat  # noqa: E402, F401  — patches before any submodule imports


# =============================================================================
# Data directory availability check
# =============================================================================

def _check_data_available() -> bool:
    data_dir_file = _repo_root / ".data_dir"
    if not data_dir_file.exists():
        return False

    try:
        data_dir = Path(data_dir_file.read_text().strip())
        # exists() is the cheapest probe available; on an unresponsive mount it blocks.
        return data_dir.exists() and data_dir.is_dir()
    except (OSError, IOError):
        return False


DATA_AVAILABLE = _check_data_available()

# Set up cache directories before importing torch or transformers.
# With .data_dir, HF_HOME lives next to the configured shared data root.
# Without .data_dir, it uses the user's home cache rather than repo-local data.
_data_dir_file = _repo_root / ".data_dir"
if _data_dir_file.exists() and DATA_AVAILABLE:
    _data_dir = Path(_data_dir_file.read_text().strip())
    # Go up from the repo data directory to the shared cache root, then into .cache/huggingface.
    _hf_cache_dir = _data_dir.parent / ".cache" / "huggingface"
    os.environ.setdefault("HF_HOME", str(_hf_cache_dir))
    os.environ.setdefault("HF_HUB_CACHE", str(_hf_cache_dir / "hub"))
else:
    _hf_cache_dir = Path.home() / ".cache" / "huggingface"
    os.environ.setdefault("HF_HOME", str(_hf_cache_dir))
    os.environ.setdefault("HF_HUB_CACHE", str(_hf_cache_dir / "hub"))

os.environ.pop("TRANSFORMERS_CACHE", None)

import pytest
import torch


# =============================================================================
# Pytest configuration
# =============================================================================

@pytest.fixture
def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture
def cpu_device():
    return "cpu"


@pytest.fixture
def set_seed():
    def _set_seed(seed: int = 42):
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    return _set_seed


# =============================================================================
# Shared test helpers
# =============================================================================

def assert_gradients_flow(module, *inputs, loss_fn=None):
    """Backpropagate from ``loss_fn(output)``, or from ``output.sum()``, and require a
    non-zero gradient on every floating-point input.

    Floating-point inputs are cloned with ``requires_grad``, so the caller's tensors are
    left alone.
    """
    grad_inputs = []
    for inp in inputs:
        if isinstance(inp, torch.Tensor) and inp.is_floating_point():
            grad_inputs.append(inp.clone().requires_grad_(True))
        else:
            grad_inputs.append(inp)

    output = module(*grad_inputs)

    if isinstance(output, tuple):
        output = output[0]

    if loss_fn is not None:
        loss = loss_fn(output)
    else:
        loss = output.sum()

    loss.backward()

    for inp, grad_inp in zip(inputs, grad_inputs):
        if isinstance(inp, torch.Tensor) and inp.is_floating_point():
            assert grad_inp.grad is not None, f"No gradient for tensor of shape {inp.shape}"
            assert not torch.all(grad_inp.grad == 0), f"Zero gradients for tensor of shape {inp.shape}"


def assert_output_shape(module, input_tensor, expected_shape):
    output = module(input_tensor)
    assert output.shape == expected_shape, f"Expected {expected_shape}, got {output.shape}"


# =============================================================================
# Shared fixtures
# =============================================================================

@pytest.fixture
def make_random_tensor():
    def _make(*shape, requires_grad=False, device="cpu"):
        return torch.randn(*shape, requires_grad=requires_grad, device=device)
    return _make

@pytest.fixture
def make_pyg_data():
    from torch_geometric.data import Data

    def _make(num_nodes=10, num_edges=25, node_dim=13, edge_dim=18):
        return Data(
            x=torch.randn(num_nodes, node_dim),
            edge_index=torch.randint(0, num_nodes, (2, num_edges)),
            edge_attr=torch.randn(num_edges, edge_dim),
        )
    return _make


@pytest.fixture
def simple_pyg_graph():
    from torch_geometric.data import Data
    return Data(
        x=torch.randn(10, 13),
        edge_index=torch.randint(0, 10, (2, 25)),
        edge_attr=torch.randn(25, 18),
    )


# =============================================================================
# Shared model fixtures for pruning tests
# =============================================================================

@pytest.fixture
def simple_linear_model():
    import torch.nn as nn

    class SimpleLinearModel(nn.Module):
        def __init__(self, input_dim=16, hidden_dim=32, output_dim=16):
            super().__init__()
            self.linear1 = nn.Linear(input_dim, hidden_dim)
            self.linear2 = nn.Linear(hidden_dim, output_dim)

        def forward(self, x):
            h = torch.relu(self.linear1(x))
            return self.linear2(h)

    return SimpleLinearModel()


@pytest.fixture
def make_linear_model():
    import torch.nn as nn

    def _make(input_dim=16, hidden_dim=32, output_dim=16):
        class SimpleLinearModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = nn.Linear(input_dim, hidden_dim)
                self.linear2 = nn.Linear(hidden_dim, output_dim)

            def forward(self, x):
                h = torch.relu(self.linear1(x))
                return self.linear2(h)

        return SimpleLinearModel()

    return _make
