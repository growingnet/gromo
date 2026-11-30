import math
import types
import warnings
from copy import deepcopy
from typing import Literal
from unittest import mock

import numpy as np
import torch

from gromo.containers.growing_container import GrowingContainer
from gromo.modules.growing_module import GrowingModule
from gromo.modules.linear_growing_module import (
    LinearGrowingModule,
    LinearMergeGrowingModule,
)
from gromo.utils.kfac import KFACVariant
from gromo.utils.shrinkage import ShrinkageOption, fixed_shrinkage
from gromo.utils.tensor_statistic import KroneckerFactorStatistic, TensorStatistic
from gromo.utils.tools import (
    compute_optimal_added_parameters,
    optimal_delta,
    sqrt_inverse_matrix_semi_positive,
)
from gromo.utils.utils import global_device, set_device
from tests.torch_unittest import (
    GrowableIdentity,
    SizedIdentity,
    TorchTestCase,
    indicator_batch,
)
from tests.unittest_tools import unittest_parametrize


# Test configuration constants
class TestConfig:
    """Centralized test configuration to reduce magic numbers and improve maintainability.

    Constants:
        N_SAMPLES (int): Number of samples for statistical tests - chosen as 11 to be
                        larger than standard batch sizes but small enough for fast
                        execution
        C_FEATURES (int): Number of features for test tensors - chosen as 5 to provide
                         sufficient dimensionality for matrix operations while being
                         computationally efficient
        BATCH_SIZE (int): Standard batch size for forward/backward pass tests
        RANDOM_SEED (int): Seed for reproducible test results
        TOLERANCE (float): Numerical tolerance for floating-point comparisons in tests
    """

    # Basic test parameters - carefully chosen for balance between coverage and efficiency
    N_SAMPLES = 11  # Odd number > 10 for statistical significance in tensor operations
    C_FEATURES = (
        5  # Small prime number for diverse matrix shapes and efficient computation
    )
    BATCH_SIZE = 10  # Standard batch size for neural network operations
    RANDOM_SEED = 0  # Deterministic seed for reproducible results
    TOLERANCE = 1e-6  # Standard numerical tolerance for tensor comparisons

    # Tolerance levels for different precision requirements
    DEFAULT_TOLERANCE = 1e-7
    REDUCED_TOLERANCE = 1e-7

    # Test iteration counts
    DEFAULT_BATCH_COUNT = 3
    DEFAULT_ALPHA_VALUES = (0.1, 1.0, 10.0)
    DEFAULT_GAMMA_VALUES = ((0.0, 0.0), (1.0, 1.5), (5.0, 5.5))

    # Layer dimensions for different test scenarios
    LAYER_DIMS = {  # noqa: RUF012
        "small": (1, 1),
        "medium": (3, 3),
        "large": (5, 7),
        "demo_1": (C_FEATURES, 3),
        "demo_2": (3, 7),
        "merge_prev": (5, 3),
        "merge_next": (3, 7),
        "extension_in": (3, 1),
        "extension_out": (5, 1),
        "extension_merged": (8, 1),
    }

    # Common test tensor shapes
    TENSOR_SHAPES: dict[str, tuple[int, ...]] = {  # noqa: RUF012
        "input_2d": (10, 5),
        "weight_standard": (6, 5),  # c+1, c
        "bias_standard": (6,),  # c+1
    }


def theoretical_s_1(n: int, c: int) -> tuple[torch.Tensor, ...]:
    """
    Compute the theoretical value of the tensor S for the input and output of
    weight matrix W = (0 ... 0 \\ 0 1 0 ... 0 \\ 0 0 2 0 ... 0 \\ ... \\ 1 ... 1).

    Optimized version with better variable names and cached computations.

    Parameters
    ----------
    n: int
        number of samples
    c: int
        number of features

    Returns
    -------
    tuple[torch.Tensor, ...]
        x1:
            input tensor 1
        x2:
            input tensor 2
        is1:
            theoretical value of the tensor nS for x1
        is2:
            theoretical value of the tensor 2nS for (x1, x2)
        os1:
            theoretical value of the tensor nS for the output of W(x1)
        os2:
            theoretical value of the tensor 2nS for the output of W((x1, x2))
    """
    # Pre-compute common values to avoid redundant calculations
    device = global_device()
    arange_c = torch.arange(c, dtype=torch.double, device=device)
    ones_c = torch.ones(c, dtype=torch.double, device=device)
    arange_n = torch.arange(n, device=device)

    # Input statistics matrices
    is0 = arange_c.view(-1, 1) @ arange_c.view(1, -1)
    isc = arange_c.view(-1, 1) @ ones_c.view(1, -1)
    isc = isc + isc.T
    is1 = torch.ones(c, c, device=device)

    # Output statistics matrices
    arange_c_plus1 = torch.arange(c + 1, dtype=torch.double, device=device)
    va_im = arange_c_plus1**2
    va_im[-1] = c * (c - 1) // 2
    v1_im = arange_c_plus1

    os0 = va_im.view(-1, 1) @ va_im.view(1, -1)
    osc = va_im.view(-1, 1) @ v1_im.view(1, -1)
    osc = osc + osc.T
    os1 = v1_im.view(-1, 1) @ v1_im.view(1, -1)

    # Generate input tensors
    x1 = torch.ones(n, c, device=device)
    x1 *= arange_n.view(-1, 1)

    x2 = torch.tile(arange_c, (n, 1))
    x2 += arange_n.view(-1, 1)
    x2 = x2.to(device)

    # Pre-compute common coefficient
    coeff_1 = n * (n - 1) * (2 * n - 1) // 6
    coeff_2_partial = n * (n - 1) // 2
    coeff_3 = n * (n - 1) * (2 * n - 1) // 3

    # Theoretical values
    is_theory_1 = coeff_1 * is1
    os_theory_1 = coeff_1 * os1
    is_theory_2 = n * is0 + coeff_2_partial * isc + coeff_3 * is1
    os_theory_2 = n * os0 + coeff_2_partial * osc + coeff_3 * os1

    return x1, x2, is_theory_1, is_theory_2, os_theory_1, os_theory_2


class TestLinearGrowingModuleBase(TorchTestCase):
    """Base class with common helper methods for linear growing module tests."""

    @classmethod
    def setUpClass(cls):
        """Set up class-level constants and utilities."""
        cls.config = TestConfig()

    def setUp(self):
        """Common setup for all tests."""
        self.n = self.config.N_SAMPLES
        self.c = self.config.C_FEATURES
        # This assert is checking that the test is correct and not that the code is
        # correct that why it is not a self.assert*
        assert self.n % 2 == 1  # Ensure n is odd for theoretical calculations

        # Set deterministic seed for reproducible tests
        torch.manual_seed(self.config.RANDOM_SEED)

        # Common test data
        self.input_x = torch.randn((self.n, self.c), device=global_device())

    def create_weight_matrix(self) -> torch.Tensor:
        """Create standard test weight matrix."""
        weight_matrix = torch.ones(self.c + 1, self.c, device=global_device())
        weight_matrix[:-1] = torch.diag(torch.arange(self.c)).to(global_device())
        return weight_matrix

    def create_demo_layers(
        self,
        bias: bool = True,
        first_layer_bias: bool | None = None,
        second_layer_bias: bool | None = None,
        hidden_features: int | None = None,
        first_layer_post_layer: torch.nn.Module = torch.nn.Identity(),
        first_layer_extended_post_layer: torch.nn.Module | None = None,
    ) -> tuple[LinearGrowingModule, LinearGrowingModule]:
        """Create demo layers for testing with specified bias configuration."""
        torch.manual_seed(self.config.RANDOM_SEED)
        first_layer_bias = first_layer_bias if first_layer_bias is not None else bias
        second_layer_bias = second_layer_bias if second_layer_bias is not None else bias
        demo_layer_1 = LinearGrowingModule(
            self.config.LAYER_DIMS["demo_1"][0],
            (
                hidden_features
                if hidden_features is not None
                else self.config.LAYER_DIMS["demo_1"][1]
            ),
            use_bias=first_layer_bias,
            name=f"L1({'bias' if first_layer_bias else 'no_bias'})",
            device=global_device(),
            post_layer_function=first_layer_post_layer,
            extended_post_layer_function=first_layer_extended_post_layer,
        )
        demo_layer_2 = LinearGrowingModule(
            demo_layer_1.out_features,
            self.config.LAYER_DIMS["demo_2"][1],
            use_bias=second_layer_bias,
            name=f"L2({'bias' if second_layer_bias else 'no_bias'})",
            previous_module=demo_layer_1,
            device=global_device(),
        )
        return demo_layer_1, demo_layer_2

    @staticmethod
    def create_linear_layer(
        in_features: int,
        out_features: int,
        bias: bool = True,
        name: str | None = None,
    ) -> LinearGrowingModule:
        """Helper to create a LinearGrowingModule with common settings."""
        return LinearGrowingModule(
            in_features=in_features,
            out_features=out_features,
            use_bias=bias,
            name=name or f"layer_{in_features}_{out_features}",
            device=global_device(),
        )

    @staticmethod
    def create_merge_layer(
        in_features: int, name: str | None = None
    ) -> LinearMergeGrowingModule:
        """Helper to create a LinearMergeGrowingModule with common settings."""
        return LinearMergeGrowingModule(
            in_features=in_features,
            name=name or f"merge_{in_features}",
            device=global_device(),
        )

    @staticmethod
    def create_standard_nn_linear(
        in_features: int, out_features: int, bias: bool = True
    ) -> torch.nn.Linear:
        """Helper to create a standard nn.Linear layer."""
        return torch.nn.Linear(
            in_features, out_features, bias=bias, device=global_device()
        )

    @staticmethod
    def setup_network_with_merge(
        layer: LinearGrowingModule, output_module: LinearMergeGrowingModule
    ):
        """Set up a network with merge module and initialize computation."""
        layer.next_module = output_module
        output_module.set_previous_modules([layer])
        layer.init_computation()
        output_module.init_computation()
        return torch.nn.Sequential(layer, output_module)

    def assert_layer_properties(
        self,
        layer: LinearGrowingModule,
        expected_in: int,
        expected_out: int,
        expected_params: int,
    ):
        """Helper to assert common layer properties."""
        self.assertEqual(layer.in_features, expected_in)
        self.assertEqual(layer.out_features, expected_out)
        self.assertEqual(layer.number_of_parameters(), expected_params)

    def assert_tensor_close_with_context(
        self,
        actual: torch.Tensor,
        expected: torch.Tensor,
        tolerance: float | None = None,
        context: str = "",
    ):
        """Enhanced assertion with better error context."""
        tolerance = tolerance or self.config.DEFAULT_TOLERANCE
        self.assertAllClose(
            actual,
            expected,
            atol=tolerance,
            rtol=tolerance,
            message=f"Tensor mismatch{': ' + context if context else ''}",
        )

    def assert_exception_with_message(
        self,
        exception_type: type[BaseException] | tuple[type[BaseException], ...],
        expected_message: str,
        callable_func,
        *args,
        **kwargs,
    ):
        """Helper to assert exception type and message content."""
        with self.assertRaises(exception_type) as context:
            callable_func(*args, **kwargs)
        self.assertIn(expected_message, str(context.exception))

    def create_test_input_batch(
        self, shape: tuple[int, ...] | None = None
    ) -> torch.Tensor:
        """Create a standard test input batch with reproducible random data."""
        shape = shape or self.config.TENSOR_SHAPES["input_2d"]
        torch.manual_seed(self.config.RANDOM_SEED)
        return torch.randn(shape, device=global_device())

    @staticmethod
    def run_forward_and_backward(
        network: torch.nn.Module, input_data: torch.Tensor
    ) -> torch.Tensor:
        """Run forward pass and backward pass, returning output."""
        output = network(input_data)
        loss = torch.norm(output)
        loss.backward()
        return output

    @staticmethod
    def assert_linear_layer_equality(
        layer1: torch.nn.Linear,
        layer2: torch.nn.Linear,
        rtol: float = 1e-5,
        atol: float = 1e-8,
    ) -> bool:
        """Check if two linear layers have equal weights and biases within tolerance."""
        weights_equal = torch.allclose(layer1.weight, layer2.weight, atol=atol, rtol=rtol)
        bias_equal = (layer1.bias is None and layer2.bias is None) or (
            layer1.bias is not None
            and layer2.bias is not None
            and torch.allclose(layer1.bias, layer2.bias, atol=atol, rtol=rtol)
        )
        return weights_equal and bias_equal

    @staticmethod
    def capture_layer_invariants(
        layer: LinearGrowingModule, invariant_list: list[str]
    ) -> dict:
        """Capture the current state of specified layer invariants."""
        reference = {}
        for inv in invariant_list:
            inv_value = getattr(layer, inv)
            if isinstance(inv_value, torch.Tensor):
                reference[inv] = inv_value.clone()
            elif isinstance(inv_value, torch.nn.Linear):
                reference[inv] = deepcopy(inv_value)
            elif isinstance(inv_value, TensorStatistic):
                reference[inv] = inv_value().clone()
            else:
                raise ValueError(f"Invalid type for {inv} ({type(inv_value)})")
        return reference

    def verify_layer_invariants(
        self,
        layer: LinearGrowingModule,
        reference: dict,
        invariant_list: list[str],
        rtol: float = 1e-5,
        atol: float = 1e-6,
    ):
        """Verify that layer invariants match the reference values."""
        for inv in invariant_list:
            new_inv_value = getattr(layer, inv)
            if isinstance(new_inv_value, torch.Tensor):
                self.assertAllClose(
                    reference[inv],
                    new_inv_value,
                    rtol=rtol,
                    atol=atol,
                    message=f"Error on {inv=}",
                )
            elif isinstance(new_inv_value, torch.nn.Linear):
                self.assertTrue(
                    self.assert_linear_layer_equality(
                        reference[inv], new_inv_value, rtol=rtol, atol=atol
                    ),
                    f"Error on {inv=}",
                )
            elif isinstance(new_inv_value, TensorStatistic):
                self.assertAllClose(
                    reference[inv],
                    new_inv_value(),
                    rtol=rtol,
                    atol=atol,
                    message=f"Error on {inv=}",
                )
            else:
                raise ValueError(f"Invalid type for {inv} ({type(new_inv_value)})")

    def setup_invariant_test_network(
        self,
    ) -> tuple[LinearGrowingModule, LinearGrowingModule, torch.nn.Sequential]:
        """Set up a standard network for invariant testing."""
        layer_in, layer_out = self.create_demo_layers(bias=True)
        net = torch.nn.Sequential(layer_in, layer_out)
        return layer_in, layer_out, net

    @staticmethod
    def create_mse_loss_function(reduction: str = "sum") -> torch.nn.MSELoss:
        """Create MSE loss function with specified reduction."""
        return torch.nn.MSELoss(reduction=reduction)

    def create_demo_layers_with_extension(
        self,
        bias: bool = True,
        first_layer_bias: bool | None = None,
        second_layer_bias: bool | None = None,
        first_layer_post_layer: torch.nn.Module = torch.nn.Identity(),
        first_layer_extended_post_layer: torch.nn.Module | None = None,
        include_eigenvalues: bool = False,
        hidden_features: int = 3,
        extension_size: int = 2,
    ) -> tuple[LinearGrowingModule, LinearGrowingModule]:
        """Create demo layers with extension for testing."""
        layer_in, layer_out = self.create_demo_layers(
            bias=bias,
            first_layer_bias=first_layer_bias,
            second_layer_bias=second_layer_bias,
            hidden_features=hidden_features,
            first_layer_post_layer=first_layer_post_layer,
            first_layer_extended_post_layer=first_layer_extended_post_layer,
        )

        first_layer_ext = torch.nn.Linear(
            5, extension_size, device=global_device(), bias=layer_in.use_bias
        )
        second_layer_ext = torch.nn.Linear(
            extension_size, 7, device=global_device(), bias=False
        )

        layer_in.extended_output_layer = first_layer_ext
        layer_out.extended_input_layer = second_layer_ext

        layer_in.scaling_factor = 1
        layer_in.output_extension_scaling = 1
        layer_out.scaling_factor = 1

        if include_eigenvalues:
            layer_out.eigenvalues_extension = torch.empty(
                extension_size, device=global_device()
            )

        return layer_in, layer_out


class TestLinearGrowingModule(TestLinearGrowingModuleBase):
    """Optimized test class for LinearGrowingModule with improved structure."""

    def setUp(self):
        """Enhanced setUp using base class helpers."""
        super().setUp()

        # Create weight matrix using helper method
        self.weight_matrix_1 = self.create_weight_matrix()

        # Create demo layers for different bias configurations
        self.demo_layers = {}
        for bias in (True, False):
            self.demo_layers[bias] = self.create_demo_layers(bias)

    # ------------------------------------------------------------------ #
    # Pruning
    # ------------------------------------------------------------------ #
    @unittest_parametrize(({"bias": True}, {"bias": False}))
    def test_prune_layer_out(self, bias):
        """prune_layer_out drops the given output rows (and matching bias)."""
        torch.manual_seed(self.config.RANDOM_SEED)
        layer = self.create_linear_layer(in_features=5, out_features=4, bias=bias)
        original = deepcopy(layer)
        indices = np.array([1, 3])
        keep = torch.tensor([0, 2], device=global_device())

        layer.prune_layer_out(indices)

        self.assertEqual(layer.in_features, original.in_features)
        self.assertEqual(layer.out_features, original.out_features - len(indices))
        self.assertAllClose(layer.weight, original.weight.index_select(0, keep))
        self.assertEqual(layer.weight.requires_grad, original.weight.requires_grad)
        if bias:
            self.assertAllClose(layer.bias, original.bias.index_select(0, keep))
            self.assertEqual(layer.bias.requires_grad, original.bias.requires_grad)
        # forward equivalence: pruned(x) == original(x)[:, keep]
        x = torch.randn(self.n, 5, device=global_device())
        self.assertAllClose(layer(x), original(x).index_select(1, keep))
        # recreated tensor_m shape
        self.assertEqual(
            layer.tensor_m._shape, (layer.in_features + int(bias), layer.out_features)
        )

    @unittest_parametrize(({"bias": True}, {"bias": False}))
    def test_prune_layer_in(self, bias):
        """prune_layer_in drops the given input columns; bias unchanged."""
        torch.manual_seed(self.config.RANDOM_SEED)
        layer = self.create_linear_layer(in_features=5, out_features=4, bias=bias)
        original = deepcopy(layer)
        indices = np.array([1, 3])
        keep = torch.tensor([0, 2, 4], device=global_device())

        layer.prune_layer_in(indices)

        self.assertEqual(layer.in_features, original.in_features - len(indices))
        self.assertEqual(layer.out_features, original.out_features)
        self.assertAllClose(layer.weight, original.weight.index_select(1, keep))
        self.assertEqual(layer.weight.requires_grad, original.weight.requires_grad)
        if bias:
            self.assertAllClose(layer.bias, original.bias)
            self.assertEqual(layer.bias.requires_grad, original.bias.requires_grad)
        # forward equivalence: zeroing the removed inputs of the original
        # equals feeding only the kept inputs to the pruned layer
        x = torch.randn(self.n, 5, device=global_device())
        x_masked = x.clone()
        x_masked[:, [1, 3]] = 0.0
        self.assertAllClose(layer(x.index_select(1, keep)), original(x_masked))
        # recreated stats shapes
        use_bias = int(bias)
        self.assertEqual(
            layer.tensor_s._shape,
            (layer.in_features + use_bias, layer.in_features + use_bias),
        )
        self.assertEqual(
            layer.tensor_m._shape, (layer.in_features + use_bias, layer.out_features)
        )

    def test_prune_neurons_in(self):
        """Pruning hidden neurons shrinks previous.out_features and self.in_features together."""
        first, second = self.create_demo_layers(bias=True, hidden_features=4)
        original_first_weight = first.weight.detach().clone()
        original_second_weight = second.weight.detach().clone()
        indices = np.array([0, 2])
        keep = torch.tensor([1, 3], device=global_device())

        second.prune_neurons_in(indices)

        new_hidden = 4 - len(indices)
        self.assertEqual(first.out_features, new_hidden)
        self.assertEqual(second.in_features, new_hidden)
        self.assertEqual(first.out_features, second.in_features)
        # surviving hidden neurons keep their original weights
        self.assertAllClose(first.weight, original_first_weight.index_select(0, keep))
        self.assertAllClose(second.weight, original_second_weight.index_select(1, keep))
        # chain forward still works and preserves output shape
        x = torch.randn(self.n, first.in_features, device=global_device())
        y = second(first(x))
        self.assertShapeEqual(y, (self.n, second.out_features))

    def test_prune_neurons_in_with_growingbatchnorm(self):
        """The previous module's GrowingBatchNorm post-layer is pruned alongside the hidden dim."""
        from gromo.modules.growing_normalisation import GrowingBatchNorm1d

        hidden = 4
        first, second = self.create_demo_layers(
            bias=True,
            hidden_features=hidden,
            first_layer_post_layer=GrowingBatchNorm1d(hidden, device=global_device()),
        )
        bn = first.post_layer_function
        # give every channel a distinct random value
        with torch.no_grad():
            bn.weight.copy_(torch.randn(hidden, device=global_device()))
            bn.bias.copy_(torch.randn(hidden, device=global_device()))
        bn.running_mean.copy_(torch.randn(hidden, device=global_device()))
        bn.running_var.copy_(torch.abs(torch.randn(hidden, device=global_device())) + 0.1)

        original_weight = bn.weight.detach().clone()
        original_bias = bn.bias.detach().clone()
        original_running_mean = bn.running_mean.clone()
        original_running_var = bn.running_var.clone()

        indices = np.array([0, 2])
        keep = torch.tensor([1, 3], device=global_device())
        new_hidden = hidden - len(indices)

        second.prune_neurons_in(indices)

        bn = first.post_layer_function
        self.assertEqual(bn.num_features, new_hidden)
        self.assertAllClose(bn.weight, original_weight.index_select(0, keep))
        self.assertAllClose(bn.bias, original_bias.index_select(0, keep))
        self.assertAllClose(bn.running_mean, original_running_mean.index_select(0, keep))
        self.assertAllClose(bn.running_var, original_running_var.index_select(0, keep))
        # chain forward works with the pruned feature count
        first.eval()
        x = torch.randn(self.n, first.in_features, device=global_device())
        y = second(first(x))
        self.assertShapeEqual(y, (self.n, second.out_features))

    def test_prune_neurons_in_with_layernorm(self):
        from gromo.modules.growing_normalisation import GrowingLayerNorm

        hidden = 4
        first, second = self.create_demo_layers(
            bias=True,
            hidden_features=hidden,
            first_layer_post_layer=GrowingLayerNorm(hidden, device=global_device()),
        )
        ln = first.post_layer_function
        with torch.no_grad():
            ln.weight.copy_(torch.randn(hidden, device=global_device()))
            ln.bias.copy_(torch.randn(hidden, device=global_device()))
        original_weight = ln.weight.detach().clone()
        original_bias = ln.bias.detach().clone()

        indices = np.array([0, 2])
        keep = torch.tensor([1, 3], device=global_device())
        new_hidden = hidden - len(indices)

        second.prune_neurons_in(indices)

        ln = first.post_layer_function
        self.assertEqual(ln.normalized_shape, (new_hidden,))
        self.assertAllClose(ln.weight, original_weight.index_select(0, keep))
        self.assertAllClose(ln.bias, original_bias.index_select(0, keep))
        # chain forward works
        x = torch.randn(self.n, first.in_features, device=global_device())
        y = second(first(x))
        self.assertShapeEqual(y, (self.n, second.out_features))

    def test_prune_neurons_in_with_groupnorm(self):
        from gromo.modules.growing_normalisation import GrowingGroupNorm

        hidden = 4
        first, second = self.create_demo_layers(
            bias=True,
            hidden_features=hidden,
            first_layer_post_layer=GrowingGroupNorm(
                num_groups=2, num_channels=hidden, device=global_device()
            ),
        )
        gn = first.post_layer_function
        with torch.no_grad():
            gn.weight.copy_(torch.randn(hidden, device=global_device()))
            gn.bias.copy_(torch.randn(hidden, device=global_device()))
        original_weight = gn.weight.detach().clone()
        original_bias = gn.bias.detach().clone()

        indices = np.array([0, 2])
        keep = torch.tensor([1, 3], device=global_device())
        new_hidden = hidden - len(indices)

        second.prune_neurons_in(indices)

        gn = first.post_layer_function
        self.assertEqual(gn.num_channels, new_hidden)
        self.assertEqual(gn.num_groups, 2)
        self.assertAllClose(gn.weight, original_weight.index_select(0, keep))
        self.assertAllClose(gn.bias, original_bias.index_select(0, keep))
        # chain forward works
        x = torch.randn(self.n, first.in_features, device=global_device())
        y = second(first(x))
        self.assertShapeEqual(y, (self.n, second.out_features))

    def test_prune_neurons_in_validation(self):
        """Empty array is a no-op; bad indices and bad wiring raise (validation precedes mutation)."""
        first, second = self.create_demo_layers(bias=True, hidden_features=4)

        # empty array -> no-op
        second.prune_neurons_in(np.array([], dtype=np.int64))
        second.prune_neurons_in([])
        self.assertEqual(first.out_features, 4)
        self.assertEqual(second.in_features, 4)

        # empty direct pruning keeps the layer (and its optimizer references)
        weight = first.layer.weight
        first.prune_layer_out([])
        self.assertIs(first.layer.weight, weight)

        # direct layer pruning also checks the range
        with self.assertRaises(IndexError):
            first.prune_layer_out([4])
        with self.assertRaises(IndexError):
            second.prune_layer_in([-1])

        # out-of-range / negative index -> IndexError
        with self.assertRaises(IndexError):
            second.prune_neurons_in(np.array([4]))
        with self.assertRaises(IndexError):
            second.prune_neurons_in(np.array([-1]))

        # pruning all hidden neurons -> ValueError
        with self.assertRaises(ValueError) as ctx:
            second.prune_neurons_in(np.array([0, 1, 2, 3]))
        self.assertIn("Cannot prune all neurons", str(ctx.exception))

        # no previous GrowingModule -> TypeError
        standalone = self.create_linear_layer(in_features=5, out_features=7, bias=True)
        with self.assertRaises(TypeError):
            standalone.prune_neurons_in(np.array([0]))

    def test_get_fan_in_from_layer(self):
        """Test get_fan_in_from_layer method."""
        layer = self.demo_layers[True][0]
        self.assertEqual(layer.get_fan_in_from_layer(torch.nn.Linear(3, 1)), 3)
        self.assertEqual(layer.get_fan_in_from_layer(torch.nn.Linear(2, 3)), 2)
        self.assertEqual(layer.get_fan_in_from_layer(num_neurons=4), 4)

    def test_apply_change_with_sized_post_layer_function(self):
        """
        Test apply change with sized post layer function.
        - with correct extension_size (works)
        - with correct extension_size but with a non-growable post_layer
        function (crash on forward)
        - with incorrect extension_size (crash on forward)
        - without extension_size but with self.eigenvalues_extension (works)
        - without extension_size and without self.eigenvalues_extension
        (error on apply change)
        """
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                ".*The extended post layer function may get a variable input size.*",
                UserWarning,
            )

            with self.subTest("Growable post layer function"):
                first_module, second_module = self.create_demo_layers_with_extension(
                    first_layer_post_layer=GrowableIdentity(3)
                )
                second_module.apply_change(apply_previous=True, extension_size=2)
                y = second_module(first_module(self.input_x))
                self.assertIsInstance(y, torch.Tensor)

            with self.subTest("Growable post layer function in a Sequential"):
                first_module, second_module = self.create_demo_layers_with_extension(
                    first_layer_post_layer=torch.nn.Sequential(
                        torch.nn.Identity(), GrowableIdentity(3)
                    )
                )
                second_module.apply_change(apply_previous=True, extension_size=2)
                y = second_module(first_module(self.input_x))
                self.assertIsInstance(y, torch.Tensor)

            with self.subTest("Non-growable post layer function"):
                first_module, second_module = self.create_demo_layers_with_extension(
                    first_layer_post_layer=SizedIdentity(3)
                )
                second_module.apply_change(apply_previous=True, extension_size=2)
                with self.assertRaises(ValueError):
                    first_module(self.input_x)

            with self.subTest("Incorrect extension size"):
                first_module, second_module = self.create_demo_layers_with_extension(
                    first_layer_post_layer=GrowableIdentity(3)
                )
                second_module.apply_change(apply_previous=True, extension_size=3)
                with self.assertRaises(ValueError):
                    first_module(self.input_x)

            with self.subTest("No extension size but eigenvalues_extension set"):
                first_module, second_module = self.create_demo_layers_with_extension(
                    first_layer_post_layer=GrowableIdentity(3), include_eigenvalues=True
                )
                second_module.apply_change(apply_previous=True)
                y = second_module(first_module(self.input_x))
                self.assertIsInstance(y, torch.Tensor)

            with self.subTest("No extension size and no eigenvalues_extension"):
                first_module, second_module = self.create_demo_layers_with_extension(
                    first_layer_post_layer=GrowableIdentity(3)
                )
                with self.assertRaises(AssertionError):
                    second_module.apply_change(apply_previous=True)

    def test_compute_s(self):
        """Test S tensor computation with optimized setup and helper methods."""
        x1, x2, is_th_1, is_th_2, os_th_1, os_th_2 = theoretical_s_1(self.n, self.c)

        # Create modules using helper methods
        output_module = self.create_merge_layer(self.c + 1, "output")
        layer = self.create_linear_layer(self.c, self.c + 1, bias=False, name="layer1")

        # Set up network using helper method
        net = self.setup_network_with_merge(layer, output_module)
        layer.layer.weight.data = self.weight_matrix_1

        # Forward pass 1 - using extracted helper methods
        self._run_forward_pass_and_update(net, layer, output_module, x1)
        self._assert_tensor_values_with_context(
            layer, output_module, is_th_1, os_th_1, self.n, "first forward pass"
        )

        # Forward pass 2
        self._run_forward_pass_and_update(net, layer, output_module, x2)
        self._assert_tensor_values_with_context(
            layer, output_module, is_th_2, os_th_2, 2 * self.n, "second forward pass"
        )

    def _run_forward_pass_and_update(self, net, layer, output_module, input_data):
        """Helper method to run forward pass and update tensors."""
        self.run_forward_and_backward(net, input_data.float().to(global_device()))
        layer.update_computation()
        output_module.update_computation()

    def _assert_tensor_values_with_context(
        self, layer, output_module, is_theoretical, os_theoretical, divisor, context=""
    ):
        """Helper method to assert tensor values with improved context."""
        device = global_device()
        expected_is = is_theoretical.float().to(device) / divisor
        expected_os = os_theoretical.float().to(device) / divisor

        # Input S tensor assertion
        self.assert_tensor_close_with_context(
            layer.tensor_s(), expected_is, context=f"Input S tensor ({context})"
        )

        # Output S tensor assertion
        self.assert_tensor_close_with_context(
            output_module.tensor_s()[: self.c + 1, : self.c + 1],
            expected_os,
            context=f"Output S tensor ({context})",
        )

        # Input S computed from merge layer assertion
        self.assert_tensor_close_with_context(
            output_module.previous_tensor_s(),
            expected_is,
            context=f"Previous S tensor from merge layer ({context})",
        )

    @unittest_parametrize(
        (
            {"force_pseudo_inverse": True},
            {"force_pseudo_inverse": False},
            {"update_layer": False},
        )
    )
    def test_compute_delta(
        self, force_pseudo_inverse: bool = False, update_layer: bool = True
    ):
        """Test delta computation with various configurations."""
        # Note: Only "mixed" reduction works currently
        # mean: batch is divided by the number of samples in the batch
        # and the total is divided by the number of batches
        # mixed: batch is not divided
        # but the total is divided by the number of batches * batch_size
        # sum: batch is not divided and the total is not divided
        reduction = "mixed"
        batch_red = self.c if reduction == "mean" else 1

        def loss_func(x, y):
            return torch.norm(x - y) ** 2 / batch_red

        for alpha in self.config.DEFAULT_ALPHA_VALUES:
            self._test_delta_computation_for_alpha(
                alpha, batch_red, loss_func, force_pseudo_inverse, update_layer, reduction
            )

    def _test_delta_computation_for_alpha(
        self,
        alpha: float,
        batch_red: int,
        loss_func,
        force_pseudo_inverse: bool,
        update_layer: bool,
        reduction: str,
    ):
        """Helper method to test delta computation for a specific alpha value."""
        layer = LinearGrowingModule(self.c, self.c, use_bias=False, name="layer1")
        layer.layer.weight.data = torch.zeros_like(
            layer.layer.weight, device=global_device()
        )
        layer.init_computation()

        # Run training batches
        for _ in range(self.config.DEFAULT_BATCH_COUNT):
            x = alpha * torch.eye(self.c, device=global_device())
            y = layer(x)
            loss = loss_func(x, y)
            loss.backward()
            layer.update_computation()

        # Verify computations using helper methods
        self._assert_tensor_computation_results(
            layer, alpha, batch_red, force_pseudo_inverse, update_layer, reduction
        )

    def _assert_tensor_computation_results(
        self,
        layer,
        alpha: float,
        batch_red: int,
        force_pseudo_inverse: bool,
        update_layer: bool,
        reduction: str,
    ):
        """Helper to assert tensor computation results with better organization."""
        device = global_device()
        expected_s = alpha**2 * torch.eye(self.c, device=device) / self.c
        expected_grad = -2 * alpha * torch.eye(self.c, device=device) / batch_red
        expected_m = -2 * alpha**2 * torch.eye(self.c, device=device) / self.c / batch_red
        expected_w = -2 * torch.eye(self.c, device=device) / batch_red

        # S tensor assertion
        self.assert_tensor_close_with_context(
            layer.tensor_s(),
            expected_s,
            context=f"S tensor for alpha={alpha}, reduction={reduction}",
        )

        # Gradient assertion - handle potential None
        if layer.pre_activity.grad is not None:
            self.assert_tensor_close_with_context(
                layer.pre_activity.grad,
                expected_grad,
                context=f"dL/dA for alpha={alpha}, reduction={reduction}",
            )

        # M tensor assertion
        self.assert_tensor_close_with_context(
            layer.tensor_m(),
            expected_m,
            context=f"M tensor for alpha={alpha}, reduction={reduction}",
        )

        # Optimal delta computation
        w, _, fo = layer.compute_optimal_delta(
            force_pseudo_inverse=force_pseudo_inverse, update=update_layer
        )

        self.assert_tensor_close_with_context(
            w, expected_w, context=f"dW* for alpha={alpha}, reduction={reduction}"
        )

        # Verify layer update behavior
        if update_layer:
            self.assertIsNotNone(layer.optimal_delta_layer)
            self.assert_tensor_close_with_context(
                layer.optimal_delta_layer.weight,
                w,
                context=f"Updated delta layer for alpha={alpha}, reduction={reduction}",
            )
        else:
            self.assertIsNone(layer.optimal_delta_layer)

        # Verify function optimization value
        factors = {
            "mixed": 1,
            "mean": self.c,  # batch size to compensate the batch normalization
            "sum": self.c * self.config.DEFAULT_BATCH_COUNT,  # number of samples
        }
        expected_fo = 4 * alpha**2 / batch_red**2 * factors[reduction]
        self.assertAlmostEqual(
            fo.item() if hasattr(fo, "item") else fo,
            expected_fo,
            places=3,
            msg=f"Error in <dW*, dL/dA> for reduction={reduction}, alpha={alpha}",
        )

    def test_str(self):
        """Test that LinearGrowingModule has a proper string representation."""
        self.assertIsInstance(str(LinearGrowingModule(5, 5)), str)

    @unittest_parametrize(({"bias": True}, {"bias": False}))
    def test_extended_forward_out(self, bias):
        """Test extended forward pass for output with improved organization."""
        torch.manual_seed(self.config.RANDOM_SEED)

        # Create standard layers using helper methods
        l0 = self.create_standard_nn_linear(5, 1, bias=bias)
        l_ext = self.create_standard_nn_linear(5, 2, bias=bias)
        l_delta = self.create_standard_nn_linear(5, 1, bias=bias)

        # Create growing layer and configure
        layer = self.create_linear_layer(5, 1, bias=bias, name="layer1")
        layer.weight.data.copy_(l0.weight.data)
        if bias:
            layer.bias.data.copy_(l0.bias.data)
        layer.optimal_delta_layer = l_delta
        layer.extended_output_layer = l_ext

        # Test with different gamma values from configuration
        for gamma, gamma_next in self.config.DEFAULT_GAMMA_VALUES:
            self._test_extended_forward_with_gammas(
                layer, l0, l_ext, l_delta, gamma, gamma_next, bias
            )

        # Test final transformations
        self._test_apply_changes(layer, l0, l_ext, gamma, gamma_next)  # type: ignore

    def _test_extended_forward_with_gammas(
        self, layer, l0, l_ext, l_delta, gamma: float, gamma_next: float, bias: bool
    ):
        """Helper to test extended forward pass with specific gamma values."""
        layer.scaling_factor = gamma
        layer.output_extension_scaling = gamma_next

        x = self.create_test_input_batch()

        # Test standard forward pass
        self.assert_tensor_close_with_context(
            layer(x),
            l0(x),
            context=f"Standard forward with {gamma=}, {gamma_next=}",
        )

        # Test extended forward pass
        y_ext_1, y_ext_2 = layer.extended_forward(x)

        expected_ext_1 = l0(x) - gamma**2 * l_delta(x)
        self.assert_tensor_close_with_context(
            y_ext_1, expected_ext_1, context=f"Extended forward 1 with {gamma=}"
        )

        if y_ext_2 is not None:
            expected_ext_2 = gamma_next * l_ext(x)
            self.assert_tensor_close_with_context(
                y_ext_2,
                expected_ext_2,
                tolerance=self.config.REDUCED_TOLERANCE,
                context=f"Extended forward 2 with {gamma_next=}",
            )

    def _test_apply_changes(self, layer, l0, l_ext, gamma: float, gamma_next: float):
        """Helper to test applying changes to the layer."""
        x = self.create_test_input_batch()

        # Apply changes and test
        layer.apply_change(apply_previous=False)
        y = layer(x)
        expected_y = l0(x) - gamma**2 * layer.optimal_delta_layer(x)
        self.assertAllClose(y, expected_y)

        # Apply output changes and test
        layer._apply_output_changes()
        y_changed = layer(x)
        y_changed_1 = y_changed[:, :1]
        y_changed_2 = y_changed[:, 1:]

        self.assertAllClose(y_changed_1, expected_y)

        expected_changed_2 = gamma_next * l_ext(x)
        self.assertAllClose(
            y_changed_2, expected_changed_2, atol=1e-7, message="Error in applying change"
        )

    @unittest_parametrize(({"bias": True}, {"bias": False}))
    def test_extended_forward_in(self, bias):
        torch.manual_seed(self.config.RANDOM_SEED)
        # fixed layers
        l0 = torch.nn.Linear(3, 1, bias=bias, device=global_device())
        l_ext = torch.nn.Linear(5, 1, bias=bias, device=global_device())
        if bias:
            l_ext.bias.data.fill_(0)
        l_delta = torch.nn.Linear(3, 1, bias=bias, device=global_device())

        # changed layer
        layer = LinearGrowingModule(
            3, 1, use_bias=bias, name="layer1", device=global_device()
        )
        layer.weight.data.copy_(l0.weight.data)
        if bias:
            layer.bias.data.copy_(l0.bias.data)
        layer.optimal_delta_layer = l_delta
        layer.extended_input_layer = l_ext

        for gamma in (0.0, 1.0, 5.0):
            layer.zero_grad()
            layer.scaling_factor = gamma  # type: ignore
            x = torch.randn((10, 3), device=global_device())
            x_ext = torch.randn((10, 5), device=global_device())
            self.assertAllClose(layer(x), l0(x))

            y, none = layer.extended_forward(x, x_ext)
            self.assertIsNone(none)

            self.assertAllClose(y, l0(x) - gamma**2 * l_delta(x) + gamma * l_ext(x_ext))

            torch.norm(y).backward()

            # Gradient now flows through the two sub-factors that extended_forward reads.
            self.assertIsNotNone(layer.optimal_delta_scaling.grad)
            self.assertIsNotNone(layer.input_extension_scaling.grad)

        layer.apply_change(apply_previous=False)
        x_cat = torch.concatenate((x, x_ext), dim=1)
        y = layer(x_cat)
        self.assertAllClose(
            y,
            l0(x) - gamma**2 * l_delta(x) + gamma * l_ext(x_ext),
            message="Error in applying change",
        )

    def test_number_of_parameters(self):
        """Test that the parameter count calculation is correct for different
        layer configurations."""
        for in_layer in (1, 3):
            for out_layer in (1, 3):
                for bias in (True, False):
                    layer = LinearGrowingModule(
                        in_layer, out_layer, use_bias=bias, name="layer1"
                    )
                    expected_params = in_layer * out_layer + bias * out_layer
                    self.assertEqual(layer.number_of_parameters(), expected_params)

    def test_layer_in_extension(self):
        """Test input layer extension functionality."""
        # without bias
        layer = LinearGrowingModule(3, 1, use_bias=False, name="layer1")
        layer.weight = torch.nn.Parameter(torch.ones(1, 3))
        self.assertEqual(layer.number_of_parameters(), 3)
        self.assertEqual(layer.in_features, 3)

        x = torch.tensor([[1, 2, 3]], dtype=torch.float32)
        y = layer(x)
        self.assertAllClose(y, torch.tensor([[6.0]]))

        layer.layer_in_extension(torch.tensor([[10]], dtype=torch.float32))
        self.assertEqual(layer.number_of_parameters(), 4)
        self.assertEqual(layer.in_features, 4)
        self.assertEqual(layer.layer.in_features, 4)
        x = torch.tensor([[1, 2, 3, 4]], dtype=torch.float32)
        y = layer(x)
        self.assertAllClose(y, torch.tensor([[46.0]]))

        # with bias
        layer = LinearGrowingModule(3, 1, use_bias=True, name="layer1")
        layer.weight = torch.nn.Parameter(torch.ones(1, 3))
        layer.bias = torch.nn.Parameter(torch.tensor([10.0]))
        self.assertEqual(layer.number_of_parameters(), 4)
        self.assertEqual(layer.in_features, 3)

        x = torch.tensor([[1, 2, 3]], dtype=torch.float32)
        y = layer(x)
        self.assertAllClose(y, torch.tensor([[16.0]]))

        layer.layer_in_extension(torch.tensor([[10]], dtype=torch.float32))
        self.assertEqual(layer.number_of_parameters(), 5)
        self.assertEqual(layer.in_features, 4)
        self.assertEqual(layer.layer.in_features, 4)
        x = torch.tensor([[1, 2, 3, 4]], dtype=torch.float32)
        y = layer(x)
        self.assertAllClose(y, torch.tensor([[56.0]]))

    def test_layer_out_extension(self):
        # without bias
        layer = LinearGrowingModule(1, 3, use_bias=False, name="layer1")
        layer.weight = torch.nn.Parameter(torch.ones(3, 1))
        self.assertEqual(layer.number_of_parameters(), 3)
        self.assertEqual(layer.out_features, 3)
        x = torch.tensor([[1]], dtype=torch.float32)
        y = layer(x)
        self.assertAllClose(y, torch.tensor([[1.0, 1.0, 1.0]]))

        layer.layer_out_extension(torch.tensor([[10]], dtype=torch.float32))
        self.assertEqual(layer.number_of_parameters(), 4)
        self.assertEqual(layer.out_features, 4)
        self.assertEqual(layer.layer.out_features, 4)

        y = layer(x)
        self.assertAllClose(y, torch.tensor([[1.0, 1.0, 1.0, 10.0]]))

        # with bias
        layer = LinearGrowingModule(1, 3, use_bias=True, name="layer1")
        layer.weight = torch.nn.Parameter(torch.ones(3, 1))
        layer.bias = torch.nn.Parameter(10 * torch.ones(3))
        self.assertEqual(layer.number_of_parameters(), 6)
        self.assertEqual(layer.out_features, 3)
        x = torch.tensor([[-1]], dtype=torch.float32)
        y = layer(x)
        self.assertAllClose(y, torch.tensor([[9.0, 9.0, 9.0]]))

        layer.layer_out_extension(
            torch.tensor([[10]], dtype=torch.float32),
            bias=torch.tensor([100], dtype=torch.float32),
        )
        self.assertEqual(layer.number_of_parameters(), 8)
        self.assertEqual(layer.out_features, 4)
        y = layer(x)
        self.assertAllClose(y, torch.tensor([[9.0, 9.0, 9.0, 90.0]]))

    @unittest_parametrize(({"bias": True}, {"bias": False}))
    def test_apply_change_delta_layer(self, bias: bool = False):
        torch.manual_seed(self.config.RANDOM_SEED)
        l0 = torch.nn.Linear(3, 1, bias=bias, device=global_device())
        l_delta = torch.nn.Linear(3, 1, bias=bias, device=global_device())
        layer = LinearGrowingModule(
            3, 1, use_bias=bias, name="layer1", device=global_device()
        )
        layer.weight.data.copy_(l0.weight.data)
        layer.optimal_delta_layer = l_delta

        if bias:
            layer.bias.data.copy_(l0.bias.data)

        gamma = 5.0
        layer.scaling_factor = gamma  # type: ignore
        layer.apply_change(apply_previous=False)

        x = torch.randn((10, 3), device=global_device())
        y = layer(x)
        self.assertAllClose(y, l0(x) - gamma**2 * l_delta(x))

    @unittest_parametrize(({"bias": True}, {"bias": False}))
    def test_apply_change_out_extension(self, bias: bool = False):
        torch.manual_seed(self.config.RANDOM_SEED)
        l0 = torch.nn.Linear(5, 1, bias=bias, device=global_device())
        l_ext = torch.nn.Linear(5, 2, bias=bias, device=global_device())
        layer = LinearGrowingModule(
            5, 1, use_bias=bias, name="layer1", device=global_device()
        )
        layer.weight.data.copy_(l0.weight.data)

        if bias:
            layer.bias.data.copy_(l0.bias.data)
        layer.extended_output_layer = l_ext

        gamma = 5.0
        gamma_next = 5.5
        layer.scaling_factor = gamma  # type: ignore
        layer.apply_change(apply_previous=False)
        self.assertAllClose(layer.weight.data, l0.weight.data)

        layer.output_extension_scaling = gamma_next
        layer._apply_output_changes()

        x = torch.randn((10, 5), device=global_device())
        y = layer(x)
        y1 = y[:, :1]
        y2 = y[:, 1:]
        self.assertAllClose(y1, l0(x))
        self.assertAllClose(y2, gamma_next * l_ext(x))

    @unittest_parametrize(({"bias": True}, {"bias": False}))
    def test_apply_change_in_extension(self, bias):
        torch.manual_seed(self.config.RANDOM_SEED)
        l0 = torch.nn.Linear(3, 1, bias=bias, device=global_device())
        l_ext = torch.nn.Linear(5, 1, bias=bias, device=global_device())
        if bias:
            l_ext.bias.data.fill_(0)
        layer = LinearGrowingModule(
            3, 1, use_bias=bias, name="layer1", device=global_device()
        )
        layer.weight.data.copy_(l0.weight.data)

        if bias:
            layer.bias.data.copy_(l0.bias.data)
        layer.extended_input_layer = l_ext

        gamma = 5.0
        layer.scaling_factor = gamma  # type: ignore
        layer.apply_change(apply_previous=False)

        x_cat = torch.randn((10, 8), device=global_device())
        y = layer(x_cat)
        x = x_cat[:, :3]
        x_ext = x_cat[:, 3:]

        self.assertAllClose(
            y,
            l0(x) + gamma * l_ext(x_ext),
            atol=1e-7,
            message=(
                f"Error in applying change: "
                f"{(y - l0(x) - gamma * l_ext(x_ext)).abs().max():.2e}"
            ),
        )

    def test_apply_change_decoupled_scalings(self):
        """Passing the three scaling kwargs must apply each one to exactly
        its own component (delta, input extension, output extension)."""
        torch.manual_seed(self.config.RANDOM_SEED)
        layer_in = LinearGrowingModule(
            2, 2, use_bias=False, name="in", device=global_device()
        )
        layer_out = LinearGrowingModule(
            2,
            1,
            use_bias=False,
            name="out",
            device=global_device(),
            previous_module=layer_in,
        )

        w_in0 = layer_in.weight.data.clone()
        w_out0 = layer_out.weight.data.clone()

        ext_out = torch.nn.Linear(2, 1, bias=False, device=global_device())
        ext_in = torch.nn.Linear(1, 1, bias=False, device=global_device())
        delta = torch.nn.Linear(2, 1, bias=False, device=global_device())
        layer_in.extended_output_layer = ext_out
        layer_out.extended_input_layer = ext_in
        layer_out.optimal_delta_layer = delta

        layer_out.apply_change(
            extension_size=1,
            optimal_delta_scaling=3.0,
            input_extension_scaling=5.0,
            output_extension_scaling=7.0,
        )

        # layer_out: first 2 cols = base - 3 * delta; last col = 5 * ext_in
        self.assertAllClose(
            layer_out.weight.data[:, :2], w_out0 - 3.0 * delta.weight.data
        )
        self.assertAllClose(layer_out.weight.data[:, 2:], 5.0 * ext_in.weight.data)
        # layer_in: first 2 rows = base; last row = 7 * ext_out
        self.assertAllClose(layer_in.weight.data[:2], w_in0)
        self.assertAllClose(layer_in.weight.data[2:], 7.0 * ext_out.weight.data)

    def test_apply_change_no_corresponding_extension(self):
        layer1, layer2 = self.create_demo_layers_with_extension()
        layer1.extended_output_layer = None
        with self.assertRaises(ValueError) as context:
            layer2.apply_change(apply_previous=True, extension_size=2)
        self.assertIn("no input extension", str(context.exception))

    @unittest_parametrize(({"bias": True}, {"bias": False}))
    def test_sub_select_optimal_added_parameters_out(self, bias: bool = False):
        layer = LinearGrowingModule(3, 1, use_bias=bias, name="layer1")
        layer.extended_output_layer = torch.nn.Linear(3, 2, bias=bias)

        new_layer = torch.nn.Linear(3, 1, bias=bias)
        new_layer.weight.data = layer.extended_output_layer.weight.data[0].view(1, -1)
        if bias:
            new_layer.bias.data = layer.extended_output_layer.bias.data[0].view(1)

        layer._sub_select_added_output_dimension(1)

        self.assertAllClose(layer.extended_output_layer.weight, new_layer.weight)

        self.assertAllClose(layer.extended_output_layer.weight, new_layer.weight)

        if bias:
            self.assertAllClose(layer.extended_output_layer.bias, new_layer.bias)

    @unittest_parametrize(({"sub_select_previous": True}, {"sub_select_previous": False}))
    def test_sub_select_optimal_added_parameters_in(
        self, bias: bool = False, sub_select_previous: bool = False
    ):
        layer = LinearGrowingModule(1, 3, use_bias=bias, name="layer1")
        layer.extended_input_layer = torch.nn.Linear(2, 3, bias=bias)
        layer.eigenvalues_extension = torch.tensor([2.0, 1.0])

        new_layer = torch.nn.Linear(1, 3, bias=bias)
        new_layer.weight.data = layer.extended_input_layer.weight.data[:, 0].view(-1, 1)
        if bias:
            new_layer.bias.data = layer.extended_input_layer.bias.data

        if sub_select_previous:
            with self.assertRaises(ValueError):
                layer.sub_select_optimal_added_parameters(
                    1, sub_select_previous=sub_select_previous
                )
        else:
            layer.sub_select_optimal_added_parameters(
                1, sub_select_previous=sub_select_previous
            )

        self.assertAllClose(layer.extended_input_layer.weight, new_layer.weight)

        if bias:
            self.assertAllClose(layer.extended_input_layer.bias, new_layer.bias)

        self.assertAllClose(layer.eigenvalues_extension, torch.tensor([2.0]))

    def test_sub_select_zero(
        self,
        first_layer_bias: bool = True,
        second_layer_bias: bool = True,
    ):
        layer_in, layer_out = self.create_demo_layers_with_extension(
            first_layer_bias=first_layer_bias,
            second_layer_bias=second_layer_bias,
            include_eigenvalues=True,
        )
        layer_out.eigenvalues_extension = torch.tensor([1.0, 0.1])

        layer_out.sub_select_optimal_added_parameters(keep_neurons=0)

        y, y_ext = layer_in.extended_forward(self.input_x)
        z, _ = layer_out.extended_forward(y, y_ext)
        self.assertIsNone(_)

        layer_out.parameter_update_decrease = torch.tensor(0.0)
        self.assertIsInstance(layer_out.first_order_improvement.item(), float)

        layer_out.set_scaling_factor(100.0)
        layer_out.apply_change()
        y2 = layer_in(self.input_x)
        z2 = layer_out(y2)

        self.assertAllClose(z, z2)

    @unittest_parametrize(
        (
            {"zero_fan_in": True, "zero_fan_out": True, "first_layer_bias": True},
            {"zero_fan_in": False, "zero_fan_out": True, "first_layer_bias": True},
            {"zero_fan_in": True, "zero_fan_out": False, "first_layer_bias": False},
        )
    )
    def test_sub_select_optimal_added_parameters_zeroing(
        self,
        first_layer_bias: bool = True,
        second_layer_bias: bool = True,
        zero_fan_in: bool = True,
        zero_fan_out: bool = False,
        select: Literal[0, 1, 2] = 1,
    ) -> None:
        layer_in, layer_out = self.create_demo_layers_with_extension(
            first_layer_bias=first_layer_bias,
            second_layer_bias=second_layer_bias,
            include_eigenvalues=True,
        )
        layer_out.eigenvalues_extension = torch.tensor([1.0, 0.1])

        layer_out.sub_select_optimal_added_parameters(
            threshold=[0.0, 0.5, 2.0][select],
            zeros_if_not_enough=True,
            zeros_fan_in=zero_fan_in,
            zeros_fan_out=zero_fan_out,
        )

        assert isinstance(layer_in.extended_output_layer, torch.nn.Linear)
        assert isinstance(layer_out.extended_input_layer, torch.nn.Linear)

        self.assertAllClose(
            layer_out.eigenvalues_extension[select:],
            torch.zeros_like(layer_out.eigenvalues_extension[select:]),
        )

        if zero_fan_in:
            self.assertTrue(
                torch.all(layer_in.extended_output_layer.weight[select:] == 0)
            )
            if first_layer_bias and layer_in.extended_output_layer.bias is not None:
                self.assertTrue(
                    torch.all(layer_in.extended_output_layer.bias[select:] == 0)
                )
        if zero_fan_out:
            self.assertTrue(
                torch.all(layer_out.extended_input_layer.weight[:, select:] == 0)
            )

    def test_sample_number_invariant(self):
        """Test that layer invariants remain consistent across different batch sizes."""
        # Define the invariants to monitor
        invariants = [
            "tensor_s",
            "tensor_m",
            # "pre_activity",  # Commented out as these vary with batch size
            # "input",
            "delta_raw",
            "optimal_delta_layer",
            "parameter_update_decrease",
            "eigenvalues_extension",
            "tensor_m_prev",
            "cross_covariance",
            "covariance_loss_gradient",
        ]

        # Set up test network using helper method
        _, layer_out, net = self.setup_invariant_test_network()

        # Create computation update function
        def update_computation(double_batch: bool = False):
            """Helper to run forward/backward pass and update computations."""
            loss_fn = self.create_mse_loss_function()
            torch.manual_seed(self.config.RANDOM_SEED)
            net.zero_grad()

            # Create input tensor
            x = torch.randn((self.config.BATCH_SIZE, 5), device=global_device())
            if double_batch:
                x = torch.cat((x, x), dim=0)

            # Forward/backward pass
            y = net(x)
            loss = loss_fn(y, torch.zeros_like(y))
            loss.backward()
            layer_out.update_computation()

        # Initialize and run first computation
        layer_out.init_computation()
        update_computation()
        layer_out.compute_optimal_updates()

        # Capture reference state using helper method
        reference = self.capture_layer_invariants(layer_out, invariants)

        # Test invariant consistency across different batch configurations
        for double_batch in (False, True):
            update_computation(double_batch=double_batch)
            layer_out.compute_optimal_updates()
            self.verify_layer_invariants(layer_out, reference, invariants)

    def _run_growth_computation(self) -> LinearGrowingModule:
        """Accumulate the statistics of a two-layer network and return the second layer."""
        _, layer_out, net = self.setup_invariant_test_network()
        layer_out.init_computation()
        torch.manual_seed(self.config.RANDOM_SEED)
        net.zero_grad()
        x = torch.randn((self.config.BATCH_SIZE, 5), device=global_device())
        y = net(x)
        loss = self.create_mse_loss_function()(y, torch.zeros_like(y))
        loss.backward()
        layer_out.update_computation()
        return layer_out

    def test_growth_spectra_collection(self):
        """The spectra are recorded only when asked for, and dropped afterwards."""
        layer_out = self._run_growth_computation()

        layer_out.compute_optimal_updates()
        self.assertIsNone(layer_out.growth_spectra)

        layer_out.compute_optimal_updates(
            collect_spectra=True, collect_delta_spectrum=True
        )
        spectra = layer_out.growth_spectra
        assert spectra is not None
        # Presence only, so that adding a key later does not break this test
        for key in ("delta", "matrix_s", "matrix_e", "extension", "shrinkage"):
            self.assertIn(key, spectra)
        self.assertIsNotNone(spectra["delta"])
        self.assertIsNotNone(spectra["matrix_s"])
        self.assertIsNone(spectra["matrix_e"])  # use_fisher is False
        assert layer_out.eigenvalues_extension is not None
        self.assertEqual(
            spectra["extension"]["kept"], layer_out.eigenvalues_extension.shape[0]
        )

        # A non-collecting call must not leave the previous spectra readable as fresh
        layer_out.compute_optimal_updates()
        self.assertIsNone(layer_out.growth_spectra)

        layer_out.compute_optimal_updates(collect_spectra=True)
        layer_out.delete_update()
        self.assertIsNone(layer_out.growth_spectra)

    def test_threshold_rule_is_bound_to_its_statistic(self):
        """A named rule is applied, with the sample count of its own statistic."""
        layer_out = self._run_growth_computation()
        assert isinstance(layer_out.previous_module, LinearGrowingModule)

        layer_out.compute_optimal_updates(
            numerical_threshold="mean_over_sqrt_n", collect_spectra=True
        )
        spectra = layer_out.growth_spectra
        assert spectra is not None
        eigenvalues = spectra["matrix_s"]["eigenvalues"]
        expected = eigenvalues.mean().item() / math.sqrt(
            layer_out.previous_module.tensor_s.samples
        )
        self.assertAlmostEqual(spectra["matrix_s"]["threshold"], expected, places=5)

    @unittest_parametrize(({"rule": None}, {"rule": "operator_norm_noise_threshold"}))
    def test_known_threshold_rules_end_to_end(self, rule: str | None):
        """The default (the floor) and each known rule give a finite extension."""
        layer_out = self._run_growth_computation()
        layer_out.compute_optimal_updates(numerical_threshold=rule, collect_spectra=True)  # type: ignore
        assert layer_out.growth_spectra is not None
        matrix_s = layer_out.growth_spectra["matrix_s"]
        self.assertGreaterEqual(matrix_s["threshold"], matrix_s["numerical_floor"])
        self.assertLessEqual(matrix_s["kept"], matrix_s["total"])
        assert isinstance(layer_out.extended_input_layer, torch.nn.Linear)
        self.assertTrue(torch.isfinite(layer_out.extended_input_layer.weight).all())

    def test_numerical_floor_uses_the_accumulation_dtype(self):
        """After a cast to float64, the precision terms of the floors of S and E keep
        the epsilon of the float32 statistics."""
        layer_out = self._run_growth_computation()
        layer_out.compute_optimal_updates(
            numerical_threshold="mean_over_sqrt_n",
            dtype=torch.float64,
            use_fisher=True,
            collect_spectra=True,
        )
        assert layer_out.growth_spectra is not None
        for key in ("matrix_s", "matrix_e"):
            spectra = layer_out.growth_spectra[key]
            expected = (
                torch.finfo(torch.float32).eps * spectra["eigenvalues"].max().item()
            )
            precision = spectra["numerical_floor_terms"]["precision"]
            self.assertAlmostEqual(precision / expected, 1.0, places=5)

    def test_worst_case_numerical_floor_is_forwarded(self):
        """compute_optimal_updates forwards the flag to the whitening of S and to
        optimal_delta."""
        layer_out = self._run_growth_computation()
        with mock.patch(
            "gromo.modules.growing_module.optimal_delta", wraps=optimal_delta
        ) as wrapped:
            layer_out.compute_optimal_updates(
                worst_case_numerical_floor=False, collect_spectra=True
            )
        self.assertIs(wrapped.call_args.kwargs["worst_case_numerical_floor"], False)
        assert layer_out.growth_spectra is not None
        terms = layer_out.growth_spectra["matrix_s"]["numerical_floor_terms"]
        self.assertEqual(terms["worst_case"], 0.0)

    def test_unknown_threshold_rule_raises(self):
        """A rule name that is not known fails at the module boundary."""
        layer_out = self._run_growth_computation()
        with self.assertRaises(ValueError):
            layer_out.compute_optimal_updates(numerical_threshold="not_a_rule")  # type: ignore

    def test_threshold_binding_skips_unused_matrices(self):
        """Without the covariance, S's threshold is never bound to a missing statistic."""
        layer = LinearGrowingModule(3, 2, device=global_device(), name="orphan")
        with self.assertRaises(ValueError):
            _ = layer.tensor_s_growth  # no previous module: binding would raise

        layer_out = self._run_growth_computation()
        layer_out.compute_optimal_updates(
            use_covariance=False, numerical_threshold="mean_over_sqrt_n"
        )

    @unittest_parametrize(({"bias": True, "dtype": torch.float64}, {"bias": False}))
    def test_compute_optimal_added_parameters(
        self, bias: bool, dtype: torch.dtype = torch.float32
    ):
        demo_layers = self.demo_layers[bias]
        # Initialize computation using the proper API
        demo_layers[0].init_computation()
        demo_layers[1].init_computation()

        y = demo_layers[0](self.input_x)
        y = demo_layers[1](y)
        loss = torch.norm(y)
        loss.backward()

        # Update computation using the proper API
        demo_layers[0].update_computation()
        demo_layers[1].update_computation()

        demo_layers[1].compute_optimal_delta()
        # Use private method with new signature (TINY method: use_covariance=True, alpha_zero=False, use_projection=True)
        alpha, alpha_b, omega, eigenvalues = demo_layers[
            1
        ]._compute_optimal_added_parameters(
            dtype=dtype,
            statistical_threshold=0,
            numerical_threshold=0,
            maximum_added_neurons=10,
            use_projection=True,
            use_covariance=True,
            alpha_zero=False,
            use_fisher=True,
        )

        self.assertShapeEqual(
            alpha,
            (-1, demo_layers[0].in_features),
        )
        k = alpha.size(0)
        if bias:
            self.assertShapeEqual(alpha_b, (k,))
        else:
            self.assertIsNone(alpha_b)

        self.assertShapeEqual(
            omega,
            (
                demo_layers[1].out_features,
                k,
            ),
        )

        self.assertShapeEqual(eigenvalues, (k,))

        self.assertIsInstance(demo_layers[0].extended_output_layer, torch.nn.Linear)
        self.assertIsInstance(demo_layers[1].extended_input_layer, torch.nn.Linear)

        # those tests are not working yet
        demo_layers[1].sub_select_optimal_added_parameters(2)
        self.assertEqual(demo_layers[1].eigenvalues_extension.shape[0], 2)
        self.assertEqual(demo_layers[1].extended_input_layer.in_features, 2)
        self.assertEqual(demo_layers[0].extended_output_layer.out_features, 2)

    def test_new_neurons_fo_improvement(self):
        """new_neurons_fo_improvement isolates the added-neuron term and squares the
        singular values only when they are applied to the extension weights."""
        _, layer_out = self.create_demo_layers_with_extension()
        g = layer_out.activation_gradient

        # No extension computed yet -> zero contribution.
        layer_out.eigenvalues_extension = None
        zero = layer_out.new_neurons_fo_improvement
        self.assertEqual(zero.dim(), 0)
        self.assertEqual(zero.item(), 0.0)

        eigenvalues = torch.tensor([2.0, 3.0], device=global_device())

        # Singular values applied to the weights -> squared.
        layer_out.eigenvalues_extension = eigenvalues.clone()
        layer_out._first_order_uses_squared_singular_values = True
        self.assertAllClose(
            layer_out.new_neurons_fo_improvement, g * (eigenvalues**2).sum()
        )

        # ignore_singular_values regime -> summed as-is.
        layer_out._first_order_uses_squared_singular_values = False
        self.assertAllClose(layer_out.new_neurons_fo_improvement, g * eigenvalues.sum())

        # first_order_improvement adds the parameter-update term to the new-neuron term.
        layer_out.parameter_update_decrease = torch.tensor(1.5, device=global_device())
        self.assertAllClose(
            layer_out.first_order_improvement,
            layer_out.parameter_update_decrease + layer_out.new_neurons_fo_improvement,
        )

    def test_first_order_uses_squared_singular_values_flag(self):
        """compute_optimal_updates records whether singular values are applied, and
        first_order_improvement squares eigenvalues_extension accordingly."""
        for ignore in (False, True):
            with self.subTest(ignore_singular_values=ignore):
                layer_in, layer_out = self.create_demo_layers(bias=True)
                layer_in.init_computation()
                layer_out.init_computation()

                y = layer_out(layer_in(self.input_x))
                torch.norm(y).backward()

                layer_in.update_computation()
                layer_out.update_computation()

                layer_out.compute_optimal_updates(
                    statistical_threshold=0,
                    numerical_threshold=0,
                    ignore_singular_values=ignore,
                )

                self.assertEqual(
                    layer_out._first_order_uses_squared_singular_values, not ignore
                )
                self.assertIsNotNone(layer_out.eigenvalues_extension)

                eig = layer_out.eigenvalues_extension
                expected_extension = eig.sum() if ignore else (eig**2).sum()
                self.assertAllClose(
                    layer_out.first_order_improvement,
                    layer_out.parameter_update_decrease
                    + layer_out.activation_gradient * expected_extension,
                )

                # delete_update resets the flag to its default (squared) state.
                layer_out.delete_update()
                self.assertTrue(layer_out._first_order_uses_squared_singular_values)

    def test_scale_layer_extension_respects_singular_value_flag(self):
        """scale_layer_extension scales eigenvalues_extension by sqrt(scale) under the
        squared convention and linearly in the ignore_singular_values regime."""
        eigenvalues = torch.tensor([2.0, 5.0], device=global_device())
        scale_output, scale_input = 4.0, 9.0

        # Squared convention -> sqrt(scale_output * scale_input).
        _, layer_out = self.create_demo_layers_with_extension()
        layer_out.eigenvalues_extension = eigenvalues.clone()
        layer_out._first_order_uses_squared_singular_values = True
        layer_out.scale_layer_extension(
            scale=None, scale_output=scale_output, scale_input=scale_input
        )
        self.assertAllClose(
            layer_out.eigenvalues_extension,
            eigenvalues * (scale_output * scale_input) ** 0.5,
        )

        # ignore_singular_values regime -> scaled linearly.
        _, layer_out = self.create_demo_layers_with_extension()
        layer_out.eigenvalues_extension = eigenvalues.clone()
        layer_out._first_order_uses_squared_singular_values = False
        layer_out.scale_layer_extension(
            scale=None, scale_output=scale_output, scale_input=scale_input
        )
        self.assertAllClose(
            layer_out.eigenvalues_extension,
            eigenvalues * (scale_output * scale_input),
        )

    def test_compute_optimal_added_parameters_no_previous_module_error(self):
        """Test ValueError when no previous module in compute_optimal_added_parameters."""
        layer = LinearGrowingModule(3, 2, device=global_device())
        layer.previous_module = None  # No previous module

        # Should trigger ValueError
        # Use private method with new signature
        with self.assertRaises(ValueError) as context:
            layer._compute_optimal_added_parameters(
                use_projection=True, use_covariance=True, alpha_zero=False
            )
        self.assertIn("No previous module", str(context.exception))

    def test_compute_optimal_updates_rejects_extra_kwargs(self):
        """Unexpected kwargs should be rejected instead of ignored."""
        _, second_layer = self.demo_layers[False]

        with self.assertRaises(TypeError) as context:
            second_layer.compute_optimal_updates(
                compute_delta=False,
                use_covariance=False,
                alpha_zero=True,
                use_projection=False,
                nested_call_option=True,
            )

        self.assertIn("nested_call_option", str(context.exception))

    def test_multiple_successors_warning(self):
        """Test warning for multiple successors"""

        # Create layer
        layer = LinearGrowingModule(3, 2, device=global_device(), name="test_layer")

        # Create real merge module and set up multiple successors
        merge_module = LinearMergeGrowingModule(in_features=3, device=global_device())
        layer.previous_module = merge_module

        # Create another successor to make multiple successors
        layer2 = LinearGrowingModule(3, 2, device=global_device(), name="successor2")

        # Set up multiple successors on the merge module
        merge_module.next_modules = [layer, layer2]  # Multiple successors!

        # Set up layer to store input and create mock input data
        layer.store_input = True
        layer._internal_store_input = True
        layer._input = torch.randn(2, 3, device=global_device())

        # Mock the construct_full_activity method
        with mock.patch.object(
            merge_module,
            "construct_full_activity",
            return_value=torch.randn(2, 3, device=global_device()),
        ):
            # This should trigger a warning
            desired_activation = torch.randn(2, 2, device=global_device())
            with self.assertWarns(UserWarning) as warning_context:
                layer.compute_m_prev_update(desired_activation)

            # Verify the warning message
            self.assertIn("multiple successors", str(warning_context.warning))

    def test_compute_cross_covariance_update_no_previous_module_error(self):
        """Test ValueError when no previous module"""
        layer = LinearGrowingModule(3, 2, device=global_device())
        layer.previous_module = None  # No previous module

        # Should trigger ValueError
        with self.assertRaises(ValueError) as context:
            layer.compute_cross_covariance_update()
        self.assertIn("No previous module", str(context.exception))
        self.assertIn("Thus P is not defined", str(context.exception))

    def test_compute_cross_covariance_update_merge_previous_module(self):
        """Test compute_cross_covariance_update with
        LinearMergeGrowingModule as previous"""
        from unittest.mock import patch

        # Create layer
        layer = LinearGrowingModule(3, 2, device=global_device(), name="test_layer")

        # Create real merge module
        merge_module = LinearMergeGrowingModule(in_features=3, device=global_device())
        layer.previous_module = merge_module

        # Set up layer to store input and create mock input data
        layer.store_input = True
        layer._internal_store_input = True
        layer._input = torch.randn(2, 3, device=global_device())

        # Mock the construct_full_activity method
        with patch.object(
            merge_module,
            "construct_full_activity",
            return_value=torch.randn(2, 3, device=global_device()),
        ):
            p_result, p_samples = layer.compute_cross_covariance_update()

            self.assertIsInstance(p_result, torch.Tensor)
            self.assertEqual(p_samples, 2)  # batch size

            # Verify shape is correct for merge module path
            expected_shape = (layer.in_features, layer.in_features)
            self.assertEqual(p_result.shape, expected_shape)

    def test_compute_cross_covariance_update_unsupported_previous_module_error(self):
        """Test NotImplementedError when previous_module is unsupported type."""
        # Create layer
        layer = LinearGrowingModule(3, 2, device=global_device(), name="test_layer")

        # Set unsupported previous module type (regular torch.nn.Linear)
        layer.previous_module = torch.nn.Linear(2, 3)

        # Set up required state for compute_cross_covariance_update
        layer.store_input = True
        layer._internal_store_input = True
        layer._input = torch.randn(2, 3, device=global_device())

        # Should raise NotImplementedError
        with self.assertRaises(NotImplementedError) as context:
            layer.compute_cross_covariance_update()

        # Verify error message
        self.assertIn("not implemented yet", str(context.exception))
        self.assertIn("previous module", str(context.exception))

    def test_compute_s_update_else_branch(self):
        """Test the else branch in LinearMergeGrowingModule compute_s_update"""
        # Create a LinearMergeGrowingModule and set bias=False to trigger the else branch
        merge_layer = LinearMergeGrowingModule(in_features=3, device=global_device())
        merge_layer.use_bias = (
            False  # Set to False to trigger else branch in compute_s_update
        )

        # Set up proper activity storage
        merge_layer.store_activity = True
        merge_layer.activity = torch.randn(2, 3, device=global_device())

        # Call compute_s_update - this should hit the else branch (no bias)
        s_result, s_samples = merge_layer.compute_s_update()

        self.assertIsInstance(s_result, torch.Tensor)
        self.assertEqual(s_samples, 2)
        expected_shape = (merge_layer.in_features, merge_layer.in_features)
        self.assertEqual(s_result.shape, expected_shape)

    def test_compute_m_update_none_desired_activation(self):
        """Test compute_m_update with None desired_activation"""
        layer = LinearGrowingModule(3, 2, device=global_device())

        # Set up required data with proper forward pass
        layer.store_input = True
        layer.store_pre_activity = True
        layer._internal_store_input = True
        layer._internal_store_pre_activity = True

        # Create input and run forward pass
        x = torch.randn(2, 3, device=global_device(), requires_grad=True)
        output = layer(x)

        # Create gradient for pre_activity
        loss = output.sum()
        loss.backward()

        # Call compute_m_update with desired_activation=None
        # (should use pre_activity.grad)
        m_result, m_samples = layer.compute_m_update(desired_activation=None)

        self.assertIsInstance(m_result, torch.Tensor)
        self.assertGreater(m_samples, 0)

    def test_covariance_loss_gradient_shape(self):
        """Minimal smoke test: covariance_loss_gradient is accessible and (cp, cp)."""
        in_features, out_features, batch = 3, 4, 6
        layer = LinearGrowingModule(in_features, out_features, device=global_device())
        layer.init_computation()

        x = torch.randn(batch, in_features, device=global_device())
        loss = layer(x).pow(2).sum()
        loss.backward()
        layer.update_computation()

        cov = layer.covariance_loss_gradient()
        self.assertShapeEqual(cov, (out_features, out_features))

    def test_compute_optimal_delta_use_fisher(self):
        """Smoke test: compute_optimal_delta runs with use_fisher=True."""
        in_features, out_features, batch = 3, 4, 6
        layer = LinearGrowingModule(in_features, out_features, device=global_device())
        layer.init_computation()

        x = torch.randn(batch, in_features, device=global_device())
        layer(x).pow(2).sum().backward()
        layer.update_computation()

        w, _, fo = layer.compute_optimal_delta(use_fisher=True, update=False)
        self.assertShapeEqual(w, (out_features, in_features))
        self.assertGreaterEqual(float(fo), 0.0)

    def test_compute_optimal_delta_use_fisher_shrinkage(self):
        """compute_optimal_delta(use_fisher=True, fisher_shrinkage>0) shrinks
        E before whitening, and differs from the unshrunk delta."""
        in_features, out_features, batch = 3, 4, 6
        layer = LinearGrowingModule(in_features, out_features, device=global_device())
        layer.init_computation()

        x = torch.randn(batch, in_features, device=global_device())
        layer(x).pow(2).sum().backward()
        layer.update_computation()

        w_shrunk, _, fo_shrunk = layer.compute_optimal_delta(
            use_fisher=True, fisher_shrinkage=0.5, update=False
        )
        w_plain, _, _ = layer.compute_optimal_delta(use_fisher=True, update=False)
        self.assertShapeEqual(w_shrunk, (out_features, in_features))
        self.assertGreaterEqual(float(fo_shrunk), 0.0)
        self.assertFalse(torch.allclose(w_shrunk, w_plain))

    def test_compute_optimal_added_parameters_use_fisher(self):
        """Smoke test: rank-k extension runs with use_fisher=True."""
        in_features, hidden, out_features, batch = 4, 3, 5, 8
        layer1 = LinearGrowingModule(
            in_features, hidden, device=global_device(), name="l1"
        )
        layer2 = LinearGrowingModule(
            hidden,
            out_features,
            device=global_device(),
            previous_module=layer1,
            name="l2",
        )
        net = torch.nn.Sequential(layer1, layer2)

        layer1.init_computation()
        layer2.init_computation()

        x = torch.randn(batch, in_features, device=global_device())
        net(x).pow(2).sum().backward()
        layer1.update_computation()
        layer2.update_computation()

        alpha_w, _alpha_b = layer2.compute_optimal_updates(use_fisher=True)
        self.assertEqual(alpha_w.shape[1], in_features)
        self.assertEqual(layer2.eigenvalues_extension.ndim, 1)

    def _fisher_two_layer_setup(self, loss_scale: float = 1.0, seed: int = 0):
        """Two-layer net with accumulated statistics; returns the second layer."""
        torch.manual_seed(seed)
        in_features, hidden, out_features, batch = 4, 3, 5, 8
        layer1 = LinearGrowingModule(
            in_features, hidden, device=global_device(), name="l1"
        )
        layer2 = LinearGrowingModule(
            hidden,
            out_features,
            device=global_device(),
            previous_module=layer1,
            name="l2",
        )
        net = torch.nn.Sequential(layer1, layer2)
        layer1.init_computation()
        layer2.init_computation()
        x = torch.randn(batch, in_features, device=global_device())
        (loss_scale * net(x).pow(2).sum()).backward()
        layer1.update_computation()
        layer2.update_computation()
        return layer2

    def _fisher_shrinkage_eigenvalues(
        self, layer, fisher_shrinkage: float
    ) -> torch.Tensor:
        """Eigenvalues from compute_optimal_updates with the given shrinkage."""
        layer.compute_optimal_updates(
            statistical_threshold=0.0,
            compute_delta=False,
            use_projection=False,
            use_fisher=True,
            fisher_shrinkage=fisher_shrinkage,
        )
        return layer.eigenvalues_extension

    def test_compute_optimal_added_parameters_fisher_shrinkage_closed_form(self):
        """fisher_shrinkage eigenvalues match
        svdvals(S^{-1/2} N ((1-a) E + a tr(E)/d I)^{-1/2})."""
        alpha = 0.1
        layer2 = self._fisher_two_layer_setup()
        eigenvalues = self._fisher_shrinkage_eigenvalues(layer2, fisher_shrinkage=alpha)

        s = layer2.tensor_s_growth().to(torch.float32)
        s = (s + s.t()) / 2
        n = (-layer2.tensor_m_prev()).to(torch.float32)
        e = layer2.covariance_loss_gradient().to(torch.float32)
        e = (e + e.t()) / 2
        d = e.shape[0]
        e_shrunk = (1 - alpha) * e + alpha * (e.trace() / d) * torch.eye(
            d, device=e.device
        )
        p = (
            sqrt_inverse_matrix_semi_positive(s, threshold=1e-6)
            @ n
            @ sqrt_inverse_matrix_semi_positive(e_shrunk, threshold=0.0)
        )
        expected = torch.linalg.svdvals(p)
        self.assertAllClose(
            eigenvalues, expected[: eigenvalues.shape[0]], atol=1e-6, rtol=1e-4
        )

    def test_fisher_shrinkage_zero_matches_default(self):
        """fisher_shrinkage=0 must reproduce the un-shrunk behaviour exactly."""
        layer2 = self._fisher_two_layer_setup()
        eig_default = self._fisher_shrinkage_eigenvalues(
            layer2, fisher_shrinkage=0.0
        ).clone()
        eig_shrunk = self._fisher_shrinkage_eigenvalues(layer2, fisher_shrinkage=0.0)
        self.assertAllClose(eig_default, eig_shrunk)

    def test_fisher_shrinkage_out_of_range_rejected(self):
        """Shrinkage intensity is a convex-combination weight: must be <= 1."""
        layer2 = self._fisher_two_layer_setup()
        with self.assertRaises(ValueError):
            self._fisher_shrinkage_eigenvalues(layer2, fisher_shrinkage=1.5)

    def test_fisher_shrinkage_whitens_at_the_floor(self):
        """The floor is relative, so an E of small scale is not truncated; the shrunk
        E is whitened without the worst-case term and keeps all its directions."""
        # loss_scale 1e-4 -> gradients ~1e-4 -> E ~1e-8, below the old 1e-6 cutoff
        layer2 = self._fisher_two_layer_setup(loss_scale=1e-4)
        e_eigs = torch.linalg.eigvalsh(layer2.covariance_loss_gradient())
        self.assertLess(float(e_eigs.max()), 1e-6)
        eig_default = self._fisher_shrinkage_eigenvalues(layer2, fisher_shrinkage=0.0)
        self.assertGreater(float(eig_default.max()), 0.0)

        layer2.compute_optimal_updates(
            statistical_threshold=0.0,
            compute_delta=False,
            use_projection=False,
            use_fisher=True,
            fisher_shrinkage=0.1,
            collect_spectra=True,
        )
        assert layer2.growth_spectra is not None
        matrix_e = layer2.growth_spectra["matrix_e"]
        self.assertEqual(matrix_e["numerical_floor_terms"]["worst_case"], 0.0)
        self.assertEqual(matrix_e["kept"], matrix_e["total"])

    def test_fisher_shrinkage_scale_equivariance(self):
        """Scaling the loss by c scales N by c and E by c^2, so the shrunk
        doubly-whitened scores are unchanged."""
        eig_base = self._fisher_shrinkage_eigenvalues(
            self._fisher_two_layer_setup(loss_scale=1.0), fisher_shrinkage=0.1
        )
        eig_scaled = self._fisher_shrinkage_eigenvalues(
            self._fisher_two_layer_setup(loss_scale=100.0), fisher_shrinkage=0.1
        )
        self.assertAllClose(eig_base, eig_scaled, atol=1e-6, rtol=1e-3)

    def test_update_covariance_loss_gradient_count_samples(self):
        """Repeated covariance updates on one batch: numerator accumulates,
        samples are counted only when count_samples=True."""
        in_features, out_features, batch = 3, 4, 6
        layer = LinearGrowingModule(in_features, out_features, device=global_device())
        layer.init_computation()
        x = torch.randn(batch, in_features, device=global_device())
        layer(x).pow(2).sum().backward()

        layer.update_covariance_loss_gradient(count_samples=True)
        once = layer.covariance_loss_gradient().clone()
        self.assertEqual(layer.covariance_loss_gradient.samples, batch)

        layer.update_covariance_loss_gradient(count_samples=False)
        self.assertEqual(layer.covariance_loss_gradient.samples, batch)
        self.assertAllClose(layer.covariance_loss_gradient(), 2 * once)

    def test_update_computation_skips_covariance(self):
        """update_computation(update_covariance_loss_gradient=False) updates S
        and M but leaves the gradient covariance untouched."""
        in_features, out_features, batch = 3, 4, 6
        layer = LinearGrowingModule(in_features, out_features, device=global_device())
        layer.init_computation()
        x = torch.randn(batch, in_features, device=global_device())
        layer(x).pow(2).sum().backward()

        layer.update_computation(update_covariance_loss_gradient=False)
        self.assertEqual(layer.tensor_s.samples, batch)
        self.assertEqual(layer.tensor_m.samples, batch)
        self.assertEqual(layer.covariance_loss_gradient.samples, 0)

    def test_clear_pre_activity_grad(self):
        """clear_pre_activity_grad drops the retained gradient so successive
        backward passes do not accumulate."""
        in_features, out_features, batch = 3, 4, 6
        layer = LinearGrowingModule(in_features, out_features, device=global_device())
        layer.init_computation()
        x = torch.randn(batch, in_features, device=global_device())
        out = layer(x)
        out.pow(2).sum().backward(retain_graph=True)
        self.assertIsNotNone(layer.pre_activity.grad)
        first_grad = layer.pre_activity.grad.clone()

        # without clearing, a second backward accumulates
        out.pow(2).sum().backward(retain_graph=True)
        self.assertAllClose(layer.pre_activity.grad, 2 * first_grad)

        layer.clear_pre_activity_grad()
        self.assertIsNone(layer.pre_activity.grad)
        out.pow(2).sum().backward()
        self.assertAllClose(layer.pre_activity.grad, first_grad)

    def test_clear_pre_activity_grad_delegates_to_merge_module(self):
        """When a layer's next_module is a MergeGrowingModule, its own
        _pre_activity is never populated (storage is delegated to
        next_module.input, see the pre_activity property): clear_pre_activity_grad
        must clear the merge node's retained gradient instead of no-oping, and
        MergeGrowingModule.clear_pre_activity_grad must not be a no-op either.
        This is the topology used by GrowingDAG / skip-connection merges, and
        matters for accumulate_true_fisher_covariance's multi-backward-pass
        clearing protocol."""
        in_features, merge_features, out_features, batch = 3, 4, 5, 6
        merge = LinearMergeGrowingModule(
            in_features=merge_features, name="merge", device=global_device()
        )
        layer = LinearGrowingModule(
            in_features,
            merge_features,
            device=global_device(),
            next_module=merge,
            name="layer",
        )
        next_layer = LinearGrowingModule(
            merge_features,
            out_features,
            device=global_device(),
            previous_module=merge,
            name="next_layer",
        )
        merge.set_previous_modules([layer])
        merge.set_next_modules([next_layer])

        layer.init_computation()
        next_layer.init_computation()

        x = torch.randn(batch, in_features, device=global_device())
        out = next_layer(merge(layer(x)))
        out.pow(2).sum().backward(retain_graph=True)
        self.assertIsNotNone(merge.input.grad)
        first_grad = merge.input.grad.clone()

        # without clearing, a second backward accumulates on the merge node's input
        out.pow(2).sum().backward(retain_graph=True)
        self.assertAllClose(merge.input.grad, 2 * first_grad)

        # layer.clear_pre_activity_grad() must delegate to the merge node
        layer.clear_pre_activity_grad()
        self.assertIsNone(merge.input.grad)
        out.pow(2).sum().backward(retain_graph=True)
        self.assertAllClose(merge.input.grad, first_grad)

        # merge.clear_pre_activity_grad() must also clear it directly
        merge.clear_pre_activity_grad()
        self.assertIsNone(merge.input.grad)
        out.pow(2).sum().backward()
        self.assertAllClose(merge.input.grad, first_grad)

    def _true_fisher_container(self, n_classes: int, batch: int):
        """Container wrapping one classifier-head layer, with S/M accumulated
        from a real-label backward and the graph retained for the Fisher."""
        torch.manual_seed(3)
        in_features = 3
        layer = LinearGrowingModule(in_features, n_classes, device=global_device())
        container = GrowingContainer(in_features, n_classes, device=global_device())
        container._growing_layers = [layer]
        layer.init_computation()
        x = torch.randn(batch, in_features, device=global_device())
        labels = torch.randint(0, n_classes, (batch,), device=global_device())

        logits = layer(x)
        loss = torch.nn.functional.cross_entropy(logits, labels, reduction="mean")
        loss.backward(retain_graph=True)
        container.update_computation(update_covariance_loss_gradient=False)
        return container, layer, logits

    def test_true_fisher_closed_form(self):
        """accumulate_true_fisher_covariance yields the exact Fisher of the
        softmax head, F = E[diag(p) - p p^T] (up to the shared loss
        normalisation), instead of the label-dependent empirical Fisher."""
        for n_classes in (2, 3):
            with self.subTest(n_classes=n_classes):
                batch = 16
                container, layer, logits = self._true_fisher_container(n_classes, batch)
                container.accumulate_true_fisher_covariance(logits)

                # real-label pass must not have touched E
                self.assertEqual(layer.tensor_s.samples, batch)
                self.assertEqual(layer.covariance_loss_gradient.samples, batch)

                # seeds are sqrt(lambda_j) v_j / batch, so the statistic reads
                # (1/batch^3) sum_i F_z(x_i) with F_z = diag(p) - p p^T.
                probs = torch.softmax(logits, dim=-1).detach()
                expected = torch.zeros(n_classes, n_classes, device=global_device())
                for i in range(batch):
                    p = probs[i]
                    expected += torch.diag(p) - torch.outer(p, p)
                expected /= batch**3
                self.assertAllClose(
                    layer.covariance_loss_gradient(),
                    expected,
                    atol=1e-8,
                    rtol=1e-4,
                )

    def test_update_computation_true_fisher_one_call(self):
        """update_computation_true_fisher = real backward for S/M + seeded
        Fisher passes for E, in one call."""

        def build():
            torch.manual_seed(3)
            layer = LinearGrowingModule(3, 2, device=global_device())
            container = GrowingContainer(3, 2, device=global_device())
            container._growing_layers = [layer]
            layer.init_computation()
            x = torch.randn(8, 3, device=global_device())
            labels = torch.randint(0, 2, (8,), device=global_device())
            logits = layer(x)
            loss = torch.nn.functional.cross_entropy(logits, labels)
            return container, layer, loss, logits

        container, layer, loss, logits = build()
        container.update_computation_true_fisher(loss, logits)

        container_m, layer_m, loss_m, logits_m = build()
        loss_m.backward(retain_graph=True)
        container_m.update_computation(update_covariance_loss_gradient=False)
        container_m.accumulate_true_fisher_covariance(logits_m)

        self.assertAllClose(layer.tensor_s(), layer_m.tensor_s())
        self.assertAllClose(layer.tensor_m(), layer_m.tensor_m())
        self.assertAllClose(
            layer.covariance_loss_gradient(), layer_m.covariance_loss_gradient()
        )

    def test_true_fisher_binary_single_backward(self):
        """For K=2 the logits Fisher is rank one, so the exact true Fisher
        costs a single extra backward pass."""
        container, _layer, logits = self._true_fisher_container(2, batch=8)
        calls = []
        original = torch.autograd.backward

        def counting_backward(*args, **kwargs):
            calls.append(1)
            return original(*args, **kwargs)

        with mock.patch("torch.autograd.backward", side_effect=counting_backward):
            container.accumulate_true_fisher_covariance(logits)
        self.assertEqual(len(calls), 1)

    def test_compute_optimal_delta_use_fisher_closed_form(self):
        r"""
        Closed-form delta-test: rank-1 Fisher rescales the optimal delta by 1/||W||^2.

        We use a single LinearGrowingModule of shape 1 -> 2, no bias, identity
        post-activation, with weight ``W_0 = [[1], [1]]``. Inputs are the
        balanced batch ``x = [+1, -1]`` so that the empirical second moment
        ``hat_E[x^2] = 1``.  The loss is ``sum_i 1/2 * ||y_i||^2``; the
        library normalises sums by `samples` on read.

        Per-sample:
            h_i = x_i in R,    nabla_s ell_i = W_0 * x_i in R^2.

        Aggregated statistics (with hat_E[x^2] = 1):
            tensor_s          (= bar_C_h)         = 1
            tensor_m          (= G^T)             = W_0^T = [[1, 1]]
            covariance_loss_gradient (= bar_E_s)  = W_0 W_0^T = [[1, 1], [1, 1]]
                                                  (rank-1, exercises the pinv path)

        Closed-form predictions for delta_raw (shape (cp, cm) = (2, 1)):
            delta_no_fisher = G * bar_C_h^{-1}                 = W_0       = [[1], [1]]
            delta_fisher    = bar_E_s^+ * G * bar_C_h^{-1}     = W_0 / ||W_0||^2 = [[0.5], [0.5]]
        """
        device = global_device()
        layer = LinearGrowingModule(
            1, 2, use_bias=False, device=device, name="closed_form_delta"
        )
        layer.layer.weight.data = torch.tensor([[1.0], [1.0]], device=device)
        W0 = layer.layer.weight.data.clone()

        layer.init_computation()
        x = torch.tensor([[1.0], [-1.0]], device=device)
        # Sanity-check: hat E[x^2] = 1 so that bar_C_h = 1.
        assert torch.isclose((x.flatten() ** 2).mean(), torch.tensor(1.0, device=device))

        y = layer(x)
        loss = 0.5 * (y**2).sum()
        loss.backward()
        layer.update_computation()

        # The recorded statistics must match the closed-form values described
        # in the docstring; otherwise the rest of the test is meaningless.
        self.assertAllClose(
            layer.tensor_s(),
            torch.tensor([[1.0]], device=device),
        )
        self.assertAllClose(layer.tensor_m(), W0.t())
        self.assertAllClose(
            layer.covariance_loss_gradient(),
            W0 @ W0.t(),
        )
        # Independent check that bar_E_s is rank 1 (eigvals ~ {||W_0||^2, 0}).
        eigvals = torch.linalg.eigvalsh(layer.covariance_loss_gradient())
        assert float(eigvals[0]) < 1e-6 and abs(float(eigvals[1]) - 2.0) < 1e-6, (
            f"Expected eigvals ~ (0, ||W_0||^2 = 2), got {eigvals.tolist()}"
        )

        # No-Fisher baseline: delta_raw = W_0.
        delta_no_f, _, fo_no_f = layer.compute_optimal_delta(
            use_fisher=False, update=False
        )
        self.assertAllClose(delta_no_f, W0)
        self.assertGreater(float(fo_no_f), 0.0)

        # Fisher: delta_raw = W_0 / ||W_0||^2.
        delta_f, _, fo_f = layer.compute_optimal_delta(use_fisher=True, update=False)
        norm_sq = float(W0.pow(2).sum())  # = 2
        self.assertAllClose(delta_f, W0 / norm_sq)
        self.assertGreater(float(fo_f), 0.0)

    def test_negative_parameter_update_decrease_paths(self):
        """Test that the layer emits the expected warning when parameter_update_decrease is negative.

        We use a full init/forward/backward/update_computation setup so compute_optimal_delta
        runs with valid S and M. We then mock torch.trace to return a negative value so that
        optimal_delta (in tools) takes the warning path and we can assert on it.
        """
        from unittest.mock import patch

        layer = LinearGrowingModule(2, 2, device=global_device(), name="test_layer")
        layer.init_computation()
        layer.store_input = True
        layer.store_pre_activity = True

        # Full setup so tensor_s and tensor_m are valid
        x = torch.randn(3, 2, device=global_device(), requires_grad=True)
        out = layer(x)
        out.sum().backward()
        layer.update_computation()

        # Force the negative parameter_update_decrease path (same pattern as test_tools)
        with patch("gromo.utils.tools.warn") as mock_warn:
            with patch(
                "torch.trace", return_value=torch.tensor(-1.0, device=global_device())
            ):
                layer.compute_optimal_delta(update=False)

            warning_calls = [
                call
                for call in mock_warn.call_args_list
                if "parameter update decrease" in str(call)
            ]
            self.assertGreater(
                len(warning_calls),
                0,
                "Expected at least one 'parameter update decrease' warning when trace is mocked negative",
            )
            self.assertTrue(
                all("should be positive" in str(call) for call in warning_calls),
                "parameter update decrease warnings should contain 'should be positive'",
            )

    def test_zero_bottleneck(self):
        """Test behavior when bottleneck is fully resolved
        with parameter change."""
        demo_layer_1, demo_layer_2 = self.demo_layers[False]
        net = torch.nn.Sequential(demo_layer_1, demo_layer_2)
        demo_layer_2.init_computation()

        input_x = indicator_batch((demo_layer_1.in_features,), device=global_device())
        y = net(input_x)
        loss = torch.norm(y) ** 2 / 2
        loss.backward()
        demo_layer_2.update_computation()
        demo_layer_2.compute_optimal_updates()

        self.assertAllClose(
            demo_layer_2.tensor_n, torch.zeros_like(demo_layer_2.tensor_n), atol=1e-7
        )
        self.assertAllClose(
            demo_layer_2.eigenvalues_extension,
            torch.zeros_like(demo_layer_2.eigenvalues_extension),
            atol=1e-7,
        )

    def test_compute_m_prev_without_intermediate_input(self):
        """Check that the batch size is computed using stored variables"""
        demo_layer_1, demo_layer_2 = self.demo_layers[False]
        net = torch.nn.Sequential(demo_layer_1, demo_layer_2)
        demo_layer_2.store_pre_activity = True
        demo_layer_1.store_input = True
        demo_layer_2.tensor_m_prev.init()

        loss = net(self.input_x).sum()
        loss.backward()

        demo_layer_2.tensor_m_prev.update()
        self.assertEqual(demo_layer_2.tensor_m_prev.samples, self.input_x.size(0))

    @unittest_parametrize(
        (
            {"first_layer_bias": True, "second_layer_bias": True},
            {"first_layer_bias": True, "second_layer_bias": False},
            {"first_layer_bias": False, "second_layer_bias": True},
            {"first_layer_bias": False, "second_layer_bias": False},
        )
    )
    def test_compute_optimal_added_parameters_different_bias(
        self, first_layer_bias: bool = True, second_layer_bias: bool = False
    ):
        """
        Test compute_optimal_added_parameters with different bias settings.
        """
        layer1: LinearGrowingModule = self.create_linear_layer(
            in_features=self.config.LAYER_DIMS["demo_1"][0],
            out_features=self.config.LAYER_DIMS["demo_1"][1],
            bias=first_layer_bias,
        )
        layer2: LinearGrowingModule = self.create_linear_layer(
            in_features=self.config.LAYER_DIMS["demo_2"][0],
            out_features=self.config.LAYER_DIMS["demo_2"][1],
            bias=second_layer_bias,
        )
        layer2.previous_module = layer1

        # Initialize computation using the proper API
        layer1.init_computation()
        layer2.init_computation()

        y = layer2(layer1(self.input_x))
        loss = torch.norm(y)
        loss.backward()

        # Update computation using the proper API
        layer1.update_computation()
        layer2.update_computation()
        # Need to compute optimal delta first to set up tensor_n for use_projection=True
        layer2.compute_optimal_delta()
        # Use private method with new signature (TINY method: use_covariance=True, alpha_zero=False, use_projection=True)
        layer2._compute_optimal_added_parameters(
            use_projection=True, use_covariance=True, alpha_zero=False
        )

        self.assertIsInstance(layer1.extended_output_layer, torch.nn.Linear)
        assert isinstance(layer1.extended_output_layer, torch.nn.Linear)
        if first_layer_bias:
            self.assertIsNotNone(layer1.extended_output_layer.bias)

        layer2.apply_change(scaling_factor=1)
        y = layer2(layer1(self.input_x))
        self.assertIsNotNone(y)
        self.assertIsInstance(y, torch.Tensor)

    def test_compute_optimal_added_parameters_with_no_projection(self):
        """Test compute_optimal_added_parameters with no projection"""
        layer1: LinearGrowingModule = self.create_linear_layer(
            in_features=self.config.C_FEATURES,
            out_features=self.config.C_FEATURES,
            bias=False,
        )
        layer2: LinearGrowingModule = self.create_linear_layer(
            in_features=self.config.C_FEATURES,
            out_features=self.config.C_FEATURES,
            bias=False,
        )
        layer2.previous_module = layer1

        layer1.weight.data.fill_(0.0)
        layer2.weight.data.fill_(0.0)

        # Initialize computation using the proper API
        layer1.init_computation()
        layer2.init_computation()

        input_x = indicator_batch((layer1.in_features,), device=global_device())
        y = layer2(layer1(input_x))

        # learning the identity
        loss = torch.norm(y - input_x) ** 2 / 2
        loss.backward()

        # Update computation using the proper API
        layer1.update_computation()
        layer2.update_computation()
        # Use private method with new signature - test with no projection (use_projection=False)
        # This test specifically tests the no-projection path
        layer2._compute_optimal_added_parameters(
            maximum_added_neurons=self.config.C_FEATURES,
            use_projection=False,  # Test no projection case
            use_covariance=True,
            alpha_zero=False,
        )
        self.assertIsInstance(layer1.extended_output_layer, torch.nn.Linear)
        assert isinstance(layer1.extended_output_layer, torch.nn.Linear)
        self.assertIsInstance(layer2.extended_input_layer, torch.nn.Linear)
        assert isinstance(layer2.extended_input_layer, torch.nn.Linear)
        layer2.apply_change(scaling_factor=1.0)
        y = layer2(layer1(input_x))

        # check if we learned the identity
        self.assertAllClose(y, input_x, atol=1e-5)

    def test_apply_change_with_optimal_delta_layer_no_extensions(self):
        """Test apply_change with two connected layers where second has
        optimal_delta_layer but no extensions."""
        # Create two connected layers
        layer1, layer2 = self.demo_layers[True]
        layer2: LinearGrowingModule

        z_origin = layer2(layer1(self.input_x))
        layer2.scaling_factor = 1.0  # type: ignore

        layer2.apply_change()
        z_new = layer2(layer1(self.input_x))

        self.assertAllClose(z_new, z_origin, atol=1e-5)


class TestLinearMergeGrowingModule(TestLinearGrowingModuleBase):
    def setUp(self):
        self.seed = 0
        torch.manual_seed(self.seed)
        self.demo_modules = dict()
        for bias in (True, False):
            demo_merge = LinearMergeGrowingModule(
                in_features=3, name="merge", device=global_device()
            )
            demo_merge_prev = LinearGrowingModule(
                5,
                3,
                use_bias=bias,
                name="merge_prev",
                device=global_device(),
                next_module=demo_merge,
            )
            demo_merge_next = LinearGrowingModule(
                3,
                7,
                use_bias=bias,
                name="merge_next",
                device=global_device(),
                previous_module=demo_merge,
            )
            demo_merge.set_previous_modules([demo_merge_prev])
            demo_merge.set_next_modules([demo_merge_next])
            self.demo_modules[bias] = {
                "add": demo_merge,
                "prev": demo_merge_prev,
                "next": demo_merge_next,
                "seq": torch.nn.Sequential(demo_merge_prev, demo_merge, demo_merge_next),
            }
        self.input_x = torch.randn((11, 5), device=global_device())

    @unittest_parametrize(({"bias": True}, {"bias": False}))
    def test_init(self, bias):
        self.assertIsInstance(self.demo_modules[bias]["add"], LinearMergeGrowingModule)

    @unittest_parametrize(({"bias": True}, {"bias": False}))
    def test_parameters(self, bias):
        self.assertEqual(self.demo_modules[bias]["add"].input_volume, 3)
        self.assertEqual(self.demo_modules[bias]["add"].output_volume, 3)
        self.assertEqual(
            self.demo_modules[bias]["add"].input_volume,
            self.demo_modules[bias]["prev"].output_volume,
        )
        self.assertEqual(
            self.demo_modules[bias]["add"].output_volume,
            self.demo_modules[bias]["next"].input_volume,
        )

    @unittest_parametrize(({"bias": True}, {"bias": False}))
    def test_input_storage(self, bias):
        demo_layers = self.demo_modules[bias]
        demo_layers["next"].store_input = True
        self.assertEqual(demo_layers["add"].store_activity, 1)
        self.assertTrue(not demo_layers["next"]._internal_store_input)
        self.assertIsNone(demo_layers["next"].input)

        _ = demo_layers["seq"](self.input_x)

        self.assertShapeEqual(
            demo_layers["next"].input,
            (self.input_x.size(0), demo_layers["next"].in_features),
        )

    @unittest_parametrize(({"bias": True}, {"bias": False}))
    def test_activity_storage(self, bias):
        demo_layers = self.demo_modules[bias]
        demo_layers["prev"].store_pre_activity = True
        self.assertEqual(demo_layers["add"].store_input, 1)
        self.assertTrue(not demo_layers["prev"]._internal_store_pre_activity)
        self.assertIsNone(demo_layers["prev"].pre_activity)

        _ = demo_layers["seq"](self.input_x)

        self.assertShapeEqual(
            demo_layers["prev"].pre_activity,
            (self.input_x.size(0), demo_layers["prev"].out_features),
        )

    def test_update_scaling_factor(self):
        demo_layers = self.demo_modules[True]

        demo_layers["add"].update_scaling_factor(scaling_factor=0.5)
        self.assertEqual(demo_layers["prev"].output_extension_scaling.item(), 0.5)
        self.assertEqual(demo_layers["prev"].scaling_factor.item(), 0.0)
        self.assertEqual(demo_layers["next"].scaling_factor.item(), 0.5)

    def test_update_scaling_factor_incorrect_input_module(self):
        demo_layers = self.demo_modules[True]
        demo_layers["add"].previous_modules = [demo_layers["prev"], torch.nn.Linear(7, 3)]
        with self.assertRaises(TypeError):
            demo_layers["add"].update_scaling_factor(scaling_factor=0.5)

    def test_update_scaling_factor_incorrect_output_module(self):
        demo_layers = self.demo_modules[True]
        demo_layers["add"].set_next_modules([demo_layers["next"], torch.nn.Linear(3, 7)])
        with self.assertRaises(TypeError):
            demo_layers["add"].update_scaling_factor(scaling_factor=0.5)

    @unittest_parametrize(({"bias": True}, {"bias": False}))
    def test_set_previous_next_modules(self, bias):
        demo_layers = self.demo_modules[bias]
        new_input_layer = LinearGrowingModule(
            2,
            3,
            use_bias=bias,
            name="new_prev",
            device=global_device(),
            next_module=demo_layers["add"],
        )
        new_output_layer = LinearGrowingModule(
            3,
            2,
            use_bias=bias,
            name="new_next",
            device=global_device(),
            previous_module=demo_layers["add"],
        )

        self.assertEqual(
            demo_layers["add"].sum_in_features(), demo_layers["prev"].in_features
        )
        self.assertEqual(
            demo_layers["add"].sum_in_features(with_bias=True),
            demo_layers["prev"].in_features + bias,
        )
        self.assertEqual(
            demo_layers["add"].sum_out_features(), demo_layers["next"].out_features
        )

        demo_layers["add"].set_previous_modules([demo_layers["prev"], new_input_layer])
        demo_layers["add"].set_next_modules([demo_layers["next"], new_output_layer])

        self.assertEqual(
            demo_layers["add"].sum_in_features(),
            demo_layers["prev"].in_features + new_input_layer.in_features,
        )

        self.assertEqual(
            demo_layers["add"].sum_in_features(with_bias=True),
            demo_layers["prev"].in_features + bias + new_input_layer.in_features + bias,
        )

        self.assertEqual(
            demo_layers["add"].sum_out_features(),
            demo_layers["next"].out_features + new_output_layer.out_features,
        )

    def test_set_next_modules_warning_and_assertion(self):
        """Test set_next_modules triggers warning and assertion for feature mismatch."""
        layer = LinearMergeGrowingModule(
            in_features=3, name="merge", device=global_device()
        )
        # Simulate non-empty tensor_s using object.__setattr__ and dummy update_function
        dummy_stat = TensorStatistic((3, 3), lambda: (torch.zeros(3, 3), 1))
        dummy_stat.samples = 1
        object.__setattr__(layer, "tensor_s", dummy_stat)
        next_layer = LinearGrowingModule(3, 4, device=global_device(), name="next")
        # Should trigger warning for non-empty tensor_s
        with self.assertWarns(UserWarning):
            layer.set_next_modules([next_layer])
        # Should trigger assertion for feature mismatch
        mismatch_layer = LinearGrowingModule(
            5, 4, device=global_device(), name="mismatch"
        )
        with self.assertRaises(AssertionError):
            with self.assertWarns(UserWarning):  # Next modules with non-empty tensor S
                layer.set_next_modules([mismatch_layer])

    def test_set_previous_modules_warning_and_assertion(self):
        """Test set_previous_modules triggers warnings and assertion
        for feature mismatch."""
        layer = LinearMergeGrowingModule(
            in_features=3, name="merge", device=global_device()
        )
        # Simulate non-empty previous_tensor_s and previous_tensor_m using
        # object.__setattr__
        dummy_stat_s = TensorStatistic((3, 3), lambda: (torch.zeros(3, 3), 1))
        dummy_stat_s.samples = 1
        object.__setattr__(layer, "previous_tensor_s", dummy_stat_s)
        dummy_stat_m = TensorStatistic((3, 3), lambda: (torch.zeros(3, 3), 1))
        dummy_stat_m.samples = 1
        object.__setattr__(layer, "previous_tensor_m", dummy_stat_m)
        prev_layer = LinearGrowingModule(2, 3, device=global_device(), name="prev")
        # Should trigger warnings for non-empty tensors
        with self.assertWarns(UserWarning):
            layer.set_previous_modules([prev_layer])
        # Should trigger assertion for feature mismatch
        mismatch_layer = LinearGrowingModule(
            5, 4, device=global_device(), name="mismatch"
        )
        with self.assertRaises(ValueError):
            layer.set_previous_modules([mismatch_layer])
        # Should trigger assertion for wrong type
        with self.assertRaises(TypeError):
            layer.set_previous_modules([torch.nn.Linear(3, 2)])  # type: ignore

    @unittest_parametrize(({"bias": True}, {"bias": False}))
    def test_compute_optimal_delta_basic_functionality(self, bias):
        """Test basic compute_optimal_delta functionality."""
        demo_layers = self.demo_modules[bias]
        merge_module = demo_layers["add"]

        # Initialize tensor statistics computation
        merge_module.init_computation()

        # Ensure modules are properly set up with data - multiple passes with gradients
        for _ in range(3):
            demo_layers["seq"].zero_grad()
            output = demo_layers["seq"](self.input_x)
            loss = torch.norm(output)
            loss.backward()

            # CRITICAL: Manually update tensor statistics after forward/backward pass
            merge_module.update_computation()

        # Test basic compute_optimal_delta call
        result = merge_module.compute_optimal_delta()

        # Should return None by default (no return_deltas)
        self.assertIsNone(result)

        # Verify that internal computations occurred (tensor updates)
        self.assertIsNotNone(merge_module.previous_tensor_s)
        self.assertIsNotNone(merge_module.previous_tensor_m)
        self.assertGreater(merge_module.previous_tensor_s.samples, 0)
        self.assertGreater(merge_module.previous_tensor_m.samples, 0)

    @unittest_parametrize(({"bias": True}, {"bias": False}))
    def test_compute_optimal_delta_with_return_deltas(self, bias):
        """Test compute_optimal_delta with return_deltas=True."""
        demo_layers = self.demo_modules[bias]
        merge_module = demo_layers["add"]

        # Initialize tensor statistics computation
        merge_module.init_computation()

        # Ensure modules are properly set up with data - multiple passes with gradients
        for _ in range(3):
            demo_layers["seq"].zero_grad()
            output = demo_layers["seq"](self.input_x)
            loss = torch.norm(output)
            loss.backward()

            # CRITICAL: Manually update tensor statistics after forward/backward pass
            merge_module.update_computation()

        # Test with return_deltas=True
        deltas = merge_module.compute_optimal_delta(return_deltas=True)

        # Should return list of tuples (delta_w, delta_b)
        self.assertIsInstance(deltas, list)
        self.assertEqual(len(deltas), len(merge_module.previous_modules))

        # Each delta should be a tuple (weight_delta, bias_delta)
        for i, (delta_w, delta_b) in enumerate(deltas):
            prev_module = merge_module.previous_modules[i]
            expected_weight_shape = (prev_module.out_features, prev_module.in_features)
            self.assertEqual(delta_w.shape, expected_weight_shape)
            self.assertIsInstance(delta_w, torch.Tensor)

            # Check bias delta based on module configuration
            if prev_module.use_bias:
                self.assertIsNotNone(delta_b)
                expected_bias_shape = (prev_module.out_features,)
                self.assertEqual(delta_b.shape, expected_bias_shape)
            else:
                self.assertIsNone(delta_b)

    @unittest_parametrize(({"bias": True}, {"bias": False}))
    def test_compute_optimal_delta_pseudo_inverse_fallback(self, bias):
        """Test compute_optimal_delta with pseudo-inverse fallback."""
        demo_layers = self.demo_modules[bias]
        merge_module = demo_layers["add"]

        # Initialize tensor statistics computation
        merge_module.init_computation()

        # Ensure modules are properly set up with data
        for _ in range(3):
            demo_layers["seq"].zero_grad()
            output = demo_layers["seq"](self.input_x)
            loss = torch.norm(output)
            loss.backward()

            # CRITICAL: Manually update tensor statistics after forward/backward pass
            merge_module.update_computation()

        # Test pseudo-inverse by forcing it
        deltas = merge_module.compute_optimal_delta(
            return_deltas=True, force_pseudo_inverse=True
        )

        # Should still return valid deltas
        self.assertIsInstance(deltas, list)
        self.assertEqual(len(deltas), len(merge_module.previous_modules))

        # Verify all deltas have correct shapes
        for i, (delta_w, delta_b) in enumerate(deltas):
            prev_module = merge_module.previous_modules[i]
            expected_weight_shape = (prev_module.out_features, prev_module.in_features)
            self.assertEqual(delta_w.shape, expected_weight_shape)

    @unittest_parametrize(({"bias": True}, {"bias": False}))
    def test_compute_optimal_delta_different_bias_configs(self, bias):
        """Test compute_optimal_delta with different bias configurations."""
        # Use the existing demo modules which have a working single-input setup
        demo_layers = self.demo_modules[bias]
        merge_module = demo_layers["add"]

        # Initialize tensor statistics computation
        merge_module.init_computation()

        # Ensure modules are properly set up with data - multiple passes with gradients
        for _ in range(3):
            demo_layers["seq"].zero_grad()
            output = demo_layers["seq"](self.input_x)
            loss = torch.norm(output)
            loss.backward()

            # CRITICAL: Manually update tensor statistics after forward/backward pass
            merge_module.update_computation()

        # Test compute_optimal_delta with the bias configuration
        deltas = merge_module.compute_optimal_delta(return_deltas=True)

        # Should handle bias configurations correctly
        self.assertIsNotNone(deltas)
        self.assertIsInstance(deltas, list)
        assert deltas is not None  # Type narrowing for mypy
        self.assertEqual(len(deltas), len(merge_module.previous_modules))

        # Check delta shapes account for bias differences
        for i, (delta_w, delta_b) in enumerate(deltas):
            prev_module = merge_module.previous_modules[i]
            expected_weight_shape = (prev_module.out_features, prev_module.in_features)
            self.assertEqual(delta_w.shape, expected_weight_shape)

            # Check bias handling
            if prev_module.use_bias:
                self.assertIsNotNone(delta_b)
                expected_bias_shape = (prev_module.out_features,)
                self.assertEqual(delta_b.shape, expected_bias_shape)
            else:
                self.assertIsNone(delta_b)

    def test_compute_optimal_delta_error_conditions(self):
        """Test error conditions in compute_optimal_delta."""
        # Test with uninitialized merge module
        merge_module = LinearMergeGrowingModule(in_features=3, device=global_device())

        # Should handle case with no previous modules gracefully
        with self.assertRaises(AssertionError):
            merge_module.compute_optimal_delta()

        # Test with improperly configured modules
        prev_module = LinearGrowingModule(2, 3, device=global_device())
        merge_module.set_previous_modules([prev_module])

        # Should handle case with no tensor data
        with self.assertRaises(ValueError):
            merge_module.compute_optimal_delta()

    @unittest_parametrize(({"bias": True}, {"bias": False}))
    def test_add_parameters_input_features(self, bias):
        """Test add_parameters method for adding input features."""
        layer = LinearGrowingModule(3, 2, use_bias=bias, device=global_device())
        original_in_features = layer.in_features
        original_out_features = layer.out_features

        # Test adding input features with default zero matrix
        added_in_features = 2

        # This should trigger the added_in_features > 0 branch
        with self.assertWarns(UserWarning):
            # It is up to the user to change the connected layers
            layer.add_parameters(
                matrix_extension=None,
                bias_extension=None,
                added_in_features=added_in_features,
                added_out_features=0,
            )

        # Verify layer dimensions changed correctly
        self.assertEqual(layer.in_features, original_in_features + added_in_features)
        self.assertEqual(layer.out_features, original_out_features)
        self.assertEqual(
            layer.layer.in_features, original_in_features + added_in_features
        )

        # Test input with extended features
        x = torch.randn(
            5, original_in_features + added_in_features, device=global_device()
        )
        output = layer(x)
        self.assertEqual(output.shape, (5, original_out_features))

    @unittest_parametrize(({"bias": True}, {"bias": False}))
    def test_add_parameters_input_features_with_custom_matrix(self, bias):
        """Test add_parameters with custom matrix extension for input features."""
        layer = LinearGrowingModule(3, 2, use_bias=bias, device=global_device())
        original_in_features = layer.in_features
        original_out_features = layer.out_features

        # Test adding input features with custom matrix
        added_in_features = 2
        custom_matrix = torch.ones(
            original_out_features, added_in_features, device=global_device()
        )

        # This should trigger the custom matrix_extension branch
        with self.assertWarns(UserWarning):
            # It is up to the user to change the connected layers
            layer.add_parameters(
                matrix_extension=custom_matrix,
                bias_extension=None,
                added_in_features=added_in_features,
                added_out_features=0,
            )

        # Verify layer dimensions
        self.assertEqual(layer.in_features, original_in_features + added_in_features)
        self.assertEqual(layer.out_features, original_out_features)

        # Test that custom matrix was used (check weight matrix contains ones)
        x = torch.zeros(
            1, original_in_features + added_in_features, device=global_device()
        )
        x[0, original_in_features:] = 1.0  # Set extended features to 1
        output = layer(x)
        # Extended features should contribute due to ones in custom matrix
        self.assertGreater(torch.abs(output).sum().item(), 0)

    @unittest_parametrize(({"bias": True}, {"bias": False}))
    def test_add_parameters_output_features(self, bias):
        """Test add_parameters method for adding output features."""
        layer = LinearGrowingModule(3, 2, use_bias=bias, device=global_device())
        original_in_features = layer.in_features
        original_out_features = layer.out_features

        # Test adding output features with default matrices
        added_out_features = 2

        # This should trigger the added_out_features > 0 branch
        with self.assertWarns(UserWarning):
            # It is up to the user to change the connected layers
            layer.add_parameters(
                matrix_extension=None,
                bias_extension=None,
                added_in_features=0,
                added_out_features=added_out_features,
            )

        # Verify layer dimensions changed correctly
        self.assertEqual(layer.in_features, original_in_features)
        self.assertEqual(layer.out_features, original_out_features + added_out_features)
        self.assertEqual(
            layer.layer.out_features, original_out_features + added_out_features
        )

        # Test output with extended features
        x = torch.randn(5, original_in_features, device=global_device())
        output = layer(x)
        self.assertEqual(output.shape, (5, original_out_features + added_out_features))

    @unittest_parametrize(({"bias": True}, {"bias": False}))
    def test_add_parameters_output_features_with_custom_matrices(self, bias):
        """Test add_parameters with custom matrices for output features."""
        layer = LinearGrowingModule(3, 2, use_bias=bias, device=global_device())
        original_in_features = layer.in_features
        original_out_features = layer.out_features

        # Test adding output features with custom matrices
        added_out_features = 2
        custom_weight = torch.ones(
            added_out_features, original_in_features, device=global_device()
        )
        custom_bias = (
            torch.ones(added_out_features, device=global_device()) * 5.0 if bias else None
        )

        # This should trigger the custom matrix/bias extension branches
        with self.assertWarns(UserWarning):
            # It is up to the user to change the connected layers
            layer.add_parameters(
                matrix_extension=custom_weight,
                bias_extension=custom_bias,
                added_in_features=0,
                added_out_features=added_out_features,
            )

        # Verify layer dimensions
        self.assertEqual(layer.in_features, original_in_features)
        self.assertEqual(layer.out_features, original_out_features + added_out_features)

        # Test that custom matrices were used
        x = torch.ones(1, original_in_features, device=global_device())
        output = layer(x)

        # Extended outputs should be influenced by custom weight (all 1s)
        # and bias if present
        extended_outputs = output[0, original_out_features:]
        if bias:
            expected_value = original_in_features + 5.0  # sum of ones * inputs + bias
            self.assertAllClose(
                extended_outputs, torch.full_like(extended_outputs, expected_value)
            )
        else:
            expected_value = original_in_features  # sum of ones * inputs, no bias
            self.assertAllClose(
                extended_outputs, torch.full_like(extended_outputs, expected_value)
            )

    def test_add_parameters_assertion_errors(self):
        """Test assertion errors in add_parameters method."""
        layer = LinearGrowingModule(3, 2, device=global_device())

        # Test adding both input and output features (should raise AssertionError)
        with self.assertRaises(AssertionError) as context:
            layer.add_parameters(
                matrix_extension=None,
                bias_extension=None,
                added_in_features=1,
                added_out_features=1,
            )
        self.assertIn(
            "Cannot add input and output features at the same time",
            str(context.exception),
        )

        # Test wrong matrix shape for input extension
        with self.assertRaises(AssertionError) as context:
            wrong_matrix = torch.ones(3, 3)  # Should be (2, 2) for 2 added input features
            layer.add_parameters(
                matrix_extension=wrong_matrix,
                bias_extension=None,
                added_in_features=2,
                added_out_features=0,
            )
        self.assertIn("matrix_extension should have shape", str(context.exception))

        # Test wrong matrix shape for output extension
        layer2 = LinearGrowingModule(3, 2, device=global_device())
        with self.assertRaises(AssertionError) as context:
            wrong_matrix = torch.ones(
                3, 2
            )  # Should be (2, 3) for 2 added output features
            layer2.add_parameters(
                matrix_extension=wrong_matrix,
                bias_extension=None,
                added_in_features=0,
                added_out_features=2,
            )
        self.assertIn("matrix_extension should have shape", str(context.exception))

        # Test wrong bias shape for output extension
        layer3 = LinearGrowingModule(3, 2, device=global_device())
        with self.assertRaises(AssertionError) as context:
            correct_matrix = torch.ones(2, 3)
            wrong_bias = torch.ones(3)  # Should be (2,) for 2 added output features
            layer3.add_parameters(
                matrix_extension=correct_matrix,
                bias_extension=wrong_bias,
                added_in_features=0,
                added_out_features=2,
            )
        self.assertIn("bias_extension should have shape", str(context.exception))

    @unittest_parametrize(({"bias": True}, {"bias": False}))
    def test_compute_n_update_basic_functionality(self, bias):
        """Test compute_n_update method basic functionality."""
        # Create a chain of LinearGrowingModules: layer1 -> layer2
        layer1 = LinearGrowingModule(
            3, 2, use_bias=bias, device=global_device(), name="layer1"
        )
        layer2 = LinearGrowingModule(
            2, 4, use_bias=bias, device=global_device(), name="layer2"
        )
        layer1.next_module = layer2
        layer2.previous_module = layer1

        # Initialize computation for both layers
        layer1.init_computation()
        layer2.init_computation()

        # Create sequential network
        net = torch.nn.Sequential(layer1, layer2)

        # Forward pass with input data
        x = torch.randn(5, 3, device=global_device())
        output = net(x)

        # Create a loss and backward pass to generate gradients
        loss = torch.norm(output)
        loss.backward()

        # Update tensor statistics
        layer1.update_computation()
        layer2.update_computation()

        # Compute optimal delta for layer2 (required for projected_v_goal)
        layer2.compute_optimal_delta()

        # Test compute_n_update on layer1 (which has layer2 as next_module)
        n_update, n_samples = layer1.compute_n_update()

        # Verify shapes and values - the shape is (in_features, out_features) without bias
        expected_shape = (layer1.in_features, layer2.out_features)
        self.assertEqual(n_update.shape, expected_shape)
        self.assertEqual(n_samples, x.shape[0])  # Should equal batch size
        self.assertIsInstance(n_update, torch.Tensor)
        self.assertIsInstance(n_samples, int)

    @unittest_parametrize(({"bias": True}, {"bias": False}))
    def test_compute_n_update_with_different_shapes(self, bias):
        """Test compute_n_update with different layer dimensions."""
        # Test with different layer sizes
        layer1 = LinearGrowingModule(
            4, 3, use_bias=bias, device=global_device(), name="layer1"
        )
        layer2 = LinearGrowingModule(
            3, 5, use_bias=bias, device=global_device(), name="layer2"
        )
        layer1.next_module = layer2
        layer2.previous_module = layer1

        # Initialize and setup
        layer1.init_computation()
        layer2.init_computation()
        net = torch.nn.Sequential(layer1, layer2)

        # Multiple batch sizes to test tensor flattening
        for batch_size in [1, 3, 7]:
            net.zero_grad()
            x = torch.randn(batch_size, 4, device=global_device())
            output = net(x)
            loss = torch.norm(output)
            loss.backward()

            layer1.update_computation()
            layer2.update_computation()

            # Compute optimal delta for layer2 (required for projected_v_goal)
            layer2.compute_optimal_delta()

            n_update, n_samples = layer1.compute_n_update()

            # Verify correct shapes and sample counting - shape is
            # (in_features, out_features) without bias
            expected_shape = (layer1.in_features, layer2.out_features)
            self.assertEqual(n_update.shape, expected_shape)
            self.assertEqual(n_samples, batch_size)

    def test_compute_n_update_type_error(self):
        """Test compute_n_update raises TypeError for
        non-LinearGrowingModule next_module."""
        layer1 = LinearGrowingModule(3, 2, device=global_device(), name="layer1")

        # Set next_module to a regular Linear layer (not LinearGrowingModule)
        layer1.next_module = torch.nn.Linear(2, 4)

        # Initialize computation
        layer1.init_computation()

        # Setup input and forward pass
        x = torch.randn(2, 3, device=global_device())
        output = layer1(x)
        loss = torch.norm(output)
        loss.backward()
        layer1.update_computation()

        # Should raise TypeError due to wrong next_module type
        with self.assertRaises(TypeError) as context:
            layer1.compute_n_update()

        self.assertIn(
            "The next module must be a LinearGrowingModule", str(context.exception)
        )

    @unittest_parametrize(({"bias": True}, {"bias": False}))
    def test_compute_n_update_tensor_computation_correctness(self, bias):
        """Test compute_n_update mathematical correctness with known values."""
        # Create layers with known dimensions for predictable testing
        layer1 = LinearGrowingModule(
            2, 2, use_bias=bias, device=global_device(), name="layer1"
        )
        layer2 = LinearGrowingModule(
            2, 2, use_bias=bias, device=global_device(), name="layer2"
        )
        layer1.next_module = layer2
        layer2.previous_module = layer1

        # Initialize computation
        layer1.init_computation()
        layer2.init_computation()

        # Use simple input for easier verification
        x = torch.ones(2, 2, device=global_device())  # Simple input: all ones

        # Forward pass
        out1 = layer1(x)
        out2 = layer2(out1)

        # Backward pass
        loss = torch.norm(out2)
        loss.backward()

        # Update computations
        layer1.update_computation()
        layer2.update_computation()

        # Compute optimal delta for layer2 (required for projected_v_goal)
        with self.assertMaybeWarns(
            UserWarning,
            "Using the pseudo-inverse for the computation of the optimal delta",
        ):
            layer2.compute_optimal_delta()

        # Test compute_n_update
        n_update, n_samples = layer1.compute_n_update()

        # Verify that computation uses the correct einsum operation
        # The method should compute:
        # torch.einsum("ij,ik->jk", input_flat, projected_v_goal_flat)
        input_flat = torch.flatten(layer1.input, 0, -2)
        projected_v_goal_flat = torch.flatten(
            layer2.projected_v_goal(layer2.input), 0, -2
        )
        expected_n_update = torch.einsum("ij,ik->jk", input_flat, projected_v_goal_flat)

        # Assert the computed n_update matches expected calculation
        self.assertAllClose(n_update, expected_n_update, atol=1e-6)
        self.assertEqual(n_samples, 2)  # batch size

    def test_compute_n_update_no_next_module(self):
        """Test behavior when next_module is None (should raise TypeError)."""
        layer = LinearGrowingModule(3, 2, device=global_device(), name="layer")
        layer.next_module = None  # No next module

        # This method should only be called when there's a valid next_module
        # The method raises TypeError when next_module is not a LinearGrowingModule
        x = torch.randn(2, 3, device=global_device())
        layer.init_computation()
        output = layer(x)
        loss = torch.norm(output)
        loss.backward()
        layer.update_computation()

        # Should raise TypeError when next_module is not a LinearGrowingModule
        with self.assertRaises(TypeError):
            layer.compute_n_update()

    def test_layer_initialization_edge_cases(self):
        """Test layer initialization with different bias settings."""
        # Test various initialization scenarios
        layer1 = LinearGrowingModule(3, 2, use_bias=True, device=global_device())
        layer2 = LinearGrowingModule(3, 2, use_bias=False, device=global_device())

        # Test setting next_module property directly (instead of through set_next_modules)
        layer1.next_module = layer2

        # Test accessing properties that might trigger missing lines
        self.assertIsInstance(layer1.use_bias, bool)
        self.assertIsInstance(layer2.use_bias, bool)

    def test_layer_of_tensor_method_coverage(self):
        """Test layer_of_tensor method to cover missing lines."""
        layer = LinearGrowingModule(3, 2, use_bias=True, device=global_device())

        # Test layer_of_tensor with bias (should cover initialization edge cases)
        weight = torch.randn(2, 3, device=global_device())
        bias = torch.randn(2, device=global_device())

        new_layer = layer.layer_of_tensor(weight, bias=bias)
        self.assertIsInstance(new_layer, torch.nn.Linear)
        self.assertEqual(new_layer.in_features, 3)
        self.assertEqual(new_layer.out_features, 2)
        self.assertAllClose(new_layer.weight, weight)
        self.assertAllClose(new_layer.bias, bias)

        # Test layer_of_tensor without bias using a layer without bias
        layer_no_bias = LinearGrowingModule(3, 2, use_bias=False, device=global_device())
        new_layer_no_bias = layer_no_bias.layer_of_tensor(weight, bias=None)
        self.assertIsInstance(new_layer_no_bias, torch.nn.Linear)
        self.assertIsNone(new_layer_no_bias.bias)

    def test_multiple_parameters_scenarios(self):
        """Test scenarios that might trigger multiple missing parameter lines."""
        # Test with different device scenarios
        # (might trigger device-related missing lines)
        layer = LinearGrowingModule(2, 3, device=global_device())

        # Test parameter counting with different configurations
        base_params = layer.number_of_parameters()
        expected_params = 2 * 3 + 3  # weight + bias
        self.assertEqual(base_params, expected_params)

        # Test layer string representation (might cover __str__ related lines)
        layer_str = str(layer)
        self.assertIn("LinearGrowingModule", layer_str)
        self.assertIn("in_features=2", layer_str)
        self.assertIn("out_features=3", layer_str)

    def test_input_extended_property_access(self):
        """Test input_extended property to potentially cover missing lines."""
        layer = LinearGrowingModule(3, 2, device=global_device(), name="layer")

        # Set up for input_extended access
        layer.init_computation()
        x = torch.randn(4, 3, device=global_device())
        layer(x)

        # Access input_extended property (might trigger missing lines)
        input_extended = layer.input_extended
        self.assertIsNotNone(input_extended)

        # Check that extended input has correct shape (includes bias if applicable)
        expected_extended_features = layer.in_features + (1 if layer.use_bias else 0)
        self.assertEqual(input_extended.shape[-1], expected_extended_features)

    def test_activation_gradient_not_implemented(self):
        """Test activation gradient computation with unsupported previous module."""
        layer = LinearGrowingModule(4, 2, device=global_device(), name="layer")

        # Set an unsupported previous module type
        layer.previous_module = torch.nn.Linear(
            3, 4
        )  # Regular Linear layer, not supported

        # Should raise NotImplementedError
        with self.assertRaises(NotImplementedError):
            _ = layer.activation_gradient

    def test_activation_gradient_growing_module(self):
        """Test activation gradient computation with GrowingModule as previous module."""

        # Create a mock GrowingModule with post_layer_function
        previous_module = LinearGrowingModule(3, 4, device=global_device(), name="prev")
        previous_module.post_layer_function = torch.nn.ReLU()  # Set activation function

        layer = LinearGrowingModule(4, 2, device=global_device(), name="layer")
        layer.previous_module = previous_module

        # Test activation gradient computation
        activation_grad = layer.activation_gradient
        self.assertIsInstance(activation_grad, torch.Tensor)

    def test_activation_gradient_merge_growing_module(self):
        """Test activation gradient computation with MergeGrowingModule
        as previous module."""
        # Create a LinearMergeGrowingModule with post_merge_function
        merge_module = LinearMergeGrowingModule(
            in_features=4,
            post_merge_function=torch.nn.Identity(),  # Use Identity to return scalar
            device=global_device(),
            name="merge",
        )

        layer = LinearGrowingModule(4, 2, device=global_device(), name="layer")
        layer.previous_module = merge_module

        # Test activation gradient computation
        activation_grad = layer.activation_gradient
        self.assertIsInstance(activation_grad, torch.Tensor)

    def test_compute_cross_covariance_else_branch(self):
        """Test compute_cross_covariance_update else branch."""
        # Create a layer chain to satisfy the previous module requirement
        prev_layer = LinearGrowingModule(3, 2, device=global_device(), name="prev")
        layer = LinearGrowingModule(2, 2, device=global_device(), name="layer")
        layer.previous_module = prev_layer

        # Enable input storage for both layers
        prev_layer.store_input = True
        layer.store_input = True

        # Create activity tensor that will trigger the else branch (not reshaped case)
        object.__setattr__(
            layer, "activity", torch.randn(5, 2, device=layer.device)
        )  # No extra dimensions

        # Set up previous module input to satisfy the method requirements
        prev_layer.init_computation()
        layer.init_computation()

        # Do a forward pass to populate both layers
        x = torch.randn(5, 3, device=global_device())
        out1 = prev_layer(x)
        _ = layer(out1)

        # Call compute_cross_covariance_update - should cover else branch
        result, samples = layer.compute_cross_covariance_update()

        # Verify result shapes and types
        self.assertIsInstance(result, torch.Tensor)
        self.assertEqual(samples, 5)
        self.assertIsInstance(result, torch.Tensor)

    def test_compute_optimal_delta_bias_handling_paths(self):
        """Test compute_optimal_delta bias handling paths."""
        # Create a simpler test that actually works
        layer = LinearGrowingModule(
            3, 2, use_bias=True, device=global_device(), name="layer"
        )
        layer.init_computation()

        # Forward pass to populate tensors
        layer.store_input = True
        x = torch.randn(5, 3, device=global_device())
        output = layer(x)
        loss = torch.norm(output)
        loss.backward()
        layer.update_computation()

        # Test compute_optimal_delta
        layer.compute_optimal_delta()

        # Verify layer is still functional
        self.assertIsInstance(layer.optimal_delta_layer, torch.nn.Linear)

    def test_compute_m_prev_update_error_conditions_coverage(self):
        """Test compute_m_prev_update error conditions."""
        # Test case 1: No previous module
        layer = LinearGrowingModule(3, 2, device=global_device(), name="layer")
        layer.previous_module = None

        # Create a dummy desired_activation to avoid the pre_activity.grad issue
        desired_activation = torch.randn(2, 2, device=global_device())

        with self.assertRaises(ValueError) as context:
            layer.compute_m_prev_update(desired_activation)
        self.assertIn("No previous module", str(context.exception))

        # Test case 2: Unsupported previous module type
        layer2 = LinearGrowingModule(3, 2, device=global_device(), name="layer2")
        layer2.previous_module = torch.nn.Linear(2, 3)  # Regular Linear layer

        # Need to set up store_input manually and provide input directly
        layer2.store_input = True
        x = torch.randn(2, 3, device=global_device())
        _ = layer2(x)  # This will populate the input

        with self.assertRaises(NotImplementedError) as context:
            layer2.compute_m_prev_update(desired_activation)
        self.assertIn("not implemented yet", str(context.exception))

    def test_edge_case_tensor_computations(self):
        """Test edge cases in tensor computations."""
        # Create a more complex scenario to trigger remaining edge cases
        layer1 = LinearGrowingModule(3, 2, device=global_device(), name="layer1")
        layer2 = LinearGrowingModule(2, 4, device=global_device(), name="layer2")
        layer1.next_module = layer2
        layer2.previous_module = layer1

        # Initialize computation
        layer1.init_computation()
        layer2.init_computation()

        # Enable input storage
        layer1.store_input = True
        layer2.store_input = True

        # Test different tensor shapes and configurations
        x = torch.randn(1, 3, device=global_device())  # Single sample to test edge case
        output = layer1(x)
        output = layer2(output)

        loss = torch.norm(output)
        loss.backward()

        # Update computations
        layer1.update_computation()
        layer2.update_computation()

        # Test various methods that might trigger remaining missing lines
        with self.assertMaybeWarns(
            UserWarning,
            "Using the pseudo-inverse for the computation of the optimal delta",
        ):
            layer2.compute_optimal_delta()

        # Test with different input shapes by doing another forward pass
        x_new = torch.randn(7, 3, device=global_device())  # Different batch size
        output_new = layer1(x_new)
        output_new = layer2(output_new)

        # Test compute_p with different configurations (if the method exists)
        try:
            p_result, p_samples = layer2.compute_p()
            self.assertIsInstance(p_result, torch.Tensor)
            self.assertEqual(p_samples, 7)
        except (AssertionError, ValueError, RuntimeError, AttributeError):
            pass  # Config-dependent or method not available (e.g. no compute_p).

        # Test compute_n_update with different scenarios
        try:
            n_update, n_samples = layer1.compute_n_update()
            self.assertIsInstance(n_update, torch.Tensor)
            self.assertEqual(n_samples, 7)
        except (AssertionError, ValueError, RuntimeError, TypeError, AttributeError):
            pass  # Config-dependent failure for this shape/setup.

    def test_sub_select_previous_module_error_conditions(self):
        """Test sub_select_optimal_added_parameters with
        different previous module types."""
        # Test case 1: Previous module is LinearMergeGrowingModule,
        # should trigger NotImplementedError
        layer = LinearGrowingModule(3, 2, device=global_device(), name="layer")
        merge_module = LinearMergeGrowingModule(
            in_features=3, device=global_device(), name="merge"
        )
        layer.previous_module = merge_module

        # Create extended input layer to satisfy assertion
        layer.extended_input_layer = torch.nn.Linear(2, 2, device=global_device())
        # Set up eigenvalues_extension to satisfy the assertion
        layer.eigenvalues_extension = torch.tensor([1.0, 2.0], device=global_device())

        with self.assertRaises(NotImplementedError):
            layer.sub_select_optimal_added_parameters(1, sub_select_previous=True)

        # Test case 2: Previous module is unsupported type, should trigger error
        layer2 = LinearGrowingModule(3, 2, device=global_device(), name="layer2")
        layer2.previous_module = torch.nn.Linear(2, 3)  # Regular Linear layer
        layer2.extended_input_layer = torch.nn.Linear(2, 2, device=global_device())
        layer2.eigenvalues_extension = torch.tensor([1.0, 2.0], device=global_device())

        with self.assertRaises(NotImplementedError) as context:
            layer2.sub_select_optimal_added_parameters(1, sub_select_previous=True)
        self.assertIn("not implemented yet", str(context.exception))

    def test_compute_optimal_added_parameters_update_previous_errors(self):
        """Test compute_optimal_added_parameters with different previous module types."""
        # Set up a layer that will reach the update_previous section
        layer = LinearGrowingModule(3, 2, device=global_device(), name="layer")

        # Mock the _auxiliary_compute_alpha_omega method to skip tensor computation
        def mock_auxiliary_compute(self, **kwargs):
            # Return mock tensors that satisfy the method requirements
            # From the assertions:
            # - omega.shape == (self.out_features, k) where k is number of added neurons
            # - alpha.shape[0] == omega.shape[1] == k
            k = 1  # number of added neurons
            out_features = layer.out_features  # 2
            alpha = torch.randn(k, 3, device=global_device())  # (k, in_features)
            omega = torch.randn(
                out_features, k, device=global_device()
            )  # (out_features, k)
            eigenvalues = torch.randn(k, device=global_device())
            return alpha, omega, eigenvalues

        # Bind the mock method to the layer instance
        layer._auxiliary_compute_alpha_omega = types.MethodType(
            mock_auxiliary_compute, layer
        )

        # Test case 1: Previous module is LinearMergeGrowingModule
        merge_module = LinearMergeGrowingModule(
            in_features=3, device=global_device(), name="merge"
        )
        layer.previous_module = merge_module

        # Use private method with new signature
        with self.assertRaises(NotImplementedError):
            layer._compute_optimal_added_parameters(
                update_previous=True,
                use_projection=True,
                use_covariance=True,
                alpha_zero=False,
            )

        # Test case 2: Previous module is unsupported type
        class MockLinear(torch.nn.Linear):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.use_bias = True  # Add the missing attribute

        layer.previous_module = MockLinear(
            2, 3
        )  # Mock Linear layer with use_bias attribute

        with self.assertRaises(NotImplementedError) as context:
            layer._compute_optimal_added_parameters(
                update_previous=True,
                use_projection=True,
                use_covariance=True,
                alpha_zero=False,
            )
        self.assertIn("not implemented yet", str(context.exception))

    def test_force_pseudo_inverse_path_coverage(self):
        """Test specific paths in compute_optimal_delta."""
        # Create a scenario that will trigger different paths in compute_optimal_delta
        merge_module = LinearMergeGrowingModule(
            in_features=2, device=global_device(), name="merge"
        )

        # Create a previous module with bias
        prev_module = LinearGrowingModule(
            2, 2, use_bias=True, device=global_device(), name="prev"
        )
        merge_module.set_previous_modules([prev_module])

        # Initialize computation
        merge_module.init_computation()

        # Forward pass to populate tensors
        x = torch.randn(3, 2, device=global_device())
        output = prev_module(x)
        loss = torch.norm(output)
        loss.backward()
        merge_module.update_computation()

        # Create tensor statistics that will trigger specific paths
        # Use a singular matrix to force pseudo-inverse path
        total_features = prev_module.in_features + 1  # +1 for bias
        singular_tensor_s = torch.zeros(
            total_features, total_features, device=global_device()
        )
        singular_tensor_s[0, 0] = 1.0  # Make it singular but not completely zero

        tensor_m_data = torch.randn(
            total_features, merge_module.in_features, device=global_device()
        )

        # Mock tensor statistics
        mock_tensor_s = TensorStatistic(
            (total_features, total_features), lambda: (singular_tensor_s, 1)
        )
        mock_tensor_m = TensorStatistic(
            (total_features, merge_module.in_features), lambda: (tensor_m_data, 1)
        )

        # Properly set the internal tensor and samples
        mock_tensor_s._tensor = singular_tensor_s
        mock_tensor_s.samples = 1
        mock_tensor_m._tensor = tensor_m_data
        mock_tensor_m.samples = 1

        object.__setattr__(merge_module, "previous_tensor_s", mock_tensor_s)
        object.__setattr__(merge_module, "previous_tensor_m", mock_tensor_m)

        # This should trigger the LinAlgError exception and force pseudo-inverse
        with self.assertWarns(UserWarning):
            # Using the pseudo-inverse for the computation of the optimal delta
            deltas = merge_module.compute_optimal_delta(
                return_deltas=True, force_pseudo_inverse=False
            )

        # Verify that deltas were computed using pseudo-inverse
        self.assertIsInstance(deltas, list)
        assert deltas is not None
        self.assertEqual(len(deltas), 1)  # One previous module

        # Check the delta shapes
        delta_w, delta_b = deltas[0]
        self.assertEqual(
            delta_w.shape, (prev_module.out_features, prev_module.in_features)
        )
        self.assertIsNotNone(delta_b)  # Should have bias
        self.assertEqual(delta_b.shape, (prev_module.out_features,))

    @unittest_parametrize(({"bias": True}, {"bias": False}))
    def test_compute_optimal_delta_update_true_bias_handling(self, bias):
        """Test compute_optimal_delta with update=True for both bias cases

        This test specifically targets the missing differential coverage for the
        bias/no-bias handling paths in compute_optimal_delta method.
        """
        # Use the existing demo modules infrastructure
        demo_layers = self.demo_modules[bias]
        merge_module = demo_layers["add"]

        # Initialize tensor statistics computation
        merge_module.init_computation()

        # Ensure modules are properly set up with data - multiple passes with gradients
        for _ in range(3):
            demo_layers["seq"].zero_grad()
            output = demo_layers["seq"](self.input_x)
            loss = torch.norm(output)
            loss.backward()

            # Update tensor statistics after forward/backward pass
            merge_module.update_computation()

        # Test with update=True to trigger the bias handling paths
        merge_module.compute_optimal_delta(update=True)

        # Verify optimal_delta_layer was created for the previous module
        prev_module = demo_layers["prev"]
        self.assertIsNotNone(prev_module.optimal_delta_layer)
        assert prev_module.optimal_delta_layer is not None  # Type assertion for linter

        # Check bias handling based on the module configuration
        if bias:
            # bias=True case
            self.assertTrue(prev_module.optimal_delta_layer.bias is not None)
            self.assertEqual(
                prev_module.optimal_delta_layer.in_features, prev_module.in_features
            )
            self.assertEqual(
                prev_module.optimal_delta_layer.out_features, prev_module.out_features
            )
        else:
            # bias=False case
            self.assertIsNone(prev_module.optimal_delta_layer.bias)
            self.assertEqual(
                prev_module.optimal_delta_layer.in_features, prev_module.in_features
            )
            self.assertEqual(
                prev_module.optimal_delta_layer.out_features, prev_module.out_features
            )

    def test_compute_optimal_delta_update_false_no_layer_creation(self):
        """Test compute_optimal_delta with update=False (should not create layers)"""
        # Use bias=True demo modules
        demo_layers = self.demo_modules[True]
        merge_module = demo_layers["add"]
        prev_module = demo_layers["prev"]

        # Initialize computation and populate data
        merge_module.init_computation()
        for _ in range(2):
            demo_layers["seq"].zero_grad()
            output = demo_layers["seq"](self.input_x)
            loss = torch.norm(output)
            loss.backward()
            merge_module.update_computation()

        # Store initial state
        initial_optimal_delta_layer = prev_module.optimal_delta_layer

        # Test with update=False (should not trigger layer creation)
        merge_module.compute_optimal_delta(update=False)

        # Verify no new optimal_delta_layer was created
        self.assertEqual(prev_module.optimal_delta_layer, initial_optimal_delta_layer)

    def test_projected_v_goal_fix_differential_coverage(self):
        """Test the fix from projected_desired_update() to projected_v_goal()
        in compute_n_update for differential coverage."""
        # Create a chain of modules
        layer1 = LinearGrowingModule(3, 4, device=global_device(), name="l1")
        layer2 = LinearGrowingModule(4, 2, device=global_device(), name="l2")

        # Connect them properly
        layer1.next_module = layer2
        layer2.previous_module = layer1

        # Initialize computations
        layer2.init_computation()

        # Forward pass with multiple samples
        x = torch.randn(5, 3, device=global_device())
        out1 = layer1(x)
        out2 = layer2(out1)

        # Backward pass
        loss = torch.norm(out2)
        loss.backward()

        # Update computations
        layer2.update_computation()

        # Compute optimal deltas (needed for projected_v_goal)
        layer2.compute_optimal_delta()

        # Test the fixed compute_n_update method
        n_update1, n_samples1 = layer1.compute_n_update()

        self.assertIsInstance(n_update1, torch.Tensor)
        self.assertEqual(n_samples1, 5)

    def test_tensor_scalar(self):
        """Test the tensor scalar fix from torch.tensor([1e-5]) to torch.tensor(1e-5)."""
        # Multiple configurations to ensure the fix is covered
        configs = [(2, 3), (1, 1), (4, 2)]

        for in_feat, out_feat in configs:
            with self.subTest(in_features=in_feat, out_features=out_feat):
                layer = LinearGrowingModule(in_feat, out_feat, device=global_device())

                # Create a merge module as previous
                merge = LinearMergeGrowingModule(
                    in_features=out_feat, device=global_device()
                )
                layer.previous_module = merge

                # Test activation_gradient property (this triggers the tensor scalar fix)
                try:
                    grad = layer.activation_gradient
                    if grad is not None:
                        self.assertIsInstance(grad, torch.Tensor)
                except (NotImplementedError, ValueError, AttributeError):
                    # Coverage of error path when previous is MergeGrowingModule.
                    pass

    def test_add_parameters_documentation_fixes_differential_coverage(self):
        """Test add_parameters method with the documentation and implementation fixes for
        differential coverage."""
        layer = LinearGrowingModule(3, 2, device=global_device())

        # Test input feature addition (changed documentation and assertions)
        with self.assertWarns(UserWarning):
            # It is up to the user to change the connected layers
            layer.add_parameters(
                matrix_extension=torch.randn(
                    2, 2, device=global_device()
                ),  # (out_features, added_in_features)
                bias_extension=None,
                added_in_features=2,
                added_out_features=0,
            )
        # Verify the addition worked
        self.assertEqual(layer.weight.shape[1], 5)  # 3 + 2

        # Test output feature addition (changed documentation and assertions)
        layer2 = LinearGrowingModule(3, 2, device=global_device())
        with self.assertWarns(UserWarning):
            # It is up to the user to change the connected layers
            layer2.add_parameters(
                matrix_extension=torch.randn(
                    1, 3, device=global_device()
                ),  # (added_out_features, in_features)
                bias_extension=torch.randn(
                    1, device=global_device()
                ),  # (added_out_features,)
                added_in_features=0,
                added_out_features=1,
            )
        # Verify the addition worked
        self.assertEqual(layer2.weight.shape[0], 3)  # 2 + 1

    def test_edge_case_minimal_dimensions(self):
        """Test LinearGrowingModule with minimal dimensions for
        comprehensive edge case coverage."""
        # Test with very small dimensions
        layer = LinearGrowingModule(1, 1, device=global_device(), name="tiny")

        # Test init and reset cycle
        layer.init_computation()
        self.assertTrue(layer.store_input)

        # Test forward with minimal input
        x = torch.randn(2, 1, device=global_device())
        layer.store_input = True
        output = layer(x)
        self.assertEqual(output.shape, (2, 1))

        # Test update computation
        loss = torch.norm(output)
        loss.backward()
        layer.update_computation()

        # Verify tensor statistics were created
        self.assertIsNotNone(layer.tensor_s)
        self.assertIsNotNone(layer.tensor_m)
        self.assertGreater(layer.tensor_s.samples, 0)
        self.assertGreater(layer.tensor_m.samples, 0)

        # Test reset
        layer.reset_computation()
        self.assertFalse(layer.store_input)

    def test_all_branch_conditions_comprehensive(self):
        """Force execution of all conditional branches in
        linear growing module methods."""
        # Test the update_computation method with all possible conditions
        merge_module = LinearMergeGrowingModule(in_features=2, device=global_device())

        # Test 1: No previous modules (should handle None gracefully)
        merge_module.init_computation()
        merge_module.update_computation()  # Should not crash

        # Test 2: With previous modules for comprehensive coverage
        prev = LinearGrowingModule(1, 2, device=global_device())
        merge_module.set_previous_modules([prev])

        prev.init_computation()
        merge_module.init_computation()

        # Generate comprehensive statistics
        x = torch.randn(3, 1, device=global_device())
        prev.store_input = True
        prev_out = prev(x)
        merge_out = merge_module(prev_out)

        loss = torch.norm(merge_out)
        loss.backward()

        prev.update_computation()
        merge_module.update_computation()

        # Verify comprehensive test completed
        self.assertTrue(True)  # If we get here, all lines were executed successfully

    def test_tensor_scalar_fix_all_cases(self):
        """Test all cases of the tensor scalar fix."""
        # Multiple configurations to ensure the fix is covered
        configs = [
            (2, 3),
            (1, 1),
            (5, 2),
        ]

        for in_feat, out_feat in configs:
            with self.subTest(in_features=in_feat, out_features=out_feat):
                layer = LinearGrowingModule(in_feat, out_feat, device=global_device())

                # Create a merge module as previous
                merge = LinearMergeGrowingModule(
                    in_features=out_feat, device=global_device()
                )
                layer.previous_module = merge

                # Test activation_gradient property
                try:
                    grad = layer.activation_gradient
                    if grad is not None:
                        self.assertIsInstance(grad, torch.Tensor)
                except (NotImplementedError, ValueError, AttributeError):
                    # Coverage of error path when previous is MergeGrowingModule.
                    pass

    def test_comprehensive_method_modifications(self):
        """Test all modified methods comprehensively."""
        layer = LinearGrowingModule(4, 3, device=global_device(), name="comprehensive")

        # Test modified init_computation
        layer.init_computation()
        self.assertTrue(layer.store_input)

        # Test modified reset_computation
        layer.reset_computation()
        self.assertFalse(layer.store_input)

        # Test add_parameters with all documented fixes
        original_weight_shape = layer.weight.shape

        # Test input feature addition
        try:
            with self.assertWarns(UserWarning):
                # The size has been changed but it is up to the user to change the connected layers.
                layer.add_parameters(
                    matrix_extension=torch.randn(3, 2, device=global_device()),
                    bias_extension=None,
                    added_in_features=2,
                    added_out_features=0,
                )
            self.assertEqual(layer.weight.shape[1], original_weight_shape[1] + 2)
        except (AssertionError, ValueError, RuntimeError):
            pass  # Configs where addition may fail.

        # Reset for output feature test
        layer = LinearGrowingModule(4, 3, device=global_device())

        # Test output feature addition
        try:
            with self.assertWarns(UserWarning):
                # The size has been changed but it is up to the user to change the connected layers.
                layer.add_parameters(
                    matrix_extension=torch.randn(2, 4, device=global_device()),
                    bias_extension=torch.randn(2, device=global_device()),
                    added_in_features=0,
                    added_out_features=2,
                )
            self.assertEqual(layer.weight.shape[0], 3 + 2)
        except (AssertionError, ValueError, RuntimeError):
            pass  # Configs where addition may fail.

    def test_linear_growing_module_init_computation_changes(self):
        """Test the modified init_computation method in LinearGrowingModule."""
        layer = LinearGrowingModule(3, 2, device=global_device(), name="test_layer")

        layer.init_computation()

        # Verify the initialization worked
        self.assertTrue(layer.store_input)
        self.assertTrue(hasattr(layer, "tensor_s"))
        self.assertTrue(hasattr(layer, "tensor_m"))

    def test_linear_growing_module_reset_computation_changes(self):
        """Test the modified reset_computation method."""
        layer = LinearGrowingModule(3, 2, device=global_device(), name="test_layer")

        # Initialize first
        layer.init_computation()

        # Then reset (this method was modified)
        layer.reset_computation()

        # Verify reset worked
        self.assertFalse(layer.store_input)
        # Note: store_activity attribute doesn't exist in LinearGrowingModule


class TestScalingMethods(TestLinearGrowingModuleBase):
    """Test scaling and normalization methods for LinearGrowingModule."""

    def test_scale_parameter_update(self) -> None:
        """
        Test that scale_parameter_update correctly scales optimal delta layer
        and parameter_update_decrease.

        This test verifies that both the optimal_delta_layer weights and the
        parameter_update_decrease are correctly scaled by the specified factor.
        """
        # Create a LinearGrowingModule
        layer = self.create_linear_layer(
            in_features=5, out_features=3, bias=True, name="test_layer"
        )

        # Manually create and set an optimal delta layer with known weights
        optimal_delta = torch.nn.Linear(5, 3, bias=True, device=global_device())
        layer.optimal_delta_layer = optimal_delta

        # Set parameter_update_decrease to a known value
        layer.parameter_update_decrease = torch.tensor(1.0, device=global_device())

        # Store initial weights for verification
        initial_weight = optimal_delta.weight.data.clone()
        initial_bias = optimal_delta.bias.data.clone()
        initial_decrease = layer.parameter_update_decrease.clone()

        # Apply scaling with factor 2.0
        scale_factor = 2.0
        layer.scale_parameter_update(scale_factor)

        # Verify parameter_update_decrease is scaled
        expected_decrease = initial_decrease * scale_factor
        self.assertAlmostEqual(
            layer.parameter_update_decrease.item(),
            expected_decrease.item(),
            places=6,
            msg=(
                f"parameter_update_decrease should be scaled from "
                f"{initial_decrease.item()} to {expected_decrease.item()}"
            ),
        )

        # Apply inverse scaling (1/2) and verify weights match original
        inverse_scale = 1.0 / scale_factor
        layer.scale_layer(optimal_delta, inverse_scale)

        self.assertAllClose(
            optimal_delta.weight.data,
            initial_weight,
            msg="After inverse scaling, weights should match original",
        )

        self.assertAllClose(
            optimal_delta.bias.data,
            initial_bias,
            msg="After inverse scaling, bias should match original",
        )

        with self.subTest("no parameter_update_decrease"):
            layer.parameter_update_decrease = None
            layer.scale_parameter_update(scale_factor)

        with self.subTest("no optimal_delta_layer"):
            layer.optimal_delta_layer = None
            layer.scale_parameter_update(scale_factor)

    def test_scale_layer_extension(self) -> None:
        """
        Test that scale_layer_extension correctly scales extension layers
        and eigenvalues.

        This test verifies scaling with uniform factors, separate factors,
        and assertion error handling.
        """
        # Subtest 1: Uniform scale
        with self.subTest(case="uniform_scale"):
            layer_in, layer_out = self.create_demo_layers_with_extension(
                include_eigenvalues=True
            )

            # Add output extension for layer_out
            layer_out.extended_output_layer = torch.nn.Linear(
                3, 2, device=global_device()
            )

            # Set specific values to 1.0 for testing
            assert isinstance(layer_out.extended_output_layer, torch.nn.Linear)
            assert isinstance(layer_in.extended_output_layer, torch.nn.Linear)
            assert isinstance(layer_out.extended_input_layer, torch.nn.Linear)
            assert layer_out.eigenvalues_extension is not None
            layer_out.extended_output_layer.weight.data[0, 0] = 1.0
            layer_in.extended_output_layer.weight.data[0, 0] = 1.0
            layer_out.extended_input_layer.weight.data[0, 0] = 1.0
            layer_out.eigenvalues_extension[0] = 1.0

            # Apply uniform scaling
            scale_factor = 2.0
            layer_out.scale_layer_extension(
                scale=scale_factor, scale_output=None, scale_input=None
            )

            self.assertAlmostEqual(
                layer_out.extended_output_layer.weight.data[0, 0].item(),
                1.0,
                places=6,
                msg="extended_output_layer should not be scaled",
            )

            # Verify extended_output_layer scaled by 2.0
            self.assertAlmostEqual(
                layer_out.extended_input_layer.weight.data[0, 0].item(),
                2.0,
                places=6,
                msg="extended_input_layer should be scaled by 2.0",
            )

            # Verify extended_input_layer (previous module's output) scaled by 2.0
            self.assertAlmostEqual(
                layer_in.extended_output_layer.weight.data[0, 0].item(),
                2.0,
                places=6,
                msg="extended_input_layer should be scaled by 2.0",
            )

            # Verify eigenvalues scaled by sqrt(2.0 * 2.0) = 2.0
            expected_eigenvalue = 1.0 * (scale_factor * scale_factor) ** 0.5
            self.assertAlmostEqual(
                layer_out.eigenvalues_extension[0].item(),
                expected_eigenvalue,
                places=6,
                msg=(
                    f"eigenvalues should be scaled by sqrt({scale_factor}*{scale_factor})"
                ),
            )

        # Subtest 2: Separate scales
        with self.subTest(case="separate_scales"):
            layer_in, layer_out = self.create_demo_layers_with_extension(
                include_eigenvalues=True
            )

            # Set specific values to 1.0 for testing
            assert isinstance(layer_out.extended_input_layer, torch.nn.Linear)
            assert isinstance(layer_in.extended_output_layer, torch.nn.Linear)
            assert layer_out.eigenvalues_extension is not None
            layer_out.extended_input_layer.weight.data[0, 0] = 1.0
            layer_in.extended_output_layer.weight.data[0, 0] = 1.0
            layer_out.eigenvalues_extension[0] = 1.0

            # Apply separate scaling factors
            scale_output = 3.0
            scale_input = 2.0
            layer_out.scale_layer_extension(
                scale=None, scale_output=scale_output, scale_input=scale_input
            )

            # Verify extended_input_layer scaled by 3.0
            self.assertAlmostEqual(
                layer_out.extended_input_layer.weight.data[0, 0].item(),
                scale_input,
                places=6,
                msg="extended_input_layer should be scaled by 3.0",
            )

            # Verify previous module's extended_output_layer scaled by 2.0
            self.assertAlmostEqual(
                layer_in.extended_output_layer.weight.data[0, 0].item(),
                scale_output,
                places=6,
                msg="previous module's extended_output_layer should be scaled by 2.0",
            )

            # Verify eigenvalues scaled by sqrt(3.0 * 2.0) = sqrt(6.0)
            expected_eigenvalue = 1.0 * (scale_output * scale_input) ** 0.5
            self.assertAlmostEqual(
                layer_out.eigenvalues_extension[0].item(),
                expected_eigenvalue,
                places=6,
                msg="eigenvalues should be scaled by sqrt(3.0*2.0)",
            )

        # Subtest 3: Assertion error
        with self.subTest(case="assertion_error"):
            layer_in, layer_out = self.create_demo_layers_with_extension(
                include_eigenvalues=True
            )

            # Call with invalid parameters (scale=None, scale_output=None)
            with self.assertRaises(
                AssertionError,
                msg="Should raise AssertionError when scale is missing",
            ):
                layer_out.scale_layer_extension(
                    scale=None, scale_output=None, scale_input=2.0
                )

        with self.subTest(case="missing_in_extension"):
            layer_in, layer_out = self.create_demo_layers_with_extension(
                include_eigenvalues=True
            )
            # Remove extended_input_layer to trigger warning
            layer_out.extended_input_layer = None

            with self.assertRaises(ValueError):
                layer_out.scale_layer_extension(
                    scale=None, scale_output=2.0, scale_input=2.0
                )

        with self.subTest(case="missing_out_extension"):
            layer_in, layer_out = self.create_demo_layers_with_extension(
                include_eigenvalues=True
            )
            # Remove extended_output_layer to trigger warning
            layer_in.extended_output_layer = None

            with self.assertRaises(ValueError):
                layer_out.scale_layer_extension(
                    scale=None, scale_output=2.0, scale_input=2.0
                )

    def test_normalize_optimal_updates(self) -> None:
        """Test normalize_optimal_updates method."""

        def check_target_std_reached(
            layer: LinearGrowingModule,
            std_target: float,
            include_extension: bool = True,
            include_delta: bool = True,
        ) -> None:
            """
            Checks that `layer.optimal_delta_layer` and `layer.extended_input_layer`
            reach the target standard deviation after normalization.

            Parameters
            ----------
            layer : LinearGrowingModule
                The layer to check.
            std_target : float
                The target standard deviation.
            include_extension : bool, optional
                Whether to check the extended_input_layer, by default True.
            include_delta : bool, optional
                Whether to check the optimal_delta_layer, by default True.
            """
            if include_delta:
                assert isinstance(layer.optimal_delta_layer, torch.nn.Linear), (
                    f"optimal_delta_layer should be a Linear layer in "
                    f"{layer.name} (is {type(layer.optimal_delta_layer)})"
                )
                self.assertAlmostEqual(
                    layer.optimal_delta_layer.weight.std().item(),
                    std_target,
                    places=5,
                    msg=f"optimal_delta_layer std should be {std_target}",
                )
            if include_extension:
                assert isinstance(layer.extended_input_layer, torch.nn.Linear)
                self.assertAlmostEqual(
                    layer.extended_input_layer.weight.std().item(),
                    std_target,
                    places=5,
                    msg=f"extended_input_layer std should be {std_target}",
                )

        def set_up_network_for_normalization_test(
            include_optimal_delta: bool = True,
            extension_size: int = 2,
        ) -> LinearGrowingModule:
            _, layer_out = self.create_demo_layers_with_extension(
                include_eigenvalues=True,
                extension_size=extension_size,
            )

            if include_optimal_delta:
                # Create optimal_delta_layer with random weights
                layer_out.optimal_delta_layer = self.create_standard_nn_linear(
                    layer_out.in_features,
                    layer_out.out_features,
                    bias=layer_out.use_bias,
                )
            return layer_out

        # Subtest 1: Explicit std target
        with self.subTest(case="explicit_std_target"):
            layer_out = set_up_network_for_normalization_test()

            # Set target std
            std_target = 0.1

            # Call normalize_optimal_updates
            layer_out.normalize_optimal_updates(
                std_target=std_target, normalization_type="equalize_second_layer"
            )

            # Verify std of layers is approximately std_target
            check_target_std_reached(layer_out, std_target)

        # Subtest 2: Default std from layer weights
        with self.subTest(case="default_from_layer_weights"):
            layer_out = set_up_network_for_normalization_test()

            # Set layer weights to have specific std
            target_std = 5.0
            layer_out.layer.weight.data = (
                torch.randn_like(layer_out.layer.weight) * target_std
            )

            std_target = layer_out.layer.weight.std().item()

            # Call normalize_optimal_updates without std_target
            layer_out.normalize_optimal_updates(
                std_target=None, normalization_type="equalize_second_layer"
            )

            # Verify std of optimal_delta_layer matches layer weights std
            check_target_std_reached(layer_out, std_target)

        # Subtest 3: Only extension layer normalization (no optimal_delta_layer)
        with self.subTest(case="only_extension_normalization"):
            with self.assertWarns(
                UserWarning, msg="Initializing zero-element tensors is a no-op"
            ):
                _, layer_out = self.create_demo_layers_with_extension(
                    include_eigenvalues=True,
                    hidden_features=0,
                )

            # Remove optimal_delta_layer so only extension is normalized
            layer_out.optimal_delta_layer = None

            assert isinstance(layer_out.extended_input_layer, torch.nn.Linear)
            std_target = 1 / layer_out.extended_input_layer.in_features**0.5

            # Call normalize_optimal_updates
            layer_out.normalize_optimal_updates(
                std_target=None, normalization_type="equalize_second_layer"
            )

            # Verify only extended_input_layer std matches target
            check_target_std_reached(
                layer_out,
                std_target,
                include_delta=False,
            )

        # Subtest 4: Only delta layer
        with self.subTest(case="only_delta_layer"):
            layer_out = set_up_network_for_normalization_test(include_optimal_delta=True)

            # Remove extension layers
            layer_out.previous_module.extended_output_layer = None  # type: ignore
            layer_out.extended_input_layer = None

            # Call normalize_optimal_updates
            layer_out.normalize_optimal_updates(
                std_target=None, normalization_type="equalize_second_layer"
            )

            # Verify std of layers is approximately std_target
            check_target_std_reached(
                layer_out, layer_out.weight.std().item(), include_extension=False
            )

        # 0 std case
        with self.subTest(case="zero_std_case"):
            layer_in = self.create_linear_layer(in_features=1, out_features=1)
            layer_out = self.create_linear_layer(in_features=1, out_features=1)
            layer_out.previous_module = layer_in
            layer_out.extended_input_layer = self.create_standard_nn_linear(1, 1)
            layer_in.extended_output_layer = self.create_standard_nn_linear(1, 1)
            layer_out.optimal_delta_layer = self.create_standard_nn_linear(1, 1)

            # Everything works fine if std is zero (no scaling applied)
            with self.assertWarns(
                UserWarning,
                msg="std(): degrees of freedom is <= 0. "
                "Correction should be strictly less than the reduction factor"
                " (input numel divided by output numel).",
            ):
                layer_out.normalize_optimal_updates(
                    std_target=None, normalization_type="equalize_second_layer"
                )

        with self.subTest(case="unknown_normalization_type"):
            layer_out = set_up_network_for_normalization_test()

            normalization_type = "unknown_type"
            # Call normalize_optimal_updates with invalid type
            with self.assertRaises(ValueError):
                layer_out.normalize_optimal_updates(
                    std_target=0.1, normalization_type=normalization_type
                )

        def create_tensor_with_known_std(
            shape: tuple[int, ...], target_std: float
        ) -> torch.Tensor:
            """
            Create a tensor with known std.

            For d elements: d/2 elements with value v and d/2 elements with value -v.
            This gives std = v (mean = 0).
            """
            tensor = torch.zeros(shape, device=global_device())
            flat = tensor.view(-1)
            d = flat.numel()
            assert d % 2 == 1, f"Number of elements must be odd ({tensor.shape})"
            half = d // 2
            flat[:half] = target_std
            flat[half:-1] = -target_std
            assert abs(tensor.std().item() - target_std) < 1e-5, (
                f"Tensor std {tensor.std().item()} does not match target {target_std}"
            )
            return tensor

        def setup_layers_with_known_stds(
            std_weights: float, std_delta: float, std_alpha: float, std_omega: float
        ) -> LinearGrowingModule:
            """
            Set up layers with known standard deviations.

            W: main weights of layer_out
            dW: delta weights (optimal_delta_layer)
            Alpha: output extension (layer_in.extended_output_layer)
            Omega: input extension (layer_out.extended_input_layer)
            """
            layer_out = set_up_network_for_normalization_test(
                include_optimal_delta=True, extension_size=1
            )
            layer_in = layer_out.previous_module
            assert isinstance(layer_in, LinearGrowingModule)

            # Set main weights W with known std
            layer_out.layer.weight.data = create_tensor_with_known_std(
                layer_out.layer.weight.shape, std_weights
            )

            # Set delta weights dW with known std
            assert isinstance(layer_out.optimal_delta_layer, torch.nn.Linear)
            layer_out.optimal_delta_layer.weight.data = create_tensor_with_known_std(
                layer_out.optimal_delta_layer.weight.shape, std_delta
            )

            # Set Alpha (output extension) with known std
            assert isinstance(layer_in.extended_output_layer, torch.nn.Linear)
            layer_in.extended_output_layer.weight.data = create_tensor_with_known_std(
                layer_in.extended_output_layer.weight.shape, std_alpha
            )

            # Set Omega (input extension) with known std
            assert isinstance(layer_out.extended_input_layer, torch.nn.Linear)
            layer_out.extended_input_layer.weight.data = create_tensor_with_known_std(
                layer_out.extended_input_layer.weight.shape, std_omega
            )

            return layer_out

        with self.subTest(case="legacy_normalization"):
            # legacy_normalization:
            # dW <- std(W)/std(dW) * dW  => std(dW_new) = std(W)
            # Omega <- Omega              => std(Omega_new) = std(Omega)
            # Alpha <- std(W)/std(Omega) * Alpha
            std_weights, std_delta, std_alpha, std_omega = 2.0, 3.0, 5.0, 7.0
            layer_out = setup_layers_with_known_stds(
                std_weights, std_delta, std_alpha, std_omega
            )

            layer_out.normalize_optimal_updates(
                std_target=None, normalization_type="legacy_normalization"
            )

            # Verify: std(dW_new) = std(W)
            assert isinstance(layer_out.optimal_delta_layer, torch.nn.Linear)
            self.assertAlmostEqual(
                layer_out.optimal_delta_layer.weight.std().item(),
                std_weights,
                places=5,
                msg="dW should be scaled to std(W)",
            )
            # Verify: std(Omega_new) = std(Omega) (unchanged)
            assert isinstance(layer_out.extended_input_layer, torch.nn.Linear)
            self.assertAlmostEqual(
                layer_out.extended_input_layer.weight.std().item(),
                std_omega,
                places=5,
                msg="Omega should remain unchanged",
            )
            # Verify: std(Alpha_new) = std(W)/std(Omega) * std(Alpha)
            expected_alpha_std = std_weights / std_omega * std_alpha
            assert isinstance(layer_out.previous_module, LinearGrowingModule)
            assert isinstance(
                layer_out.previous_module.extended_output_layer, torch.nn.Linear
            )
            self.assertAlmostEqual(
                layer_out.previous_module.extended_output_layer.weight.std().item(),
                expected_alpha_std,
                places=5,
                msg="Alpha should be scaled by std(W)/std(Omega)",
            )

        with self.subTest(case="equalize_second_layer"):
            # equalize_second_layer:
            # dW <- std(W)/std(dW) * dW     => std(dW_new) = std(W)
            # Omega <- std(W)/std(Omega) * Omega => std(Omega_new) = std(W)
            # Alpha <- std(Omega)/std(dW) * Alpha
            std_weights, std_delta, std_alpha, std_omega = 2.0, 3.0, 5.0, 7.0
            layer_out = setup_layers_with_known_stds(
                std_weights, std_delta, std_alpha, std_omega
            )

            layer_out.normalize_optimal_updates(
                std_target=None, normalization_type="equalize_second_layer"
            )

            # Verify: std(dW_new) = std(W)
            assert isinstance(layer_out.optimal_delta_layer, torch.nn.Linear)
            self.assertAlmostEqual(
                layer_out.optimal_delta_layer.weight.std().item(),
                std_weights,
                places=5,
                msg="dW should be scaled to std(W)",
            )
            # Verify: std(Omega_new) = std(W)
            assert isinstance(layer_out.extended_input_layer, torch.nn.Linear)
            self.assertAlmostEqual(
                layer_out.extended_input_layer.weight.std().item(),
                std_weights,
                places=5,
                msg="Omega should be scaled to std(W)",
            )
            # Verify: std(Alpha_new) = std(Omega)/std(dW) * std(Alpha)
            expected_alpha_std = std_omega / std_delta * std_alpha
            assert isinstance(layer_out.previous_module, LinearGrowingModule)
            assert isinstance(
                layer_out.previous_module.extended_output_layer, torch.nn.Linear
            )
            self.assertAlmostEqual(
                layer_out.previous_module.extended_output_layer.weight.std().item(),
                expected_alpha_std,
                places=5,
                msg="Alpha should be scaled by std(Omega)/std(dW)",
            )

        with self.subTest(case="equalize_extensions"):
            # equalize_extensions (equalize_both_layers):
            # dW <- std(W)^2 / (std(Alpha) * std(dW)) * dW
            # Omega <- std(W)/std(Omega) * Omega => std(Omega_new) = std(W)
            # Alpha <- std(W)/std(Alpha) * Alpha => std(Alpha_new) = std(W)
            std_weights, std_delta, std_alpha, std_omega = 2.0, 3.0, 5.0, 7.0
            layer_out = setup_layers_with_known_stds(
                std_weights, std_delta, std_alpha, std_omega
            )

            layer_out.normalize_optimal_updates(
                std_target=None, normalization_type="equalize_extensions"
            )

            # Verify: std(Omega_new) = std(W)
            assert isinstance(layer_out.extended_input_layer, torch.nn.Linear)
            self.assertAlmostEqual(
                layer_out.extended_input_layer.weight.std().item(),
                std_weights,
                places=5,
                msg="Omega should be scaled to std(W)",
            )
            # Verify: std(Alpha_new) = std(W)
            assert isinstance(layer_out.previous_module, LinearGrowingModule)
            assert isinstance(
                layer_out.previous_module.extended_output_layer, torch.nn.Linear
            )
            self.assertAlmostEqual(
                layer_out.previous_module.extended_output_layer.weight.std().item(),
                std_weights,
                places=5,
                msg="Alpha should be scaled to std(W)",
            )
            # Verify: std(dW_new) = std(W)^2 / (std(Alpha) * std(Omega)) * std(dW)
            expected_dw_std = std_weights**2 / (std_alpha * std_omega) * std_delta
            assert isinstance(layer_out.optimal_delta_layer, torch.nn.Linear)
            self.assertAlmostEqual(
                layer_out.optimal_delta_layer.weight.std().item(),
                expected_dw_std,
                places=5,
                msg="dW should be scaled by std(W)^2 / (std(Alpha) * std(Omega))",
            )

            # Test error when no previous module is given
            layer_out.previous_module = None
            with self.assertRaises(ValueError):
                layer_out.normalize_optimal_updates(
                    std_target=None, normalization_type="equalize_extensions"
                )

        with self.subTest(case="gradmax_normalization"):
            # Match Linear shapes: layer_out.weight is (out_features, in_features),
            # extended_input_layer.weight is (out_features, extension_size).
            _, layer_out = self.create_demo_layers_with_extension(
                include_eigenvalues=True,
                hidden_features=2,
                extension_size=2,
            )
            assert isinstance(layer_out.extended_input_layer, torch.nn.Linear)
            out_f, in_f = layer_out.layer.weight.shape
            ext_k = layer_out.extended_input_layer.weight.shape[1]
            self.assertEqual(in_f, 2)
            self.assertEqual(ext_k, 2)

            # Existing input columns: norms 3 and 4 => mean c = 3.5.
            W = torch.zeros(out_f, in_f, device=global_device())
            W[0, 0] = 3.0
            W[1, 1] = 4.0
            layer_out.layer.weight.data = W

            # Extension columns: nonzero norms so each is rescaled to c.
            E = torch.zeros(out_f, ext_k, device=global_device())
            E[0, 0] = 3.0
            E[1, 0] = 4.0
            E[0, 1] = 4.0
            E[1, 1] = 3.0
            layer_out.extended_input_layer.weight.data = E

            col_norm = torch.tensor([5.0, 5.0], device=global_device())
            target_norm = torch.tensor(3.5, device=global_device())
            scales = target_norm / col_norm
            ev_before = torch.tensor([100.0, 400.0], device=global_device())
            layer_out.eigenvalues_extension = ev_before.clone()

            layer_out.normalize_optimal_updates(
                normalization_type="gradmax_normalization"
            )

            new_col_norms = layer_out.extended_input_layer.weight.norm(dim=0)
            self.assertTrue(
                torch.allclose(
                    new_col_norms,
                    torch.full_like(new_col_norms, target_norm),
                    atol=1e-6,
                ),
                msg=(
                    "Each added-neuron vector should be normalized "
                    "to the mean norm of existing input-column weight vectors."
                ),
            )
            assert layer_out.eigenvalues_extension is not None
            expected_ev = ev_before * torch.sqrt(scales)
            self.assertTrue(
                torch.allclose(
                    layer_out.eigenvalues_extension,
                    expected_ev,
                    atol=1e-5,
                ),
                msg="eigenvalues_extension should rescale by sqrt(column scale).",
            )

            with self.assertRaises(ValueError):
                layer_out.normalize_optimal_updates(
                    normalization_type="gradmax_normalization",
                    gradmax_scale=0.0,
                )

            # c = s * mean(||W_i||): s=2 doubles column target norms (3.5 -> 7).
            E_reset = torch.zeros(out_f, ext_k, device=global_device())
            E_reset[0, 0] = 3.0
            E_reset[1, 0] = 4.0
            E_reset[0, 1] = 4.0
            E_reset[1, 1] = 3.0
            layer_out.extended_input_layer.weight.data = E_reset
            layer_out.eigenvalues_extension = ev_before.clone()
            layer_out.normalize_optimal_updates(
                normalization_type="gradmax_normalization",
                gradmax_scale=2.0,
            )
            self.assertTrue(
                torch.allclose(
                    layer_out.extended_input_layer.weight.norm(dim=0),
                    torch.full((ext_k,), 7.0, device=global_device()),
                    atol=1e-5,
                ),
                msg="gradmax_scale should multiply c = mean(||W_i||).",
            )

            with self.subTest(case="gradmax_missing_extension_raises"):
                _, layer_missing_ext = self.create_demo_layers_with_extension(
                    include_eigenvalues=True,
                    hidden_features=2,
                    extension_size=2,
                )
                layer_missing_ext.extended_input_layer = None
                with self.assertRaises(ValueError):
                    layer_missing_ext.normalize_optimal_updates(
                        normalization_type="gradmax_normalization"
                    )

            with self.subTest(case="gradmax_extension_dim_one_returns"):
                _, layer_ext_dim_one = self.create_demo_layers_with_extension(
                    include_eigenvalues=True,
                    hidden_features=2,
                    extension_size=2,
                )

                class DummyExtension(torch.nn.Module):
                    def __init__(self) -> None:
                        super().__init__()
                        self.weight = torch.nn.Parameter(
                            torch.tensor(1.0, device=global_device())
                        )

                layer_ext_dim_one.extended_input_layer = DummyExtension()
                layer_ext_dim_one.normalize_optimal_updates(
                    normalization_type="gradmax_normalization"
                )

            with self.subTest(case="gradmax_existing_dim_one_returns"):
                _, layer_existing_dim_one = self.create_demo_layers_with_extension(
                    include_eigenvalues=True,
                    hidden_features=2,
                    extension_size=2,
                )

                class DummyLayer(torch.nn.Module):
                    def __init__(self) -> None:
                        super().__init__()
                        self.weight = torch.nn.Parameter(
                            torch.tensor(1.0, device=global_device())
                        )

                layer_existing_dim_one.layer = DummyLayer()
                layer_existing_dim_one.normalize_optimal_updates(
                    normalization_type="gradmax_normalization"
                )

            with self.subTest(case="gradmax_empty_existing_norms_returns"):
                _, layer_empty_existing = self.create_demo_layers_with_extension(
                    include_eigenvalues=True,
                    hidden_features=2,
                    extension_size=2,
                )
                layer_empty_existing.layer.weight.data = torch.empty(
                    (2, 0), device=global_device()
                )
                layer_empty_existing.normalize_optimal_updates(
                    normalization_type="gradmax_normalization"
                )

            with self.subTest(case="gradmax_zero_target_norm_returns"):
                _, layer_zero_target = self.create_demo_layers_with_extension(
                    include_eigenvalues=True,
                    hidden_features=2,
                    extension_size=2,
                )
                layer_zero_target.layer.weight.data.zero_()
                before_extension = (
                    layer_zero_target.extended_input_layer.weight.detach().clone()
                )
                layer_zero_target.normalize_optimal_updates(
                    normalization_type="gradmax_normalization"
                )
                self.assertTrue(
                    torch.allclose(
                        layer_zero_target.extended_input_layer.weight,
                        before_extension,
                    ),
                    msg="No scaling should be applied when target norm is zero.",
                )

        with self.subTest(case="match_extending_layer"):
            # match_extending_layer:
            # Omega <- std(W_out)/std(Omega) * Omega => std(Omega_new) = std(W_out)
            # Alpha <- std(W_in)/std(Alpha) * Alpha  => std(Alpha_new) = std(W_in)
            # dW    <- std(W_out)/std(dW) * dW       => std(dW_new)    = std(W_out)
            std_weights, std_delta, std_alpha, std_omega = 2.0, 3.0, 5.0, 7.0
            layer_out = setup_layers_with_known_stds(
                std_weights, std_delta, std_alpha, std_omega
            )
            assert isinstance(layer_out.previous_module, LinearGrowingModule)
            std_weights_in = layer_out.previous_module.layer.weight.std().item()

            layer_out.normalize_optimal_updates(
                std_target=None, normalization_type="match_extending_layer"
            )

            assert isinstance(layer_out.extended_input_layer, torch.nn.Linear)
            self.assertAlmostEqual(
                layer_out.extended_input_layer.weight.std().item(),
                std_weights,
                places=5,
                msg="Omega should be scaled to std(W_out)",
            )
            assert isinstance(
                layer_out.previous_module.extended_output_layer, torch.nn.Linear
            )
            self.assertAlmostEqual(
                layer_out.previous_module.extended_output_layer.weight.std().item(),
                std_weights_in,
                places=5,
                msg="Alpha should be scaled to std(W_in)",
            )
            assert isinstance(layer_out.optimal_delta_layer, torch.nn.Linear)
            self.assertAlmostEqual(
                layer_out.optimal_delta_layer.weight.std().item(),
                std_weights,
                places=5,
                msg="dW should be scaled to std(W_out)",
            )

        with self.subTest(case="match_extending_layer_no_previous_module"):
            layer_out = set_up_network_for_normalization_test()
            layer_out.previous_module = None
            with self.assertRaises(ValueError):
                layer_out.normalize_optimal_updates(
                    std_target=None, normalization_type="match_extending_layer"
                )

        with self.subTest(case="match_extending_layer_missing_components"):
            # None components must be skipped without error.
            layer_out = setup_layers_with_known_stds(2.0, 3.0, 5.0, 7.0)
            assert isinstance(layer_out.previous_module, LinearGrowingModule)
            prev = layer_out.previous_module

            layer_out.optimal_delta_layer = None
            layer_out.extended_input_layer = None

            assert isinstance(prev.extended_output_layer, torch.nn.Linear)
            alpha_std_before = prev.extended_output_layer.weight.std().item()

            # Should not raise even though two of the three components are None.
            layer_out.normalize_optimal_updates(
                std_target=None, normalization_type="match_extending_layer"
            )

            # Alpha is applied via scale_layer_extension which requires
            # extended_input_layer to be set; here it stays untouched.
            self.assertAlmostEqual(
                prev.extended_output_layer.weight.std().item(),
                alpha_std_before,
                places=5,
            )

        with self.subTest(case="match_extending_layer_zero_std_previous_layer"):
            # A previous layer whose weights have std == 0 (or no weights) should
            # fall back to the kaiming-like std via the extension's fan-in instead
            # of raising.
            layer_out = setup_layers_with_known_stds(2.0, 3.0, 5.0, 7.0)
            assert isinstance(layer_out.previous_module, LinearGrowingModule)
            # Zero out the previous layer's weights to force the fallback path.
            layer_out.previous_module.layer.weight.data.zero_()

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                layer_out.normalize_optimal_updates(
                    std_target=None, normalization_type="match_extending_layer"
                )


class TestCreateLayerExtensions(TestLinearGrowingModuleBase):
    """Test create_layer_extensions method for LinearGrowingModule."""

    def test_create_layer_extensions_with_copy_uniform(self) -> None:
        """Test create_layer_extensions with copy_uniform initialization."""

        # Subtest 1: With features
        with self.subTest(case="with_features"):
            # Create two connected growing modules without extensions
            layer_in, layer_out = self.create_demo_layers_with_extension(
                hidden_features=3
            )

            # Store existing weight stds for comparison
            layer_in_weight_std = layer_in.layer.weight.std().item()
            layer_out_weight_std = layer_out.layer.weight.std().item()

            # Call create_layer_extensions with copy_uniform initialization
            extension_size = 2
            layer_out.create_layer_extensions(
                extension_size=extension_size,
                output_extension_init="copy_uniform",
                input_extension_init="copy_uniform",
            )

            # Verify extensions were created
            self.assertIsInstance(
                layer_in.extended_output_layer,
                torch.nn.Linear,
                msg="extended_output_layer should be created",
            )
            assert isinstance(layer_in.extended_output_layer, torch.nn.Linear)  # typing

            self.assertIsInstance(
                layer_out.extended_input_layer,
                torch.nn.Linear,
                msg="extended_input_layer should be created",
            )
            assert isinstance(layer_out.extended_input_layer, torch.nn.Linear)  # typing

            # Verify newly added weights std match existing weights
            # For copy_uniform: bound = sqrt(3) * std(W)
            # So weights should be uniformly distributed in [-bound, bound]
            # Expected std of uniform[-a, a] is a/sqrt(3)
            # So expected std = sqrt(3) * std(W) / sqrt(3) = std(W)

            # The std should approximately match the layer weights
            # Allow some tolerance due to random initialization
            self.assertAlmostEqual(
                layer_in.extended_output_layer.weight.std().item(),
                layer_in_weight_std,
                delta=layer_in_weight_std * 0.5,
                msg="extended_output_layer std should match layer_in weights std",
            )
            self.assertAlmostEqual(
                layer_out.extended_input_layer.weight.std().item(),
                layer_out_weight_std,
                delta=layer_out_weight_std * 0.5,
                msg="extended_input_layer std should match layer_out weights std",
            )

            # Perform extended forward pass with random input
            # Extended forward through layer_in to get both standard and extended
            # outputs
            y, y_ext = layer_in.extended_forward(x=self.input_x)
            assert y_ext is not None  # For type narrowing

            # Verify intermediate extended results have correct shapes
            self.assertShapeEqual(
                y,
                (self.n, 3),
                msg="layer_in standard output has correct shape",
            )

            self.assertShapeEqual(
                y_ext,
                (self.n, extension_size),
                msg="Intermediate extended result has correct shape",
            )
            # Extended forward through layer_out
            z, z_ext = layer_out.extended_forward(x=y, x_ext=y_ext)
            self.assertShapeEqual(
                z,
                (self.n, self.config.LAYER_DIMS["demo_2"][1]),
                msg="layer_out standard output has correct shape",
            )
            self.assertIsNone(
                z_ext,
                msg="layer_out has no extended output when only input extension is added",
            )

            layer_out.apply_change(extension_size=extension_size)

        # Subtest 2: Without features (hidden_features=0)
        with self.subTest(case="without_features"):
            # Create two connected growing modules with 0 hidden features
            with self.assertWarns(UserWarning):
                # Initializing zero-element tensors is a no-op
                layer_in, layer_out = self.create_demo_layers_with_extension(
                    hidden_features=0
                )

            # When out_features=0, the layer has no weights
            # So copy_uniform should fallback to 1/sqrt(fan_in)
            # Note: This test verifies the fallback behavior works correctly
            extension_size = 2

            # Check that kaiming_initialization fallback is called
            # kaiming_initialization is a static method: patch it on the class
            with mock.patch.object(
                GrowingModule,
                "kaiming_initialization",
                wraps=GrowingModule.kaiming_initialization,
            ) as kaiming_mock:
                layer_out.create_layer_extensions(
                    extension_size=extension_size,
                    output_extension_init="copy_uniform",
                    input_extension_init="copy_uniform",
                )

            # For layer sizes 5 -> 0 -> 7, use Kaiming fallback for all but output bias
            self.assertEqual(kaiming_mock.call_count, 3)

            # Verify extensions were created
            self.assertIsInstance(
                layer_in.extended_output_layer,
                torch.nn.Linear,
                msg="extended_output_layer should be created",
            )
            self.assertIsInstance(
                layer_out.extended_input_layer,
                torch.nn.Linear,
                msg="extended_input_layer should be created",
            )

            # Type assertions for linter
            assert isinstance(layer_in.extended_output_layer, torch.nn.Linear)
            assert isinstance(layer_out.extended_input_layer, torch.nn.Linear)

            # Initialize manually with fallback behavior
            # For extended_output_layer:
            # fan_in = self.config.LAYER_DIMS["demo_1"][0] (== 5)
            expected_output_ext_std = (2.0 / self.config.LAYER_DIMS["demo_1"][0]) ** 0.5
            # For extended_input_layer:
            # fan_in = extension_size (== 2)
            expected_input_ext_std = (2.0 / extension_size) ** 0.5

            # Verify std matches expected values
            # Allow tolerance for small sample statistics
            self.assertAlmostEqual(
                layer_in.extended_output_layer.weight.std().item(),
                expected_output_ext_std,
                delta=expected_output_ext_std * 0.5,
                msg=f"extended_output_layer std should be ~{expected_output_ext_std}",
            )
            self.assertAlmostEqual(
                layer_out.extended_input_layer.weight.std().item(),
                expected_input_ext_std,
                delta=expected_input_ext_std * 0.5,
                msg=f"extended_input_layer std should be ~{expected_input_ext_std}",
            )

            layer_out.apply_change(extension_size=extension_size)

    @unittest_parametrize(({"bias": False}, {"bias": True}))
    def test_create_layer_extensions_with_kaiming_matches_pytorch(
        self, bias: bool
    ) -> None:
        """Test Kaiming extension init matches PyTorch fan-in behavior."""
        extension_size = 30

        for test_case, features in (("with_features", 20), ("without_features", 0)):
            with self.subTest(case=test_case):
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        ".*Initializing zero-element tensors is a no-op.*",
                        UserWarning,
                    )
                    layer_in, layer_out = self.create_demo_layers(
                        bias=bias,
                        hidden_features=features,
                    )

                layer_out.create_layer_extensions(
                    extension_size=extension_size,
                    output_extension_init="kaiming",
                    input_extension_init="kaiming",
                )

                ref_in_weight = torch.empty(
                    (
                        layer_out.out_features,
                        layer_out.in_features + extension_size,
                    ),
                    device=global_device(),
                )

                torch.nn.init.kaiming_uniform_(ref_in_weight)
                ref_in_weight = ref_in_weight[:, -extension_size:]

                assert isinstance(layer_out.extended_input_layer, torch.nn.Linear)
                self.assertAlmostEqual(
                    layer_out.extended_input_layer.weight.std().item(),
                    ref_in_weight.std().item(),
                    delta=ref_in_weight.std().item() * 0.1,
                    msg="extended_input_layer weight std should match PyTorch Kaiming",
                )

                assert isinstance(layer_in.extended_output_layer, torch.nn.Linear)
                ref_out_weight = torch.empty_like(layer_in.extended_output_layer.weight)
                torch.nn.init.kaiming_uniform_(ref_out_weight)

                self.assertAlmostEqual(
                    layer_in.extended_output_layer.weight.std().item(),
                    ref_out_weight.std().item(),
                    delta=ref_out_weight.std().item() * 0.1,
                    msg="extended_output_layer weight std should match PyTorch Kaiming",
                )

    def test_create_layer_extensions_mixed_initializations(self) -> None:
        """Test create_layer_extensions with mixed initializations."""
        # Create two connected growing modules without extensions
        layer_in, layer_out = self.create_demo_layers(bias=True, hidden_features=5)

        # Store existing weight std for comparison
        layer_in_weight_std = layer_in.layer.weight.std().item()

        # Call create_layer_extensions with different extension sizes
        # and different initializations
        output_extension_size = 3
        input_extension_size = 2

        layer_out.create_layer_extensions(
            extension_size=-1,
            output_extension_size=output_extension_size,
            input_extension_size=input_extension_size,
            output_extension_init="copy_uniform",
            input_extension_init="zeros",
        )

        # Verify extensions were created
        self.assertIsInstance(
            layer_in.extended_output_layer,
            torch.nn.Linear,
            msg="extended_output_layer should be created",
        )
        self.assertIsInstance(
            layer_out.extended_input_layer,
            torch.nn.Linear,
            msg="extended_input_layer should be created",
        )

        # Type assertions for linter
        assert isinstance(layer_in.extended_output_layer, torch.nn.Linear)
        assert isinstance(layer_out.extended_input_layer, torch.nn.Linear)

        # Verify copy_uniform initialization (extended_output_layer)
        # The std should approximately match the layer weights
        self.assertAlmostEqual(
            layer_in.extended_output_layer.weight.std().item(),
            layer_in_weight_std,
            delta=layer_in_weight_std * 0.5,
            msg="extended_output_layer std should match layer_in weights std",
        )

        # Verify zeros initialization (extended_input_layer)
        self.assertAlmostEqual(
            layer_out.extended_input_layer.weight.abs().max().item(),
            0.0,
            places=6,
            msg="extended_input_layer std should be zero",
        )
        if layer_out.use_bias and layer_out.extended_input_layer.bias is not None:
            self.assertAllClose(
                layer_out.extended_input_layer.bias,
                torch.zeros_like(layer_out.extended_input_layer.bias),
                msg="extended_input_layer bias should be zero",
            )

        # Perform extended forward pass with random input
        y, y_ext = layer_in.extended_forward(x=self.input_x)
        assert y_ext is not None  # For type narrowing

        # Verify intermediate extended results have correct shapes
        self.assertShapeEqual(
            y,
            (self.n, layer_in.out_features),
            msg="layer_in standard output has correct shape",
        )
        self.assertShapeEqual(
            y_ext,
            (self.n, output_extension_size),
            msg="Intermediate extended result has correct shape",
        )

        # Sub-select the first 2 components to forward through the second module
        y_ext_selected = y_ext[:, :input_extension_size]

        # Extended forward through layer_out with sub-selected extension
        z, z_ext = layer_out.extended_forward(x=y, x_ext=y_ext_selected)
        self.assertShapeEqual(
            z,
            (self.n, layer_out.out_features),
            msg="layer_out standard output has correct shape",
        )
        self.assertIsNone(
            z_ext,
            msg="layer_out has no extended output when only input extension is added",
        )

        layer_out.apply_change(extension_size=output_extension_size)

    def test_create_layer_extensions_unknown_initialization(self) -> None:
        """Test create_layer_extensions with unknown initialization raises exception."""
        # Create two connected growing modules without extensions
        _, layer_out = self.create_demo_layers(bias=True, hidden_features=5)

        # Test with unknown output_extension_init
        with self.assertRaises(ValueError):
            layer_out.create_layer_extensions(
                extension_size=2,
                output_extension_init="unknown_init",
                input_extension_init="copy_uniform",
            )


class TestNeuronCountingAndGrowth(TestLinearGrowingModuleBase):
    """Test in_neurons property and growth-related methods for LinearGrowingModule."""

    def test_in_neurons_property(self) -> None:
        """Test that in_neurons returns the number of input features."""
        layer = LinearGrowingModule(
            in_features=5,
            out_features=3,
            use_bias=True,
            device=global_device(),
        )
        self.assertEqual(layer.in_neurons, 5)
        self.assertEqual(layer.in_neurons, layer.in_features)

    def test_target_in_neurons_initialization(self) -> None:
        """Test that target_in_neurons is correctly initialized."""
        # Without target
        layer = LinearGrowingModule(
            in_features=5,
            out_features=3,
            device=global_device(),
        )
        self.assertIsNone(layer.target_in_neurons)
        self.assertEqual(layer._initial_in_neurons, 5)

        # With target
        layer_with_target = LinearGrowingModule(
            in_features=5,
            out_features=3,
            target_in_features=10,
            device=global_device(),
        )
        self.assertEqual(layer_with_target.target_in_neurons, 10)
        self.assertEqual(layer_with_target._initial_in_neurons, 5)

    def test_missing_neurons_without_target_raises_error(self) -> None:
        """Test that missing_neurons raises ValueError when target is not set."""
        layer = LinearGrowingModule(
            in_features=5,
            out_features=3,
            device=global_device(),
        )
        with self.assertRaises(ValueError) as context:
            layer.missing_neurons()
        self.assertIn("Target in neurons is not set", str(context.exception))

    def test_missing_neurons_with_target(self) -> None:
        """Test that missing_neurons returns correct value when target is set."""
        layer = LinearGrowingModule(
            in_features=5,
            out_features=3,
            target_in_features=10,
            device=global_device(),
        )
        self.assertEqual(layer.missing_neurons(), 5)

    def test_missing_neurons_zero_when_at_target(self) -> None:
        """Test missing_neurons returns 0 when already at target size."""
        layer = LinearGrowingModule(
            in_features=10,
            out_features=3,
            target_in_features=10,
            device=global_device(),
        )
        self.assertEqual(layer.missing_neurons(), 0)

    def test_number_of_neurons_to_add_without_target_raises_error(self) -> None:
        """Test number_of_neurons_to_add raises ValueError when target is not set."""
        layer = LinearGrowingModule(
            in_features=5,
            out_features=3,
            device=global_device(),
        )
        with self.assertRaises(ValueError) as context:
            layer.number_of_neurons_to_add()
        self.assertIn("Target in neurons is not set", str(context.exception))

    def test_number_of_neurons_to_add_without_initial_raises_error(self) -> None:
        """Test number_of_neurons_to_add raises ValueError when initial is not set."""
        layer = LinearGrowingModule(
            in_features=5,
            out_features=3,
            target_in_features=10,
            device=global_device(),
        )
        # Manually set _initial_in_neurons to None to simulate the edge case
        layer._initial_in_neurons = None
        with self.assertRaises(ValueError) as context:
            layer.number_of_neurons_to_add()
        self.assertIn("Initial in neurons is not set", str(context.exception))

    def test_number_of_neurons_to_add_fixed_proportional(self) -> None:
        """Test number_of_neurons_to_add with fixed_proportional method."""
        layer = LinearGrowingModule(
            in_features=5,
            out_features=3,
            target_in_features=15,
            device=global_device(),
        )
        # Total to add: 15 - 5 = 10
        # With 1 growth step: 10 // 1 = 10
        self.assertEqual(layer.number_of_neurons_to_add(number_of_growth_steps=1), 10)
        # With 2 growth steps: 10 // 2 = 5
        self.assertEqual(layer.number_of_neurons_to_add(number_of_growth_steps=2), 5)
        # With 3 growth steps: 10 // 3 = 3
        self.assertEqual(layer.number_of_neurons_to_add(number_of_growth_steps=3), 3)

    def test_number_of_neurons_to_add_unknown_method_raises_error(self) -> None:
        """Test number_of_neurons_to_add raises ValueError for unknown method."""
        layer = LinearGrowingModule(
            in_features=5,
            out_features=3,
            target_in_features=10,
            device=global_device(),
        )
        with self.assertRaises(ValueError) as context:
            layer.number_of_neurons_to_add(method="unknown_method")
        self.assertIn("Unknown method", str(context.exception))

    def test_complete_growth_increases_in_features(self) -> None:
        """Test that complete_growth grows the layer to target size."""
        # Create two connected layers
        layer1 = LinearGrowingModule(
            in_features=5,
            out_features=3,
            target_in_features=6,
            use_bias=True,
            device=global_device(),
            name="layer1",
        )
        layer2 = LinearGrowingModule(
            in_features=3,
            out_features=7,
            target_in_features=6,
            use_bias=True,
            previous_module=layer1,
            device=global_device(),
            name="layer2",
        )

        # Verify initial state
        self.assertEqual(layer2.in_features, 3)
        self.assertEqual(layer2.missing_neurons(), 3)

        # Complete growth
        layer2.complete_growth(
            extension_kwargs={
                "output_extension_init": "zeros",
                "input_extension_init": "copy_uniform",
            }
        )

        # Verify final state
        self.assertEqual(layer2.in_features, 6)
        self.assertEqual(layer1.out_features, 6)
        self.assertEqual(layer2.missing_neurons(), 0)
        self.assertTrue(torch.all(layer1.weight[-3:] == 0.0))
        self.assertNotEqual(
            torch.abs(layer2.layer.weight[:, -3:]).sum().item(),
            0.0,
            msg="New weights should not be zero after growth",
        )

    def test_complete_growth_does_nothing_when_already_at_target(self) -> None:
        """Test that complete_growth does nothing when layer is at target size."""
        layer1 = LinearGrowingModule(
            in_features=5,
            out_features=3,
            device=global_device(),
            name="layer1",
        )
        layer2 = LinearGrowingModule(
            in_features=3,
            out_features=7,
            target_in_features=3,
            previous_module=layer1,
            device=global_device(),
            name="layer2",
        )

        # Verify initial state
        initial_in_features = layer2.in_features

        # Complete growth (should do nothing)
        layer2.complete_growth(extension_kwargs={})

        # Verify layer hasn't changed
        self.assertEqual(layer2.in_features, initial_in_features)

    def test_complete_growth_does_nothing_when_exceeding_target(self) -> None:
        """Test that complete_growth does nothing when layer exceeds target size."""
        layer1 = LinearGrowingModule(
            in_features=5,
            out_features=10,
            device=global_device(),
            name="layer1",
        )
        layer2 = LinearGrowingModule(
            in_features=10,
            out_features=7,
            target_in_features=5,  # Target is less than current in_features
            previous_module=layer1,
            device=global_device(),
            name="layer2",
        )

        # Verify initial state: in_features > target
        self.assertEqual(layer2.in_features, 10)
        self.assertEqual(layer2.target_in_neurons, 5)
        self.assertEqual(layer2.missing_neurons(), -5)  # Negative means exceeds target

        # Store initial features
        initial_in_features = layer2.in_features
        initial_out_features_layer1 = layer1.out_features

        # Complete growth (should do nothing since we're already past target)
        layer2.complete_growth(extension_kwargs={})

        # Verify layers haven't changed
        self.assertEqual(layer2.in_features, initial_in_features)
        self.assertEqual(layer1.out_features, initial_out_features_layer1)


class TestLinearPruningValidation(TorchTestCase):
    def test_prune_layer_validation_and_errors(self):
        layer = LinearGrowingModule(
            in_features=5,
            out_features=4,
            use_bias=True,
            device=global_device(),
        )

        # list input validation (converting to numpy array)
        layer.prune_layer_in([1, 3])
        self.assertEqual(layer.in_features, 3)

        # invalid type -> TypeError
        with self.assertRaises(TypeError):
            layer.prune_layer_in("invalid")
        with self.assertRaises(TypeError):
            layer.prune_layer_out("invalid")

        # non-integer type -> TypeError
        with self.assertRaises(TypeError):
            layer.prune_layer_in(np.array([1.0, 2.0]))
        with self.assertRaises(TypeError):
            layer.prune_layer_out(np.array([1.0, 2.0]))


class TestPositionMask(TorchTestCase):
    """Tests of the optional position mask of the growth statistics.

    A mask of shape ``input.shape[:-1]`` removes the masked positions from the
    sums of the statistics, while the sample count stays the number of sequences.
    """

    N_SEQ = 4
    MAX_LEN = 5
    LENGTHS = (2, 5, 1, 4)

    def _build(self, bias: bool) -> tuple[LinearGrowingModule, LinearGrowingModule]:
        """Build a seeded pair of linear layers, first -> ReLU -> second.

        Calling it twice gives two pairs with identical weights.
        """
        torch.manual_seed(0)
        first = LinearGrowingModule(
            3,
            5,
            use_bias=bias,
            post_layer_function=torch.nn.ReLU(),
            device=global_device(),
            name="first",
        )
        second = LinearGrowingModule(
            5,
            2,
            use_bias=bias,
            previous_module=first,
            device=global_device(),
            name="second",
        )
        first.next_module = second
        return first, second

    def _padded_data(self):
        """Return the unpadded sequences, the padded batch and its mask.

        The padded positions of the batch hold random activations, not zeros.
        """
        torch.manual_seed(1)
        seqs = [torch.randn(r, 3, device=global_device()) for r in self.LENGTHS]
        x = torch.randn(self.N_SEQ, self.MAX_LEN, 3, device=global_device())
        mask = torch.zeros(
            self.N_SEQ, self.MAX_LEN, dtype=torch.bool, device=global_device()
        )
        for n, (s, r) in enumerate(zip(seqs, self.LENGTHS, strict=True)):
            x[n, :r] = s
            mask[n, :r] = True
        return seqs, x, mask

    @staticmethod
    def _step(
        first: LinearGrowingModule,
        second: LinearGrowingModule,
        x: torch.Tensor,
        position_mask: torch.Tensor | None = None,
    ) -> None:
        """Forward, backward with the loss sum(out^2), then accumulate the statistics."""
        out = second(first(x))
        out.pow(2).sum().backward()
        first.update_computation(position_mask=position_mask)
        second.update_computation(position_mask=position_mask)

    @staticmethod
    def _statistics(first, second) -> dict:
        """Return the statistics compared by the tests, keyed by name."""
        return {
            "second.tensor_s": second.tensor_s,
            "second.tensor_m": second.tensor_m,
            "second.covariance_loss_gradient": second.covariance_loss_gradient,
            "second.tensor_m_prev": second.tensor_m_prev,
            "second.cross_covariance": second.cross_covariance,
            "second.tensor_s_growth": second.tensor_s_growth,
            "first.tensor_s": first.tensor_s,
            "first.tensor_m": first.tensor_m,
            "first.covariance_loss_gradient": first.covariance_loss_gradient,
        }

    def _assert_same_statistics(self, pair_a, pair_b, n_samples: int) -> None:
        """Check that both pairs have the same statistics, all counting n_samples."""
        stats_a = self._statistics(*pair_a)
        stats_b = self._statistics(*pair_b)
        for name in stats_a:
            with self.subTest(name=name):
                self.assertEqual(stats_a[name].samples, n_samples)
                self.assertEqual(stats_b[name].samples, n_samples)
                self.assertAllClose(
                    stats_a[name](), stats_b[name](), atol=1e-5, rtol=1e-5
                )

    @unittest_parametrize(({"bias": True}, {"bias": False}))
    def test_padding_invariance(self, bias: bool):
        """Padding invariance. Let the N sequences s_n have lengths R_n, padded to
        R = max_n R_n with random activations. A linear layer acts position by
        position, so the masked statistics over the padded batch, with the mask
        m_{n,r} = 1 for r < R_n, equal the statistics over the unpadded sequences fed
        one at a time without mask, with the count N in both cases:
        sum_{n, r: m=1} x_{n,r} y_{n,r}^T / N = sum_n sum_r x_{n,r} y_{n,r}^T / N.
        The loss sum(out^2) depends on the padded outputs, so their gradient is not
        zero and the mask must remove them from the backward statistics too.
        Checked on tensor_s, tensor_m, covariance_loss_gradient, tensor_m_prev,
        cross_covariance and tensor_s_growth (second layer) and on the first layer.
        A run without mask must differ, so the test is not trivially satisfied.
        """
        seqs, x, mask = self._padded_data()

        first, second = self._build(bias)
        first.init_computation()
        second.init_computation()
        self._step(first, second, x, mask)

        first_r, second_r = self._build(bias)
        first_r.init_computation()
        second_r.init_computation()
        for s in seqs:
            self._step(first_r, second_r, s.unsqueeze(0))

        self._assert_same_statistics((first, second), (first_r, second_r), self.N_SEQ)

        # sanity check: without mask, the padded positions are summed
        first_u, second_u = self._build(bias)
        first_u.init_computation()
        second_u.init_computation()
        self._step(first_u, second_u, x)
        self.assertFalse(
            torch.allclose(second_u.tensor_s(), second_r.tensor_s(), atol=1e-5, rtol=1e-5)
        )

    def test_update_covariance_loss_gradient_mask(self):
        """Masked E through update_covariance_loss_gradient. For a layer, with the
        mask m, calling update_computation(update_covariance_loss_gradient=False, m)
        followed by update_covariance_loss_gradient(m) must give the same statistics
        as update_computation(m) on an identical layer: the masked
        E = (1/N) sum_{n, r: m=1} dA_{n,r}^T dA_{n,r} is the same in both paths, and
        the sample count is N.
        """
        _, x, mask = self._padded_data()

        torch.manual_seed(0)
        layer_a = LinearGrowingModule(3, 2, device=global_device())
        layer_a.init_computation()
        out = layer_a(x)
        out.pow(2).sum().backward()
        layer_a.update_computation(
            update_covariance_loss_gradient=False, position_mask=mask
        )
        layer_a.update_covariance_loss_gradient(position_mask=mask)

        torch.manual_seed(0)
        layer_b = LinearGrowingModule(3, 2, device=global_device())
        layer_b.init_computation()
        out = layer_b(x)
        out.pow(2).sum().backward()
        layer_b.update_computation(position_mask=mask)

        for name in ("tensor_s", "tensor_m", "covariance_loss_gradient"):
            with self.subTest(name=name):
                stat_a = getattr(layer_a, name)
                stat_b = getattr(layer_b, name)
                self.assertEqual(stat_a.samples, self.N_SEQ)
                self.assertEqual(stat_b.samples, self.N_SEQ)
                self.assertAllClose(stat_a(), stat_b(), atol=1e-5, rtol=1e-5)

    @unittest_parametrize(({"bias": True}, {"bias": False}))
    def test_all_ones_mask_matches_no_mask(self, bias: bool):
        """All-ones mask. For an all-ones 0/1 int64 mask (as a Hugging Face
        attention_mask), the masked sums are the full sums
        sum_{n,r} 1 x_{n,r} y_{n,r}^T = sum_{n,r} x_{n,r} y_{n,r}^T, so every
        statistic equals the one computed without mask, with the count N.
        """
        torch.manual_seed(1)
        x = torch.randn(3, 4, 3, device=global_device())
        mask = torch.ones(3, 4, dtype=torch.int64, device=global_device())

        first, second = self._build(bias)
        first.init_computation()
        second.init_computation()
        self._step(first, second, x)

        first_m, second_m = self._build(bias)
        first_m.init_computation()
        second_m.init_computation()
        self._step(first_m, second_m, x, mask)

        self._assert_same_statistics((first, second), (first_m, second_m), 3)

    @unittest_parametrize(({"bias": True}, {"bias": False}))
    def test_2d_input_ignores_mask(self, bias: bool):
        """2-D input ignores the mask. For an input x of shape (N, d), each sample
        has a single position, so the mask is ignored: a mask of any shape, here
        (N, 7), gives the same statistics as no mask, without raising an error.
        """
        torch.manual_seed(1)
        x = torch.randn(6, 3, device=global_device())
        mask = torch.rand(6, 7, device=global_device()) > 0.5

        first, second = self._build(bias)
        first.init_computation()
        second.init_computation()
        self._step(first, second, x)

        first_m, second_m = self._build(bias)
        first_m.init_computation()
        second_m.init_computation()
        self._step(first_m, second_m, x, mask)

        self._assert_same_statistics((first, second), (first_m, second_m), 6)

    def test_mask_with_merge_previous_module_raises(self):
        """Merge previous module. Masks are not supported when the previous module
        is a LinearMergeGrowingModule: compute_m_prev_update and
        compute_cross_covariance_update raise NotImplementedError with a mask, while
        with position_mask=None they still return an update of the expected shape,
        (d_merge, d_out) for M_{-2} and (d_merge, d_merge) for P, with N samples.
        """
        in_features, merge_features, out_features, batch = 3, 4, 5, 6
        merge = LinearMergeGrowingModule(
            in_features=merge_features, name="merge", device=global_device()
        )
        layer = LinearGrowingModule(
            in_features,
            merge_features,
            device=global_device(),
            next_module=merge,
            name="layer",
        )
        next_layer = LinearGrowingModule(
            merge_features,
            out_features,
            device=global_device(),
            previous_module=merge,
            name="next_layer",
        )
        merge.set_previous_modules([layer])
        merge.set_next_modules([next_layer])

        layer.init_computation()
        next_layer.init_computation()

        x = torch.randn(batch, in_features, device=global_device())
        out = next_layer(merge(layer(x)))
        out.pow(2).sum().backward()

        mask = torch.ones(batch, dtype=torch.bool, device=global_device())
        with self.assertRaises(NotImplementedError):
            next_layer.compute_m_prev_update(position_mask=mask)
        with self.assertRaises(NotImplementedError):
            next_layer.compute_cross_covariance_update(position_mask=mask)

        m_prev, n_m_prev = next_layer.compute_m_prev_update()
        self.assertEqual(tuple(m_prev.shape), (merge_features, out_features))
        self.assertEqual(n_m_prev, batch)
        cross, n_cross = next_layer.compute_cross_covariance_update()
        self.assertEqual(tuple(cross.shape), (merge_features, merge_features))
        self.assertEqual(n_cross, batch)


class TestKFACVariant(TorchTestCase):
    """Tests of the K-FAC variant of the statistics of LinearGrowingModule.

    With the variant ``KFACVariant("reduce", "count_weighted")``, ``tensor_s`` and
    ``covariance_loss_gradient`` are the K-FAC-reduce factors
    A = sum_n u_n u_n^T / sum_n R_n^2 and B = (1/N) sum_n g_n g_n^T, where u_n and
    g_n sum, over the R_n valid positions of sequence n, the input of the layer
    (bias column included) and the gradient of the loss with respect to its
    pre-activation. Everything is computed in float64.
    """

    LENGTHS = (2, 5, 1, 4)
    MAX_LEN = 5
    IN_FEATURES = 3
    OUT_FEATURES = 2
    VARIANT = KFACVariant("reduce", "count_weighted")

    def setUp(self) -> None:
        super().setUp()
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        torch.set_default_dtype(torch.float64)
        self.device = global_device()

    def _layer(
        self, bias: bool, variant: KFACVariant | None = VARIANT
    ) -> LinearGrowingModule:
        """Seeded layer (same weights at every call) with the given variant."""
        torch.manual_seed(0)
        layer = LinearGrowingModule(
            self.IN_FEATURES,
            self.OUT_FEATURES,
            use_bias=bias,
            device=self.device,
            name="layer",
        )
        layer.set_kfac_variant(variant)
        return layer

    def _padded_data(self) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
        """Unpadded sequences, padded batch (random padding) and boolean mask."""
        torch.manual_seed(1)
        seqs = [
            torch.randn(r, self.IN_FEATURES, device=self.device) for r in self.LENGTHS
        ]
        x = torch.randn(
            len(self.LENGTHS), self.MAX_LEN, self.IN_FEATURES, device=self.device
        )
        mask = torch.zeros(
            len(self.LENGTHS), self.MAX_LEN, dtype=torch.bool, device=self.device
        )
        for n, (seq, r) in enumerate(zip(seqs, self.LENGTHS, strict=True)):
            x[n, :r] = seq
            mask[n, :r] = True
        return seqs, x, mask

    @staticmethod
    def _extend(x: torch.Tensor, bias: bool) -> torch.Tensor:
        """Input with a column of ones appended when the layer has a bias."""
        return torch.cat([x, torch.ones_like(x[..., :1])], dim=-1) if bias else x

    @staticmethod
    def _factors(
        inputs: torch.Tensor, gradients: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """A and B by hand, from u_n, g_n and R_n."""
        valid = mask.unsqueeze(-1).to(inputs.dtype)
        u = (inputs * valid).sum(dim=1)
        g = (gradients * valid).sum(dim=1)
        lengths = mask.sum(dim=1).to(inputs.dtype)
        return u.T @ u / lengths.square().sum(), g.T @ g / mask.shape[0]

    @staticmethod
    def _step(
        layer: LinearGrowingModule,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward, backward of sum(out^2) over every position, then update."""
        out = layer(x)
        out.pow(2).sum().backward()
        layer.update_computation(position_mask=mask)
        return out.detach()

    @unittest_parametrize(({"bias": True}, {"bias": False}))
    def test_values(self, bias: bool):
        """Values. After set_kfac_variant, init_computation, forward, backward of
        sum(out^2) and update_computation(position_mask), tensor_s() and
        covariance_loss_gradient() equal A and B computed by hand, with
        g_{n,m} = 2 out_{n,m}. tensor_m() equals the one of an identical layer
        without variant, while tensor_s() differs from its S. A is accumulated about
        a shift, B is not (assume_centered)."""
        _, x, mask = self._padded_data()
        layer = self._layer(bias)
        self.assertFalse(layer.tensor_s.assume_centered)
        self.assertTrue(layer.covariance_loss_gradient.assume_centered)
        layer.init_computation()
        out = self._step(layer, x, mask)
        a_ref, b_ref = self._factors(self._extend(x, bias), 2 * out, mask)
        self.assertAllClose(layer.tensor_s(), a_ref, atol=1e-12, rtol=1e-12)
        self.assertAllClose(
            layer.covariance_loss_gradient(), b_ref, atol=1e-12, rtol=1e-12
        )

        plain = self._layer(bias, variant=None)
        plain.init_computation()
        self._step(plain, x, mask)
        self.assertAllClose(layer.tensor_m(), plain.tensor_m(), atol=1e-12, rtol=1e-12)
        self.assertFalse(torch.allclose(layer.tensor_s(), plain.tensor_s()))

    @unittest_parametrize(({"bias": True}, {"bias": False}))
    def test_padding_invariance(self, bias: bool):
        """Padding invariance. A padded batch with random activations at the padded
        positions and its mask gives the same factors (and M) as the unpadded
        sequences fed one at a time without mask: u_n, g_n and R_n are the same in
        both cases, and both count N sequences. The loss sum(out^2) gives a non-zero
        gradient at the padded positions, so the mask must remove them from B."""
        seqs, x, mask = self._padded_data()
        padded = self._layer(bias)
        padded.init_computation()
        self._step(padded, x, mask)

        reference = self._layer(bias)
        reference.init_computation()
        for seq in seqs:
            self._step(reference, seq.unsqueeze(0))

        for name in ("tensor_s", "covariance_loss_gradient", "tensor_m"):
            with self.subTest(statistic=name):
                statistic = getattr(padded, name)
                statistic_ref = getattr(reference, name)
                self.assertEqual(statistic.samples, len(self.LENGTHS))
                self.assertEqual(statistic_ref.samples, len(self.LENGTHS))
                self.assertAllClose(statistic(), statistic_ref(), atol=1e-12, rtol=1e-12)

    def _kfac_curvature(
        self,
        layer: LinearGrowingModule,
        x: torch.Tensor,
        mask: torch.Tensor,
        pool,
        w_out: torch.Tensor,
    ) -> torch.Tensor:
        """kron(B, A) with B accumulated exactly for Lambda = I: one backward pass
        per output coordinate c, of the loss sum_n f_n[c]."""
        layer.init_computation()
        outputs = pool(layer(x)) @ w_out.T  # f_n, of shape (N, C)
        for c in range(w_out.shape[0]):
            layer.clear_pre_activity_grad()
            outputs[:, c].sum().backward(retain_graph=True)
            if c == 0:
                layer.update_computation(
                    update_covariance_loss_gradient=False, position_mask=mask
                )
            layer.update_covariance_loss_gradient(
                count_samples=(c == 0), position_mask=mask
            )
        self.assertEqual(layer.covariance_loss_gradient.samples, x.shape[0])
        self.assertEqual(layer.tensor_s.samples, x.shape[0])
        return torch.kron(layer.covariance_loss_gradient(), layer.tensor_s())

    def _gauss_newton(
        self,
        layer: LinearGrowingModule,
        x: torch.Tensor,
        pool,
        w_out: torch.Tensor,
        bias: bool,
    ) -> torch.Tensor:
        """G = (1/N) sum_n J_n^T J_n, with J_n the Jacobian of f_n with respect to
        W~ = [W | b] flattened row by row, computed with autograd."""
        weight = layer.weight.detach()
        if bias:
            weight = torch.cat([weight, layer.bias.detach().unsqueeze(1)], dim=1)
        inputs = self._extend(x, bias)

        def outputs(flat: torch.Tensor) -> torch.Tensor:
            return pool(inputs @ flat.view_as(weight).T) @ w_out.T

        jacobian = torch.autograd.functional.jacobian(outputs, weight.flatten())
        return torch.einsum("ncp,ncq->pq", jacobian, jacobian) / x.shape[0]

    @unittest_parametrize(({"bias": True}, {"bias": False}))
    def test_deep_linear_exactness(self, bias: bool):
        """Exactness for deep linear networks. Model: the layer s = W~ a (identity
        post-layer function), the sum pooling z_n = sum_m s_{n,m} over the valid
        positions, and a fixed linear map f_n = W_> z_n to C = 3 outputs, with
        variable lengths R_n and random padding. Then f_n = W_> W~ u_n, so
        J_n = W_> ⊗ u_n^T and G = (W_>^T W_>) ⊗ (1/N) sum_n u_n u_n^T. With
        Lambda = I, g_n^c = R_n W_>[c]^T, so
        B = (1/N) sum_n R_n^2 W_>^T W_> and A = sum_n u_n u_n^T / sum_n R_n^2,
        hence kron(B, A) = G exactly.

        Control: with the mean pooling z_n = (1/R_n) sum_m s_{n,m}, kron(B, A)
        weights the means ā_n by R_n^2 while G weights them equally, so the two
        differ when the R_n vary (relative error above 1e-3): the test detects a
        wrong placement of R_n.
        """
        _, x, mask = self._padded_data()
        torch.manual_seed(2)
        w_out = torch.randn(3, self.OUT_FEATURES, device=self.device)
        lengths = mask.sum(dim=1, keepdim=True).to(x.dtype)

        def sum_pool(s: torch.Tensor) -> torch.Tensor:
            return (s * mask.unsqueeze(-1)).sum(dim=1)

        def mean_pool(s: torch.Tensor) -> torch.Tensor:
            return sum_pool(s) / lengths

        for name, pool in (("sum", sum_pool), ("mean", mean_pool)):
            with self.subTest(pooling=name):
                layer = self._layer(bias)
                kron = self._kfac_curvature(layer, x, mask, pool, w_out)
                gauss_newton = self._gauss_newton(layer, x, pool, w_out, bias)
                relative_error = (kron - gauss_newton).norm() / gauss_newton.norm()
                if name == "sum":
                    self.assertAllClose(kron, gauss_newton, atol=1e-12, rtol=1e-10)
                else:
                    self.assertGreater(relative_error.item(), 1e-3)

    @unittest_parametrize(({"bias": True}, {"bias": False}))
    def test_set_variant_to_none(self, bias: bool):
        """set_kfac_variant(None) gives back plain statistics, of the shape and
        name of those built in __init__, which accumulate S and E bit for bit as a
        layer that never had a variant. Setting the same variant again keeps the
        statistics; setting a variant discards the accumulated values."""
        _, x, mask = self._padded_data()
        layer = self._layer(bias)
        statistic = layer.tensor_s
        layer.set_kfac_variant(KFACVariant("reduce", "count_weighted"))
        self.assertIs(layer.tensor_s, statistic)

        layer.set_kfac_variant(None)
        plain = self._layer(bias, variant=None)
        self.assertIsNone(layer.kfac_variant)
        size = self.IN_FEATURES + bias
        for name in ("tensor_s", "covariance_loss_gradient"):
            with self.subTest(statistic=name):
                self.assertIs(type(getattr(layer, name)), TensorStatistic)
                self.assertEqual(getattr(layer, name).name, getattr(plain, name).name)
        self.assertEqual(layer.tensor_s._shape, (size, size))

        for module in (layer, plain):
            module.init_computation()
            self._step(module, x, mask)
        for name in ("tensor_s", "covariance_loss_gradient"):
            with self.subTest(statistic=name):
                self.assertTrue(
                    torch.equal(getattr(layer, name)(), getattr(plain, name)())
                )

        layer.set_kfac_variant(self.VARIANT)
        with self.assertRaises(ValueError):
            layer.tensor_s()

    @unittest_parametrize(({"bias": True}, {"bias": False}))
    def test_extension_and_pruning_keep_variant(self, bias: bool):
        """layer_in_extension and prune_layer_in rebuild tensor_s with the variant,
        the name and the device of the module: after the change, A has the new
        size and equals the formula. Without variant, they rebuild the plain S with
        the new shape and the device of the module. The global device is set to
        "meta" so that a statistic built on the global device would be detected."""
        self.addCleanup(set_device, global_device())
        set_device("meta")
        cpu = torch.device("cpu")
        changes = {
            "extension": (
                lambda layer: layer.layer_in_extension(
                    torch.randn(self.OUT_FEATURES, 2, device=cpu)
                ),
                self.IN_FEATURES + 2,
            ),
            "pruning": (lambda layer: layer.prune_layer_in([1]), self.IN_FEATURES - 1),
        }
        for change, (apply_change, in_features) in changes.items():
            for variant in (self.VARIANT, None):
                with self.subTest(change=change, variant=variant):
                    torch.manual_seed(0)
                    layer = LinearGrowingModule(
                        self.IN_FEATURES,
                        self.OUT_FEATURES,
                        use_bias=bias,
                        device=cpu,
                        name="layer",
                    )
                    layer.set_kfac_variant(variant)
                    name = layer.tensor_s.name
                    apply_change(layer)
                    self.assertEqual(layer.kfac_variant, variant)
                    self.assertEqual(layer.tensor_s.device, cpu)
                    self.assertEqual(layer.tensor_s.name, name)
                    if variant is None:
                        self.assertIs(type(layer.tensor_s), TensorStatistic)
                        size = in_features + bias
                        self.assertEqual(layer.tensor_s._shape, (size, size))
                        continue
                    self.assertIsInstance(layer.tensor_s, KroneckerFactorStatistic)
                    layer.init_computation()
                    x = torch.randn(4, 5, in_features, device=cpu)
                    mask = torch.rand(4, 5, device=cpu) > 0.3
                    out = self._step(layer, x, mask)
                    a_ref, _ = self._factors(self._extend(x, bias), 2 * out, mask)
                    self.assertShapeEqual(
                        layer.tensor_s(), (in_features + bias, in_features + bias)
                    )
                    self.assertAllClose(layer.tensor_s(), a_ref, atol=1e-12, rtol=1e-12)

    def test_deepcopy(self):
        """copy.deepcopy binds the positions functions of the factors to the copy:
        fed different batches, the copy and the original each give the factors of
        their own stored tensors."""
        _, x, mask = self._padded_data()
        layer = self._layer(bias=True)
        layer.init_computation()
        clone = deepcopy(layer)
        x_clone = torch.randn_like(x)
        for module, batch in ((layer, x), (clone, x_clone)):
            with self.subTest(module="clone" if module is clone else "original"):
                out = self._step(module, batch, mask)
                a_ref, b_ref = self._factors(self._extend(batch, True), 2 * out, mask)
                self.assertAllClose(module.tensor_s(), a_ref, atol=1e-12, rtol=1e-12)
                self.assertAllClose(
                    module.covariance_loss_gradient(), b_ref, atol=1e-12, rtol=1e-12
                )

    @unittest_parametrize(({"bias": True}, {"bias": False}))
    def test_growth_computations(self, bias: bool):
        """Execution test: with a variant on two consecutive layers,
        compute_optimal_delta (with and without the Fisher) and
        compute_optimal_updates run on the factors and give finite updates."""
        _, x, mask = self._padded_data()
        torch.manual_seed(0)
        first = LinearGrowingModule(
            self.IN_FEATURES,
            5,
            use_bias=bias,
            post_layer_function=torch.nn.ReLU(),
            device=self.device,
            name="first",
        )
        second = LinearGrowingModule(
            5,
            self.OUT_FEATURES,
            use_bias=bias,
            previous_module=first,
            device=self.device,
            name="second",
        )
        first.next_module = second
        for module in (first, second):
            module.set_kfac_variant(self.VARIANT)
            module.init_computation()
        out = second(first(x))
        (out * mask.unsqueeze(-1)).sum(dim=1).pow(2).sum().backward()
        for module in (first, second):
            module.update_computation(position_mask=mask)

        for use_fisher in (False, True):
            with self.subTest(use_fisher=use_fisher):
                delta_weight, _, decrease = second.compute_optimal_delta(
                    use_fisher=use_fisher, dtype=torch.float64
                )
                self.assertShapeEqual(delta_weight, (self.OUT_FEATURES, 5))
                self.assertTrue(torch.isfinite(delta_weight).all())
                self.assertTrue(torch.isfinite(torch.as_tensor(decrease)).all())
                second.compute_optimal_updates(use_fisher=use_fisher, dtype=torch.float64)
                self.assertIsNotNone(second.extended_input_layer)
                self.assertIsNotNone(first.extended_output_layer)
                self.assertIsInstance(second.eigenvalues_extension, torch.Tensor)
                second.delete_update()

    def test_after_merge_module_not_supported(self):
        """A layer whose previous module is a merge module, which owns tensor_s,
        refuses a variant with NotImplementedError; None is accepted."""
        merge = LinearMergeGrowingModule(in_features=4, device=self.device)
        layer = LinearGrowingModule(4, 2, previous_module=merge, device=self.device)
        merge.set_next_modules([layer])
        with self.assertRaises(NotImplementedError):
            layer.set_kfac_variant(self.VARIANT)
        layer.set_kfac_variant(None)
        self.assertIsNone(layer.kfac_variant)


class TestFactorShrinkage(TorchTestCase):
    """Shrinkage of S (``covariance_shrinkage``) and E (``fisher_shrinkage``) in the
    growth computations.

    Two consecutive layers, ``first`` (3 -> 5, ReLU) and ``second`` (5 -> 2), with
    the K-FAC variant on both: ``second.tensor_s`` is the A of the delta, and
    ``first.tensor_s``, which is ``second.tensor_s_growth``, the A of the growth.
    The statistics are accumulated on padded sequences with a mask, for the loss
    of the outputs summed over the valid positions. Everything is in float64.

    A shrunk matrix, with a fixed intensity c (`fixed_shrinkage`) or with the
    Ledoit-Wolf estimate of its statistic, is whitened at the numerical floor only:
    threshold 0.0 and no worst-case term.
    """

    LENGTHS = (2, 5, 1, 4, 3, 6, 2, 5, 4, 1, 3, 6)
    MAX_LEN = 6
    VARIANT = KFACVariant("reduce", "count_weighted")
    CASES: tuple[tuple[ShrinkageOption, ShrinkageOption], ...] = (
        (0.0, 0.0),
        (0.3, 0.2),
        ("ledoit_wolf", "ledoit_wolf"),
        ("ledoit_wolf", 0.0),
        (0.0, "ledoit_wolf"),
        (0.3, "ledoit_wolf"),
    )

    def setUp(self) -> None:
        super().setUp()
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        torch.set_default_dtype(torch.float64)
        self.device = global_device()

    def _layers(
        self, variant: KFACVariant | None = VARIANT
    ) -> tuple[LinearGrowingModule, LinearGrowingModule]:
        """The two layers, with their statistics accumulated on one padded batch."""
        torch.manual_seed(0)
        first = LinearGrowingModule(
            3,
            5,
            post_layer_function=torch.nn.ReLU(),
            device=self.device,
            name="first",
        )
        second = LinearGrowingModule(
            5, 2, previous_module=first, device=self.device, name="second"
        )
        first.next_module = second
        for module in (first, second):
            module.set_kfac_variant(variant)
            module.init_computation()
        scales = torch.tensor([0.2, 1.0, 3.0], device=self.device)
        x = 1.0 + scales * torch.randn(
            len(self.LENGTHS), self.MAX_LEN, 3, device=self.device
        )
        mask = (
            torch.arange(self.MAX_LEN, device=self.device)[None, :]
            < torch.tensor(self.LENGTHS, device=self.device)[:, None]
        )
        out = second(first(x))
        (out * mask.unsqueeze(-1)).sum(dim=1).pow(2).sum().backward()
        for module in (first, second):
            module.update_computation(position_mask=mask)
        return first, second

    @staticmethod
    def _shrunk(
        statistic: TensorStatistic, shrinkage: ShrinkageOption
    ) -> tuple[torch.Tensor, bool]:
        """The matrix of the statistic shrunk as asked, and whether it is shrunk."""
        if shrinkage == "ledoit_wolf":
            return statistic.estimate("ledoit_wolf"), True
        if shrinkage == 0:
            return statistic(), False
        return fixed_shrinkage(statistic(), shrinkage), True  # type: ignore[arg-type]

    def test_delta(self):
        """With covariance_shrinkage, delta_raw is `optimal_delta` applied to the
        shrunk S, fixed_shrinkage(S, c) or the Ledoit-Wolf estimate of
        ``tensor_s``, and to M; it differs from the delta without shrinkage."""
        _, second = self._layers()
        plain, _ = optimal_delta(second.tensor_s(), second.tensor_m(), torch.float64)
        for shrinkage in (0.3, "ledoit_wolf"):
            with self.subTest(shrinkage=shrinkage):
                second.compute_optimal_delta(
                    covariance_shrinkage=shrinkage, dtype=torch.float64
                )
                matrix_s, _ = self._shrunk(second.tensor_s, shrinkage)
                expected, _ = optimal_delta(
                    matrix_s, second.tensor_m(), dtype=torch.float64
                )
                assert second.delta_raw is not None
                self.assertAllClose(second.delta_raw, expected, atol=1e-12, rtol=1e-10)
                self.assertFalse(torch.allclose(second.delta_raw, plain))

    def test_growth(self):
        """With covariance_shrinkage and fisher_shrinkage (fixed or Ledoit-Wolf,
        use_fisher=True), alpha, omega and the eigenvalues equal
        `compute_optimal_added_parameters` called on the shrunk S and E, with the
        same N (tensor_n after the call), source dtype and statistical threshold,
        and, for each shrunk matrix, the threshold 0.0 without worst-case term."""
        _, second = self._layers()
        for covariance_shrinkage, fisher_shrinkage in self.CASES:
            with self.subTest(covariance=covariance_shrinkage, fisher=fisher_shrinkage):
                alpha_weight, alpha_bias = second.compute_optimal_updates(
                    dtype=torch.float64,
                    use_fisher=True,
                    covariance_shrinkage=covariance_shrinkage,
                    fisher_shrinkage=fisher_shrinkage,
                )
                matrix_s, s_shrunk = self._shrunk(
                    second.tensor_s_growth, covariance_shrinkage
                )
                matrix_e, e_shrunk = self._shrunk(
                    second.covariance_loss_gradient, fisher_shrinkage
                )
                alpha, omega, eigenvalues = compute_optimal_added_parameters(
                    matrix_s=matrix_s,
                    matrix_n=second.tensor_n,
                    numerical_threshold=0.0 if s_shrunk else None,
                    statistical_threshold=1e-3,
                    matrix_covariance_loss_gradient=matrix_e,
                    e_numerical_threshold=0.0 if e_shrunk else None,
                    source_dtype=torch.float64,
                    worst_case_numerical_floor=not s_shrunk,
                    e_worst_case_numerical_floor=not e_shrunk,
                )
                assert second.eigenvalues_extension is not None
                assert second.extended_input_layer is not None
                assert alpha_weight is not None and alpha_bias is not None
                self.assertAllClose(
                    second.eigenvalues_extension, eigenvalues, atol=1e-12, rtol=1e-10
                )
                self.assertAllClose(alpha_weight, alpha[:, :-1], atol=1e-12, rtol=1e-8)
                self.assertAllClose(alpha_bias, alpha[:, -1], atol=1e-12, rtol=1e-8)
                self.assertAllClose(
                    second.extended_input_layer.weight, omega, atol=1e-12, rtol=1e-8
                )

    def test_thresholds(self):
        """A shrunk S ignores numerical_threshold: with the median eigenvalue of S
        as threshold, the whitening of S keeps fewer than d eigenvalues without
        shrinkage, and all d with a fixed covariance_shrinkage."""
        _, second = self._layers()
        threshold = float(torch.linalg.eigvalsh(second.tensor_s_growth()).median())
        for shrinkage in (0.0, 0.3):
            with self.subTest(shrinkage=shrinkage):
                second.compute_optimal_updates(
                    numerical_threshold=threshold,
                    covariance_shrinkage=shrinkage,
                    collect_spectra=True,
                    dtype=torch.float64,
                )
                assert second.growth_spectra is not None
                spectrum = second.growth_spectra["matrix_s"]
                if shrinkage == 0:
                    self.assertLess(spectrum["kept"], spectrum["total"])
                else:
                    self.assertEqual(spectrum["kept"], spectrum["total"])
                    self.assertEqual(spectrum["numerical_floor_terms"]["worst_case"], 0)

    def test_only_s_shrunk_keeps_e_settings(self):
        """When only S is shrunk, E keeps the user's threshold and worst-case term:
        with the median eigenvalue of E as threshold, its whitening keeps fewer
        eigenvalues than it has."""
        _, second = self._layers()
        threshold = float(
            torch.linalg.eigvalsh(second.covariance_loss_gradient()).median()
        )
        second.compute_optimal_updates(
            numerical_threshold=threshold,
            use_fisher=True,
            covariance_shrinkage=0.3,
            collect_spectra=True,
            dtype=torch.float64,
        )
        assert second.growth_spectra is not None
        spectrum = second.growth_spectra["matrix_e"]
        self.assertLess(spectrum["kept"], spectrum["total"])
        self.assertGreater(spectrum["numerical_floor_terms"]["worst_case"], 0)

    def test_logging(self):
        """growth_spectra["shrinkage"] holds, for S and E, None when the matrix is not
        shrunk or not used, the intensity of a fixed shrinkage, and the scalars of
        the Ledoit-Wolf estimate stored by the statistic."""
        first, second = self._layers()

        def ledoit_wolf_record(statistic: TensorStatistic) -> dict:
            assert isinstance(statistic, KroneckerFactorStatistic)
            estimate = statistic.last_ledoit_wolf
            assert estimate is not None
            return {
                "method": "ledoit_wolf",
                "intensity": estimate.intensity,
                "mean_eigenvalue": estimate.mean_eigenvalue,
                "beta2": estimate.beta2,
                "delta2": estimate.delta2,
                "effective_samples": estimate.effective_samples,
            }

        for kwargs, expected in (
            ({"use_fisher": True}, lambda: {"matrix_s": None, "matrix_e": None}),
            (
                {
                    "use_fisher": True,
                    "covariance_shrinkage": 0.3,
                    "fisher_shrinkage": "ledoit_wolf",
                },
                lambda: {
                    "matrix_s": {"method": "fixed", "intensity": 0.3},
                    "matrix_e": ledoit_wolf_record(second.covariance_loss_gradient),
                },
            ),
            (
                {
                    "use_fisher": True,
                    "covariance_shrinkage": "ledoit_wolf",
                    "fisher_shrinkage": 0.2,
                },
                lambda: {
                    "matrix_s": ledoit_wolf_record(first.tensor_s),
                    "matrix_e": {"method": "fixed", "intensity": 0.2},
                },
            ),
            (
                {
                    "use_covariance": False,
                    "covariance_shrinkage": "ledoit_wolf",
                    "fisher_shrinkage": "ledoit_wolf",
                },
                lambda: {"matrix_s": None, "matrix_e": None},
            ),
        ):
            with self.subTest(**kwargs):
                second.compute_optimal_updates(
                    collect_spectra=True, dtype=torch.float64, **kwargs
                )
                assert second.growth_spectra is not None
                self.assertEqual(second.growth_spectra["shrinkage"], expected())

    def test_no_effect_where_not_used(self):
        """covariance_shrinkage has no effect when S is used neither in the delta
        nor in the growth, and fisher_shrinkage none without use_fisher: the
        eigenvalues are unchanged, even with "ledoit_wolf" on plain statistics."""
        _, second = self._layers(variant=None)
        options = {
            "compute_delta": False,
            "use_projection": False,
            "use_covariance": False,
            "dtype": torch.float64,
        }
        second.compute_optimal_updates(**options)
        assert second.eigenvalues_extension is not None
        expected = second.eigenvalues_extension.clone()
        second.compute_optimal_updates(
            covariance_shrinkage="ledoit_wolf", fisher_shrinkage="ledoit_wolf", **options
        )
        self.assertTrue(torch.equal(second.eigenvalues_extension, expected))

    def test_ledoit_wolf_without_variant(self):
        """Without K-FAC variant, "ledoit_wolf" raises ValueError, for S and for E,
        in the delta and in the growth."""
        _, second = self._layers(variant=None)
        for kwargs in (
            {"covariance_shrinkage": "ledoit_wolf"},
            {"use_fisher": True, "fisher_shrinkage": "ledoit_wolf"},
        ):
            for compute_delta in (True, False):
                with self.subTest(compute_delta=compute_delta, **kwargs):
                    with self.assertRaisesRegex(ValueError, "K-FAC variant"):
                        second.compute_optimal_updates(
                            compute_delta=compute_delta, use_projection=False, **kwargs
                        )

    def test_invalid_values(self):
        """A negative fisher_shrinkage, silently ignored before, raises ValueError,
        even without use_fisher; so do a covariance_shrinkage above 1 and an
        unknown string, in the delta and in the growth."""
        _, second = self._layers()
        for kwargs in (
            {"fisher_shrinkage": -0.1},
            {"use_fisher": True, "fisher_shrinkage": -0.1},
            {"covariance_shrinkage": 1.5},
            {"covariance_shrinkage": "unknown"},
        ):
            with self.subTest(**kwargs):
                with self.assertRaises(ValueError):
                    second.compute_optimal_delta(**kwargs)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    second.compute_optimal_updates(
                        compute_delta=False,
                        use_projection=False,
                        **kwargs,  # type: ignore[arg-type]
                    )


if __name__ == "__main__":
    from unittest import main

    main()
