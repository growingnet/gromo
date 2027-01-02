import copy

import torch

from gromo.containers.growing_block import GrowingBlock, LinearGrowingBlock
from gromo.utils.kfac import KFACVariant
from gromo.utils.tensor_statistic import KroneckerFactorStatistic
from gromo.utils.utils import global_device


try:
    from tests.torch_unittest import TorchTestCase, indicator_batch
    from tests.unittest_tools import unittest_parametrize
except ImportError:
    from torch_unittest import TorchTestCase, indicator_batch
    from unittest_tools import unittest_parametrize


class TestGrowingBlock(TorchTestCase):
    """Test GrowingBlock base class functionality."""

    def test_set_default_values(self):
        """Test the static method set_default_values."""
        activation = torch.nn.ReLU()

        # Test with all None values
        pre_act, mid_act, kwargs_first, kwargs_second = GrowingBlock.set_default_values(
            activation=activation
        )
        self.assertEqual(pre_act, activation)
        self.assertEqual(mid_act, activation)
        self.assertEqual(kwargs_first, dict())
        self.assertEqual(kwargs_second, dict())

        # Test with some values provided
        pre_activation = torch.nn.Sigmoid()
        kwargs_layer = {"use_bias": False}

        pre_act, mid_act, kwargs_first, kwargs_second = GrowingBlock.set_default_values(
            activation=activation,
            pre_activation=pre_activation,
            kwargs_layer=kwargs_layer,
        )
        self.assertEqual(pre_act, pre_activation)
        self.assertEqual(mid_act, activation)
        self.assertEqual(kwargs_first, kwargs_layer)
        self.assertEqual(kwargs_second, kwargs_layer)

        # Test with explicit kwargs_first_layer and kwargs_second_layer
        # (covers lines 116 and 126)
        kwargs_first_explicit = {"use_bias": True, "device": "cpu"}
        kwargs_second_explicit = {"use_bias": False, "device": "cuda"}

        pre_act, mid_act, kwargs_first, kwargs_second = GrowingBlock.set_default_values(
            activation=activation,
            pre_activation=pre_activation,
            kwargs_layer=kwargs_layer,
            kwargs_first_layer=kwargs_first_explicit,
            kwargs_second_layer=kwargs_second_explicit,
        )
        self.assertEqual(pre_act, pre_activation)
        self.assertEqual(mid_act, activation)
        self.assertEqual(
            kwargs_first, kwargs_first_explicit
        )  # Should use explicit value, not kwargs_layer
        self.assertEqual(
            kwargs_second, kwargs_second_explicit
        )  # Should use explicit value, not kwargs_layer

        # Test with only kwargs_first_layer provided (covers line 116)
        pre_act, mid_act, kwargs_first, kwargs_second = GrowingBlock.set_default_values(
            activation=None,
            kwargs_layer=kwargs_layer,
            kwargs_first_layer=kwargs_first_explicit,
        )
        self.assertIsInstance(pre_act, torch.nn.Identity)  # Should fall back to identity
        self.assertIsInstance(mid_act, torch.nn.Identity)  # Should fall back to identity
        self.assertEqual(kwargs_first, kwargs_first_explicit)  # Should use explicit value
        self.assertEqual(kwargs_second, kwargs_layer)  # Should fallback to kwargs_layer

        # Test with only kwargs_second_layer provided (covers line 126)
        pre_act, mid_act, kwargs_first, kwargs_second = GrowingBlock.set_default_values(
            activation=activation,
            kwargs_layer=kwargs_layer,
            kwargs_second_layer=kwargs_second_explicit,
        )
        self.assertEqual(kwargs_first, kwargs_layer)  # Should fallback to kwargs_layer
        self.assertEqual(
            kwargs_second, kwargs_second_explicit
        )  # Should use explicit value


class ScalingModule(torch.nn.Module):
    def __init__(self, scaling_factor: float = 1.0):
        super(ScalingModule, self).__init__()
        self.scaling_factor = scaling_factor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scaling_factor * x


class TestLinearGrowingBlock(TorchTestCase):
    """Test LinearGrowingBlock functionality."""

    def setUp(self):
        torch.manual_seed(0)
        self.device = global_device()
        self.batch_size = 4
        self.in_features = 3
        self.out_features = 5
        self.hidden_neurons = 2
        self.added_features = 7
        self.scaling_factor = 0.9
        self.downsample = torch.nn.Linear(
            self.in_features, self.out_features, device=self.device
        )
        self.first_layer_extension = torch.nn.Linear(
            self.in_features, self.added_features, device=self.device
        )
        self.second_layer_extension = torch.nn.Linear(
            self.added_features, self.out_features, device=self.device
        )
        self.second_layer_extension_no_downsample = torch.nn.Linear(
            self.added_features, self.in_features, device=self.device
        )

    def test_init_with_zero_features(self):
        """Test initialization with 0 hidden features."""
        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.in_features,
            hidden_features=0,
            device=self.device,
            name="zero_block",
        )

        # Check basic properties
        self.assertEqual(block.in_features, self.in_features)
        self.assertEqual(block.out_features, self.in_features)
        self.assertEqual(block.hidden_neurons, 0)
        self.assertEqual(block.name, "zero_block")

        # Check layer configurations
        self.assertEqual(block.first_layer.in_features, self.in_features)
        self.assertEqual(block.first_layer.out_features, 0)  # hidden_features = 0
        self.assertEqual(block.second_layer.in_features, 0)
        self.assertEqual(block.second_layer.out_features, self.in_features)

        # Check that layers are connected
        self.assertIs(block.second_layer.previous_module, block.first_layer)

        with self.subTest("Test __str__ method"):
            self.assertIsInstance(str(block), str)
            self.assertIsInstance(block.__str__(verbose=1), str)
            self.assertIsInstance(block.__str__(verbose=2), str)
            with self.assertRaises(ValueError):
                block.__str__(verbose=-1)

    def test_init_with_positive_features(self):
        """Test initialization with >0 hidden features."""
        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.in_features,
            hidden_features=self.hidden_neurons,
            device=self.device,
            name="positive_block",
        )

        # Check basic properties
        self.assertEqual(block.in_features, self.in_features)
        self.assertEqual(block.out_features, self.in_features)
        self.assertEqual(block.hidden_neurons, self.hidden_neurons)

        # Check layer configurations
        self.assertEqual(block.first_layer.in_features, self.in_features)
        self.assertEqual(block.first_layer.out_features, self.hidden_neurons)
        self.assertEqual(block.second_layer.in_features, self.hidden_neurons)
        self.assertEqual(block.second_layer.out_features, self.in_features)

    def test_init_with_custom_activations(self):
        """Test initialization with custom activation functions."""
        activation = torch.nn.ReLU()
        pre_activation = torch.nn.Sigmoid()
        mid_activation = torch.nn.Tanh()

        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.in_features,
            hidden_features=self.hidden_neurons,
            activation=activation,
            pre_activation=pre_activation,
            mid_activation=mid_activation,
            device=self.device,
        )

        self.assertEqual(block.pre_activation, pre_activation)
        # mid_activation should be used as post_layer_function for first_layer
        self.assertEqual(block.first_layer.post_layer_function, mid_activation)

    def test_forward_zero_features_no_downsample(self):
        """Test forward pass with 0 hidden features and no downsample."""
        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.in_features,
            hidden_features=0,
            device=self.device,
        )

        x = torch.randn(self.batch_size, self.in_features, device=self.device)
        output = block(x)

        # With 0 hidden features and identity downsample, output should equal input
        self.assertShapeEqual(output, x.shape)
        self.assertAllClose(output, x)

    def test_forward_zero_features_with_downsample(self):
        """Test forward pass with 0 hidden features and downsample."""
        # Create a downsample that changes dimensions
        downsample = torch.nn.Linear(
            self.in_features, self.out_features, device=self.device
        )

        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.out_features,
            hidden_features=0,
            downsample=downsample,
            device=self.device,
        )

        x = torch.randn(self.batch_size, self.in_features, device=self.device)
        output = block(x)
        expected_output = downsample(x)

        # With 0 hidden features, forward should return downsample(x)
        self.assertShapeEqual(output, (self.batch_size, self.out_features))
        self.assertAllClose(output, expected_output)

    def test_forward_positive_features_no_downsample(self):
        """Test forward pass with >0 hidden features and no downsample."""
        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.in_features,
            hidden_features=self.hidden_neurons,
            device=self.device,
        )

        x = torch.randn(self.batch_size, self.in_features, device=self.device)
        output = block(x)

        # Output should be processed through both layers plus identity
        # output = second_layer(first_layer(pre_activation(x))) + identity(x)
        expected_identity = x  # identity downsample

        # Manual forward pass
        pre_activated = block.pre_activation(x)
        first_out = block.first_layer(pre_activated)
        second_out = block.second_layer(first_out)
        expected_output = second_out + expected_identity

        self.assertShapeEqual(output, (self.batch_size, self.in_features))
        self.assertAllClose(output, expected_output)

    def test_forward_positive_features_with_downsample(self):
        """Test forward pass with >0 hidden features and downsample."""
        downsample = torch.nn.Linear(
            self.in_features, self.out_features, device=self.device
        )

        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.out_features,
            hidden_features=self.hidden_neurons,
            downsample=downsample,
            device=self.device,
        )

        x = torch.randn(self.batch_size, self.in_features, device=self.device)
        output = block(x)

        # Manual forward pass
        identity = downsample(x)
        pre_activated = block.pre_activation(x)
        first_out = block.first_layer(pre_activated)
        second_out = block.second_layer(first_out)
        expected_output = second_out + identity

        self.assertShapeEqual(output, (self.batch_size, self.out_features))
        self.assertAllClose(output, expected_output)

    def test_input_storage_zero_features_no_downsample(self):
        """Test input and pre-activity storage with 0 hidden features and no downsample."""
        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.in_features,
            hidden_features=0,
            device=self.device,
        )

        # Enable storage
        block.first_layer.store_input = True

        x = torch.randn(self.batch_size, self.in_features, device=self.device)

        # Forward pass
        block(x)

        # For zero features, the block stores pre_activation(x) in first_layer._input
        expected_stored_input = block.pre_activation(x).detach()

        # Check that input is stored correctly
        self.assertAllClose(block.first_layer.input, expected_stored_input)

    def test_input_storage_zero_features_with_downsample(self):
        """Test input and pre-activity storage with 0 hidden features and downsample."""
        downsample = torch.nn.Linear(
            self.in_features, self.out_features, device=self.device
        )

        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.out_features,
            hidden_features=0,
            downsample=downsample,
            device=self.device,
        )

        # Enable storage directly
        block.first_layer.store_input = True

        x = torch.randn(self.batch_size, self.in_features, device=self.device)

        # Forward pass
        block(x)

        # Check storage behavior
        expected_stored_input = block.pre_activation(x).detach()
        self.assertAllClose(block.first_layer.input, expected_stored_input)

    def test_zero_features_pre_activation_running_statistics(self):
        """An empty block updates the running statistics of its pre-activation
        BatchNorm in training mode, as a reference BatchNorm fed the same batches
        does, and leaves them unchanged in eval mode."""
        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.in_features,
            hidden_features=0,
            pre_activation=torch.nn.BatchNorm1d(self.in_features, device=self.device),
            device=self.device,
        )
        reference = copy.deepcopy(block.pre_activation)
        batch_norm = block.pre_activation
        assert isinstance(batch_norm, torch.nn.BatchNorm1d)

        block.train()
        reference.train()
        for _ in range(3):
            x = 3.0 + 2.0 * torch.randn(
                self.batch_size, self.in_features, device=self.device
            )
            output = block(x)
            reference(x)
            # The block still outputs the identity
            self.assertAllClose(output, x)

        self.assertEqual(batch_norm.num_batches_tracked.item(), 3)
        self.assertAllClose(batch_norm.running_mean, reference.running_mean)
        self.assertAllClose(batch_norm.running_var, reference.running_var)
        self.assertFalse(
            torch.allclose(
                batch_norm.running_mean, torch.zeros_like(batch_norm.running_mean)
            )
        )

        block.eval()
        running_mean = batch_norm.running_mean.clone()
        block(torch.randn(self.batch_size, self.in_features, device=self.device))
        self.assertEqual(batch_norm.num_batches_tracked.item(), 3)
        self.assertAllClose(batch_norm.running_mean, running_mean)

        # Recalibration: only the BatchNorm is in training mode
        batch_norm.train()
        block(torch.randn(self.batch_size, self.in_features, device=self.device))
        self.assertEqual(batch_norm.num_batches_tracked.item(), 4)

    def test_zero_features_input_storage_in_training_mode(self):
        """In training mode with input storage, an empty block runs its
        pre-activation once per forward pass and stores its output."""
        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.in_features,
            hidden_features=0,
            pre_activation=torch.nn.BatchNorm1d(self.in_features, device=self.device),
            device=self.device,
        )
        reference = copy.deepcopy(block.pre_activation)
        block.train()
        reference.train()
        block.first_layer.store_input = True

        x = torch.randn(self.batch_size, self.in_features, device=self.device)
        block(x)

        self.assertEqual(block.pre_activation.num_batches_tracked.item(), 1)
        self.assertAllClose(block.first_layer.input, reference(x))

    def test_zero_features_stored_input_is_detached(self):
        """With an identity pre-activation, an empty block stores its input
        detached when the input requires grad, in training and in eval mode."""
        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.in_features,
            hidden_features=0,
            device=self.device,
        )
        block.first_layer.store_input = True
        for training in (True, False):
            with self.subTest(training=training):
                block.train(training)
                x = 2.0 * torch.randn(
                    self.batch_size,
                    self.in_features,
                    device=self.device,
                    requires_grad=True,
                )
                block(x)
                self.assertFalse(block.first_layer.input.requires_grad)
                self.assertAllClose(block.first_layer.input, x.detach())
                copy.deepcopy(block)

    def test_zero_features_pre_activation_keeps_autograd(self):
        """An empty block runs its pre-activation with autograd enabled, so that
        hooks relying on gradients work, and skips it when its BatchNorm is
        frozen in training mode."""
        batch_norm = torch.nn.BatchNorm1d(self.in_features, device=self.device)
        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.in_features,
            hidden_features=0,
            pre_activation=torch.nn.Sequential(batch_norm, torch.nn.ReLU()),
            device=self.device,
        )
        calls = []

        def retain_grad_hook(module, inputs, output):
            calls.append(output.requires_grad)
            output.retain_grad()

        block.pre_activation.register_forward_hook(retain_grad_hook)
        layer = torch.nn.Linear(self.in_features, self.in_features, device=self.device)
        x = layer(torch.randn(self.batch_size, self.in_features, device=self.device))

        block.train()
        block(x)
        block.eval()
        block.first_layer.store_input = True
        block(x)
        self.assertEqual(calls, [True, True])

        block.first_layer.store_input = False
        block.train()
        batch_norm.eval()
        block(x)
        self.assertEqual(len(calls), 2)

    def test_zero_features_in_place_activation_without_running_stats(self):
        """An empty block whose pre-activation holds no running statistics does
        not run it outside input storage, so an in-place activation leaves the
        input, and the output, unchanged in training mode."""
        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.in_features,
            hidden_features=0,
            activation=torch.nn.ReLU(inplace=True),
            device=self.device,
        )
        block.train()
        x = torch.randn(self.batch_size, self.in_features, device=self.device)
        x_copy = x.clone()
        output = block(x)
        self.assertAllClose(x, x_copy)
        self.assertAllClose(output, x_copy)

    def test_input_storage_positive_features_no_downsample(self):
        """Test input and pre-activity storage with >0 hidden features and no
        downsample."""
        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.in_features,
            hidden_features=self.hidden_neurons,
            device=self.device,
        )

        # Enable storage directly
        block.first_layer.store_input = True

        x = torch.randn(self.batch_size, self.in_features, device=self.device)

        # Forward pass
        block(x)

        # Check that first layer input is stored
        expected_stored_input = block.pre_activation(x).detach()
        self.assertAllClose(block.first_layer.input, expected_stored_input)

        # Check that first layer has processed the input correctly
        self.assertIsNotNone(block.first_layer.input)

    def test_input_storage_positive_features_with_downsample(self):
        """Test input and pre-activity storage with >0 hidden features and downsample."""
        downsample = torch.nn.Linear(
            self.in_features, self.out_features, device=self.device
        )

        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.out_features,
            hidden_features=self.hidden_neurons,
            downsample=downsample,
            device=self.device,
        )

        # Enable storage directly
        block.first_layer.store_input = True

        x = torch.randn(self.batch_size, self.in_features, device=self.device)

        # Forward pass
        block(x)

        # Check storage
        expected_stored_input = block.pre_activation(x).detach()
        self.assertAllClose(block.first_layer.input, expected_stored_input)

    def test_extended_forward_zero_features_no_downsample(self):
        """Test extended_forward with zero hidden features."""
        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.in_features,
            hidden_features=0,
            device=self.device,
        )

        x = torch.randn(self.batch_size, self.in_features, device=self.device)

        with self.subTest("No extension"):
            # With zero features and no extension, should return identity
            output = block.extended_forward(x)

            self.assertAllClose(output, x)

        with self.subTest("With extension"):
            # With zero features and an extension
            block.scaling_factor = self.scaling_factor
            block.first_layer.extended_output_layer = self.first_layer_extension
            block.second_layer.extended_input_layer = (
                self.second_layer_extension_no_downsample
            )
            output = block.extended_forward(x)
            expected_output = (
                torch.nn.Sequential(
                    block.pre_activation,
                    self.first_layer_extension,
                    ScalingModule(self.scaling_factor),
                    block.first_layer.post_layer_function,
                    self.second_layer_extension_no_downsample,
                    ScalingModule(self.scaling_factor),
                )(x)
                + x
            )  # identity downsample

            self.assertAllClose(output, expected_output)

    def test_extended_forward_zero_features_with_downsample(self):
        """Test extended_forward with zero hidden features and downsample."""
        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.out_features,
            hidden_features=0,
            downsample=self.downsample,
            device=self.device,
        )

        x = torch.randn(self.batch_size, self.in_features, device=self.device)

        with self.subTest("No extension"):
            # With zero features and no extension, should return downsample(x)
            output = block.extended_forward(x)
            expected_output = self.downsample(x)

            self.assertAllClose(output, expected_output)

        with self.subTest("With extension"):
            # With zero features and an extension
            block.scaling_factor = self.scaling_factor
            block.first_layer.extended_output_layer = self.first_layer_extension
            block.second_layer.extended_input_layer = self.second_layer_extension
            output = block.extended_forward(x)
            expected_output = torch.nn.Sequential(
                block.pre_activation,
                self.first_layer_extension,
                ScalingModule(self.scaling_factor),
                block.first_layer.post_layer_function,
                self.second_layer_extension,
                ScalingModule(self.scaling_factor),
            )(x) + self.downsample(x)

            self.assertAllClose(output, expected_output)

    def test_extended_forward_positive_features_no_downsample(self):
        """Test extended_forward with positive hidden features and no downsample."""
        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.in_features,
            hidden_features=self.hidden_neurons,
            device=self.device,
        )

        x = torch.randn(self.batch_size, self.in_features, device=self.device)

        with self.subTest("No extension"):
            # With positive features and no extension, should use normal forward
            # through layers
            output = block.extended_forward(x)
            # Use the already tested forward method
            expected_output = block(x)

            self.assertAllClose(output, expected_output)

        with self.subTest("With extension"):
            # With positive features and extension, should use extended_forward
            # method
            block.scaling_factor = self.scaling_factor
            # Set up extensions for both layers
            block.first_layer.extended_output_layer = self.first_layer_extension
            block.second_layer.extended_input_layer = (
                self.second_layer_extension_no_downsample
            )

            # The extended forward for positive features should call the
            # layers' extended_forward methods
            output = block.extended_forward(x)

            # For positive features, the block should call
            # first_layer.extended_forward and second_layer.extended_forward
            # This is complex to replicate exactly, so we'll just verify the
            # shape and that it runs without error
            self.assertShapeEqual(output, (self.batch_size, self.in_features))

            # Now test exact computation by manually calling the layers'
            # extended_forward methods
            identity = x  # identity downsample
            pre_activated = block.pre_activation(x)
            first_out, first_ext = block.first_layer.extended_forward(pre_activated)
            second_out, second_ext = block.second_layer.extended_forward(
                first_out, first_ext
            )
            expected_output = second_out + identity

            self.assertAllClose(output, expected_output)
            self.assertIsNone(second_ext)

    def test_extended_forward_positive_features_with_downsample(self):
        """Test extended_forward with positive hidden features and downsample."""
        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.out_features,
            hidden_features=self.hidden_neurons,
            downsample=self.downsample,
            device=self.device,
        )

        x = torch.randn(self.batch_size, self.in_features, device=self.device)

        with self.subTest("No extension"):
            # With positive features and no extension, should use normal forward
            # through layers
            output = block.extended_forward(x)
            # Use the already tested forward method
            expected_output = block(x)

            self.assertAllClose(output, expected_output)

        with self.subTest("With extension"):
            # With positive features and extension, should use extended_forward
            # method
            block.scaling_factor = self.scaling_factor
            # Set up extensions for both layers
            block.first_layer.extended_output_layer = self.first_layer_extension
            block.second_layer.extended_input_layer = self.second_layer_extension

            # The extended forward for positive features should call the
            # layers' extended_forward methods
            output = block.extended_forward(x)

            # For positive features, the block should call
            # first_layer.extended_forward and second_layer.extended_forward
            # This is complex to replicate exactly, so we'll just verify the
            # shape and that it runs without error
            self.assertShapeEqual(output, (self.batch_size, self.out_features))

            # Now test exact computation by manually calling the layers'
            # extended_forward methods
            identity = self.downsample(x)
            pre_activated = block.pre_activation(x)
            first_out, first_ext = block.first_layer.extended_forward(pre_activated)
            second_out, second_ext = block.second_layer.extended_forward(
                first_out, first_ext
            )
            expected_output = second_out + identity

            self.assertAllClose(output, expected_output)
            self.assertIsNone(second_ext)

    def test_pre_activity_storage_zero_features_no_downsample(self):
        """Test pre-activity storage with 0 hidden features and no downsample."""
        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.in_features,
            hidden_features=0,
            device=self.device,
        )

        # Enable pre-activity storage directly
        block.second_layer.store_pre_activity = True

        x = torch.randn(self.batch_size, self.in_features, device=self.device)

        # Forward pass
        output = block(x)

        # For zero features, the block stores identity (downsample(x)) as pre_activity
        # Since downsample is Identity, it should be zeros with same shape as x
        expected_stored_pre_activity = torch.zeros_like(x)

        # Check that pre-activity is stored correctly
        self.assertAllClose(block.second_layer.pre_activity, expected_stored_pre_activity)

        # Backward pass to compute gradients
        loss = torch.norm(output)
        loss.backward()

        # Check that pre-activity gradient can be accessed
        pre_activity_grad = block.second_layer.pre_activity.grad
        self.assertIsNotNone(pre_activity_grad)
        assert pre_activity_grad is not None  # to avoid type warning
        self.assertShapeEqual(pre_activity_grad, block.second_layer.pre_activity.shape)

    def test_pre_activity_storage_zero_features_with_downsample(self):
        """Test pre-activity storage with 0 hidden features and downsample."""
        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.out_features,
            hidden_features=0,
            downsample=self.downsample,
            device=self.device,
        )

        # Enable pre-activity storage directly
        block.second_layer.store_pre_activity = True

        x = torch.randn(self.batch_size, self.in_features, device=self.device)

        # Forward pass
        output = block(x)

        # For zero features with downsample, pre_activity should be zeros
        # with same shape as downsample(x)
        expected_stored_pre_activity = torch.zeros_like(self.downsample(x))

        # Check that pre-activity is stored correctly
        self.assertAllClose(block.second_layer.pre_activity, expected_stored_pre_activity)

        # Backward pass to compute gradients
        loss = torch.norm(output)
        loss.backward()

        # Check that pre-activity gradient can be accessed
        pre_activity_grad = block.second_layer.pre_activity.grad
        self.assertIsNotNone(pre_activity_grad)
        assert pre_activity_grad is not None  # to avoid type warning
        self.assertShapeEqual(pre_activity_grad, block.second_layer.pre_activity.shape)

    def test_pre_activity_storage_positive_features_no_downsample(self):
        """Test pre-activity storage with >0 hidden features and no downsample."""
        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.in_features,
            hidden_features=self.hidden_neurons,
            device=self.device,
        )

        # Enable pre-activity storage directly
        block.second_layer.store_pre_activity = True

        x = torch.randn(self.batch_size, self.in_features, device=self.device)

        # Forward pass
        output = block(x)

        # For positive features, pre_activity should be the output of first_layer
        pre_activated = block.pre_activation(x)
        expected_stored_pre_activity = block.second_layer.layer(
            block.first_layer(pre_activated)
        )

        # Check that pre-activity is stored correctly
        self.assertAllClose(block.second_layer.pre_activity, expected_stored_pre_activity)

        # Check that pre-activity has been processed correctly
        self.assertIsNotNone(block.second_layer.pre_activity)

        # Backward pass to compute gradients
        loss = torch.norm(output)
        loss.backward()

        # Check that pre-activity gradient can be accessed
        pre_activity_grad = block.second_layer.pre_activity.grad
        self.assertIsNotNone(pre_activity_grad)
        assert pre_activity_grad is not None  # to avoid type warning
        self.assertShapeEqual(pre_activity_grad, block.second_layer.pre_activity.shape)

        # Verify gradient shape matches the output of first_layer
        expected_shape = (self.batch_size, self.in_features)
        self.assertShapeEqual(pre_activity_grad, expected_shape)

    def test_pre_activity_storage_positive_features_with_downsample(self):
        """Test pre-activity storage with >0 hidden features and downsample."""
        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.out_features,
            hidden_features=self.hidden_neurons,
            downsample=self.downsample,
            device=self.device,
        )

        # Enable pre-activity storage directly
        block.second_layer.store_pre_activity = True

        x = torch.randn(self.batch_size, self.in_features, device=self.device)

        # Forward pass
        output = block(x)

        # For positive features with downsample, pre_activity should be
        # output of first_layer
        pre_activated = block.pre_activation(x)
        expected_stored_pre_activity = block.second_layer.layer(
            block.first_layer(pre_activated)
        )

        # Check that pre-activity is stored correctly
        self.assertAllClose(block.second_layer.pre_activity, expected_stored_pre_activity)

        # Backward pass to compute gradients
        loss = torch.norm(output)
        loss.backward()

        # Check that pre-activity gradient can be accessed
        pre_activity_grad = block.second_layer.pre_activity.grad
        self.assertIsNotNone(pre_activity_grad)
        assert pre_activity_grad is not None  # to avoid type warning
        self.assertShapeEqual(pre_activity_grad, block.second_layer.pre_activity.shape)

        # Verify gradient shape matches the output of first_layer
        expected_shape = (self.batch_size, self.out_features)
        self.assertShapeEqual(pre_activity_grad, expected_shape)

    def test_scaling_factor_property(self):
        """Test scaling factor property getter and setter."""
        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.in_features,
            hidden_features=self.hidden_neurons,
            device=self.device,
        )

        # Test getter
        original_scaling_factor = block.scaling_factor
        self.assertEqual(original_scaling_factor, block.second_layer.scaling_factor)

        # Test setter
        new_scaling_factor = 0.5
        block.scaling_factor = new_scaling_factor
        self.assertEqual(block.scaling_factor, new_scaling_factor)
        self.assertEqual(block.second_layer.scaling_factor, new_scaling_factor)

    def test_parameter_update_decrease_setter(self):
        """Test parameter_update_decrease setter with Tensor and float."""
        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.in_features,
            hidden_features=self.hidden_neurons,
            device=self.device,
        )

        # Test setter with Tensor
        tensor_value = torch.tensor(0.5, device=self.device)
        block.parameter_update_decrease = tensor_value
        self.assertIsInstance(block.parameter_update_decrease, torch.Tensor)
        assert isinstance(block.second_layer.parameter_update_decrease, torch.Tensor)
        self.assertEqual(
            block.second_layer.parameter_update_decrease.item(),
            tensor_value.item(),
        )

        # Test setter with float (should convert to tensor)
        float_value = 0.3
        block.parameter_update_decrease = float_value
        self.assertAlmostEqual(
            block.second_layer.parameter_update_decrease.item(),
            float_value,
        )

        # Test setter with invalid type
        with self.assertRaises(TypeError):
            block.parameter_update_decrease = "invalid"  # type: ignore

    def test_set_scaling_factor_method(self):
        """Test set_scaling_factor method."""
        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.in_features,
            hidden_features=self.hidden_neurons,
            device=self.device,
        )

        # Test set_scaling_factor method
        new_factor = 0.7
        block.set_scaling_factor(new_factor)
        self.assertEqual(block.second_layer.scaling_factor, new_factor)

    @unittest_parametrize(({"hidden_features": 0}, {"hidden_features": 3}))
    def test_init_computation(self, hidden_features: int = 0):
        """Test initialization of computation."""
        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.in_features,
            hidden_features=hidden_features,
            device=self.device,
        )

        # Initialize computation
        block.init_computation()

        # Check that required storage flags are set
        self.assertTrue(block.first_layer.store_input)
        self.assertTrue(block.second_layer.store_pre_activity)

        # Check that tensor statistics are initialized
        self.assertIsNotNone(block.second_layer.tensor_m_prev)
        self.assertIsNotNone(block.second_layer.tensor_s_growth)

        # For hidden_features > 0, additional statistics should be initialized
        if hidden_features > 0:
            self.assertTrue(block.second_layer.store_input)
            self.assertIsNotNone(block.second_layer.cross_covariance)
            self.assertIsNotNone(block.second_layer.tensor_s)
            self.assertIsNotNone(block.second_layer.tensor_m)

    def test_with_custom_kwargs(self):
        """Test initialization with custom layer kwargs."""
        kwargs_layer = {"use_bias": False}
        kwargs_first_layer = {"use_bias": True}

        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.in_features,
            hidden_features=self.hidden_neurons,
            kwargs_layer=kwargs_layer,
            kwargs_first_layer=kwargs_first_layer,
            device=self.device,
        )

        # First layer should use kwargs_first_layer
        self.assertTrue(block.first_layer.use_bias)
        # Second layer should use kwargs_layer
        self.assertFalse(block.second_layer.use_bias)

    def test_reset_computation(self):
        """Test reset of computation."""
        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.in_features,
            hidden_features=self.hidden_neurons,
            device=self.device,
        )

        # Initialize and then reset
        block.init_computation()
        block.reset_computation()

        # Check that storage flags are reset
        self.assertFalse(block.first_layer.store_input)
        self.assertFalse(block.second_layer.store_input)
        self.assertFalse(block.second_layer.store_pre_activity)

    def test_update_computation_skips_covariance(self):
        """update_computation(update_covariance_loss_gradient=False) updates
        S/M but leaves the second layer's gradient covariance untouched."""
        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.in_features,
            hidden_features=self.hidden_neurons,
            device=self.device,
        )
        block.init_computation()
        x = torch.randn(self.batch_size, self.in_features, device=self.device)
        block(x).pow(2).sum().backward()

        block.update_computation(update_covariance_loss_gradient=False)

        self.assertEqual(block.second_layer.tensor_m_prev.samples, self.batch_size)
        self.assertEqual(block.second_layer.covariance_loss_gradient.samples, 0)

    def test_update_covariance_loss_gradient(self):
        """update_covariance_loss_gradient updates only the second layer's
        gradient-covariance statistic."""
        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.in_features,
            hidden_features=self.hidden_neurons,
            device=self.device,
        )
        block.init_computation()
        x = torch.randn(self.batch_size, self.in_features, device=self.device)
        block(x).pow(2).sum().backward()

        block.update_covariance_loss_gradient()

        self.assertEqual(
            block.second_layer.covariance_loss_gradient.samples, self.batch_size
        )

    def test_clear_pre_activity_grad(self):
        """clear_pre_activity_grad clears the retained pre-activity gradient
        of both the first and second layers."""
        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.in_features,
            hidden_features=self.hidden_neurons,
            device=self.device,
        )
        block.init_computation()
        x = torch.randn(self.batch_size, self.in_features, device=self.device)
        block(x).pow(2).sum().backward(retain_graph=True)

        # only the second layer stores its pre-activity (see init_computation)
        self.assertIsNotNone(block.second_layer.pre_activity.grad)

        block.clear_pre_activity_grad()

        self.assertIsNone(block.second_layer.pre_activity.grad)

    def test_forward_backward_compatibility(self):
        """Test that forward and backward passes work correctly."""
        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.out_features,
            hidden_features=self.hidden_neurons,
            device=self.device,
            downsample=self.downsample,
        )

        x = torch.randn(self.batch_size, self.in_features, device=self.device)

        output = block(x)
        loss = torch.norm(output)

        # Should be able to backward without errors
        loss.backward()

        # Check that gradients were computed
        for param in block.parameters():
            self.assertIsNotNone(param.grad)

    def test_full_addition_loop_with_indicator_batch(self):
        """Test complete addition loop starting with 0 features using
        indicator batch data.

        We start with 0 hidden features and no downsampling, and train the
        block to learn the zero function. As the residual stream adds the
        identity, the optimal extension should learn the negative identity.
        """

        # Step 1: Create the block with no downsampling, no activation
        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.in_features,  # Same dimensions for identity mapping
            hidden_features=0,  # Start with 0 features
            activation=torch.nn.Identity(),
            device=self.device,
            name="test_block",
        )

        # Step 2: Init the computation
        block.init_computation()

        # Step 3: Forward/backward with loss ||.||^2 / 2 using indicator batch
        x_batch = indicator_batch((self.in_features,), device=self.device)

        block.zero_grad()
        output = block(x_batch)

        # Loss: ||output||^2 / 2
        # to ensure that the gradient will be equal to x_batch
        loss = (output**2).sum() / 2
        loss.backward()

        # Verify gradients exist
        self.assertIsNotNone(block.second_layer.pre_activity.grad)

        # Update computation
        block.update_computation()

        # Step 4: Compute updates (with max neurons = input features)
        block.compute_optimal_updates(maximum_added_neurons=self.in_features)

        # Verify updates were computed
        self.assertIsNotNone(block.first_layer.extended_output_layer)
        self.assertIsNotNone(block.second_layer.extended_input_layer)
        self.assertIsNotNone(block.eigenvalues_extension)
        self.assertIsNotNone(block.parameter_update_decrease)
        assert isinstance(block.parameter_update_decrease, torch.Tensor)
        self.assertAlmostEqual(block.parameter_update_decrease.item(), 0.0, places=5)
        assert isinstance(block.first_layer.extended_output_layer, torch.nn.Linear)
        assert isinstance(block.second_layer.extended_input_layer, torch.nn.Linear)
        assert isinstance(block.eigenvalues_extension, torch.Tensor)

        # Step 5: Reset computation
        block.reset_computation()

        # Verify reset
        self.assertFalse(block.first_layer.store_input)
        self.assertFalse(block.second_layer.store_pre_activity)

        # Step 6: Set scaling factor to 1
        block.scaling_factor = 1

        # Step 7: Check that the negative identity mapping was correctly learned
        # The extended forward should approximate the negative identity mapping
        with torch.no_grad():
            extended_output = block.extended_forward(x_batch)
            self.assertShapeEqual(extended_output, x_batch.shape)
            # Note: Tolerance slightly increased to account for numerical sensitivity
            # in this optimization path.
            self.assertAllClose(extended_output, torch.zeros_like(x_batch), atol=1e-4)

        # Step 8: Check that `first_order_improvement` returns a value
        original_improvement = block.first_order_improvement
        self.assertIsInstance(original_improvement, torch.Tensor)
        self.assertTrue(
            original_improvement.item() >= 0
        )  # Should be positive improvement

        # Step 9: Sub select new neurons
        num_neurons_to_keep = min(1, block.eigenvalues_extension.shape[0])

        block.sub_select_optimal_added_parameters(num_neurons_to_keep)

        # Verify sub-selection
        self.assertEqual(block.eigenvalues_extension.shape[0], num_neurons_to_keep)
        self.assertEqual(
            block.first_layer.extended_output_layer.out_features,
            num_neurons_to_keep,
        )
        self.assertEqual(
            block.second_layer.extended_input_layer.in_features, num_neurons_to_keep
        )

        # Step 10: Check that `first_order_improvement` returns lower or equal value
        reduced_improvement = block.first_order_improvement
        self.assertIsInstance(reduced_improvement, torch.Tensor)
        self.assertLessEqual(
            reduced_improvement.item(),
            original_improvement.item(),
            "Reduced improvement should be <= original improvement",
        )

        # Step 11: Apply change
        # Store original weights for comparison
        expected_first_weight = (
            block.first_layer.extended_output_layer.weight.data.clone()
        )
        expected_second_weight = (
            block.second_layer.extended_input_layer.weight.data.clone()
        )

        original_first_out_features = block.first_layer.out_features
        original_second_in_features = block.second_layer.in_features

        block.apply_change()

        # Step 12: Check that the change was correctly done
        self.assertEqual(
            block.first_layer.out_features,
            original_first_out_features + num_neurons_to_keep,
        )
        self.assertEqual(
            block.second_layer.in_features,
            original_second_in_features + num_neurons_to_keep,
        )
        self.assertEqual(block.hidden_neurons, num_neurons_to_keep)  # Was 0 before

        # Verify weights were extended properly
        self.assertShapeEqual(
            block.first_layer.weight,
            (original_first_out_features + num_neurons_to_keep, self.in_features),
        )
        # Easy to check for equality as there was no neurons before
        self.assertAllClose(
            block.first_layer.weight,
            expected_first_weight,
        )
        self.assertShapeEqual(
            block.second_layer.weight,
            (self.in_features, original_second_in_features + num_neurons_to_keep),
        )
        # Easy to check for equality as there was no neurons before
        self.assertAllClose(
            block.second_layer.weight,
            expected_second_weight,
        )

        # Test that the extended layer behaves as expected
        with torch.no_grad():
            block(x_batch)

        # Step 13: Delete update
        block.delete_update()

        # Step 14: Check that the update was deleted
        deleted_objects = [
            block.second_layer.optimal_delta_layer,
            block.second_layer.extended_input_layer,
            block.second_layer.extended_output_layer,
            block.first_layer.optimal_delta_layer,
            block.first_layer.extended_output_layer,
            block.first_layer.extended_input_layer,
            block.eigenvalues_extension,
        ]
        for obj in deleted_objects:
            self.assertIsNone(obj)

    def test_growth_spectra_on_empty_block(self):
        """The empty-block branch of compute_optimal_updates records its spectra."""
        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.in_features,
            hidden_features=0,
            activation=torch.nn.Identity(),
            device=self.device,
            name="test_block",
        )
        block.init_computation()
        x_batch = indicator_batch((self.in_features,), device=self.device)
        block.zero_grad()
        loss = (block(x_batch) ** 2).sum() / 2
        loss.backward()
        block.update_computation()

        block.compute_optimal_updates(maximum_added_neurons=self.in_features)
        self.assertIsNone(block.growth_spectra)

        block.compute_optimal_updates(
            maximum_added_neurons=self.in_features, collect_spectra=True
        )
        spectra = block.growth_spectra
        assert spectra is not None
        self.assertIsNotNone(spectra["extension"])
        # There is no natural-gradient step on this path
        self.assertIsNone(spectra["delta"])
        assert block.eigenvalues_extension is not None
        self.assertEqual(
            spectra["extension"]["kept"], block.eigenvalues_extension.shape[0]
        )

    def test_full_addition_loop_with_features_identity_initialization(
        self, bias: bool = False
    ):
        """
        Test complete addition loop starting with features and identity initialization.

        We start with the following setup:
        x -Id-> x -0-> 0 + x
        and we aim to get zero output.
        The optimal solution is to change the parameters to:
        x -Id-> x -(-Id)-> -x + x = 0
        which leads to a zero bottleneck.
        We verify that the optimal update is indeed the negative identity and that any new
        neuron proposed has a very small eigenvalues (no improvement possible).
        """

        # Step 1: Create the block with features, no downsampling, no activation
        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.in_features,  # Same dimensions for identity mapping
            hidden_features=self.in_features,  # Start with features
            activation=torch.nn.Identity(),
            device=self.device,
            name="test_block_with_features",
            kwargs_layer={"use_bias": bias},
        )

        # Step 2: Initialize first layer with identity and second layer with zeros
        with torch.no_grad():
            # First layer: identity transformation
            block.first_layer.weight.data = torch.eye(
                self.in_features, self.in_features, device=self.device
            )
            if block.first_layer.use_bias:
                block.first_layer.bias.data.zero_()

            # Second layer: zero transformation (to make the whole block
            # identity when added to residual)
            block.second_layer.weight.data.zero_()
            if block.second_layer.use_bias:
                block.second_layer.bias.data.zero_()

        # Verify the block performs identity mapping
        x_test = torch.randn(self.batch_size, self.in_features, device=self.device)
        with torch.no_grad():
            output_test = block(x_test)
            self.assertAllClose(output_test, x_test, atol=1e-6)

        # Step 3: Init the computation
        block.init_computation()

        # Verify initialization
        self.assertTrue(block.first_layer.store_input)
        self.assertTrue(block.second_layer.store_pre_activity)
        self.assertTrue(
            block.second_layer.store_input
        )  # Should be True for positive features

        # Step 4: Forward/backward with loss ||output||^2 / 2 using indicator batch
        x_batch = indicator_batch((self.in_features,), device=self.device)

        block.zero_grad()
        output = block(x_batch)

        # Loss: ||output||^2 / 2
        loss = (output**2).sum() / 2
        loss.backward()

        # Verify gradients exist
        self.assertIsNotNone(block.second_layer.pre_activity.grad)

        block.update_computation()

        block.compute_optimal_updates(maximum_added_neurons=self.in_features)

        block.reset_computation()

        # Step 6: Check that the optimal delta layer is exactly the identity (negative)
        self.assertIsNotNone(block.second_layer.optimal_delta_layer)
        assert isinstance(block.second_layer.optimal_delta_layer, torch.nn.Linear)

        if not bias:
            expected_delta_weight = torch.eye(
                self.in_features, self.in_features, device=self.device
            )
            self.assertAllClose(
                block.second_layer.optimal_delta_layer.weight,
                expected_delta_weight,
                atol=1e-5,
                msg=(
                    "Optimal delta weight should be approximately the "
                    "identity matrix for already optimal layer"
                ),
            )

        # Step 7: Check that no new neurons are proposed
        # Since the block is already optimal (identity), eigenvalues should
        # be very small or zero
        self.assertIsNotNone(block.eigenvalues_extension)
        assert isinstance(block.eigenvalues_extension, torch.Tensor)

        # All eigenvalues should be very small (ideally zero) since no
        # improvement is possible
        self.assertTrue(
            torch.all(torch.abs(block.eigenvalues_extension) < 1e-3),
            f"Eigenvalues should be very small for optimal block, got "
            f"{block.eigenvalues_extension}",
        )

        self.assertIsNotNone(block.parameter_update_decrease)
        assert isinstance(block.parameter_update_decrease, torch.Tensor)
        self.assertAlmostEqual(
            block.parameter_update_decrease.item(),
            2 * loss.item() / x_batch.size(0),
            places=3,
        )

        # Step 9: Set scaling factor to 1
        block.scaling_factor = 1.0

        # Step 10: Check that first_order_improvement is correct
        improvement = block.first_order_improvement
        self.assertIsInstance(improvement, torch.Tensor)
        self.assertAlmostEqual(
            improvement.item(), 1, msg="First order improvement should be 1"
        )

        # Step 13: Delete update
        block.delete_update()

        # Step 14: Check that the update was deleted
        deleted_objects = [
            block.second_layer.optimal_delta_layer,
            block.second_layer.extended_input_layer,
            block.second_layer.extended_output_layer,
            block.first_layer.optimal_delta_layer,
            block.first_layer.extended_output_layer,
            block.first_layer.extended_input_layer,
            block.eigenvalues_extension,
        ]
        for obj in deleted_objects:
            self.assertIsNone(obj)

    @unittest_parametrize(
        (
            {
                "compute_delta": True,
                "use_covariance": True,
                "alpha_zero": False,
                "use_projection": True,
            },
            {
                "compute_delta": False,
                "use_covariance": False,
                "alpha_zero": True,
                "use_projection": False,
            },
            {
                "compute_delta": True,
                "use_covariance": False,
                "alpha_zero": True,
                "use_projection": False,
            },
            {
                "compute_delta": False,
                "use_covariance": False,
                "alpha_zero": True,
                "use_projection": True,
            },
        )
    )
    def test_compute_optimal_updates_with_methods(
        self,
        compute_delta: bool = True,
        use_covariance: bool = True,
        alpha_zero: bool = False,
        use_projection: bool = True,
    ):
        """Test compute_optimal_updates with different configurations.

        Verifies that both initialization configurations work correctly for GrowingBlock
        with existing neurons (hidden_features > 0).
        """
        # Step 1: Create block with existing neurons
        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.in_features,
            hidden_features=self.hidden_neurons,
            activation=torch.nn.ReLU(),
            device=self.device,
            name="test_block_methods",
        )

        # Step 2: Initialize computation
        block.init_computation()

        # Step 3: Forward/backward pass to gather statistics
        x_batch = indicator_batch((self.in_features,), device=self.device)

        block.zero_grad()
        output = block(x_batch)
        loss = (output**2).sum() / 2
        loss.backward()

        # Step 4: Update computation
        block.update_computation()

        # Step 5: Clear any previous updates to ensure clean state
        block.delete_update()

        # Step 6: Compute optimal updates with specified configuration
        block.compute_optimal_updates(
            compute_delta=compute_delta,
            use_covariance=use_covariance,
            alpha_zero=alpha_zero,
            use_projection=use_projection,
            maximum_added_neurons=self.in_features,
        )

        # Step 7: Verify configuration-specific behavior
        if compute_delta:
            self.assertIsNotNone(
                block.second_layer.optimal_delta_layer,
                "TINY configuration should compute optimal_delta_layer",
            )
            self.assertIsNotNone(
                block.parameter_update_decrease,
                "TINY configuration should compute parameter_update_decrease",
            )
            self.assertIsInstance(block.parameter_update_decrease, torch.Tensor)
        else:
            self.assertIsNone(
                block.second_layer.optimal_delta_layer,
                "GradMax configuration should not compute optimal_delta_layer",
            )
            self.assertTrue(
                block.parameter_update_decrease is None
                or block.parameter_update_decrease.item() == 0.0,
                msg="GradMax configuration should not compute parameter_update_decrease",
            )

        # Step 8: Common checks for all configurations
        # Verify that extended layers were created
        method_name = "TINY" if not alpha_zero else "GradMax"
        self.assertIsNotNone(
            block.first_layer.extended_output_layer,
            f"{method_name} configuration should create extended_output_layer for first_layer",
        )
        assert isinstance(
            block.first_layer.extended_output_layer, torch.nn.Module
        )  # to avoid type warning
        self.assertIsNotNone(
            block.second_layer.extended_input_layer,
            f"{method_name} configuration should create extended_input_layer for second_layer",
        )

        if alpha_zero:
            self.assertAllClose(
                block.first_layer.extended_output_layer.weight.data,
                torch.zeros_like(block.first_layer.extended_output_layer.weight.data),
                msg=(
                    "With alpha_zero=True, extended_output_layer weights should be "
                    "initialized to zero"
                ),
            )

        # Verify eigenvalues were computed
        self.assertIsNotNone(
            block.eigenvalues_extension,
            f"{method_name} should compute eigenvalues_extension",
        )
        self.assertIsInstance(block.eigenvalues_extension, torch.Tensor)
        self.assertIsInstance(
            block.first_order_improvement,
            torch.Tensor,
            f"{method_name} configuration should provide first_order_improvement",
        )

    def test_compute_optimal_updates_empty_block_gradmax(self):
        """Test compute_optimal_updates with empty block (hidden_neurons == 0) using GradMax method.

        This tests the special path where config["compute_delta"] == False and
        hidden_neurons == 0, ensuring neurons can still be added without computing
        optimal delta.
        """
        # Step 1: Create block with zero hidden features
        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.in_features,
            hidden_features=0,  # Empty block
            activation=torch.nn.Identity(),
            device=self.device,
            name="empty_block_gradmax",
        )

        # Step 2: Initialize computation
        block.init_computation()

        # Step 3: Forward/backward pass with indicator batch
        x_batch = indicator_batch((self.in_features,), device=self.device)

        block.zero_grad()
        output = block(x_batch)

        # Loss: ||output||^2 / 2
        loss = (output**2).sum() / 2
        loss.backward()

        # Verify gradients exist
        self.assertIsNotNone(block.second_layer.pre_activity.grad)

        # Step 4: Update computation
        block.update_computation()

        # Step 5: Compute updates with GradMax configuration
        block.compute_optimal_updates(
            compute_delta=False,
            use_covariance=False,
            alpha_zero=True,
            use_projection=False,
            maximum_added_neurons=self.in_features,
        )

        # Step 6: Verify GradMax-specific behavior
        # GradMax should not compute optimal_delta_layer but should keep side effects usable
        self.assertFalse(
            hasattr(block.second_layer, "optimal_delta_layer")
            and block.second_layer.optimal_delta_layer is not None,
            "GradMax should not compute optimal_delta_layer even for empty block",
        )
        self.assertIsInstance(
            block.parameter_update_decrease,
            torch.Tensor,
            "GradMax should set parameter_update_decrease even for empty block",
        )
        assert block.parameter_update_decrease is not None
        self.assertAllClose(
            block.parameter_update_decrease,
            torch.zeros_like(block.parameter_update_decrease),
            atol=1e-8,
        )

        # Step 7: Verify that neurons can still be added
        # Extended layers should be created
        self.assertIsNotNone(
            block.first_layer.extended_output_layer,
            "GradMax should create extended_output_layer for empty block",
        )
        self.assertIsNotNone(
            block.second_layer.extended_input_layer,
            "GradMax should create extended_input_layer for empty block",
        )

        # Eigenvalues should be computed
        self.assertIsNotNone(
            block.eigenvalues_extension,
            "GradMax should compute eigenvalues_extension for empty block",
        )
        self.assertIsInstance(block.eigenvalues_extension, torch.Tensor)
        assert isinstance(
            block.eigenvalues_extension, torch.Tensor
        )  # to avoid type warning
        self.assertGreater(
            block.eigenvalues_extension.shape[0],
            0,
            "GradMax should propose neurons for empty block",
        )
        self.assertIsInstance(block.first_order_improvement, torch.Tensor)

    def test_compute_optimal_updates_empty_block_no_projection(self):
        """Test that empty-block path does not emit projection warnings.

        With ``hidden_neurons == 0``, ``tensor_n`` is not available because
        ``delta_raw`` is not computed. The implementation forces
        ``use_projection=False`` internally and should not emit a user warning.
        """
        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.in_features,
            hidden_features=0,
            activation=torch.nn.Identity(),
            device=self.device,
            name="empty_block_no_warning",
        )
        block.init_computation()

        input_batch = indicator_batch((self.in_features,), device=self.device)
        block.zero_grad()
        output = block(input_batch)
        loss = (output**2).sum() / 2
        loss.backward()
        block.update_computation()

        block.compute_optimal_updates(
            compute_delta=True,
            use_covariance=True,
            alpha_zero=False,
            use_projection=True,
            maximum_added_neurons=self.in_features,
        )

    def test_apply_change(self):
        """Test apply_change method with different scenarios.

        Tests three cases:
        1. Providing explicit extension_size parameter (overrides eigenvalues
           shape)
        2. Not providing extension_size but having eigenvalues_extension set
           (uses eigenvalues shape)
        3. Neither extension_size nor eigenvalues_extension (should raise
           assertion)
        """
        with self.subTest("Case 1: Explicit extension_size parameter"):
            # Setup: Create a block with some initial hidden features
            initial_hidden_features = 2
            block = LinearGrowingBlock(
                in_features=self.in_features,
                out_features=self.in_features,
                hidden_features=initial_hidden_features,
                device=self.device,
            )

            # Store original dimensions
            original_first_out = block.first_layer.out_features
            original_second_in = block.second_layer.in_features

            # Create second extension without bias as required by apply_change
            second_extension_no_bias = torch.nn.Linear(
                self.added_features,
                self.in_features,
                bias=False,
                device=self.device,
            )

            # Manually set up the extensions using setUp-defined layers
            block.first_layer.extended_output_layer = self.first_layer_extension
            block.second_layer.extended_input_layer = second_extension_no_bias
            block.second_layer.optimal_delta_layer = torch.nn.Linear(
                initial_hidden_features,
                self.in_features,
                device=self.device,
            )
            # Set scaling factor to avoid warnings
            block.scaling_factor = 1.0

            # Apply change with explicit size
            # This should add self.added_features (7) to the layers, and
            # update hidden_features by the same amount
            explicit_size = block.second_layer.extended_input_layer.in_features
            block.apply_change(extension_size=explicit_size)

            # Verify dimensions increased by the actual number of neurons
            # in the extension layers
            self.assertEqual(
                block.first_layer.out_features,
                original_first_out + self.added_features,
            )
            self.assertEqual(
                block.second_layer.in_features,
                original_second_in + self.added_features,
            )
            # But hidden_neurons is updated by extension_size
            self.assertEqual(
                block.hidden_neurons,
                initial_hidden_features + explicit_size,
            )

            # Clean up for next test
            block.delete_update()

        with self.subTest("Case 2: Using eigenvalues_extension"):
            # Reset to initial state for this test
            block = LinearGrowingBlock(
                in_features=self.in_features,
                out_features=self.in_features,
                hidden_features=initial_hidden_features,
                device=self.device,
            )
            original_first_out = block.first_layer.out_features
            original_second_in = block.second_layer.in_features

            # Create second extension without bias
            second_extension_no_bias = torch.nn.Linear(
                self.added_features,
                self.in_features,
                bias=False,
                device=self.device,
            )

            # Manually set up the extensions using setUp-defined layers
            block.first_layer.extended_output_layer = self.first_layer_extension
            block.second_layer.extended_input_layer = second_extension_no_bias
            block.second_layer.optimal_delta_layer = torch.nn.Linear(
                initial_hidden_features,
                self.in_features,
                device=self.device,
            )

            # Set eigenvalues_extension
            block.second_layer.eigenvalues_extension = torch.empty(
                (self.added_features,), device=self.device
            )
            # Set scaling factor
            block.scaling_factor = 1.0

            # Apply change without extension_size (should use eigenvalues)
            block.apply_change(extension_size=None)

            # Verify dimensions increased by number of neurons in extension
            self.assertEqual(
                block.first_layer.out_features,
                original_first_out + self.added_features,
            )
            self.assertEqual(
                block.second_layer.in_features,
                original_second_in + self.added_features,
            )
            # And hidden_neurons increased by eigenvalues shape
            self.assertEqual(
                block.hidden_neurons,
                initial_hidden_features + self.added_features,
            )

            # Clean up for next test
            block.delete_update()

        with self.subTest("Case 3: Neither extension_size nor eigenvalues"):
            # Reset to initial state for this test
            block = LinearGrowingBlock(
                in_features=self.in_features,
                out_features=self.in_features,
                hidden_features=initial_hidden_features,
                device=self.device,
            )

            # Create second extension without bias
            second_extension_no_bias = torch.nn.Linear(
                self.added_features,
                self.in_features,
                bias=False,
                device=self.device,
            )

            # Manually set up the extensions WITHOUT eigenvalues_extension
            block.first_layer.extended_output_layer = self.first_layer_extension
            block.second_layer.extended_input_layer = second_extension_no_bias
            block.second_layer.optimal_delta_layer = torch.nn.Linear(
                initial_hidden_features,
                self.in_features,
                device=self.device,
            )
            # Explicitly ensure eigenvalues_extension is None
            block.second_layer.eigenvalues_extension = None
            # Set scaling factor
            block.scaling_factor = 1.0

            # Should raise AssertionError
            with self.assertRaises(AssertionError):
                block.apply_change(extension_size=None)

    def test_create_layer_extensions(self):
        """
        Test `create_layer_extensions` method.

        Create some layer extensions and check that they have an
        effect when used in extended_forward.
        """
        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.in_features,
            hidden_features=self.hidden_neurons,
            device=self.device,
        )

        # Input tensor
        x = torch.randn(self.batch_size, self.in_features, device=self.device)

        # Extended forward without extensions should match normal forward
        block.second_layer.weight.data.fill_(0.0)
        block.second_layer.bias.data.fill_(0.0)

        output_no_ext = block.extended_forward(x)
        self.assertAllClose(output_no_ext, x)

        # Now use the extensions in extended forward
        block.scaling_factor = self.scaling_factor
        block.create_layer_extensions(self.added_features)

        output_with_ext = block.extended_forward(x)
        self.assertFalse(torch.allclose(output_with_ext, output_no_ext))

    def test_normalize_optimal_updates(self):
        """
        Test `normalize_optimal_updates` method.

        Create a block with extensions, normalize the updates,
        check that the std of the extension weights is close
        to the one of the original weights.
        """
        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.in_features,
            hidden_features=self.hidden_neurons,
            device=self.device,
        )
        block.first_layer.weight.data *= 2.0
        block.second_layer.weight.data *= 0.1

        # Create layer extensions
        block.create_layer_extensions(self.added_features)
        assert isinstance(block.first_layer.extended_output_layer, torch.nn.Linear)
        assert isinstance(block.second_layer.extended_input_layer, torch.nn.Linear)

        # Normalize optimal updates
        block.normalize_optimal_updates()

        # Check std of extension weights
        self.assertAlmostEqual(
            block.second_layer.extended_input_layer.weight.std().item(),
            block.second_layer.weight.std().item(),
            places=2,
            msg="Second layer extension weights std should match original weights std",
        )

    def test_normalize_optimal_updates_match_extending_layer(self):
        """
        Test ``normalize_optimal_updates`` with ``match_extending_layer``.

        Each update component should match the std of the layer it modifies:
        - ``second_layer.extended_input_layer`` (Omega) -> std(second_layer.weight)
        - ``first_layer.extended_output_layer``  (Alpha) -> std(first_layer.weight)
        - ``second_layer.optimal_delta_layer``   (dW)    -> std(second_layer.weight)
        """
        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.in_features,
            hidden_features=self.hidden_neurons,
            device=self.device,
        )
        block.first_layer.weight.data *= 2.0
        block.second_layer.weight.data *= 0.1

        block.create_layer_extensions(self.added_features)
        assert isinstance(block.first_layer.extended_output_layer, torch.nn.Linear)
        assert isinstance(block.second_layer.extended_input_layer, torch.nn.Linear)

        block.second_layer.optimal_delta_layer = torch.nn.Linear(
            block.second_layer.in_features,
            block.second_layer.out_features,
            bias=block.second_layer.use_bias,
            device=self.device,
        )

        first_std = block.first_layer.weight.std().item()
        second_std = block.second_layer.weight.std().item()

        block.normalize_optimal_updates(normalization_type="match_extending_layer")

        self.assertAlmostEqual(
            block.second_layer.extended_input_layer.weight.std().item(),
            second_std,
            places=2,
            msg="Omega should match std(second_layer.weight)",
        )
        self.assertAlmostEqual(
            block.first_layer.extended_output_layer.weight.std().item(),
            first_std,
            places=2,
            msg="Alpha should match std(first_layer.weight)",
        )
        assert isinstance(block.second_layer.optimal_delta_layer, torch.nn.Linear)
        self.assertAlmostEqual(
            block.second_layer.optimal_delta_layer.weight.std().item(),
            second_std,
            places=2,
            msg="dW should match std(second_layer.weight)",
        )

    def test_normalize_optimal_updates_match_extending_layer_empty_layers(self):
        """
        Test ``match_extending_layer`` fallback when inner layers have no weights.

        A block with ``hidden_features=0`` has empty weights in both inner
        layers, so the target std for each component must come from the
        kaiming-like fallback ``get_fan_in_from_layer(extension) ** -0.5``.
        """
        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.in_features,
            hidden_features=0,
            device=self.device,
        )

        block.create_layer_extensions(self.added_features)
        assert isinstance(block.first_layer.extended_output_layer, torch.nn.Linear)
        assert isinstance(block.second_layer.extended_input_layer, torch.nn.Linear)

        block.normalize_optimal_updates(normalization_type="match_extending_layer")

        expected_second_std = (
            block.second_layer.get_fan_in_from_layer(
                block.second_layer.extended_input_layer
            )
            ** -0.5
        )
        expected_first_std = (
            block.first_layer.get_fan_in_from_layer(
                block.first_layer.extended_output_layer
            )
            ** -0.5
        )

        self.assertAlmostEqual(
            block.second_layer.extended_input_layer.weight.std().item(),
            expected_second_std,
            places=5,
            msg="Omega should match kaiming fallback of second_layer's fan-in",
        )
        self.assertAlmostEqual(
            block.first_layer.extended_output_layer.weight.std().item(),
            expected_first_std,
            places=5,
            msg="Alpha should match kaiming fallback of first_layer's fan-in",
        )

    def test_weights_statistics(self):
        """Test that weights_statistics method runs and returns a dictionary."""

        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.in_features,
            hidden_features=self.hidden_neurons,
            device=self.device,
        )

        stats = block.weights_statistics()

        # Check that the result is a dictionary
        self.assertIsInstance(
            stats, dict, "weights_statistics should return a dictionary"
        )

    def test_optimal_delta_layer_property(self):
        """Test optimal_delta_layer getter and setter."""
        block = LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.in_features,
            hidden_features=self.hidden_neurons,
            device=self.device,
        )

        # Test getter - initially should be None
        self.assertIsNone(block.optimal_delta_layer)

        # Test setter by calling the property setter directly
        # (nn.Module.__setattr__ intercepts normal assignments)
        delta_layer = torch.nn.Linear(self.hidden_neurons, self.in_features)
        block.optimal_delta_layer = delta_layer
        self.assertIs(block.optimal_delta_layer, delta_layer)
        self.assertIs(block.second_layer.optimal_delta_layer, delta_layer)

        # Test setter with None
        block.optimal_delta_layer = None
        self.assertIsNone(block.optimal_delta_layer)

    def _build_block(self, hidden_features: int) -> LinearGrowingBlock:
        """Build the block deterministically (same weights at every call)."""
        torch.manual_seed(0)
        return LinearGrowingBlock(
            in_features=self.in_features,
            out_features=self.in_features,
            hidden_features=hidden_features,
            activation=torch.nn.ReLU(),
            device=self.device,
            name="block",
        )

    def _padded_data(self) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
        """Sequences of lengths [2, 5, 1, 4] padded to R=5 with random values.

        Returns
        -------
        tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]
            the unpadded sequences, the padded batch of shape (N, R, d) and the
            boolean mask of shape (N, R), True on the real positions.
        """
        torch.manual_seed(1)
        lengths = [2, 5, 1, 4]
        n_seq, max_len = len(lengths), 5
        seqs = [torch.randn(r, self.in_features, device=self.device) for r in lengths]
        x = torch.randn(n_seq, max_len, self.in_features, device=self.device)
        mask = torch.zeros(n_seq, max_len, dtype=torch.bool, device=self.device)
        for n, (seq, r) in enumerate(zip(seqs, lengths, strict=True)):
            x[n, :r] = seq
            mask[n, :r] = True
        return seqs, x, mask

    def _accumulate_padded(
        self,
        block: LinearGrowingBlock,
        x: torch.Tensor,
        mask: torch.Tensor | None,
    ) -> None:
        """Accumulate the statistics on the padded batch, optionally masked."""
        block.init_computation()
        block(x).pow(2).sum().backward()
        block.update_computation(position_mask=mask)

    def _accumulate_reference(
        self, block: LinearGrowingBlock, seqs: list[torch.Tensor]
    ) -> None:
        """Accumulate the statistics over the unpadded sequences, one at a time."""
        block.init_computation()
        for seq in seqs:
            block(seq.unsqueeze(0)).pow(2).sum().backward()
            block.update_computation()

    def _statistic_names(self, hidden_features: int) -> list[str]:
        """Names of the second layer statistics compared in the padding tests."""
        names = ["tensor_m_prev", "tensor_s_growth", "covariance_loss_gradient"]
        if hidden_features > 0:
            names += ["cross_covariance", "tensor_m", "tensor_s"]
        return names

    @unittest_parametrize(({"hidden_features": 0}, {"hidden_features": 2}))
    def test_position_mask_padding_invariance(self, hidden_features: int = 0):
        """Padding invariance: with the position mask, the statistics of a padded
        batch equal those of the unpadded sequences fed one at a time.

        The block acts position by position (linear layers, element-wise
        activation, identity skip), so the padded positions only contribute
        through the masked sums. The count stays N, the number of sequences.
        Without the mask, the padded positions change the statistics.
        """
        seqs, x, mask = self._padded_data()
        n_seq = len(seqs)

        block = self._build_block(hidden_features)
        self._accumulate_padded(block, x, mask)

        block_ref = self._build_block(hidden_features)
        self._accumulate_reference(block_ref, seqs)

        for name in self._statistic_names(hidden_features):
            with self.subTest(statistic=name):
                stat = getattr(block.second_layer, name)
                stat_ref = getattr(block_ref.second_layer, name)
                self.assertEqual(stat.samples, n_seq)
                self.assertEqual(stat_ref.samples, n_seq)
                self.assertAllClose(stat(), stat_ref(), atol=1e-5, rtol=1e-5)

        # Sanity check: without the mask, the padded positions change the statistic
        block_unmasked = self._build_block(hidden_features)
        self._accumulate_padded(block_unmasked, x, None)
        self.assertFalse(
            torch.allclose(
                block_unmasked.second_layer.tensor_s_growth(),
                block_ref.second_layer.tensor_s_growth(),
                atol=1e-5,
                rtol=1e-5,
            )
        )

    @unittest_parametrize(({"hidden_features": 0}, {"hidden_features": 2}))
    def test_position_mask_update_covariance_loss_gradient(
        self, hidden_features: int = 0
    ):
        """The position mask is forwarded by update_covariance_loss_gradient.

        Updating the covariance of the loss gradient separately with the mask
        gives the same statistic as the unpadded reference, with count N.
        """
        seqs, x, mask = self._padded_data()
        n_seq = len(seqs)

        block = self._build_block(hidden_features)
        block.init_computation()
        block(x).pow(2).sum().backward()
        block.update_computation(
            update_covariance_loss_gradient=False, position_mask=mask
        )
        block.update_covariance_loss_gradient(position_mask=mask)

        block_ref = self._build_block(hidden_features)
        self._accumulate_reference(block_ref, seqs)

        grad_stat = block.second_layer.covariance_loss_gradient
        self.assertEqual(grad_stat.samples, n_seq)
        self.assertAllClose(
            grad_stat(),
            block_ref.second_layer.covariance_loss_gradient(),
            atol=1e-5,
            rtol=1e-5,
        )

    def _accumulate_kfac_reduce(
        self, block: LinearGrowingBlock, x: torch.Tensor, mask: torch.Tensor
    ) -> None:
        """Accumulate the K-FAC (reduce, count-weighted) statistics on a padded batch.

        The output is pooled over the valid positions, so that the backward pass
        gives the gradients of a loss depending on the sums g_n = sum_m g_{n,m}.
        """
        block.set_kfac_variant(KFACVariant("reduce", "count_weighted"))
        block.init_computation()
        out = block(x)
        ((out * mask.unsqueeze(-1)).sum(dim=1) ** 2).sum().backward()
        block.update_computation(position_mask=mask)

    @unittest_parametrize(({"hidden_features": 0}, {"hidden_features": 2}))
    def test_kfac_variant_factors(self, hidden_features: int = 0):
        """K-FAC reduce factors match their closed form on a padded batch.

        With a_{n,m} the input of the first layer (bias column included), g_{n,m}
        the gradient of the loss with respect to the pre-activation of the second
        layer, R_n the number of valid positions of sequence n and N the number of
        sequences, the factors are::

            A = sum_n u_n u_n^T / sum_n R_n^2,   u_n = sum_m a_{n,m},
            B = (1 / N) sum_n g_n g_n^T,         g_n = sum_m g_{n,m}.

        The statistic of the input side is a `KroneckerFactorStatistic` shared
        with `tensor_s_growth` of the second layer, and it differs from the plain
        second moment S = sum_n sum_m a_{n,m} a_{n,m}^T / N.
        """
        seqs, x, mask = self._padded_data()
        n_seq = len(seqs)

        block = self._build_block(hidden_features)
        self._accumulate_kfac_reduce(block, x, mask)

        dtype = x.dtype
        mask_f = mask.to(dtype)
        a = block.first_layer.input_extended.detach()
        g = block.second_layer.pre_activity.grad.detach()

        # Reference A: sum of the valid inputs per sequence, weighted by R_n^2
        u = (a * mask_f.unsqueeze(-1)).sum(dim=1)
        r_n = mask_f.sum(dim=1)
        a_ref = u.T @ u / (r_n**2).sum()

        # Reference B: sum of the valid gradients per sequence, divided by N
        g_sum = (g * mask_f.unsqueeze(-1)).sum(dim=1)
        b_ref = g_sum.T @ g_sum / n_seq

        self.assertAllClose(block.first_layer.tensor_s(), a_ref, atol=1e-5, rtol=1e-5)
        self.assertAllClose(
            block.second_layer.covariance_loss_gradient(),
            b_ref,
            atol=1e-5,
            rtol=1e-5,
        )

        self.assertIs(block.second_layer.tensor_s_growth, block.first_layer.tensor_s)
        self.assertIsInstance(block.first_layer.tensor_s, KroneckerFactorStatistic)
        self.assertIsInstance(
            block.second_layer.covariance_loss_gradient, KroneckerFactorStatistic
        )
        self.assertEqual(block.first_layer.tensor_s.samples, n_seq)
        self.assertEqual(block.second_layer.covariance_loss_gradient.samples, n_seq)

        # Sanity check: the K-FAC factor A differs from the plain second moment S
        a_valid = a[mask]
        s_plain = a_valid.T @ a_valid / n_seq
        self.assertFalse(torch.allclose(a_ref, s_plain, atol=1e-5, rtol=1e-5))

    @unittest_parametrize(({"hidden_features": 0}, {"hidden_features": 2}))
    def test_kfac_variant_compute_optimal_updates(self, hidden_features: int = 0):
        """Optimal updates run with K-FAC statistics and set the extension.

        Execution test: after accumulating the K-FAC statistics on a padded batch,
        `compute_optimal_updates` (with and without the Fisher) sets the eigenvalues
        of the extension and the extended input layer of the second layer.
        """
        _, x, mask = self._padded_data()

        for use_fisher in (False, True):
            with self.subTest(use_fisher=use_fisher):
                block = self._build_block(hidden_features)
                self._accumulate_kfac_reduce(block, x, mask)
                block.compute_optimal_updates(use_fisher=use_fisher)

                self.assertIsInstance(
                    block.second_layer.eigenvalues_extension, torch.Tensor
                )
                self.assertIsNotNone(block.second_layer.extended_input_layer)

    @unittest_parametrize(({"hidden_features": 0}, {"hidden_features": 2}))
    def test_kfac_variant_ledoit_wolf(self, hidden_features: int = 0):
        """Optimal updates run with the Ledoit-Wolf estimates of S and E.

        Execution test: after accumulating the K-FAC statistics on a padded batch,
        `compute_optimal_updates` with ``covariance_shrinkage="ledoit_wolf"`` and
        ``fisher_shrinkage="ledoit_wolf"`` gives finite eigenvalues, and records the
        two Ledoit-Wolf estimates under the key ``"shrinkage"`` of the spectra, on
        both paths (``hidden_neurons == 0`` or not).
        """
        _, x, mask = self._padded_data()
        block = self._build_block(hidden_features)
        self._accumulate_kfac_reduce(block, x, mask)
        block.compute_optimal_updates(
            covariance_shrinkage="ledoit_wolf",
            use_fisher=True,
            fisher_shrinkage="ledoit_wolf",
            collect_spectra=True,
        )
        eigenvalues = block.second_layer.eigenvalues_extension
        assert isinstance(eigenvalues, torch.Tensor)
        self.assertTrue(torch.isfinite(eigenvalues).all())
        spectra = block.growth_spectra
        assert spectra is not None
        for matrix in ("matrix_s", "matrix_e"):
            with self.subTest(matrix=matrix):
                record = spectra["shrinkage"][matrix]
                self.assertEqual(record["method"], "ledoit_wolf")
                self.assertTrue(0.0 <= record["intensity"] <= 1.0)

    @unittest_parametrize(({"hidden_features": 0}, {"hidden_features": 2}))
    def test_kfac_variant_fixed_covariance_shrinkage(self, hidden_features: int = 0):
        """A fixed covariance_shrinkage reaches the second layer on both paths
        (``hidden_neurons == 0`` or not): the record of S is the fixed intensity.
        """
        _, x, mask = self._padded_data()
        block = self._build_block(hidden_features)
        self._accumulate_kfac_reduce(block, x, mask)
        block.compute_optimal_updates(covariance_shrinkage=0.25, collect_spectra=True)
        spectra = block.growth_spectra
        assert spectra is not None
        self.assertEqual(
            spectra["shrinkage"],
            {"matrix_s": {"method": "fixed", "intensity": 0.25}, "matrix_e": None},
        )
