"""
Tests for growra container: GrowRAModel, get_growra_model, and utilities.

Tests cover:
- _matches_target helper
- get_growra_model / GrowRAModel: model conversion, target filtering, freezing
- get_growra_parameters, get_growra_modules, merge_all_growra
- get_growra_state_dict, load_growra_state_dict
- End-to-end and regression tests
"""

import copy
from unittest import TestCase

import torch
import torch.nn as nn

from gromo.growra.container import (
    GrowRAModel,
    _matches_target,
    get_growra_model,
    get_growra_modules,
    get_growra_parameters,
    get_growra_state_dict,
    load_growra_state_dict,
    merge_all_growra,
)
from gromo.growra.module import GrowRAConv2d, GrowRALinear
from gromo.utils.kfac import KFACVariant
from gromo.utils.utils import global_device
from tests.torch_unittest import TorchTestCase


def _linear(*args, **kwargs):
    return nn.Linear(*args, device=global_device(), **kwargs)


def _conv2d(*args, **kwargs):
    return nn.Conv2d(*args, device=global_device(), **kwargs)


def _randn(*args, **kwargs):
    return torch.randn(*args, device=global_device(), **kwargs)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_simple_model():
    return nn.Sequential(_linear(10, 20), nn.ReLU(), _linear(20, 5))


def _grow(lora_model, data, added_rank=2):
    """Run one growth step using the low-level gromo pipeline (gradmax method)."""
    growra_mods = lora_model.growra_modules()
    for m in growra_mods:
        m.init_computation()
    lora_model.eval()
    for x, y in data:
        lora_model.zero_grad()
        nn.functional.mse_loss(lora_model(x), y).backward()
        for m in growra_mods:
            m.update_computation()
    for m in growra_mods:
        m.compute_optimal_updates(
            compute_delta=False,
            use_covariance=True,
            use_projection=False,
            alpha_zero=False,
            omega_zero=False,
            ignore_singular_values=True,
            use_fisher=True,
        )
    for m in growra_mods:
        if added_rank is not None:
            m.sub_select_optimal_added_parameters(keep_neurons=added_rank)
        # Merge what was sub-selected: fewer than added_rank when fewer candidates exist.
        m.apply_change(scaling_factor=1.0)
    for m in growra_mods:
        m.reset_computation()


# ===================== _matches_target Tests =====================


class TestMatchesTarget(TestCase):
    def test_matches_by_type(self):
        self.assertTrue(_matches_target("fc", _linear(10, 5), None, (nn.Linear,)))

    def test_rejects_wrong_type(self):
        self.assertFalse(_matches_target("fc", _linear(10, 5), None, (nn.Conv2d,)))

    def test_matches_by_name(self):
        self.assertTrue(
            _matches_target("layer1.fc", _linear(10, 5), ["fc"], (nn.Linear,))
        )

    def test_rejects_by_name(self):
        self.assertFalse(
            _matches_target("layer1.conv", _linear(10, 5), ["fc"], (nn.Linear,))
        )

    def test_none_target_modules_matches_all(self):
        self.assertTrue(_matches_target("anything", _linear(10, 5), None, (nn.Linear,)))


# ===================== get_growra_model / GrowRAModel Tests =====================


class TestAsGrowraModel(TestCase):
    """Tests for the get_growra_model factory and GrowRAModel class."""

    def test_returns_lora_growing_model(self):
        model = _make_simple_model()
        lora_model = get_growra_model(model)
        self.assertIsInstance(lora_model, GrowRAModel)

    def test_replaces_all_linear(self):
        model = _make_simple_model()
        lora_model = get_growra_model(model)
        lora_count = sum(1 for m in lora_model.modules() if isinstance(m, GrowRALinear))
        self.assertEqual(lora_count, 2)

    def test_rank_zero_at_init(self):
        model = _make_simple_model()
        lora_model = get_growra_model(model)
        for m in lora_model.modules():
            if isinstance(m, GrowRALinear):
                self.assertEqual(m.rank, 0)

    def test_scaling_propagated(self):
        model = _make_simple_model()
        lora_model = get_growra_model(model, scaling=3.0)
        for m in lora_model.modules():
            if isinstance(m, GrowRALinear):
                self.assertAlmostEqual(m.scaling_fn(1), 3.0)

    def test_target_modules_filtering(self):
        model = nn.Sequential(_linear(10, 20), nn.ReLU(), _linear(20, 5))
        lora_model = get_growra_model(model, target_modules=["0"])
        self.assertIsInstance(lora_model.model[0], GrowRALinear)
        self.assertIsInstance(lora_model.model[2], nn.Linear)

    def test_freeze_original(self):
        model = _make_simple_model()
        lora_model = get_growra_model(model)
        for m in lora_model.modules():
            if isinstance(m, GrowRALinear):
                self.assertFalse(m.linear.weight.requires_grad)

    def test_lora_params_trainable(self):
        model = _make_simple_model()
        lora_model = get_growra_model(model)
        for m in lora_model.modules():
            if isinstance(m, GrowRALinear):
                for p in m.growra_parameters():
                    self.assertTrue(p.requires_grad)

    def test_forward_after_apply(self):
        model = _make_simple_model()
        x = _randn(3, 10)
        lora_model = get_growra_model(model)
        out = lora_model(x)
        self.assertEqual(out.shape, (3, 5))

    def test_forward_equals_original_at_rank_zero(self):
        model = _make_simple_model()
        x = _randn(3, 10)
        with torch.no_grad():
            expected = model(x).clone()
        lora_model = get_growra_model(model)
        with torch.no_grad():
            out = lora_model(x)
        self.assertTrue(torch.allclose(out, expected))

    def test_inferred_in_out_features(self):
        model = _make_simple_model()
        lora_model = get_growra_model(model)
        self.assertEqual(lora_model.in_features, 10)
        self.assertEqual(lora_model.out_features, 5)

    def test_explicit_in_out_features(self):
        model = _make_simple_model()
        lora_model = get_growra_model(model, in_features=10, out_features=5)
        self.assertEqual(lora_model.in_features, 10)
        self.assertEqual(lora_model.out_features, 5)

    def test_growable_layers_populated(self):
        model = _make_simple_model()
        lora_model = get_growra_model(model)
        self.assertEqual(len(lora_model._growable_layers), 2)
        self.assertEqual(len(lora_model._growing_layers), 2)


class TestAsGrowraModelNested(TestCase):
    """Test get_growra_model on nested model structures."""

    def test_nested_modules(self):
        model = nn.Sequential(
            nn.Sequential(_linear(10, 20), nn.ReLU()),
            nn.Sequential(_linear(20, 15), nn.ReLU()),
            _linear(15, 5),
        )
        lora_model = get_growra_model(model)
        lora_count = sum(1 for m in lora_model.modules() if isinstance(m, GrowRALinear))
        self.assertEqual(lora_count, 3)

    def test_named_modules_model(self):
        class SimpleNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = _linear(10, 20)
                self.decoder = _linear(20, 10)
                self.relu = nn.ReLU()

            def forward(self, x):
                return self.decoder(self.relu(self.encoder(x)))

        model = SimpleNet()
        lora_model = get_growra_model(model, target_modules=["encoder"])
        self.assertIsInstance(lora_model.model.encoder, GrowRALinear)
        self.assertIsInstance(lora_model.model.decoder, nn.Linear)

    def test_empty_model(self):
        model = nn.Sequential(nn.ReLU(), nn.Sigmoid())
        with self.assertRaises(ValueError):
            get_growra_model(model)


# ===================== Utility Function Tests =====================


class TestGetGrowraParameters(TestCase):
    def test_collects_all_lora_params(self):
        model = _make_simple_model()
        lora_model = get_growra_model(model)
        params = get_growra_parameters(lora_model)
        # 2 Linear layers -> 2 x (A + B) = 4 parameter tensors
        self.assertEqual(len(params), 4)

    def test_params_are_trainable(self):
        model = _make_simple_model()
        lora_model = get_growra_model(model)
        for p in get_growra_parameters(lora_model):
            self.assertTrue(p.requires_grad)

    def test_no_lora_returns_empty(self):
        model = _make_simple_model()
        self.assertEqual(len(get_growra_parameters(model)), 0)

    def test_lora_model_convenience_method(self):
        model = _make_simple_model()
        lora_model = get_growra_model(model)
        self.assertEqual(
            len(lora_model.growra_parameters()),
            len(get_growra_parameters(lora_model)),
        )


class TestGetGrowraModules(TestCase):
    def test_finds_modules(self):
        model = _make_simple_model()
        lora_model = get_growra_model(model)
        modules = get_growra_modules(lora_model)
        self.assertEqual(len(modules), 2)
        for m in modules:
            self.assertIsInstance(m, GrowRALinear)

    def test_empty_model(self):
        model = nn.Sequential(nn.ReLU())
        self.assertEqual(len(get_growra_modules(model)), 0)

    def test_lora_model_convenience_method(self):
        model = _make_simple_model()
        lora_model = get_growra_model(model)
        self.assertEqual(
            len(lora_model.growra_modules()), len(get_growra_modules(lora_model))
        )


class TestMergeAllGrowra(TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_merge_removes_wrappers(self):
        model = _make_simple_model()
        lora_model = get_growra_model(model)
        lora_model.merge()
        self.assertEqual(len(get_growra_modules(lora_model)), 0)

    def test_merge_rank_zero_equals_original(self):
        """Merging rank-0 LoRA recovers the original weights exactly."""
        model = _make_simple_model()
        x = _randn(3, 10)
        with torch.no_grad():
            out_orig = model(x).clone()
        lora_model = get_growra_model(model)
        with torch.no_grad():
            out_before = lora_model(x).clone()
        lora_model.merge()
        with torch.no_grad():
            out_after = lora_model(x)
        self.assertTrue(torch.allclose(out_orig, out_before))
        self.assertTrue(torch.allclose(out_before, out_after, atol=1e-6))

    def test_standalone_merge_all_growra(self):
        """merge_all_growra on lora_model.model works too."""
        model = _make_simple_model()
        lora_model = get_growra_model(model)
        merge_all_growra(lora_model.model)
        self.assertEqual(len(get_growra_modules(lora_model.model)), 0)


class TestGrowraStateDict(TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_get_state_dict_keys(self):
        model = _make_simple_model()
        lora_model = get_growra_model(model)
        state = lora_model.growra_state_dict()
        a_keys = [k for k in state if k.endswith("first_layer.weight")]
        b_keys = [k for k in state if k.endswith("second_layer.weight")]
        self.assertEqual(len(a_keys), 2)
        self.assertEqual(len(b_keys), 2)

    def test_save_load_roundtrip_after_growth(self):
        """After growing, save and reload LoRA state into a fresh model."""
        model = _make_simple_model()
        lora_model = get_growra_model(model)

        # Grow first so weights are non-trivial
        data = [(_randn(4, 10), _randn(4, 5)) for _ in range(2)]
        _grow(lora_model, data, added_rank=2)

        state = lora_model.growra_state_dict()

        model2 = _make_simple_model()
        lora_model2 = get_growra_model(model2)
        lora_model2.load_growra_state_dict(state)

        for m1, m2 in zip(
            lora_model.growra_modules(), lora_model2.growra_modules(), strict=True
        ):
            self.assertTrue(torch.allclose(m1.first_layer.weight, m2.first_layer.weight))
            self.assertTrue(
                torch.allclose(m1.second_layer.weight, m2.second_layer.weight)
            )

    def test_state_dict_values_are_detached(self):
        model = _make_simple_model()
        lora_model = get_growra_model(model)
        state = lora_model.growra_state_dict()
        for key, val in state.items():
            if isinstance(val, torch.Tensor) and val.dim() > 0:
                self.assertFalse(val.requires_grad)


# ===================== Integration / End-to-end Tests =====================


class TestEndToEnd(TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_training_loop(self):
        model = _make_simple_model()
        lora_model = get_growra_model(model)
        x, y = _randn(16, 10), _randn(16, 5)
        # Grow first so there are trainable parameters with a grad_fn
        _grow(lora_model, [(x, y)] * 2, added_rank=2)
        optimizer = torch.optim.Adam(lora_model.growra_parameters(), lr=0.01)
        for _ in range(3):
            optimizer.zero_grad()
            nn.functional.mse_loss(lora_model(x), y).backward()
            optimizer.step()

    def test_grow_during_training(self):
        model = _make_simple_model()
        lora_model = get_growra_model(model)
        x, y = _randn(8, 10), _randn(8, 5)

        # First growth step
        _grow(lora_model, [(x, y)] * 2, added_rank=2)

        optimizer = torch.optim.SGD(lora_model.growra_parameters(), lr=1e-3)
        for _ in range(3):
            optimizer.zero_grad()
            nn.functional.mse_loss(lora_model(x), y).backward()
            optimizer.step()

        # Second growth step
        _grow(lora_model, [(x, y)] * 2, added_rank=2)

        optimizer = torch.optim.SGD(lora_model.growra_parameters(), lr=1e-3)
        for _ in range(3):
            optimizer.zero_grad()
            nn.functional.mse_loss(lora_model(x), y).backward()
            optimizer.step()

        for m in lora_model.growra_modules():
            self.assertEqual(m.rank, 4)

    def test_grow_merge_consistency(self):
        """After growing, merged output should still match forward pass."""
        model = _make_simple_model()
        lora_model = get_growra_model(model)

        data = [(_randn(4, 10), _randn(4, 5)) for _ in range(2)]
        _grow(lora_model, data, added_rank=3)
        # Set non-trivial B weights
        for m in lora_model.growra_modules():
            nn.init.normal_(m.second_layer.weight)

        x = _randn(4, 10)
        with torch.no_grad():
            out_before = lora_model(x).clone()
        lora_model.merge()
        with torch.no_grad():
            out_after = lora_model(x)
        self.assertTrue(
            torch.allclose(out_before, out_after, atol=1e-5),
            f"Max diff: {(out_before - out_after).abs().max().item()}",
        )

    def test_full_growth_pipeline(self):
        model = nn.Sequential(_linear(8, 16), nn.ReLU(), _linear(16, 4))
        x = _randn(5, 8)
        lora_model = get_growra_model(model)

        data = [(_randn(8, 8), _randn(8, 4)) for _ in range(2)]
        _grow(lora_model, data, added_rank=2)

        optimizer = torch.optim.SGD(lora_model.growra_parameters(), lr=0.01)
        loss = nn.MSELoss()(lora_model(_randn(8, 8)), _randn(8, 4))
        loss.backward()
        optimizer.step()

        lora_model.merge()
        self.assertEqual(len(get_growra_modules(lora_model)), 0)
        self.assertEqual(lora_model(x).shape, (5, 4))


class TestOriginalWeightsUnchanged(TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_original_weights_unchanged_after_training(self):
        model = _make_simple_model()
        lora_model = get_growra_model(model)
        x, y = _randn(16, 10), _randn(16, 5)
        # Grow first so that training actually uses LoRA parameters
        _grow(lora_model, [(x, y)] * 2, added_rank=2)
        optimizer = torch.optim.Adam(lora_model.growra_parameters(), lr=0.1)
        for _ in range(5):
            optimizer.zero_grad()
            nn.functional.mse_loss(lora_model(x), y).backward()
            optimizer.step()
        for m in lora_model.modules():
            if isinstance(m, GrowRALinear):
                self.assertFalse(m.linear.weight.requires_grad)

    def test_original_weights_unchanged_after_grow(self):
        model = _make_simple_model()
        lora_model = get_growra_model(model)
        orig_weights = {
            n: m.linear.weight.data.clone()
            for n, m in lora_model.named_modules()
            if isinstance(m, GrowRALinear)
        }
        data = [(_randn(2, 10), _randn(2, 5)) for _ in range(2)]
        _grow(lora_model, data, added_rank=5)
        for n, m in lora_model.named_modules():
            if isinstance(m, GrowRALinear):
                self.assertTrue(torch.allclose(m.linear.weight.data, orig_weights[n]))


# ===================== Conv2d Tests =====================


class TestAsGrowraModelConv2d(TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_apply_on_conv_model(self):
        model = nn.Sequential(
            _conv2d(3, 16, 3, padding=1), nn.ReLU(), _conv2d(16, 32, 3, padding=1)
        )
        lora_model = get_growra_model(model)
        lora_mods = lora_model.growra_modules()
        self.assertEqual(len(lora_mods), 2)
        for m in lora_mods:
            self.assertIsInstance(m, GrowRAConv2d)

    def test_forward_after_apply_on_conv_model(self):
        model = nn.Sequential(
            _conv2d(3, 16, 3, padding=1), nn.ReLU(), _conv2d(16, 32, 3, padding=1)
        )
        lora_model = get_growra_model(model)
        out = lora_model(_randn(2, 3, 8, 8))
        self.assertEqual(out.shape, (2, 32, 8, 8))

    def test_mixed_model_linear_and_conv(self):
        class MixedModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = _conv2d(3, 16, 3, padding=1)
                self.relu = nn.ReLU()
                self.pool = nn.AdaptiveAvgPool2d(1)
                self.fc = _linear(16, 5)

            def forward(self, x):
                x = self.relu(self.conv(x))
                return self.fc(self.pool(x).flatten(1))

        model = MixedModel()
        lora_model = get_growra_model(model)
        lora_mods = lora_model.growra_modules()
        self.assertEqual(len(lora_mods), 2)
        types = {type(m) for m in lora_mods}
        self.assertIn(GrowRALinear, types)
        self.assertIn(GrowRAConv2d, types)
        self.assertEqual(lora_model(_randn(2, 3, 8, 8)).shape, (2, 5))

    def test_target_modules_filter(self):
        class NamedConvModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = _conv2d(3, 16, 3, padding=1)
                self.conv2 = _conv2d(16, 32, 3, padding=1)

            def forward(self, x):
                return self.conv2(nn.functional.relu(self.conv1(x)))

        model = NamedConvModel()
        lora_model = get_growra_model(model, target_modules=["conv1"])
        self.assertEqual(len(lora_model.growra_modules()), 1)


# ===================== Dropout / Extra Coverage Tests =====================


class TestGrowraDropoutContainer(TestCase):
    """Tests covering lora_dropout propagation through the container."""

    def setUp(self):
        torch.manual_seed(0)

    def test_dropout_propagated_to_modules(self):
        model = nn.Sequential(_linear(10, 20), nn.ReLU(), _linear(20, 5))
        lora_model = get_growra_model(model, dropout=0.4)
        for m in lora_model.growra_modules():
            self.assertAlmostEqual(m.dropout.p, 0.4)

    def test_extra_repr_shows_dropout(self):
        model = nn.Sequential(_linear(10, 5))
        lora_model = get_growra_model(model, dropout=0.3)
        self.assertIn("dropout=0.3", lora_model.extra_repr())

    def test_extra_repr_no_dropout_by_default(self):
        model = nn.Sequential(_linear(10, 5))
        lora_model = get_growra_model(model)
        self.assertNotIn("dropout", lora_model.extra_repr())

    def test_explicit_in_features_only(self):
        """Pass in_features but let out_features be inferred."""
        model = nn.Sequential(_linear(10, 5))
        lora_model = get_growra_model(model, in_features=10)
        self.assertEqual(lora_model.in_features, 10)
        self.assertEqual(lora_model.out_features, 5)

    def test_explicit_out_features_only(self):
        """Pass out_features but let in_features be inferred."""
        model = nn.Sequential(_linear(10, 5))
        lora_model = get_growra_model(model, out_features=5)
        self.assertEqual(lora_model.in_features, 10)
        self.assertEqual(lora_model.out_features, 5)


class TestLoadGrowraStateDictCoverage(TestCase):
    """Edge-case coverage for load_lora_state_dict."""

    def setUp(self):
        torch.manual_seed(0)

    def test_load_same_rank_no_expansion(self):
        """Loading a state with same rank should copy weights without expanding."""
        model = nn.Sequential(_linear(10, 20), nn.ReLU(), _linear(20, 5))
        lora_model = get_growra_model(model)
        # Grow to rank 2
        data = [(_randn(4, 10), _randn(4, 5)) for _ in range(2)]
        _grow(lora_model, data, added_rank=2)
        state = lora_model.growra_state_dict()

        # Reload into fresh model already at rank 2 — no expansion should happen
        model2 = nn.Sequential(_linear(10, 20), nn.ReLU(), _linear(20, 5))
        lora_model2 = get_growra_model(model2)
        _grow(lora_model2, data, added_rank=2)
        lora_model2.load_growra_state_dict(state)

        for m1, m2 in zip(
            lora_model.growra_modules(), lora_model2.growra_modules(), strict=True
        ):
            self.assertTrue(torch.allclose(m1.first_layer.weight, m2.first_layer.weight))

    def test_load_empty_state(self):
        """An empty state raises by default and loads nothing with strict=False."""
        model = nn.Sequential(_linear(10, 20), nn.ReLU(), _linear(20, 5))
        lora_model = get_growra_model(model)
        with self.assertRaisesRegex(KeyError, "2 adapter"):
            lora_model.load_growra_state_dict({})
        lora_model.load_growra_state_dict({}, strict=False)
        for m in lora_model.growra_modules():
            self.assertEqual(m.rank, 0)

    def test_load_malformed_state_raises_key_error(self):
        """State dict with first_layer.weight but missing second_layer.weight raises KeyError."""
        model = nn.Sequential(_linear(10, 20), nn.ReLU())
        lora_model = get_growra_model(model)
        bad_state = {"0.first_layer.weight": torch.zeros(2, 10)}
        with self.assertRaises(KeyError):
            lora_model.load_growra_state_dict(bad_state)

    def test_load_rank_reduction_raises_value_error(self):
        """Loading a state with smaller rank than current raises ValueError."""
        model = nn.Sequential(_linear(10, 20), nn.ReLU())
        lora_model = get_growra_model(model)
        data = [(_randn(4, 10), _randn(4, 20))]
        _grow(lora_model, data, added_rank=4)
        # Build a state dict at rank 2 (less than current rank 4)
        rank2_state = lora_model.growra_state_dict()
        for key in list(rank2_state):
            if "first_layer.weight" in key:
                rank2_state[key] = rank2_state[key][:2]
            elif "second_layer.weight" in key:
                rank2_state[key] = rank2_state[key][:, :2]
            elif key.endswith("rank"):
                rank2_state[key] = torch.tensor(2)
        with self.assertRaises(ValueError):
            lora_model.load_growra_state_dict(rank2_state)

    def test_load_state_dict_resyncs_scaling_fn(self):
        """load_growra_state_dict must keep _scaling.scaling_fn in sync with module.scaling_fn."""
        model = _make_simple_model()
        lora_model = get_growra_model(model, scaling=2.0)
        data = [(_randn(4, 10), _randn(4, 5))]
        _grow(lora_model, data, added_rank=2)
        state = lora_model.growra_state_dict()

        # Load into a model that was initialised with a different scaling
        model2 = _make_simple_model()
        lora_model2 = get_growra_model(model2, scaling=1.0)
        _grow(lora_model2, data, added_rank=2)
        lora_model2.load_growra_state_dict(state)

        for m in lora_model2.growra_modules():
            # _scaling.scaling_fn must agree with module.scaling_fn
            self.assertAlmostEqual(m._scaling.scaling_fn(m.rank), m.scaling_fn(m.rank))
            self.assertAlmostEqual(m._scaling.scaling_fn(m.rank), 2.0)

    def test_merge_all_growra_top_level_module(self):
        """merge_all_growra works when a LoRA wrapper is at the top level (no dot in name)."""
        linear = _linear(4, 8)

        class TopLevel(nn.Module):
            def __init__(self):
                super().__init__()
                self.lora = GrowRALinear(linear, rank=0)

            def forward(self, x):
                return self.lora(x)

        model = TopLevel()
        from gromo.growra.container import merge_all_growra

        merge_all_growra(model)
        self.assertIsInstance(model.lora, nn.Linear)

    def test_merge_all_growra_nested_module(self):
        """merge_all_growra works when a LoRA wrapper is nested (dotted path, lines 432-433)."""

        class NestedModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.block = nn.Sequential(_linear(4, 8))

            def forward(self, x):
                return self.block(x)

        model = NestedModel()
        lora_model = get_growra_model(model)
        x = _randn(2, 4)
        _ = lora_model(x)
        lora_model.merge()
        self.assertEqual(lora_model(x).shape, (2, 8))


class TestDoRAContainer(TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_use_dora_propagates_to_modules(self):
        model = _make_simple_model()
        lora_model = get_growra_model(model, use_dora=True)
        self.assertTrue(lora_model.use_dora)
        for module in lora_model.growra_modules():
            self.assertTrue(module.use_dora)
            self.assertIsNotNone(module.magnitude)

    def test_extra_repr_mentions_dora(self):
        model = _make_simple_model()
        lora_model = get_growra_model(model, use_dora=True)
        self.assertIn("use_dora=True", lora_model.extra_repr())

    def test_dora_state_dict_roundtrip(self):
        model = _make_simple_model()
        lora_model = get_growra_model(model, use_dora=True)
        for module in lora_model.growra_modules():
            with torch.no_grad():
                assert module.magnitude is not None
                module.magnitude.add_(0.5)

        state = lora_model.growra_state_dict()

        model2 = _make_simple_model()
        lora_model2 = get_growra_model(model2, use_dora=False)
        lora_model2.load_growra_state_dict(state)

        for m1, m2 in zip(
            lora_model.growra_modules(), lora_model2.growra_modules(), strict=True
        ):
            self.assertTrue(m2.use_dora)
            self.assertIsNotNone(m1.magnitude)
            self.assertIsNotNone(m2.magnitude)
            self.assertTrue(torch.allclose(m1.magnitude, m2.magnitude))

    def test_dora_state_dict_load_when_target_already_uses_dora(self):
        model = _make_simple_model()
        lora_model = get_growra_model(model, use_dora=True)
        state = lora_model.growra_state_dict()

        model2 = _make_simple_model()
        lora_model2 = get_growra_model(model2, use_dora=True)
        lora_model2.load_growra_state_dict(state)

        for module in lora_model2.growra_modules():
            self.assertTrue(module.use_dora)
            self.assertIsNotNone(module.magnitude)


# ===================== _matches_target Conv2d Tests =====================


class TestMatchesTargetConv2d(TestCase):
    def test_matches_conv2d_by_type(self):
        self.assertTrue(_matches_target("conv", _conv2d(3, 8, 3), None, (nn.Conv2d,)))

    def test_rejects_linear_for_conv2d_target(self):
        self.assertFalse(_matches_target("fc", _linear(10, 5), None, (nn.Conv2d,)))

    def test_matches_conv2d_by_name(self):
        self.assertTrue(
            _matches_target("layer1.conv", _conv2d(3, 8, 3), ["conv"], (nn.Conv2d,))
        )

    def test_rejects_conv2d_wrong_name(self):
        self.assertFalse(
            _matches_target("layer1.fc", _conv2d(3, 8, 3), ["conv"], (nn.Conv2d,))
        )

    def test_matches_mixed_types(self):
        """target_types containing both Linear and Conv2d should match either."""
        self.assertTrue(
            _matches_target("fc", _linear(10, 5), None, (nn.Linear, nn.Conv2d))
        )
        self.assertTrue(
            _matches_target("conv", _conv2d(3, 8, 3), None, (nn.Linear, nn.Conv2d))
        )


# ===================== Double-wrapping guard Tests =====================


class TestInjectGrowraDoubleWrapGuard(TestCase):
    """_inject_lora_inplace must not wrap a layer that is a descendant of an already-wrapped one."""

    def setUp(self):
        torch.manual_seed(0)

    def test_no_double_wrapping_in_nested_sequential(self):
        """Inner linear inside a Sequential that itself contains a linear must be wrapped once."""
        model = nn.Sequential(
            nn.Sequential(_linear(10, 20), nn.ReLU()),
            _linear(20, 5),
        )
        lora_model = get_growra_model(model)
        # Total wraps == number of linear layers, no double-wrapping
        lora_count = sum(1 for m in lora_model.modules() if isinstance(m, GrowRALinear))
        self.assertEqual(lora_count, 2)

    def test_already_wrapped_layer_not_re_wrapped(self):
        """A GrowRALinear already in the model is itself a descendant of the top model;
        calling get_growra_model on a model that already contains LoRA wrappers
        should not wrap the inner linear again."""
        inner = _linear(10, 20)
        lora_inner = GrowRALinear(inner, rank=0)

        class ModelWithLoRA(nn.Module):
            def __init__(self):
                super().__init__()
                self.lora = lora_inner
                self.head = _linear(20, 5)

            def forward(self, x):
                return self.head(self.lora(x))

        model = ModelWithLoRA()
        lora_model = get_growra_model(model, target_modules=["head"])
        # Only 'head' should be wrapped; lora_inner should remain untouched
        self.assertIsInstance(lora_model.model.lora, GrowRALinear)
        self.assertIsInstance(lora_model.model.head, GrowRALinear)
        # The inner .linear of lora_inner must not have been re-wrapped
        self.assertIsInstance(lora_model.model.lora.linear, nn.Linear)


# ===================== Conv2d load_lora_state_dict expansion Tests =====================


class TestLoadGrowraStateDictConv2dExpansion(TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def _grow_conv_model(self, lora_model, added_rank=2):
        data = [(_randn(2, 3, 8, 8), _randn(2, 16, 8, 8)) for _ in range(2)]
        for m in lora_model.growra_modules():
            m.init_computation()
        for x, y in data:
            lora_model.zero_grad()
            nn.functional.mse_loss(lora_model(x), y).backward()
            for m in lora_model.growra_modules():
                m.update_computation()
        for m in lora_model.growra_modules():
            m.compute_optimal_updates(
                compute_delta=False,
                use_covariance=True,
                use_projection=False,
                alpha_zero=False,
                omega_zero=False,
                ignore_singular_values=True,
                use_fisher=True,
            )
            m.sub_select_optimal_added_parameters(keep_neurons=added_rank)
            m.apply_change(scaling_factor=1.0, extension_size=added_rank)
            m.reset_computation()

    def _make_conv_lora(self):
        model = nn.Sequential(
            _conv2d(3, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            _conv2d(8, 16, kernel_size=3, padding=1),
        )
        return get_growra_model(model)

    def test_load_conv2d_grown_state_expands_rank(self):
        """load_lora_state_dict expands Conv2d rank and copies weights correctly."""
        lora_model = self._make_conv_lora()
        self._grow_conv_model(lora_model, added_rank=2)

        for m in lora_model.growra_modules():
            self.assertEqual(m.rank, 2)

        state = lora_model.growra_state_dict()

        lora_model2 = self._make_conv_lora()
        lora_model2.load_growra_state_dict(state)

        for m1, m2 in zip(
            lora_model.growra_modules(), lora_model2.growra_modules(), strict=True
        ):
            self.assertEqual(m2.rank, 2)
            self.assertTrue(torch.allclose(m1.first_layer.weight, m2.first_layer.weight))
            self.assertTrue(
                torch.allclose(m1.second_layer.weight, m2.second_layer.weight)
            )

    def test_load_conv2d_grown_state_forward_matches(self):
        """After loading, forward output matches when the base convs are the same."""
        lora_model = self._make_conv_lora()
        self._grow_conv_model(lora_model, added_rank=2)
        # Set non-trivial B weights so the output is interesting
        for m in lora_model.growra_modules():
            nn.init.normal_(m.second_layer.weight)
        state = lora_model.growra_state_dict()

        lora_model2 = self._make_conv_lora()
        lora_model2.load_growra_state_dict(state)
        # The two fresh models have different random base-conv weights; align them
        # so the only difference would be a bad LoRA load.
        with torch.no_grad():
            for m1, m2 in zip(
                lora_model.growra_modules(), lora_model2.growra_modules(), strict=True
            ):
                m2.conv.weight.copy_(m1.conv.weight)
                if m1.conv.bias is not None:
                    m2.conv.bias.copy_(m1.conv.bias)

        x = _randn(2, 3, 8, 8)
        with torch.no_grad():
            out1 = lora_model(x)
            out2 = lora_model2(x)
        self.assertTrue(torch.allclose(out1, out2, atol=1e-5))

    def test_load_conv2d_same_rank_no_error(self):
        """load_lora_state_dict at same rank does not error for Conv2d."""
        model = nn.Sequential(_conv2d(3, 8, kernel_size=3, padding=1))
        lora_model = get_growra_model(model)
        state = lora_model.growra_state_dict()
        model2 = nn.Sequential(_conv2d(3, 8, kernel_size=3, padding=1))
        lora_model2 = get_growra_model(model2)
        lora_model2.load_growra_state_dict(state)  # should not raise


# ===================== load_growra_state_dict checks =====================


class TestLoadGrowraStateDictChecks(TorchTestCase):
    """``load_growra_state_dict`` refuses a state that does not fit the model.

    The source has two adapters, ``0`` (10 -> 20) and ``2`` (20 -> 5), grown to
    rank 2 with a random B, so that every loaded adapter changes the output.
    Each target starts from a copy of the same backbone, so a target equals the
    source if and only if its adapters were loaded. A refused state must leave
    every adapter of the target at rank 0 (the checks run before any change).
    """

    def setUp(self):
        torch.manual_seed(0)
        self.base = _make_simple_model()
        self.source = get_growra_model(copy.deepcopy(self.base))
        _grow(self.source, [(_randn(8, 10), _randn(8, 5))], added_rank=2)
        for m in self.source.growra_modules():
            self.assertEqual(m.rank, 2)
            nn.init.normal_(m.second_layer.weight)
        self.state = self.source.growra_state_dict()
        self.x = _randn(4, 10)

    def _target(self, **kwargs) -> GrowRAModel:
        return get_growra_model(copy.deepcopy(self.base), **kwargs)

    def _assert_untouched(self, target: GrowRAModel) -> None:
        self.assertEqual([m.rank for m in target.growra_modules()], [0] * 2)

    def test_prefixed_keys_raise(self):
        """``get_growra_state_dict(growra_model)`` prefixes the keys with
        ``model.``, while the method ``load_growra_state_dict`` reads keys
        relative to ``growra_model.model``: it raises instead of loading
        nothing. The function applied to the GrowRAModel itself loads it.
        """
        prefixed = get_growra_state_dict(self.source)
        self.assertIn("model.0.first_layer.weight", prefixed)
        target = self._target()
        with self.assertRaisesRegex(KeyError, "unexpected"):
            target.load_growra_state_dict(prefixed)
        self._assert_untouched(target)
        load_growra_state_dict(target, prefixed)
        self.assertAllClose(target(self.x), self.source(self.x), atol=1e-6)

    def test_unexpected_adapter(self):
        """A target that wraps only layer ``0``: the keys of adapter ``2`` are
        unexpected. Strict raises; ``strict=False`` loads adapter ``0``."""
        target = self._target(target_modules=["0"])
        with self.assertRaisesRegex(KeyError, "unexpected"):
            target.load_growra_state_dict(self.state)
        self.assertEqual([m.rank for m in target.growra_modules()], [0])
        target.load_growra_state_dict(self.state, strict=False)
        (loaded,) = target.growra_modules()
        source = self.source.growra_modules()[0]
        self.assertAllClose(loaded.first_layer.weight, source.first_layer.weight)
        self.assertAllClose(loaded.second_layer.weight, source.second_layer.weight)

    def test_missing_adapter(self):
        """A state without adapter ``2``: strict raises; ``strict=False`` loads
        adapter ``0`` and leaves adapter ``2`` at rank 0."""
        partial = {k: v for k, v in self.state.items() if k.startswith("0.")}
        target = self._target()
        with self.assertRaisesRegex(KeyError, "1 adapter"):
            target.load_growra_state_dict(partial)
        self._assert_untouched(target)
        target.load_growra_state_dict(partial, strict=False)
        self.assertEqual([m.rank for m in target.growra_modules()], [2, 0])

    def test_shape_mismatch_raises_before_loading(self):
        """Adapter ``2`` of the state (20 -> 5) does not fit a 20 -> 6 layer:
        ValueError, and adapter ``0``, which fits and comes first, is not
        loaded either."""
        target = get_growra_model(
            nn.Sequential(_linear(10, 20), nn.ReLU(), _linear(20, 6))
        )
        with self.assertRaisesRegex(ValueError, "do not fit"):
            target.load_growra_state_dict(self.state)
        self._assert_untouched(target)

    def test_dora_flag_without_magnitude_raises(self):
        """``use_dora`` set without its ``magnitude`` is a malformed state."""
        state = get_growra_model(
            copy.deepcopy(self.base), use_dora=True
        ).growra_state_dict()
        del state["0.magnitude"]
        target = self._target()
        with self.assertRaisesRegex(KeyError, "magnitude"):
            target.load_growra_state_dict(state)
        self._assert_untouched(target)
        self.assertFalse(any(m.use_dora for m in target.growra_modules()))

    def test_dora_module_loaded_from_state_without_dora(self):
        """A DoRA target keeps DoRA, with the magnitude ``m = ||W + s B A||``
        (per output row) of the loaded weights. Then
        ``m (W + s B A) / ||W + s B A|| = W + s B A``: the target computes the
        source's output. A stale magnitude (``||W||``, from rank 0) would not.
        """
        target = self._target(use_dora=True)
        target.load_growra_state_dict(self.state)
        self.assertAllClose(target(self.x), self.source(self.x), atol=1e-5)
        for m in target.growra_modules():
            self.assertTrue(m.use_dora)
            assert m.magnitude is not None
            self.assertAllClose(
                m.magnitude, (m.weight + m._delta_weight()).norm(dim=1), atol=1e-6
            )

    def test_linear_load_after_moving_to_cuda(self):
        """Loading rank 2 into Linear adapters built on the CPU and moved to
        CUDA: the new ranks are created on CUDA, where the weights are."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA is not available")
        base = nn.Sequential(
            nn.Linear(10, 20, device="cpu"), nn.ReLU(), nn.Linear(20, 5, device="cpu")
        )
        base.load_state_dict(self.base.state_dict())
        target = get_growra_model(base).to("cuda")
        target.load_growra_state_dict(self.state)
        for m in target.growra_modules():
            self.assertEqual(m.rank, 2)
            self.assertEqual(m.first_layer.weight.device.type, "cuda")
            self.assertEqual(m.second_layer.weight.device.type, "cuda")
        x = self.x.to("cuda")
        self.assertAllClose(target(x), self.source.to("cuda")(x), atol=1e-6)


# ===================== Bare layer as the model =====================


class TestBareLayerModel(TestCase):
    """A layer passed as the model itself cannot be replaced in a parent."""

    def test_get_growra_model_refuses_a_bare_layer(self):
        """The layer is refused and left without a child (no module cycle)."""
        for layer in (_linear(4, 3), _conv2d(3, 4, kernel_size=3)):
            with self.subTest(layer=type(layer).__name__):
                with self.assertRaisesRegex(ValueError, "nn.Sequential"):
                    get_growra_model(layer)
                self.assertEqual(list(layer.children()), [])

    def test_bare_layer_not_targeted_is_accepted(self):
        """The check is on the layers to wrap: a filter that excludes the bare
        layer gives a model without adapters, as for any model."""
        model = get_growra_model(_linear(4, 3), target_modules=["head"])
        self.assertEqual(model.growra_modules(), [])

    def test_merge_all_growra_refuses_a_bare_adapter(self):
        """An adapter cannot replace itself: use its ``merge`` method."""
        adapter = GrowRALinear(_linear(4, 3), rank=2)
        with self.assertRaisesRegex(ValueError, "merge"):
            merge_all_growra(adapter)
        self.assertIsInstance(adapter.merge(), nn.Linear)


# ===================== extended_forward Tests =====================


class TestGrowRAModelExtendedForward(TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_output_shape_rank_zero(self):
        """extended_forward returns the same shape as forward at rank 0."""
        model = _make_simple_model()
        lora_model = get_growra_model(model)
        x = _randn(3, 10)
        with torch.no_grad():
            out_fwd = lora_model(x)
            out_ext = lora_model.extended_forward(x)
        self.assertEqual(out_fwd.shape, out_ext.shape)

    def test_equals_forward_at_rank_zero_no_directions(self):
        """With no growth directions computed, extended_forward == forward."""
        model = _make_simple_model()
        lora_model = get_growra_model(model)
        x = _randn(3, 10)
        with torch.no_grad():
            out_fwd = lora_model(x)
            out_ext = lora_model.extended_forward(x)
        self.assertTrue(torch.allclose(out_fwd, out_ext))

    def test_hooks_removed_after_call(self):
        """Forward hooks installed by extended_forward must be cleaned up."""
        model = _make_simple_model()
        lora_model = get_growra_model(model)
        x = _randn(3, 10)
        lora_model.extended_forward(x)
        # If hooks were not removed, forward would call extended_forward again,
        # producing a different result; running forward normally must still work.
        with torch.no_grad():
            out1 = lora_model(x)
            out2 = lora_model(x)
        self.assertTrue(torch.allclose(out1, out2))
        # Also verify no hooks are registered on any GrowRA module
        for m in lora_model.growra_modules():
            self.assertEqual(len(m._forward_hooks), 0)

    def test_differs_from_forward_after_compute_optimal_updates(self):
        """After computing growth directions at rank > 0, extended_forward diverges from forward."""
        model = _make_simple_model()
        lora_model = get_growra_model(model)
        x, y = _randn(8, 10), _randn(8, 5)
        data = [(x, y)] * 2

        # Grow to rank 2 first: at rank 0 tensor_m is empty so no valid directions.
        _grow(lora_model, data, added_rank=2)

        # Compute growth directions from rank 2.
        for m in lora_model.growra_modules():
            m.init_computation()
        lora_model.zero_grad()
        nn.functional.mse_loss(lora_model(x), y).backward()
        for m in lora_model.growra_modules():
            m.update_computation()
        for m in lora_model.growra_modules():
            m.compute_optimal_updates(
                compute_delta=False,
                use_covariance=True,
                use_projection=False,
                alpha_zero=False,
                omega_zero=False,
                ignore_singular_values=True,
                use_fisher=True,
            )
        for m in lora_model.growra_modules():
            m.reset_computation()

        # scaling_factor defaults to 0; set it to expose the extension contribution.
        lora_model.set_scaling_factor(1.0)

        with torch.no_grad():
            out_fwd = lora_model(x)
            out_ext = lora_model.extended_forward(x)
        self.assertFalse(
            torch.allclose(out_fwd, out_ext),
            "extended_forward should differ from forward when growth directions are set",
        )

    def test_container_apply_change_requires_scaling_factor(self):
        """``select_best_update(); apply_change()`` passes no scaling factor.

        With the stored factor at 0 it must raise rather than merge ranks with
        A = B = 0; after ``set_scaling_factor(1.0)`` it grows the selected layer.
        """
        torch.manual_seed(0)
        lora_model = get_growra_model(_make_simple_model())
        x, y = _randn(8, 10), _randn(8, 5)

        def candidates():
            lora_model.init_computation()
            lora_model.zero_grad()
            nn.functional.mse_loss(lora_model(x), y).backward()
            lora_model.update_computation()
            lora_model.compute_optimal_updates(use_fisher=True, compute_delta=False)
            lora_model.reset_computation()
            return lora_model.select_best_update()

        best = candidates()
        with self.assertRaisesRegex(ValueError, "scaling"):
            lora_model.apply_change()
        self.assertEqual([m.rank for m in lora_model.growra_modules()], [0, 0])

        best = candidates()
        lora_model.set_scaling_factor(1.0)
        lora_model.apply_change()
        grown = lora_model.growra_modules()[best]
        self.assertGreater(grown.rank, 0)
        self.assertGreater(grown.second_layer.weight.norm().item(), 0)

    def test_hooks_removed_after_exception(self):
        """Hooks must be removed even if an exception occurs inside the model forward."""

        class BrokenModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = _linear(4, 4)

            def forward(self, x):
                raise RuntimeError("intentional error")

        inner = BrokenModel()
        lora_model = get_growra_model(inner, in_features=4, out_features=4)
        x = _randn(2, 4)
        with self.assertRaises(RuntimeError):
            lora_model.extended_forward(x)
        for m in lora_model.growra_modules():
            self.assertEqual(len(m._forward_hooks), 0)

    def test_extended_forward_conv2d(self):
        """extended_forward works for Conv2d adapters."""
        model = nn.Sequential(
            _conv2d(3, 8, 3, padding=1), nn.ReLU(), _conv2d(8, 16, 3, padding=1)
        )
        lora_model = get_growra_model(model)
        x = _randn(2, 3, 8, 8)
        with torch.no_grad():
            out_fwd = lora_model(x)
            out_ext = lora_model.extended_forward(x)
        self.assertEqual(out_fwd.shape, out_ext.shape)
        self.assertTrue(torch.allclose(out_fwd, out_ext))


class TestInitialRank(TorchTestCase):
    """Tests for the ``initial_rank`` seed-rank parameter (G2)."""

    # (in, out) of each layer wrapped by _make_simple_model() / the conv model
    # below.  Expected adapter shapes are derived from these so that the
    # rank-axis convention is pinned rather than restated per test.
    LINEAR_TARGETS = ((10, 20), (20, 5))
    CONV_TARGETS = ((3, 8), (8, 16))
    CONV_KERNEL = (3, 3)

    @staticmethod
    def _conv_model():
        return nn.Sequential(
            _conv2d(3, 8, 3, padding=1), nn.ReLU(), _conv2d(8, 16, 3, padding=1)
        )

    def _assert_linear_shapes(self, mods, k):
        """A is ``(k, in)``, B is ``(out, k)`` — a transposed seed cannot pass."""
        self.assertEqual(len(mods), len(self.LINEAR_TARGETS))
        for m, (in_f, out_f) in zip(mods, self.LINEAR_TARGETS, strict=True):
            self.assertShapeEqual(
                m.first_layer.weight, (k, in_f), message=f"A of {m.name}"
            )
            self.assertShapeEqual(
                m.second_layer.weight, (out_f, k), message=f"B of {m.name}"
            )

    def _assert_conv_shapes(self, mods, k):
        """A is ``(k, in, kh, kw)``, B is ``(out, k, 1, 1)`` — B's kernel is 1x1."""
        self.assertEqual(len(mods), len(self.CONV_TARGETS))
        for m, (in_c, out_c) in zip(mods, self.CONV_TARGETS, strict=True):
            self.assertShapeEqual(
                m.first_layer.weight,
                (k, in_c, *self.CONV_KERNEL),
                message=f"A of {m.name}",
            )
            self.assertShapeEqual(
                m.second_layer.weight, (out_c, k, 1, 1), message=f"B of {m.name}"
            )

    def test_initial_rank_is_applied(self):
        """Every adapter starts at ``initial_rank``, on the right axes."""
        for k in (0, 1, 4):
            with self.subTest(k=k):
                lora_model = get_growra_model(_make_simple_model(), initial_rank=k)
                mods = lora_model.growra_modules()
                for m in mods:
                    self.assertEqual(m.rank, k)
                self._assert_linear_shapes(mods, k)

    def test_initial_rank_is_applied_conv2d(self):
        """Same, for Conv2d adapters."""
        lora_model = get_growra_model(
            self._conv_model(), initial_rank=3, in_features=3, out_features=16
        )
        mods = lora_model.growra_modules()
        for m in mods:
            self.assertIsInstance(m, GrowRAConv2d)
            self.assertEqual(m.rank, 3)
        self._assert_conv_shapes(mods, 3)

    def test_seed_adapter_is_a_noop(self):
        """A seeded model reproduces the backbone exactly, before any training.

        The ``use_dora=True`` arm is the point: ``enable_dora`` snapshots
        ``||W + BA||``, so resetting the adapter *after* injection leaves
        ``magnitude != ||W||`` and the model is not a no-op. That arm fails
        under the naive ordering while ``use_dora=False`` passes.
        """
        for use_dora in (False, True):
            with self.subTest(use_dora=use_dora):
                model = _make_simple_model()
                x = _randn(3, 10)
                with torch.no_grad():
                    expected = model(x).clone()
                lora_model = get_growra_model(model, initial_rank=3, use_dora=use_dora)
                with torch.no_grad():
                    out = lora_model(x)
                # W0 + 0 * A re-materializes the weight, so close, not bit-equal.
                self.assertAllClose(out, expected, atol=1e-6)

    def test_seed_adapter_is_a_noop_conv2d(self):
        """Same no-op guarantee for Conv2d targets, both DoRA arms."""
        for use_dora in (False, True):
            with self.subTest(use_dora=use_dora):
                model = self._conv_model()
                x = _randn(2, 3, 8, 8)
                with torch.no_grad():
                    expected = model(x).clone()
                lora_model = get_growra_model(
                    model,
                    initial_rank=3,
                    use_dora=use_dora,
                    in_features=3,
                    out_features=16,
                )
                with torch.no_grad():
                    out = lora_model(x)
                self.assertAllClose(out, expected, atol=1e-6)

    def test_seed_adapter_b_is_zero_and_a_is_not(self):
        """The no-op is achieved by zeroing B, not by zeroing the whole adapter."""
        lora_model = get_growra_model(_make_simple_model(), initial_rank=3)
        for m in lora_model.growra_modules():
            self.assertAllClose(
                m.second_layer.weight,
                torch.zeros_like(m.second_layer.weight),
                message=f"B of {m.name} must be exactly zero",
            )
            self.assertGreater(m.first_layer.weight.abs().max().item(), 0.0)

    def test_seed_adapter_is_trainable_and_grows(self):
        """A seed rank yields trainable parameters and composes with growth."""
        lora_model = get_growra_model(_make_simple_model(), initial_rank=3)
        params = lora_model.growra_parameters()
        self.assertGreater(len(params), 0)
        for p in params:
            self.assertTrue(p.requires_grad)

        data = [(_randn(8, 10), _randn(8, 5)) for _ in range(3)]
        _grow(lora_model, data, added_rank=2)
        mods = lora_model.growra_modules()
        for m in mods:
            # rank == seed + added, not just added: growth extends the seed
            # rather than overwriting it.
            self.assertEqual(m.rank, 5)
        self._assert_linear_shapes(mods, 5)

    def test_rank_zero_has_no_growra_parameters(self):
        """Contrast for the test above: rank 0 is empty with DoRA off."""
        lora_model = get_growra_model(_make_simple_model(), initial_rank=0)
        for m in lora_model.growra_modules():
            self.assertEqual(sum(p.numel() for p in m.growra_parameters()), 0)

    def test_scaling_sees_the_seed_rank(self):
        """The scaling function is live from the first forward at a seed rank.

        At rank 0 there is no adapter path and ``scaling`` is the 0.0
        sentinel; with a seed rank it is ``scaling_fn(initial_rank)``. So an
        ablation's effective scale now depends on ``initial_rank`` where
        before it did not.
        """
        lora_model = get_growra_model(
            _make_simple_model(), initial_rank=4, scaling=lambda r: 1.0 / r
        )
        for m in lora_model.growra_modules():
            self.assertAlmostEqual(m.scaling, 0.25)

        rank0 = get_growra_model(_make_simple_model(), scaling=lambda r: 1.0 / r)
        for m in rank0.growra_modules():
            self.assertAlmostEqual(m.scaling, 0.0)


# ===================== Attention mask as default position mask =====================


class _MaskedPoolingModel(nn.Module):
    """Sequence classifier ignoring the padding.

    ``fc1`` and ``fc2`` act position by position on ``x`` of shape (N, R, d); the
    result is averaged over the valid positions of each sequence, then ``head``
    maps the pooled (N, h) tensor to the logits. The output, hence the loss, does
    not depend on the padded positions.
    """

    def __init__(self, d: int = 4, h: int = 5, n_classes: int = 3) -> None:
        super().__init__()
        self.fc1 = _linear(d, h)
        self.fc2 = _linear(h, h)
        self.head = _linear(h, n_classes)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))

    def forward(
        self, x: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        z = self.features(x)
        if attention_mask is None:
            pooled = z.mean(dim=1)
        else:
            w = attention_mask.to(z.dtype).unsqueeze(-1)
            pooled = (z * w).sum(dim=1) / w.sum(dim=1)
        return self.head(pooled)


class _SharedTableModel(_MaskedPoolingModel):
    """Variant whose ``fc1`` is also called, last, on a table of shape (1, K, d)
    shared by the batch, as ``query_proj`` on the relative positions of
    DeBERTa-v3."""

    def __init__(self, d: int = 4, h: int = 5, n_classes: int = 3, k: int = 6):
        super().__init__(d, h, n_classes)
        self.register_buffer("table", _randn(1, k, d))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        z = self.fc1(x)
        z = z + self.fc1(self.table).mean(dim=1, keepdim=True)
        return self.fc2(torch.relu(z))


_LENGTHS = (2, 4, 3)
_MAX_LENGTH = 4
_D = 4


def _padded_batch(
    lengths: tuple[int, ...] = _LENGTHS, n_classes: int = 3
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Padded batch ``(x, mask, y)``, with random activations at padded positions."""
    x = _randn(len(lengths), _MAX_LENGTH, _D)
    mask = torch.zeros(len(lengths), _MAX_LENGTH, device=global_device())
    for n, r in enumerate(lengths):
        mask[n, :r] = 1
    y = torch.randint(n_classes, (len(lengths),), device=global_device())
    return x, mask.bool(), y


def _statistics(model: GrowRAModel) -> dict[str, torch.Tensor]:
    """Every growth statistic of every adapter, by name."""
    stats: dict[str, torch.Tensor] = {}
    for i, m in enumerate(model.growra_modules()):
        layer = m.second_layer
        names = ["tensor_s_growth", "covariance_loss_gradient", "tensor_m_prev"]
        if m.hidden_neurons > 0:
            names += ["cross_covariance", "tensor_s", "tensor_m"]
        for name in names:
            stats[f"{i}.{name}"] = getattr(layer, name)().clone()
    return stats


def _accumulate(
    model: GrowRAModel,
    batches: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]],
    explicit_mask: bool = False,
) -> dict[str, torch.Tensor]:
    """Accumulate the statistics over ``batches`` and return them.

    The forward always receives the batch mask; ``explicit_mask`` also passes it
    to ``update_computation``. The loss is summed so that the gradient of a
    sequence does not depend on the batch it belongs to.
    """
    model.init_computation()
    for x, mask, y in batches:
        model.zero_grad()
        loss = nn.functional.cross_entropy(
            model(x, attention_mask=mask), y, reduction="sum"
        )
        loss.backward()
        model.update_computation(position_mask=mask if explicit_mask else None)
    stats = _statistics(model)
    model.reset_computation()
    return stats


class TestGrowRAAttentionMask(TorchTestCase):
    def _model(self, initial_rank: int = 0, **kwargs) -> GrowRAModel:
        return get_growra_model(
            _MaskedPoolingModel(), initial_rank=initial_rank, **kwargs
        )

    def assertStatisticsClose(
        self, actual: dict[str, torch.Tensor], expected: dict[str, torch.Tensor]
    ) -> None:
        self.assertEqual(actual.keys(), expected.keys())
        for name in expected:
            with self.subTest(statistic=name):
                self.assertAllClose(actual[name], expected[name], atol=1e-5)

    # ----- recording -----

    def test_records_boolean_mask(self):
        """The forward records the attention mask, cast to bool."""
        model = self._model()
        self.assertIsNone(model.position_mask)
        x, mask, _ = _padded_batch()
        int_mask = mask.long()
        model(x, attention_mask=int_mask)
        assert model.position_mask is not None
        self.assertEqual(model.position_mask.dtype, torch.bool)
        self.assertTrue(torch.equal(model.position_mask, mask))
        self.assertNotIn("position_mask", model.state_dict())

    def test_forward_without_mask_records_none(self):
        """A forward without mask overwrites the mask of the previous forward."""
        model = self._model()
        x, mask, _ = _padded_batch()
        model(x, attention_mask=mask)
        model(x)
        self.assertIsNone(model.position_mask)

    def test_option_off_records_none(self):
        model = self._model(use_attention_mask=False)
        self.assertFalse(model.use_attention_mask)
        x, mask, _ = _padded_batch()
        model(x, attention_mask=mask)
        self.assertIsNone(model.position_mask)

    # ----- default mask = explicit mask -----

    def test_recorded_mask_equals_explicit_mask(self):
        """Statistics with the recorded mask equal those with the explicit mask
        and the option off; with the option off and no explicit mask, they are
        the unmasked statistics of the parent container."""
        batches = [_padded_batch() for _ in range(2)]
        for rank in (0, 2):
            with self.subTest(rank=rank):
                model = self._model(initial_rank=rank)
                recorded = _accumulate(model, batches)

                model.use_attention_mask = False
                explicit = _accumulate(model, batches, explicit_mask=True)
                self.assertStatisticsClose(recorded, explicit)

                off = _accumulate(model, batches)
                model.init_computation()
                for x, mask, y in batches:
                    model.zero_grad()
                    nn.functional.cross_entropy(
                        model(x, attention_mask=mask), y, reduction="sum"
                    ).backward()
                    super(GrowRAModel, model).update_computation()
                unmasked = _statistics(model)
                self.assertStatisticsClose(off, unmasked)
                # The padding does change the statistics of fc1.
                self.assertFalse(
                    torch.allclose(
                        off["0.tensor_s_growth"], recorded["0.tensor_s_growth"]
                    )
                )

    def test_explicit_mask_takes_precedence(self):
        """An explicit position mask overrides the recorded one."""
        x, mask, y = _padded_batch()
        other = torch.ones_like(mask)
        other[0, 1:] = False
        model = self._model()
        model.init_computation()
        nn.functional.cross_entropy(model(x, attention_mask=mask), y).backward()
        model.update_computation(position_mask=other)
        overridden = _statistics(model)

        model.use_attention_mask = False
        model.init_computation()
        model.zero_grad()
        nn.functional.cross_entropy(model(x, attention_mask=mask), y).backward()
        model.update_computation(position_mask=other)
        self.assertStatisticsClose(overridden, _statistics(model))
        self.assertFalse(
            torch.allclose(
                overridden["0.tensor_s_growth"],
                _accumulate(model, [(x, mask, y)], explicit_mask=True)[
                    "0.tensor_s_growth"
                ],
            )
        )

    # ----- end to end -----

    def test_padding_invariance_kfac_reduce(self):
        """With K-FAC-reduce, the factors of a padded batch and its attention mask
        equal those of the unpadded sequences fed one at a time."""
        x, mask, y = _padded_batch()
        model = self._model(initial_rank=2)
        model.set_kfac_variant(KFACVariant("reduce", "count_weighted"))
        one_at_a_time = _accumulate(
            model,
            [(x[n : n + 1, :r], None, y[n : n + 1]) for n, r in enumerate(_LENGTHS)],
        )

        model.init_computation()
        model.zero_grad()
        nn.functional.cross_entropy(
            model(x, attention_mask=mask), y, reduction="sum"
        ).backward()
        model.update_computation()
        self.assertStatisticsClose(_statistics(model), one_at_a_time)

        model.compute_optimal_updates(
            covariance_shrinkage="ledoit_wolf",
            use_fisher=True,
            fisher_shrinkage="ledoit_wolf",
        )
        for m in model.growra_modules():
            self.assertIsNotNone(m.eigenvalues_extension)

    def test_true_fisher_uses_recorded_mask(self):
        """The true-Fisher update with the recorded mask gives the gradient factor
        of the explicit mask."""
        x, mask, _ = _padded_batch()
        model = get_growra_model(_MaskedPoolingModel(n_classes=2))

        def gradient_factors(explicit: bool) -> dict[str, torch.Tensor]:
            model.init_computation()
            model.zero_grad()
            logits = model(x, attention_mask=mask)
            loss = nn.functional.cross_entropy(logits, logits.argmax(-1))
            model.update_computation_true_fisher(
                loss, logits, position_mask=mask if explicit else None
            )
            return {
                name: stat
                for name, stat in _statistics(model).items()
                if name.endswith("covariance_loss_gradient")
            }

        recorded = gradient_factors(explicit=False)
        model.use_attention_mask = False
        self.assertStatisticsClose(recorded, gradient_factors(explicit=True))

    # ----- limitation -----

    def test_layer_called_on_shared_table(self):
        """A targeted layer called last on a (1, K, d) table: the mask does not
        fit its stored input, unless the option is off."""
        x, mask, y = _padded_batch()
        for use_attention_mask in (True, False):
            with self.subTest(use_attention_mask=use_attention_mask):
                model = get_growra_model(
                    _SharedTableModel(),
                    target_modules=["fc1"],
                    use_attention_mask=use_attention_mask,
                )
                model.init_computation()
                nn.functional.cross_entropy(model(x, attention_mask=mask), y).backward()
                if use_attention_mask:
                    with self.assertRaises(ValueError):
                        model.update_computation()
                else:
                    model.update_computation()
                    self.assertEqual(
                        model.growra_modules()[0].second_layer.tensor_m_prev.samples,
                        1,
                    )
