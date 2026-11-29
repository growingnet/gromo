"""Tests of the K-FAC variants and of the Kronecker factor statistic."""

import dataclasses
from typing import get_args

import torch

from gromo.utils.kfac import KFACVariant, Placement, Setting
from gromo.utils.shrinkage import (
    LedoitWolfEstimate,
    fixed_shrinkage,
    weighted_ledoit_wolf,
)
from gromo.utils.tensor_statistic import KroneckerFactorStatistic, TensorStatistic
from gromo.utils.utils import global_device
from tests.torch_unittest import TorchTestCase


REDUCE = KFACVariant("reduce", "count_weighted")


class TestKFACVariant(TorchTestCase):
    def test_count_weighted_reduce(self) -> None:
        """Count-weighted K-FAC-reduce: rho_n = R_n^2 (the number of pairs of
        positions), omega_n = rho_n for both factors, D_A = sum_n omega_n."""
        lengths = torch.tensor([2.0, 5.0, 1.0, 0.0])
        rho = REDUCE.rho(lengths)
        self.assertAllClose(rho, torch.tensor([4.0, 25.0, 1.0, 0.0]))
        self.assertAllClose(REDUCE.input_weights(rho), rho)
        self.assertAllClose(REDUCE.gradient_weights(rho), rho)
        sum_weights = torch.tensor(30.0)
        self.assertAllClose(REDUCE.input_denominator(sum_weights, 4), sum_weights)

    def test_other_combinations_not_implemented(self) -> None:
        """Every known (setting, placement) pair other than ("reduce",
        "count_weighted") raises NotImplementedError."""
        for setting in get_args(Setting):
            for placement in get_args(Placement):
                if (setting, placement) == ("reduce", "count_weighted"):
                    continue
                with self.subTest(setting=setting, placement=placement):
                    with self.assertRaises(NotImplementedError):
                        KFACVariant(setting, placement)

    def test_unknown_setting_or_placement(self) -> None:
        """An unknown setting or placement raises ValueError naming it."""
        for setting, placement, unknown in (
            ("unknown", "count_weighted", "unknown"),
            ("reduce", "unknown", "unknown"),
            ("expand", "other", "other"),
        ):
            with self.subTest(setting=setting, placement=placement):
                with self.assertRaises(ValueError) as context:
                    KFACVariant(setting, placement)  # type: ignore[arg-type]
                self.assertIn(unknown, str(context.exception))

    def test_frozen_and_comparable(self) -> None:
        """Variants are immutable values: equal fields give equal variants."""
        self.assertEqual(REDUCE, KFACVariant("reduce", "count_weighted"))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            REDUCE.setting = "expand"  # type: ignore[misc]


class TestKroneckerFactorStatistic(TorchTestCase):
    """Factors on fixed tensors returned by the positions function.

    The references are computed in float64 from the per-sequence sums over the
    valid positions u_n = sum_m x_{n,m} and the lengths R_n:
    A = sum_n u_n u_n^T / sum_n R_n^2 and B = sum_n u_n u_n^T / N.
    """

    LENGTHS = (2, 5, 1, 4)

    def setUp(self) -> None:
        super().setUp()
        self.device = global_device()
        self.current: torch.Tensor | None = None

    def _positions(self) -> torch.Tensor:
        assert self.current is not None
        return self.current

    def _statistic(
        self, side: str, assume_centered: bool = False
    ) -> KroneckerFactorStatistic:
        return KroneckerFactorStatistic(
            REDUCE,
            side,
            self._positions,
            assume_centered=assume_centered,
            device=self.device,
            name=side,
        )

    def _feed(
        self,
        statistic: KroneckerFactorStatistic,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        count_samples: bool = True,
    ) -> None:
        """Make x the current batch and add it to the statistic."""
        self.current = x
        statistic.updated = False
        statistic.update(count_samples=count_samples, position_mask=mask)

    def _padded(
        self, lengths: tuple[int, ...], max_len: int, d: int = 3, offset: float = 0.0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Random float64 batch (N, max_len, d) with random padding, and its mask."""
        x = offset + torch.randn(
            len(lengths), max_len, d, dtype=torch.float64, device=self.device
        )
        mask = torch.zeros(len(lengths), max_len, dtype=torch.bool, device=self.device)
        for n, r in enumerate(lengths):
            mask[n, :r] = True
        return x, mask

    @staticmethod
    def _sums(x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Sums u_n over the valid positions and lengths R_n, by hand."""
        u = torch.stack(
            [x[n, mask[n]].sum(dim=0) for n in range(x.shape[0])]
        )  # empty sum: 0
        return u, mask.sum(dim=1).to(x.dtype)

    def _reference(
        self, batches: list[tuple[torch.Tensor, torch.Tensor]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """A = sum_n u_n u_n^T / sum_n R_n^2 and B = sum_n u_n u_n^T / N."""
        u, lengths = zip(*(self._sums(x, mask) for x, mask in batches), strict=True)
        u, lengths = torch.cat(u), torch.cat(lengths)
        return u.T @ u / lengths.square().sum(), u.T @ u / u.shape[0]

    def test_variable_lengths_with_mask(self) -> None:
        """Variable lengths, padding with random values and a mask: A and B equal the
        formulas computed from u_n and g_n. A boolean and a 0/1 integer mask give
        the same factors."""
        x, mask = self._padded(self.LENGTHS, 5)
        a_ref, b_ref = self._reference([(x, mask)])
        for mask_used in (mask, mask.to(torch.int64)):
            with self.subTest(mask_dtype=mask_used.dtype):
                input_stat = self._statistic("input")
                gradient_stat = self._statistic("gradient")
                self._feed(input_stat, x, mask_used)
                self._feed(gradient_stat, x, mask_used)
                self.assertAllClose(input_stat(), a_ref, atol=1e-12, rtol=1e-12)
                self.assertAllClose(gradient_stat(), b_ref, atol=1e-12, rtol=1e-12)

    def test_equal_lengths(self) -> None:
        """Equal lengths R, no mask: A = (1/N) sum_n ā_n ā_n^T with the means
        ā_n = u_n / R, since sum_n R^2 = N R^2; B = (1/N) sum_n g_n g_n^T."""
        x = torch.randn(4, 6, 3, dtype=torch.float64, device=self.device)
        means, sums = x.mean(dim=1), x.sum(dim=1)
        input_stat = self._statistic("input")
        gradient_stat = self._statistic("gradient")
        self._feed(input_stat, x)
        self._feed(gradient_stat, x)
        self.assertAllClose(input_stat(), means.T @ means / 4, atol=1e-12, rtol=1e-12)
        self.assertAllClose(gradient_stat(), sums.T @ sums / 4, atol=1e-12, rtol=1e-12)

    def test_2d_input_is_plain_statistic(self) -> None:
        """2-D input (one position per sample, R_n = 1): A and B both equal the plain
        S = E = (1/N) sum_n x_n x_n^T of a TensorStatistic, over several batches,
        whatever the mask."""
        batches = [
            torch.randn(n, 3, dtype=torch.float64, device=self.device) for n in (5, 3)
        ]
        plain = TensorStatistic(
            (3, 3),
            update_function=lambda: (
                self._positions().T @ self._positions(),
                self._positions().shape[0],
            ),
        )
        input_stat = self._statistic("input")
        gradient_stat = self._statistic("gradient")
        for x in batches:
            ignored_mask = torch.zeros(x.shape[0], 7, device=self.device)
            self._feed(input_stat, x, ignored_mask)
            self._feed(gradient_stat, x, ignored_mask)
            plain.updated = False
            plain.update()
        self.assertAllClose(input_stat(), plain(), atol=1e-12, rtol=1e-12)
        self.assertAllClose(gradient_stat(), plain(), atol=1e-12, rtol=1e-12)

    def _shift_batches(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Three padded batches with a large mean (100), where the shift matters."""
        return [
            self._padded((2, 5, 1), 5, offset=100.0),
            self._padded((3, 4), 5, offset=100.0),
            self._padded((5, 1, 1, 2), 5, offset=100.0),
        ]

    def test_shift_batches_equal_concatenation(self) -> None:
        """Shift. The numerator W_2 + w_1 s^T + s w_1^T + W_0 s s^T equals
        sum_n omega_n x̄_n x̄_n^T for any shift s, so several batches give the same
        factors as their concatenation, whose shift is different, on both sides and
        with or without the shift (assume_centered)."""
        batches = self._shift_batches()
        whole = (
            torch.cat([x for x, _ in batches]),
            torch.cat([mask for _, mask in batches]),
        )
        for side in ("input", "gradient"):
            for assume_centered in (False, True):
                with self.subTest(side=side, assume_centered=assume_centered):
                    by_batch = self._statistic(side, assume_centered)
                    for x, mask in batches:
                        self._feed(by_batch, x, mask)
                    concatenated = self._statistic(side, assume_centered)
                    self._feed(concatenated, *whole)
                    self.assertEqual(by_batch.samples, concatenated.samples)
                    self.assertAllClose(
                        by_batch(), concatenated(), atol=1e-12, rtol=1e-12
                    )

    def test_assume_centered(self) -> None:
        """When assume_centered is False, the shift is the weighted mean of the
        samples of the first batch: on the input side, the means ā_n with weights
        R_n^2, s = sum_n R_n^2 ā_n / sum_n R_n^2 = sum_n R_n u_n / sum_n R_n^2; on
        the gradient side, the sums g_n with weights 1, s = sum_n g_n / N. When True,
        no shift is set (s = 0). In both cases the factor is the uncentred one, A or
        B of the formulas."""
        batches = self._shift_batches()
        u, lengths = self._sums(*batches[0])
        shifts = {
            "input": (lengths @ u) / lengths.square().sum(),
            "gradient": u.mean(dim=0),
        }
        a_ref, b_ref = self._reference(batches)
        for side, reference in (("input", a_ref), ("gradient", b_ref)):
            for assume_centered in (False, True):
                with self.subTest(side=side, assume_centered=assume_centered):
                    statistic = self._statistic(side, assume_centered)
                    for x, mask in batches:
                        self._feed(statistic, x, mask)
                    if assume_centered:
                        self.assertIsNone(statistic._shift)
                    else:
                        self.assertAllClose(
                            statistic._shift, shifts[side], atol=1e-12, rtol=1e-12
                        )
                    self.assertAllClose(statistic(), reference, atol=1e-10, rtol=1e-12)

    def test_count_samples_false(self) -> None:
        """count_samples=False adds the batch to the sums but not to N:
        B = (sum_{n in batch 1} g_n g_n^T + sum_{n in batch 2} g_n g_n^T) / N_1."""
        first, mask_first = self._padded(self.LENGTHS, 5)
        second, mask_second = self._padded(self.LENGTHS, 5)
        statistic = self._statistic("gradient")
        self._feed(statistic, first, mask_first)
        self._feed(statistic, second, mask_second, count_samples=False)
        u_first, _ = self._sums(first, mask_first)
        u_second, _ = self._sums(second, mask_second)
        expected = (u_first.T @ u_first + u_second.T @ u_second) / len(self.LENGTHS)
        self.assertEqual(statistic.samples, len(self.LENGTHS))
        self.assertAllClose(statistic(), expected, atol=1e-12, rtol=1e-12)

    def test_updated_flag(self) -> None:
        """update does nothing while `updated` is True, and sets it otherwise."""
        x, mask = self._padded(self.LENGTHS, 5)
        statistic = self._statistic("input")
        self.assertTrue(statistic.updated)
        self.current = x
        statistic.update(position_mask=mask)
        self.assertEqual(statistic.samples, 0)
        self._feed(statistic, x, mask)
        self.assertTrue(statistic.updated)
        before = statistic()
        statistic.update(position_mask=mask)
        self.assertEqual(statistic.samples, len(self.LENGTHS))
        self.assertAllClose(statistic(), before)

    def test_accumulation_dtype(self) -> None:
        """init(torch.float64) with float32 updates: the sums are kept in float64
        (`dtype`) and the factor is returned in float32, close to the float64
        reference."""
        x, mask = self._padded(self.LENGTHS, 5)
        a_ref, b_ref = self._reference([(x, mask)])
        for side, reference in (("input", a_ref), ("gradient", b_ref)):
            with self.subTest(side=side):
                statistic = self._statistic(side)
                statistic.init(torch.float64)
                self._feed(statistic, x.float(), mask)
                self.assertEqual(statistic.dtype, torch.float64)
                factor = statistic()
                self.assertEqual(factor.dtype, torch.float32)
                self.assertAllClose(factor.double(), reference, atol=1e-5, rtol=1e-5)

    def test_reset(self) -> None:
        """reset clears the sums, the count and the shift, and keeps the accumulation
        dtype: after a reset, the factor is the one of the new batches only."""
        old, mask_old = self._padded(self.LENGTHS, 5, offset=10.0)
        new, mask_new = self._padded((3, 1), 5)
        statistic = self._statistic("input")
        statistic.init(torch.float64)
        self._feed(statistic, old.float(), mask_old)
        statistic.reset()
        self.assertEqual(statistic.samples, 0)
        self.assertIsNone(statistic.dtype)
        self.assertIsNone(statistic._shift)
        with self.assertRaises(ValueError):
            statistic()
        self._feed(statistic, new.float(), mask_new)
        self.assertEqual(statistic.dtype, torch.float64)
        a_ref, _ = self._reference([(new, mask_new)])
        self.assertAllClose(statistic().double(), a_ref, atol=1e-5, rtol=1e-5)

    def test_value_error_before_update(self) -> None:
        """Calling a factor before any counted update raises ValueError."""
        for side in ("input", "gradient"):
            with self.subTest(side=side):
                with self.assertRaises(ValueError):
                    self._statistic(side)()

    def test_empty_sequence(self) -> None:
        """A sequence with R_n = 0 adds nothing to the sums but counts in N: A is
        unchanged (its denominator sum_n R_n^2 is unchanged), B is multiplied by
        N / (N + 1), `samples` is N + 1, and there is no NaN."""
        x, mask = self._padded(self.LENGTHS, 5)
        x_empty = torch.cat([x, torch.randn_like(x[:1])])
        mask_empty = torch.cat([mask, torch.zeros_like(mask[:1])])
        n = len(self.LENGTHS)
        for side, scale in (("input", 1.0), ("gradient", n / (n + 1))):
            with self.subTest(side=side):
                without = self._statistic(side)
                self._feed(without, x, mask)
                with_empty = self._statistic(side)
                self._feed(with_empty, x_empty, mask_empty)
                self.assertEqual(with_empty.samples, n + 1)
                self.assertFalse(with_empty().isnan().any())
                self.assertAllClose(
                    with_empty(), scale * without(), atol=1e-12, rtol=1e-12
                )

    def test_first_batch_without_valid_position(self) -> None:
        """A first batch without valid position counts in N but does not set the
        shift: A is undefined (sum_n R_n^2 = 0) and raises ValueError, and after a
        valid batch A is finite and equals the formula over both batches."""
        empty = torch.full((2, 5, 3), float("nan"), dtype=torch.float64)
        empty = empty.to(self.device)
        empty_mask = torch.zeros(2, 5, dtype=torch.bool, device=self.device)
        x, mask = self._padded(self.LENGTHS, 5)
        statistic = self._statistic("input")
        self._feed(statistic, empty, empty_mask)
        self.assertIsNone(statistic._shift)
        self.assertEqual(statistic.samples, 2)
        with self.assertRaises(ValueError):
            statistic()
        self._feed(statistic, x, mask)
        self.assertIsNotNone(statistic._shift)
        self.assertEqual(statistic.samples, 2 + len(self.LENGTHS))
        a_ref, _ = self._reference([(x, mask)])
        self.assertAllClose(statistic(), a_ref, atol=1e-12, rtol=1e-12)

    def test_unexpected_keyword(self) -> None:
        """update accepts only position_mask, even when `updated` is True."""
        statistic = self._statistic("input")
        for updated in (True, False):
            with self.subTest(updated=updated):
                statistic.updated = updated
                with self.assertRaises(TypeError):
                    statistic.update(mask=None)

    def test_constructor(self) -> None:
        """The side must be "input" or "gradient"; the statistic is a
        TensorStatistic, with the default name and device of TensorStatistic."""
        with self.assertRaises(ValueError):
            KroneckerFactorStatistic(REDUCE, "output", self._positions)  # type: ignore[arg-type]
        statistic = KroneckerFactorStatistic(REDUCE, "gradient", self._positions)
        self.assertIsInstance(statistic, TensorStatistic)
        self.assertEqual(statistic.name, "KroneckerFactorStatistic")
        self.assertFalse(statistic.assume_centered)
        self.assertEqual(statistic.device, global_device())
        self.assertIsNone(statistic.dtype)
        self.assertIn("gradient", str(statistic))


class TestKroneckerFactorLedoitWolf(TorchTestCase):
    """Ledoit-Wolf estimate of the K-FAC-reduce factors, estimate("ledoit_wolf").

    The references are computed in float64 from the per-sequence sums
    u_n = sum_m x_{n,m} over the valid positions and the lengths R_n, with
    LW = `weighted_ledoit_wolf` called on sums computed directly:

    - input side: the samples are the means ā_n = u_n / R_n of the sequences with
      R_n > 0, with weights nu_n = R_n^2; ā = sum_n nu_n ā_n / sum_n nu_n,
      Z_n = (ā_n - ā)(ā_n - ā)^T and A_LW = LW(sum_n nu_n Z_n / sum_n nu_n) + ā ā^T;
    - gradient side: the samples are the sums g_n = u_n of the N sequences, with
      weights nu_n = 1: B_LW = LW(B), with sum_n ||g_n||^4 as fourth moment, or,
      centred, LW(B - ĝ ĝ^T) + ĝ ĝ^T with ĝ = sum_n g_n / N.

    The references are centred when the statistic does not assume centred samples
    (``assume_centered=False``), and uncentred otherwise, on both sides.

    The activations are anisotropic (column scales from 0.2 to 3), so that the
    intensity of the references is strictly inside (0, 1) and the comparisons are
    not vacuous: with isotropic data, beta^2 is clipped and the intensity is 1. The
    gradient side has more sequences, as its samples g_n are sums, more dispersed
    than the means of the input side.
    """

    LENGTHS = (2, 5, 1, 0, 4, 3, 6)
    GRADIENT_LENGTHS = LENGTHS * 4
    MAX_LEN = 6
    D = 4

    def setUp(self) -> None:
        super().setUp()
        self.device = global_device()
        self.current: torch.Tensor | None = None

    def _positions(self) -> torch.Tensor:
        assert self.current is not None
        return self.current

    def _statistic(
        self, side: str, assume_centered: bool = False
    ) -> KroneckerFactorStatistic:
        return KroneckerFactorStatistic(
            REDUCE,
            side,  # type: ignore[arg-type]
            self._positions,
            assume_centered=assume_centered,
            device=self.device,
            name=side,
        )

    def _feed(
        self,
        statistic: KroneckerFactorStatistic,
        batches: list[tuple[torch.Tensor, torch.Tensor]],
        count_samples: bool = True,
        dtype: torch.dtype | None = None,
    ) -> KroneckerFactorStatistic:
        """Add the batches to the statistic, cast to dtype if given."""
        for x, mask in batches:
            self.current = x if dtype is None else x.to(dtype)
            statistic.updated = False
            statistic.update(count_samples=count_samples, position_mask=mask)
        return statistic

    def _batch(
        self,
        lengths: tuple[int, ...] = LENGTHS,
        offset: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Anisotropic float64 batch (N, max(MAX_LEN, R_n), D), with random values at
        the padded positions, and its mask."""
        max_len = max(self.MAX_LEN, *lengths)
        scales = torch.linspace(0.2, 3.0, self.D, dtype=torch.float64)
        x = offset + scales * torch.randn(
            len(lengths), max_len, self.D, dtype=torch.float64, generator=generator
        )
        mask = torch.arange(max_len)[None, :] < torch.tensor(lengths)[:, None]
        return x.to(self.device), mask.to(self.device)

    def _random_batches(
        self, n_batches: int, size: int, offset: float
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Batches of random lengths in [1, MAX_LEN]."""
        generator = torch.Generator().manual_seed(0)
        batches = []
        for _ in range(n_batches):
            lengths = torch.randint(1, self.MAX_LEN + 1, (size,), generator=generator)
            batches.append(self._batch(tuple(lengths.tolist()), offset, generator))
        return batches

    @staticmethod
    def _sums(
        batches: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sums u_n over the valid positions and lengths R_n of all the batches."""
        u = torch.cat(
            [(x * mask.unsqueeze(-1)).sum(dim=1) for x, mask in batches]
        ).double()
        lengths = torch.cat([mask.sum(dim=1) for _, mask in batches]).double()
        return u, lengths

    def _reference(
        self,
        batches: list[tuple[torch.Tensor, torch.Tensor]],
        side: str,
        centred: bool,
    ) -> tuple[LedoitWolfEstimate, torch.Tensor]:
        """Reference estimate of LW and shrunk factor (see the class docstring)."""
        u, lengths = self._sums(batches)
        if side == "input":
            valid = lengths > 0
            samples, nu = u[valid] / lengths[valid, None], lengths[valid].square()
        else:
            samples, nu = u, torch.ones_like(lengths)
        mean = nu @ samples / nu.sum() if centred else torch.zeros_like(samples[0])
        z = samples - mean
        estimate = weighted_ledoit_wolf(
            (nu[:, None] * z).T @ z / nu.sum(),
            sum_weights=float(nu.sum()),
            sum_squared_weights=float(nu.square().sum()),
            weighted_fourth_moment=float(nu.square() @ z.square().sum(dim=1).square()),
        )
        return estimate, estimate.matrix + torch.outer(mean, mean)

    def _assert_matches_reference(
        self,
        statistic: KroneckerFactorStatistic,
        batches: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> LedoitWolfEstimate:
        """The estimate and the stored scalars equal the reference, centred unless
        the statistic assumes centred samples; the reference intensity is strictly
        inside (0, 1)."""
        reference, factor = self._reference(
            batches, statistic.side, centred=not statistic.assume_centered
        )
        self.assertGreater(reference.intensity, 0.0)
        self.assertLess(reference.intensity, 1.0)
        self.assertAllClose(
            statistic.estimate("ledoit_wolf"), factor, atol=1e-12, rtol=1e-10
        )
        estimate = statistic.last_ledoit_wolf
        assert estimate is not None
        for name in (
            "intensity",
            "mean_eigenvalue",
            "beta2",
            "delta2",
            "effective_samples",
        ):
            with self.subTest(scalar=name):
                self.assertAlmostEqual(
                    getattr(estimate, name),
                    getattr(reference, name),
                    delta=1e-10 * abs(getattr(reference, name)),
                )
        return estimate

    def test_input_reference(self) -> None:
        """Input side, variable lengths, padding, a mask and an empty sequence: A_LW
        and the stored estimate equal the reference, centred about the weighted mean
        ā (A not assumed centred, the default) or not (assumed centred, with the
        fourth moment sum_n nu_n^2 ||ā_n||^4 about the origin)."""
        batches = [self._batch(offset=2.0)]
        for assume_centered in (False, True):
            with self.subTest(assume_centered=assume_centered):
                statistic = self._feed(self._statistic("input", assume_centered), batches)
                self._assert_matches_reference(statistic, batches)

    def test_gradient_reference(self) -> None:
        """Gradient side, with empty sequences (counted in N, with g_n = 0): assumed
        centred, B_LW = LW(B; N, N, sum_n ||g_n||^4); not assumed centred,
        B_LW = LW(B - ĝ ĝ^T) + ĝ ĝ^T, the empty sequences counting as g_n = 0 in ĝ
        and in the fourth moment."""
        batches = [self._batch(self.GRADIENT_LENGTHS, offset=0.5)]
        for assume_centered in (True, False):
            with self.subTest(assume_centered=assume_centered):
                statistic = self._feed(
                    self._statistic("gradient", assume_centered), batches
                )
                self.assertEqual(statistic.samples, len(self.GRADIENT_LENGTHS))
                estimate = self._assert_matches_reference(statistic, batches)
                self.assertEqual(estimate.effective_samples, len(self.GRADIENT_LENGTHS))

    def test_accumulation(self) -> None:
        """On both sides, centred or not, several batches give the same estimate as
        their concatenation, whose shift differs."""
        batches = self._random_batches(3, 10, offset=5.0)
        whole = [
            (
                torch.cat([x for x, _ in batches]),
                torch.cat([mask for _, mask in batches]),
            )
        ]
        for side in ("input", "gradient"):
            for assume_centered in (False, True):
                with self.subTest(side=side, assume_centered=assume_centered):
                    expected = self._feed(
                        self._statistic(side, assume_centered), whole
                    ).estimate("ledoit_wolf")
                    statistic = self._feed(
                        self._statistic(side, assume_centered), batches
                    )
                    self.assertAllClose(
                        statistic.estimate("ledoit_wolf"),
                        expected,
                        atol=1e-10,
                        rtol=1e-10,
                    )

    def test_memory(self) -> None:
        """The d x d sum Q of the moments is only kept when the samples are not
        assumed centred: the fourth moment about the origin does not need it."""
        for side in ("input", "gradient"):
            for assume_centered in (False, True):
                with self.subTest(side=side, assume_centered=assume_centered):
                    statistic = self._feed(
                        self._statistic(side, assume_centered), [self._batch()]
                    )
                    assert statistic._moments is not None
                    self.assertEqual(
                        statistic._moments.sum_outer_products is None, assume_centered
                    )

    def test_input_properties(self) -> None:
        """A_LW keeps the trace of A, and its smallest eigenvalue is at least
        tau * lambda, where lambda = tr(A_c) / d is the stored mean eigenvalue, for
        the centred factor A_c = A - ā ā^T."""
        batches = [self._batch(offset=2.0)]
        statistic = self._feed(self._statistic("input"), batches)
        factor = statistic()
        shrunk = statistic.estimate("ledoit_wolf")
        estimate = statistic.last_ledoit_wolf
        assert estimate is not None
        u, lengths = self._sums(batches)
        mean = lengths @ u / lengths.square().sum()  # sum R_n^2 ā_n / sum R_n^2
        centred_trace = float((factor - torch.outer(mean, mean)).trace())
        self.assertAlmostEqual(
            estimate.mean_eigenvalue, centred_trace / self.D, delta=1e-12
        )
        self.assertAlmostEqual(float(shrunk.trace()), float(factor.trace()), delta=1e-10)
        smallest = float(torch.linalg.eigvalsh(shrunk).min())
        self.assertGreater(estimate.intensity, 0.0)
        self.assertGreaterEqual(
            smallest, estimate.intensity * estimate.mean_eigenvalue * (1 - 1e-10)
        )

    def test_centring_matters(self) -> None:
        """With a large mean (50, against column scales of 0.2 to 3), the rank-one
        mean dominates the dispersion of the uncentred A: assuming A centred gives a
        LW intensity of about 0, while not assuming it keeps an intensity clearly
        above 0."""
        batches = self._random_batches(4, 100, offset=50.0)
        intensities = {}
        for assume_centered in (False, True):
            statistic = self._feed(self._statistic("input", assume_centered), batches)
            statistic.estimate("ledoit_wolf")
            assert statistic.last_ledoit_wolf is not None
            intensities[assume_centered] = statistic.last_ledoit_wolf.intensity
        self.assertGreater(intensities[False], 1e-2)
        self.assertLess(intensities[True], 1e-3 * intensities[False])

    def test_float32_large_mean(self) -> None:
        """float32 updates, no accumulation dtype, a mean of 50 (against column
        scales of 0.2 to 3), 4 batches of 100 sequences, A not assumed centred: the
        moments are accumulated about the shift, and the intensity is within 1e-3
        (relative) of the float64 reference."""
        batches = self._random_batches(4, 100, offset=50.0)
        reference, _ = self._reference(batches, "input", centred=True)
        self.assertGreater(reference.intensity, 0.0)
        self.assertLess(reference.intensity, 1.0)
        statistic = self._feed(self._statistic("input"), batches, dtype=torch.float32)
        shrunk = statistic.estimate("ledoit_wolf")
        self.assertEqual(shrunk.dtype, torch.float32)
        assert statistic.last_ledoit_wolf is not None
        intensity = statistic.last_ledoit_wolf.intensity
        self.assertLess(abs(intensity / reference.intensity - 1), 1e-3)

    def test_moments_dtype(self) -> None:
        """The moments are in the accumulation dtype if one is set, otherwise in the
        dtype of the updates promoted to at least float32. With float16 updates and
        lengths of 20, nu_n^2 = R_n^4 = 1.6e5 overflows float16, but not the
        moments: the estimate is finite, in float16."""
        x, mask = self._batch(lengths=(20, 20, 12), offset=1.0)
        for side in ("input", "gradient"):
            for update_dtype, accumulation_dtype, moment_dtype in (
                (torch.float16, None, torch.float32),
                (torch.float32, None, torch.float32),
                (torch.float16, torch.float64, torch.float64),
            ):
                with self.subTest(
                    side=side, update=update_dtype, accumulation=accumulation_dtype
                ):
                    statistic = self._statistic(side)
                    statistic.init(accumulation_dtype)
                    self._feed(statistic, [(x, mask)], dtype=update_dtype)
                    assert statistic._moments is not None
                    self.assertEqual(statistic._moments.sum_vectors.dtype, moment_dtype)
                    shrunk = statistic.estimate("ledoit_wolf")
                    self.assertEqual(shrunk.dtype, update_dtype)
                    self.assertTrue(torch.isfinite(shrunk).all())

    def test_errors(self) -> None:
        """estimate("ledoit_wolf") raises ValueError in the cases of __call__:
        before any update, and on the input side while no valid position has been
        seen."""
        for side in ("input", "gradient"):
            with self.subTest(side=side):
                with self.assertRaises(ValueError):
                    self._statistic(side).estimate("ledoit_wolf")
        empty = self._batch(lengths=(0, 0))
        statistic = self._feed(self._statistic("input"), [empty])
        with self.assertRaises(ValueError):
            statistic.estimate("ledoit_wolf")

    def test_bookkeeping(self) -> None:
        """Every call to estimate clears last_ledoit_wolf before setting it, so a
        fixed intensity leaves None; reset (hence init) clears the moments and the
        stored estimate, and the next estimate is the one of the new batch only."""
        old, new = self._batch(offset=10.0), self._batch(lengths=(3, 1, 5, 2))
        statistic = self._feed(self._statistic("input"), [old])
        statistic.estimate("ledoit_wolf")
        self.assertIsNotNone(statistic.last_ledoit_wolf)
        statistic.estimate(0.5)
        self.assertIsNone(statistic.last_ledoit_wolf)
        statistic.estimate("ledoit_wolf")
        statistic.init()
        self.assertIsNone(statistic._moments)
        self.assertIsNone(statistic.last_ledoit_wolf)
        self._feed(statistic, [new])
        self._assert_matches_reference(statistic, [new])

    def test_count_samples_false(self) -> None:
        """After an update with count_samples=False (e.g. a second backward pass of
        the true Fisher), the Ledoit-Wolf estimate raises ValueError on both sides,
        a fixed intensity still works, and init makes the Ledoit-Wolf estimate
        available again."""
        batch = self._batch(self.GRADIENT_LENGTHS)
        for side in ("input", "gradient"):
            with self.subTest(side=side):
                statistic = self._feed(self._statistic(side), [batch])
                self._feed(
                    statistic, [self._batch(self.GRADIENT_LENGTHS)], count_samples=False
                )
                with self.assertRaises(ValueError):
                    statistic.estimate("ledoit_wolf")
                self.assertAllClose(
                    statistic.estimate(0.5), fixed_shrinkage(statistic(), 0.5)
                )
                statistic.init()
                self._feed(statistic, [batch])
                self._assert_matches_reference(statistic, [batch])

    def test_zero_gradients(self) -> None:
        """B = 0: the intensity is 0 and the estimate is 0, without NaN, assumed
        centred or not."""
        x = torch.zeros(3, 4, self.D, dtype=torch.float64, device=self.device)
        for assume_centered in (False, True):
            with self.subTest(assume_centered=assume_centered):
                statistic = self._feed(
                    self._statistic("gradient", assume_centered),
                    [(x, torch.ones(3, 4, dtype=torch.bool, device=self.device))],
                )
                shrunk = statistic.estimate("ledoit_wolf")
                assert statistic.last_ledoit_wolf is not None
                self.assertEqual(statistic.last_ledoit_wolf.intensity, 0.0)
                self.assertTrue(torch.equal(shrunk, torch.zeros_like(shrunk)))

    def test_invalid_options(self) -> None:
        """An unknown string or a float outside [0, 1] raises ValueError."""
        statistic = self._feed(self._statistic("input"), [self._batch()])
        for shrinkage in ("unknown", -0.5, 2.0):
            with self.subTest(shrinkage=shrinkage):
                with self.assertRaises(ValueError):
                    statistic.estimate(shrinkage)  # type: ignore[arg-type]


if __name__ == "__main__":
    from unittest import main

    main()
