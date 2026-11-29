from unittest import TestCase, main

import torch
from torch.utils.data import DataLoader, TensorDataset

from gromo.utils.shrinkage import fixed_shrinkage
from gromo.utils.tensor_statistic import (
    TensorStatistic,
    TensorStatiticWithEstimationError,
)
from gromo.utils.utils import reset_device, set_device


class TestTensorStatistic(TestCase):
    _tested_class = TensorStatistic

    def test_mean(self):
        set_device("cpu")
        x = None
        n_samples = 0
        f = lambda: (x.sum(dim=0), x.size(0))  # type: ignore
        tensor_statistic = self._tested_class(
            shape=(2, 3), update_function=f, name="Average"
        )
        tensor_statistic_unshaped = self._tested_class(
            shape=None, update_function=f, name="Average-unshaped"
        )

        for t in [tensor_statistic, tensor_statistic_unshaped]:
            self.assertRaises(ValueError, t)

        tensor_statistic.init()
        tensor_statistic_unshaped.init()
        mean_x = torch.zeros((2, 3))
        for n in [1, 5, 8, 15]:
            x = torch.randn(n, 2, 3)
            n_samples += x.size(0)
            mean_x += x.sum(dim=0)
            for t in [tensor_statistic, tensor_statistic_unshaped]:
                t.updated = False
                t.update()
                self.assertTrue(torch.allclose(t(), mean_x / n_samples))
                self.assertEqual(t.samples, n_samples)

                t.update()
                self.assertTrue(torch.allclose(t(), mean_x / n_samples))
                self.assertEqual(t.samples, n_samples)

        x = torch.zeros(1, 3, 4)
        for t in [tensor_statistic, tensor_statistic_unshaped]:
            t.updated = False
            self.assertRaises(AssertionError, t.update)

            t.reset()
            self.assertIsNone(t._tensor)
            self.assertEqual(t.samples, 0)

    def test_dtype(self):
        """The dtype is that of the accumulated tensor, None before any update."""
        t = self._tested_class(
            shape=None,
            update_function=lambda: (torch.zeros(2, dtype=torch.float64), 1),
        )
        self.assertIsNone(t.dtype)
        t.updated = False
        t.update()
        self.assertEqual(t.dtype, torch.float64)

    def _fed(
        self, updates: list[torch.Tensor], accumulation_dtype: torch.dtype | None = None
    ) -> TensorStatistic:
        """A statistic that received ``updates`` in order, one sample each.

        The statistic keeps its first update as its running sum and adds to it in
        place, so it is fed copies.
        """
        pending = iter([u.clone() for u in updates])
        t = self._tested_class(shape=None, update_function=lambda: (next(pending), 1))
        t.init(accumulation_dtype)
        for _ in updates:
            t.updated = False
            t.update()
        return t

    def test_default_accumulation_dtype(self):
        """Without an override, accumulation uses the update dtype."""
        t = self._fed([torch.ones(1, dtype=torch.bfloat16)])
        self.assertEqual(t.dtype, torch.bfloat16)

    def test_requested_accumulation_dtype(self):
        """An explicit accumulation dtype determines the running sum dtype."""
        t = self._fed([torch.ones(1, dtype=torch.bfloat16)], torch.float64)
        self.assertEqual(t.dtype, torch.float64)

    def test_average_dtype(self):
        """The average retains the update dtype when accumulation uses float64."""
        t = self._fed([torch.ones(1, dtype=torch.bfloat16)], torch.float64)
        self.assertEqual(t().dtype, torch.bfloat16)

    def test_float64_accumulation_keeps_small_updates(self):
        """Float64 accumulation preserves increments lost during bfloat16 accumulation."""
        updates = [
            torch.tensor([value], dtype=torch.bfloat16)
            for value in (1, 2**-9, 2**-9, 2**-9)
        ]
        # At 1, bfloat16 spacing is 2**-7: each increment rounds away.
        for dtype, expected in ((None, 0.25), (torch.float64, 129 / 512)):
            with self.subTest(accumulation_dtype=dtype):
                t = self._fed(updates, dtype)
                torch.testing.assert_close(
                    t(),
                    torch.tensor([expected], dtype=torch.bfloat16),
                    rtol=0,
                    atol=0,
                )

    def test_init_restores_default_accumulation(self):
        """Calling init without a dtype clears a previous accumulation override."""
        t = self._tested_class(
            shape=None,
            update_function=lambda: (torch.ones(1, dtype=torch.bfloat16), 1),
        )
        t.init(torch.float64)
        t.updated = False
        t.update()
        t.init()
        t.updated = False
        t.update()
        self.assertEqual(t.dtype, torch.bfloat16)

    def tearDown(self) -> None:
        reset_device()


class TestTensorStatiticWithEstimationError(TestTensorStatistic):
    _tested_class = TensorStatiticWithEstimationError

    def setUp(self) -> None:
        set_device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(0)

    def test_error(self):
        num_batches = 10
        batch_size = 10
        total_samples = torch.Size((num_batches * batch_size,))
        mean = torch.tensor([3.0, 4.0])
        cov = torch.tensor([[1.0, 0.5], [0.5, 2.0]])

        dist = torch.distributions.MultivariateNormal(mean, covariance_matrix=cov)
        samples = dist.sample(total_samples)
        dataloader = DataLoader(
            TensorDataset(samples), batch_size=batch_size, shuffle=False
        )

        mean_statistic = TensorStatiticWithEstimationError(
            shape=None,
            update_function=lambda x: (x.sum(dim=0), x.size(0)),
            name="Mean with Error",
        )

        self.assertRaises(AssertionError, mean_statistic.error)
        for i, (batch,) in enumerate(dataloader):
            mean_statistic.updated = False
            mean_statistic.update(x=batch)
            if i == 0:
                self.assertEqual(mean_statistic.error(), float("inf"))
        self.assertEqual(mean_statistic.samples, num_batches * batch_size)
        true_error = torch.norm(mean_statistic() - mean).item() ** 2
        self.assertLessEqual(
            true_error, mean_statistic.error() * 3
        )  # this test pass most of the time, but can fail due to randomness
        # (if no seed is set)

        cov_statistic = TensorStatiticWithEstimationError(
            shape=None,
            update_function=lambda x: (
                (x - mean_statistic()).T @ (x - mean_statistic()),
                x.size(0),
            ),
            name="Covariance with Error",
        )

        for (batch,) in dataloader:
            cov_statistic.updated = False
            cov_statistic.update(x=batch)

        true_error = torch.norm(cov_statistic() - cov).item() ** 2
        self.assertLessEqual(
            true_error, cov_statistic.error() * 2
        )  # this test pass most of the time, but can fail due to randomness
        # (if no seed is set)

    def test_update_count_samples_false(self):
        """update(count_samples=False) returns the raw update without
        counting it as a new batch for the trace-error estimate or the
        sample counter."""
        mean_statistic = TensorStatiticWithEstimationError(
            shape=None,
            update_function=lambda x: (x.sum(dim=0), x.size(0)),
            name="Mean with Error",
        )
        x = torch.randn(5, 2)

        mean_statistic.updated = False
        update, nb_sample = mean_statistic.update(x=x, count_samples=False)

        self.assertTrue(torch.allclose(update, x.sum(dim=0)))
        self.assertEqual(nb_sample, 0)
        self.assertEqual(mean_statistic.samples, 0)
        self.assertEqual(mean_statistic._batches, 0)

    def test_stop_trace_computation(self):
        num_batches = 3
        batch_size = 10
        total_samples = torch.Size((num_batches * batch_size,))
        mean = torch.tensor([3.0, 4.0])
        cov = torch.tensor([[1.0, 0.5], [0.5, 2.0]])

        dist = torch.distributions.MultivariateNormal(mean, covariance_matrix=cov)
        samples = dist.sample(total_samples)
        dataloader = DataLoader(
            TensorDataset(samples), batch_size=batch_size, shuffle=False
        )

        mean_statistic = TensorStatiticWithEstimationError(
            shape=None,
            update_function=lambda x: (x.sum(dim=0), x.size(0)),
            name="Mean with Error",
            trace_precision=5.0,
        )

        self.assertRaises(AssertionError, mean_statistic.error)
        for i, (batch,) in enumerate(dataloader):
            mean_statistic.updated = False
            mean_statistic.update(x=batch)

        self.assertFalse(mean_statistic._compute_trace)


class TestTensorStatisticEstimate(TestCase):
    """estimate(shrinkage) of a plain TensorStatistic: the second moment
    S = (1/N) sum_n x_n x_n^T, shrunk with a fixed intensity or not at all."""

    def setUp(self) -> None:
        torch.manual_seed(0)
        x = torch.randn(20, 4, dtype=torch.float64)
        self.statistic = TensorStatistic(
            shape=(4, 4), update_function=lambda: (x.T @ x, x.shape[0]), name="S"
        )
        self.statistic.updated = False
        self.statistic.update()

    def test_no_shrinkage(self):
        """0.0, the default, gives S bit for bit."""
        for estimate in (self.statistic.estimate(), self.statistic.estimate(0.0)):
            self.assertTrue(torch.equal(estimate, self.statistic()))

    def test_fixed_shrinkage(self):
        """A float c in (0, 1] gives fixed_shrinkage(S, c)."""
        for intensity in (0.3, 1.0):
            with self.subTest(intensity=intensity):
                self.assertTrue(
                    torch.equal(
                        self.statistic.estimate(intensity),
                        fixed_shrinkage(self.statistic(), intensity),
                    )
                )

    def test_invalid_options(self):
        """ "ledoit_wolf" (no per-sequence samples), an unknown string and a float
        outside [0, 1] raise ValueError; the message of "ledoit_wolf" points to the
        K-FAC variants."""
        with self.assertRaisesRegex(ValueError, "K-FAC variant"):
            self.statistic.estimate("ledoit_wolf")
        for shrinkage in ("unknown", -0.1, 1.5):
            with self.subTest(shrinkage=shrinkage):
                with self.assertRaises(ValueError):
                    self.statistic.estimate(shrinkage)  # type: ignore[arg-type]

    def test_not_computed(self):
        """Before any update, estimate raises ValueError, as __call__."""
        self.statistic.reset()
        for shrinkage in (0.0, 0.5):
            with self.subTest(shrinkage=shrinkage):
                with self.assertRaises(ValueError):
                    self.statistic.estimate(shrinkage)


if __name__ == "__main__":
    main()
