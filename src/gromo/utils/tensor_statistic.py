from collections.abc import Callable
from typing import Any, Literal

import numpy as np
import torch

from gromo.utils.kfac import KFACVariant
from gromo.utils.shrinkage import (
    LedoitWolfEstimate,
    ReduceMoments,
    ShrinkageOption,
    check_shrinkage,
    fixed_shrinkage,
    reduce_fourth_moment,
    weighted_ledoit_wolf,
)
from gromo.utils.utils import global_device, sum_positions


class TensorStatistic:
    """
    Class to store a tensor statistic and update it with a given function.
    A tensor statistic is a tensor that is an average of a given tensor over
    multiple samples. It is typically computed by batch.

    When computing the new source data, the tensor statistic should be
    informed that it is not updated. Then the update function should be called
    to update the tensor statistic.

    Example:
        We want to compute the average of a set of tensors of shape (2, 3) in data
        loader `data_loader`. We can use the following code:

            ```python
            tensor_statistic = TensorStatistic(
                shape=(2, 3),
                update_function=lambda data: (data.sum(dim=0), data.size(0)),
                name="Average",
            )
            for data_batch in data_loader:
                tensor_statistic.updated = False
                tensor_statistic.update(data_batch)

            print(tensor_statistic())
            ```

    Parameters
    ----------
    shape: tuple[int, ...] | None
        shape of the tensor to compute, if None use the shape of the first update
    update_function: Callable[[Any], tuple[torch.Tensor, int]] | Callable[[], tuple[torch.Tensor, int]]
        function to update the tensor
    device : torch.device | str | None
        default device, by default None
    name: str | None
        used for debugging, by default None
    """

    def __init__(
        self,
        shape: tuple[int, ...] | None,
        update_function: (
            Callable[[Any], tuple[torch.Tensor, int]]
            | Callable[[], tuple[torch.Tensor, int]]
        ),
        device: torch.device | str | None = None,
        name: str | None = None,
    ) -> None:
        assert shape is None or all(
            i >= 0 and isinstance(i, (int, np.int64))
            for i in shape  # type: ignore
        ), f"The shape must be a tuple of positive integers. {type(shape)}, {shape}"
        self._shape = shape
        self._update_function = update_function
        self.name = name if name is not None else "TensorStatistic"
        self._tensor: torch.Tensor | None = None
        self.samples = 0
        self.updated = True
        self.device = device if device else global_device()
        # dtype of the running sum (None: the dtype of the updates), and the dtype of
        # the updates, in which the average is handed back
        self._accumulation_dtype: torch.dtype | None = None
        self._update_dtype: torch.dtype | None = None

    def __str__(self):
        return f"{self.name} tensor of shape {self._shape} with {self.samples} samples"

    @property
    def dtype(self) -> torch.dtype | None:
        """Dtype the statistic is accumulated in, None before the first update.

        Without an accumulation dtype (see `init`), it is the dtype of the updates,
        which bounds the precision of the statistic, even when the averaged tensor
        is later cast to a more precise one. With one, the running sum is kept in
        that dtype and the average is rounded once to the dtype of the updates.

        Returns
        -------
        torch.dtype | None
            dtype of the accumulated tensor
        """
        return None if self._tensor is None else self._tensor.dtype

    @torch.no_grad()
    def update(
        self, count_samples: bool = True, **kwargs: Any
    ) -> tuple[torch.Tensor, int] | None:
        """Update tensor based on update_function

        Parameters
        ----------
        count_samples : bool
            if False, accumulate the update tensor without increasing the
            sample counter. Used when several updates are computed from the
            same samples (e.g. one backward pass per class for the true
            Fisher) and should be averaged as a single-pass contribution.
        **kwargs : Any

        Returns
        -------
        tuple[torch.Tensor, int] | None
            the update tensor, number of samples used to compute the update
        """
        if self.updated is False:
            update, nb_sample = self._update_function(**kwargs)  # type: ignore
            if not count_samples:
                nb_sample = 0
            assert (self._shape is None or self._shape == update.size()) and (
                self._tensor is None or self._tensor.size() == update.size()
            ), (
                f"The update tensor has a different size than the tensor statistic "
                f"{self.name} : {self._shape=}, {update.size()=}, "
                f"{None if self._tensor is None else self._tensor.size()=}"
            )
            if self._tensor is None:
                self._update_dtype = update.dtype
                self._tensor = (
                    update
                    if self._accumulation_dtype is None
                    else update.to(self._accumulation_dtype)
                )
            else:
                self._tensor += update
            self.samples += nb_sample
            self.updated = True
            return update, nb_sample

    def init(self, accumulation_dtype: torch.dtype | None = None) -> None:
        """Reset the tensor and choose the dtype of the running sum

        Parameters
        ----------
        accumulation_dtype : torch.dtype | None
            dtype in which the updates are summed, e.g. ``torch.float64`` so that
            the rounding of a long accumulation does not degrade the statistic.
            The average is still returned in the dtype of the updates. None sums
            in the dtype of the updates.
        """
        self.reset()
        self._accumulation_dtype = accumulation_dtype

    def reset(self):
        """Reset the tensor"""
        self._tensor = None
        self.samples = 0
        self._update_dtype = None

    def __call__(self) -> torch.Tensor:
        """Get the average of the precomputed tensor over the number of samples

        Returns
        -------
        torch.Tensor
            averaged tensor, in the dtype of the updates

        Raises
        ------
        ValueError
            if the tensor has not been computed
        """
        if self.samples == 0:
            raise ValueError("The tensor statistic has not been computed.")
        else:
            assert self._tensor is not None, (
                "If the number of samples is not zero the tensor should not be None."
            )
            average = self._tensor / self.samples
            # _update_dtype is set with the first update, so whenever _tensor is
            if self._accumulation_dtype is not None and self._update_dtype is not None:
                average = average.to(self._update_dtype)
            return average

    def estimate(self, shrinkage: ShrinkageOption = 0.0) -> torch.Tensor:
        """Get the average, shrunk towards the multiple of the identity of same trace.

        Parameters
        ----------
        shrinkage: ShrinkageOption
            0.0, by default, for the average ``self()`` itself; a float in (0, 1] for
            `fixed_shrinkage` of the average with this intensity; ``"ledoit_wolf"``
            for the Ledoit-Wolf estimate of the intensity, which needs per-sequence
            samples and is only available for a `KroneckerFactorStatistic`

        Returns
        -------
        torch.Tensor
            the shrunk average, in the dtype of the updates

        Raises
        ------
        ValueError
            if the option is invalid (see `check_shrinkage`), if it is
            ``"ledoit_wolf"``, or if the statistic has not been computed
        """
        check_shrinkage(shrinkage)
        if isinstance(shrinkage, str):
            raise ValueError(
                f"The Ledoit-Wolf shrinkage needs per-sequence samples, which the "
                f"statistic {self.name} does not keep: set a K-FAC variant (see "
                f"GrowingModule.set_kfac_variant)."
            )
        if shrinkage == 0:
            return self()
        return fixed_shrinkage(self(), shrinkage)


class KroneckerFactorStatistic(TensorStatistic):
    """
    Kronecker factor A or B of a K-FAC variant, accumulated over batches.

    It replaces the `TensorStatistic` of the input second moment S (input side) or of
    the gradient second moment E (gradient side) of a layer. A batch has N
    sequences; sequence n has R_n valid positions, given by the position mask. At
    position m, a_{n,m} is the input of the layer (bias column included) and g_{n,m}
    the gradient of the loss with respect to its pre-activation. With the means over
    the valid positions x̄_n = (sum_m x_{n,m}) / R_n, rho_n = ``variant.rho(R_n)``
    and the weights omega_n of the side (see `KFACVariant`), the factors are::

        A = sum_n omega_n ā_n ā_n^T / D_A,    D_A = sum_n omega_n (count-weighted),
        B = sum_n omega_n ḡ_n ḡ_n^T / N,

    the sums running over every batch accumulated. For K-FAC-reduce with
    count-weighted lengths, with u_n = sum_m a_{n,m} and g_n = sum_m g_{n,m}::

        A = sum_n u_n u_n^T / sum_n R_n^2,    B = sum_n g_n g_n^T / N.

    **Samples.** Each factor is the weighted second moment of one sample x_n per
    sequence, with a weight nu_n, divided by a denominator D::

        F = sum_n nu_n x_n x_n^T / D,

    - input side: x_n = ā_n and nu_n = omega_n, for the sequences with a valid
      position (a sequence without valid position has no sample), and D = D_A;
    - gradient side: x_n = sqrt(omega_n) ḡ_n (= g_n here) and nu_n = 1, for each of
      the N sequences (x_n = 0 for a sequence without valid position), and D = N.

    For K-FAC-reduce with count-weighted lengths, sum_n nu_n = D on both sides
    (when every update is counted): the factor is the nu-weighted mean of the
    x_n x_n^T, the form the Ledoit-Wolf estimate below assumes. The side only
    chooses the samples and D: the rest of this class treats both sides alike.

    **Shift.** The sums are accumulated about a shift s::

        W_0 = sum_n nu_n,    w_1 = sum_n nu_n (x_n - s),
        W_2 = sum_n nu_n (x_n - s)(x_n - s)^T,

    and the numerator is recovered exactly, for any s, by::

        sum_n nu_n x_n x_n^T = W_2 + w_1 s^T + s w_1^T + W_0 s s^T.

    **assume_centered.** With ``assume_centered=False``, the samples are not
    assumed to be centred: s is the weighted mean sum nu_n x_n / sum nu_n of the
    first update with a sample, which keeps the sums close to zero mean, and the
    Ledoit-Wolf estimate shrinks the centred factor. With ``assume_centered=True``,
    the samples are assumed to have a mean close to zero: s = 0, and the Ledoit-Wolf
    estimate shrinks the factor as it is. The factor itself, ``self()``, is the
    uncentred one in both cases. Set ``assume_centered`` before the first update.

    The number of samples `samples` is N, the number of sequences, as for
    `TensorStatistic`.

    **Ledoit-Wolf shrinkage** (``estimate("ledoit_wolf")``, see
    `gromo.utils.shrinkage.weighted_ledoit_wolf`, written LW below). With the mean
    m = s + w_1 / W_0 of the samples, M = sum_n nu_n x_n x_n^T / W_0 and the centred
    matrix C = (W_2 - w_1 w_1^T / W_0) / W_0 = M - m m^T, the estimate is::

        assume_centered=False:  F_LW = (W_0 / D) (LW(C) + m m^T),
        assume_centered=True:   F_LW = (W_0 / D) LW(M),

    LW using the weighted fourth moment sum_n nu_n^2 ||x_n - m||^4, or
    sum_n nu_n^2 ||x_n||^4 when assumed centred. The scale W_0 / D is 1 for
    K-FAC-reduce with count-weighted lengths. With ā the omega-weighted mean of the
    ā_n, A_c = A - ā ā^T and ĝ = sum_n g_n / N, this gives::

        A_LW = LW(A_c) + ā ā^T       (A not assumed centred),
        B_LW = LW(B)                 (B assumed centred),
        B_LW = LW(B - ĝ ĝ^T) + ĝ ĝ^T  (B not assumed centred).

    A_LW keeps the trace of A, and its smallest eigenvalue is at least
    tau tr(A_c) / d, tau being the intensity. Centring matters for A: the large mean
    of the inputs (the column of ones of the bias, non-centred features) would
    otherwise dominate the dispersion of the samples, and LW would barely shrink.
    `GrowingModule.set_kfac_variant` chooses ``assume_centered`` for each factor.

    The moments of LW, a `ReduceMoments` of the x_n - s with the weights nu_n, are
    accumulated by `update` whatever the shrinkage chosen later, as the shrinkage is
    chosen after the pass over the data. Their d x d sum, which doubles the memory
    of the factor, is only kept when not assumed centred: the fourth moment about
    the origin does not need it. Their dtype is the accumulation dtype if one is
    set, otherwise the dtype of the updates promoted to at least float32, as the
    terms grow like R_n^4.

    The Ledoit-Wolf estimate is not available after an update with
    ``count_samples=False`` (e.g. the true Fisher of more than two classes, one
    backward pass per class): the sample of a sequence then spans several updates,
    which the moments, accumulated update by update, do not capture.

    For logging, the attribute ``last_ledoit_wolf`` holds the `LedoitWolfEstimate`
    of the last call to ``estimate("ledoit_wolf")``: the result of LW for the
    matrix shrunk, C or M, so its ``matrix`` is LW(C) or LW(M), not the factor
    returned. Every call to `estimate` clears it first, and so does `reset`.

    Parameters
    ----------
    variant: KFACVariant
        K-FAC variant giving rho_n, the weights and the denominator of A
    side: Literal["input", "gradient"]
        factor computed: A for ``"input"``, B for ``"gradient"``
    positions_function: Callable[[], torch.Tensor]
        function returning the tensor of the current batch, of shape (N, *, d): the
        input of the layer on the input side, the gradient of the loss with respect
        to the pre-activation on the gradient side. Use a bound method of the module
        rather than a closure, so that ``copy.deepcopy`` binds it to the copy.
    assume_centered: bool
        if True, the samples are assumed centred: the sums are accumulated about
        s = 0 and the Ledoit-Wolf estimate shrinks the factor as it is. If False,
        by default, they are accumulated about the weighted mean of the first
        update with a sample, and the Ledoit-Wolf estimate shrinks the centred
        factor and adds the mean back.
    device: torch.device | str | None
        default device, by default None
    name: str | None
        used for debugging, by default None

    Raises
    ------
    ValueError
        if the side is neither ``"input"`` nor ``"gradient"``
    """

    def __init__(
        self,
        variant: KFACVariant,
        side: Literal["input", "gradient"],
        positions_function: Callable[[], torch.Tensor],
        assume_centered: bool = False,
        device: torch.device | str | None = None,
        name: str | None = None,
    ) -> None:
        if side not in ("input", "gradient"):
            raise ValueError(f"The side must be 'input' or 'gradient', got {side!r}.")
        # `update` is overridden: it reads the positions with `_read_positions`.
        super().__init__(
            None,
            update_function=self._read_positions,
            device=device,
            name=name if name is not None else "KroneckerFactorStatistic",
        )
        self.variant = variant
        self.side = side
        self.assume_centered = assume_centered
        self._positions_function = positions_function
        # s, in the dtype of the updates: set by the first update with a sample
        # unless assume_centered (None means s = 0), cleared by reset
        self._shift: torch.Tensor | None = None
        self._weight_sum: torch.Tensor | None = None  # W_0
        self._first_moment: torch.Tensor | None = None  # w_1
        # moments of the Ledoit-Wolf samples x_n - s, with Q unless assume_centered
        self._moments: ReduceMoments | None = None
        # False after an update with count_samples=False
        self._ledoit_wolf_available = True
        self.last_ledoit_wolf: LedoitWolfEstimate | None = None

    def __str__(self) -> str:
        return (
            f"{self.name} Kronecker factor ({self.side} side of {self.variant}) "
            f"with {self.samples} samples"
        )

    def _read_positions(self) -> tuple[torch.Tensor, int]:
        """Read the tensor of the current batch.

        Returns
        -------
        torch.Tensor
            tensor of shape (N, *, d) returned by the positions function
        int
            number of sequences N
        """
        positions = self._positions_function()
        return positions, positions.shape[0]

    @torch.no_grad()
    def update(self, count_samples: bool = True, **kwargs: Any) -> None:
        """Add the current batch to the factor.

        Does nothing when `updated` is True. Otherwise, adds the samples of the
        batch to W_0, w_1, W_2 and the moments of the Ledoit-Wolf estimate, adds N
        to `samples` when ``count_samples`` is True, and sets `updated` to True.
        Unless ``assume_centered``, the first batch with a sample sets the shift.

        Parameters
        ----------
        count_samples : bool
            if False, accumulate the batch without increasing the sample counter
            (see `TensorStatistic.update`). It makes the Ledoit-Wolf estimate
            unavailable until the next `reset`.
        **kwargs : Any
            ``position_mask``, the mask of the valid positions, of shape
            ``positions.shape[:-1]`` (see `gromo.utils.utils.sum_positions`), by
            default None (every position is valid). No other keyword is accepted.

        Raises
        ------
        TypeError
            if a keyword other than ``position_mask`` is given
        """
        position_mask = kwargs.pop("position_mask", None)
        if kwargs:
            raise TypeError(
                f"{type(self).__name__}.update got unexpected keyword arguments "
                f"{sorted(kwargs)}, only position_mask is accepted."
            )
        if self.updated:
            return
        positions, n_sequences = self._read_positions()
        samples, weights = self._samples(*sum_positions(positions, position_mask))
        if not self.assume_centered and self._shift is None and samples.shape[0] > 0:
            self._shift = weights @ samples / weights.sum()
        centred = samples if self._shift is None else samples - self._shift
        weighted = weights.unsqueeze(1) * centred
        self._accumulate(weights.sum(), weighted.sum(dim=0), weighted.T @ centred)
        self._accumulate_moments(centred, weights)
        if count_samples:
            self.samples += n_sequences
        else:
            self._ledoit_wolf_available = False
        self.updated = True

    def _samples(
        self, sums: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Samples x_n of a batch and their weights nu_n (see the class docstring).

        This is the only place, with the denominator D, where the two sides differ.
        Every sample returned has a positive weight.

        Parameters
        ----------
        sums: torch.Tensor
            sums u_n over the valid positions, of shape (N, d)
        lengths: torch.Tensor
            numbers of valid positions R_n, of shape (N,)

        Returns
        -------
        torch.Tensor
            input side: the means ā_n of the sequences with a valid position;
            gradient side: sqrt(omega_n) ḡ_n for every sequence, 0 without valid
            position. Of shape (n, d), in the dtype of the updates.
        torch.Tensor
            input side: nu_n = omega_n; gradient side: nu_n = 1. Of shape (n,).
        """
        rho = self.variant.rho(lengths)
        if self.side == "input":
            valid = lengths > 0
            means = sums[valid] / lengths[valid].unsqueeze(1)
            return means, self.variant.input_weights(rho[valid])
        # sqrt(omega_n) ḡ_n = (sqrt(omega_n) / R_n) u_n, and u_n = 0 when R_n = 0
        scale = self.variant.gradient_weights(rho).sqrt() / lengths.clamp_min(1)
        return sums * scale.unsqueeze(1), torch.ones_like(lengths)

    def _accumulate_moments(self, centred: torch.Tensor, weights: torch.Tensor) -> None:
        """Add the samples of a batch to the moments of the Ledoit-Wolf estimate.

        The moments are created at the first update, on its device, without Q when
        ``assume_centered``. Their dtype is the accumulation dtype if one is set,
        otherwise the dtype of the updates promoted to at least float32; the
        samples and the weights are cast to it before the terms are computed.

        Parameters
        ----------
        centred: torch.Tensor
            samples x_n - s (x_n while there is no shift), of shape (n, d)
        weights: torch.Tensor
            weights nu_n, of shape (n,)
        """
        if self._moments is None:
            dtype = self._accumulation_dtype or torch.promote_types(
                centred.dtype, torch.float32
            )
            self._moments = ReduceMoments.zeros(
                centred.shape[1],
                dtype=dtype,
                device=centred.device,
                outer_products=not self.assume_centered,
            )
        dtype = self._moments.sum_vectors.dtype
        self._moments.add(centred.to(dtype), weights.to(dtype))

    def _accumulate(
        self,
        weight_sum: torch.Tensor,
        first_moment: torch.Tensor,
        second_moment: torch.Tensor,
    ) -> None:
        """Add the terms of a batch to W_0, w_1 and W_2.

        Parameters
        ----------
        weight_sum: torch.Tensor
            term of W_0, a scalar
        first_moment: torch.Tensor
            term of w_1, of shape (d,)
        second_moment: torch.Tensor
            term of W_2, of shape (d, d)
        """
        if self._tensor is None:
            self._update_dtype = second_moment.dtype
            dtype = (
                second_moment.dtype
                if self._accumulation_dtype is None
                else self._accumulation_dtype
            )
            self._weight_sum = weight_sum.to(dtype)
            self._first_moment = first_moment.to(dtype)
            self._tensor = second_moment.to(dtype)
        else:
            assert self._weight_sum is not None and self._first_moment is not None
            self._weight_sum += weight_sum
            self._first_moment += first_moment
            self._tensor += second_moment

    def _second_moment(self) -> torch.Tensor:
        """Numerator sum_n omega_n x̄_n x̄_n^T, in the accumulation dtype.

        Returns
        -------
        torch.Tensor
            W_2 + w_1 s^T + s w_1^T + W_0 s s^T, of shape (d, d)
        """
        assert (
            self._tensor is not None
            and self._first_moment is not None
            and self._weight_sum is not None
        )
        if self._shift is None:
            return self._tensor
        shift = self._shift.to(self._tensor.dtype)
        cross = torch.outer(self._first_moment, shift)
        return (
            self._tensor + cross + cross.T + self._weight_sum * torch.outer(shift, shift)
        )

    def _denominator(self) -> torch.Tensor | int:
        """Denominator of the factor: D_A on the input side, N on the gradient side.

        Returns
        -------
        torch.Tensor | int
            the denominator, positive

        Raises
        ------
        ValueError
            if no sample has been counted, or, on the input side, if no valid
            position has been seen
        """
        if self.samples == 0:
            raise ValueError(f"The Kronecker factor {self.name} has not been computed.")
        if self.side == "gradient":
            return self.samples
        assert self._weight_sum is not None
        denominator = self.variant.input_denominator(self._weight_sum, self.samples)
        if denominator == 0:
            raise ValueError(
                f"The Kronecker factor {self.name} has no valid position yet."
            )
        return denominator

    def __call__(self) -> torch.Tensor:
        """Get the factor A (input side) or B (gradient side).

        It raises ValueError if no sample has been counted, or, on the input side,
        if no valid position has been seen (see `_denominator`).

        Returns
        -------
        torch.Tensor
            the factor, of shape (d, d), in the dtype of the updates
        """
        denominator = self._denominator()
        assert self._update_dtype is not None
        return (self._second_moment() / denominator).to(self._update_dtype)

    def estimate(self, shrinkage: ShrinkageOption = 0.0) -> torch.Tensor:
        """Get the factor, shrunk towards the multiple of the identity of same trace.

        It raises ValueError if the option is invalid (see `check_shrinkage`), in
        the cases where `__call__` raises, or for ``"ledoit_wolf"`` after an update
        with ``count_samples=False``.

        Parameters
        ----------
        shrinkage: ShrinkageOption
            0.0, by default, for the factor ``self()`` itself; a float in (0, 1] for
            `fixed_shrinkage` of the factor with this intensity; ``"ledoit_wolf"``
            for the Ledoit-Wolf estimate (see the class docstring), whose
            `LedoitWolfEstimate` is stored in ``last_ledoit_wolf``

        Returns
        -------
        torch.Tensor
            the shrunk factor, of shape (d, d), in the dtype of the updates
        """
        self.last_ledoit_wolf = None
        if shrinkage != "ledoit_wolf":
            return super().estimate(shrinkage)
        self.last_ledoit_wolf, factor = self._ledoit_wolf()
        return factor

    def _ledoit_wolf(self) -> tuple[LedoitWolfEstimate, torch.Tensor]:
        """Ledoit-Wolf estimate of the factor (see the class docstring).

        The matrices are computed in the accumulation dtype, the scalars of LW in
        float64, and the factor is returned in the dtype of the updates.

        Returns
        -------
        LedoitWolfEstimate
            result of LW for the matrix shrunk, C or M
        torch.Tensor
            the shrunk factor, of shape (d, d), in the dtype of the updates

        Raises
        ------
        ValueError
            in the cases where `__call__` raises, or after an update with
            ``count_samples=False``
        """
        denominator = self._denominator()
        if not self._ledoit_wolf_available:
            raise ValueError(
                f"The Ledoit-Wolf estimate of the Kronecker factor {self.name} is not "
                f"available after an update with count_samples=False (e.g. the true "
                f"Fisher of more than two classes)."
            )
        assert (
            self._tensor is not None
            and self._weight_sum is not None
            and self._first_moment is not None
            and self._moments is not None
            and self._update_dtype is not None
        )
        moments = self._moments
        weight_sum = self._weight_sum  # W_0 = sum_n nu_n
        if self.assume_centered:
            # s = 0: M and the fourth moment about the origin, s_4
            matrix = self._second_moment() / weight_sum
            fourth_moment = float(moments.sum_fourth_powers)
            mean = None
        else:
            assert self._shift is not None  # set by the first sample, as W_0 > 0
            centre = self._first_moment / weight_sum  # m - s
            # C = sum_n nu_n (x_n - m)(x_n - m)^T / W_0 = (W_2 - w_1 w_1^T / W_0) / W_0
            matrix = (self._tensor - torch.outer(self._first_moment, centre)) / weight_sum
            fourth_moment = reduce_fourth_moment(moments, centre)
            mean = self._shift.to(centre.dtype) + centre
        estimate = weighted_ledoit_wolf(
            matrix,
            sum_weights=float(moments.sum_weights),
            sum_squared_weights=float(moments.sum_squared_weights),
            weighted_fourth_moment=fourth_moment,
        )
        factor = estimate.matrix
        if mean is not None:
            factor = factor + torch.outer(mean, mean)
        factor = factor * (weight_sum / denominator)
        return estimate, factor.to(self._update_dtype)

    def reset(self) -> None:
        """Reset the sums, the shift and the Ledoit-Wolf state.

        The Ledoit-Wolf state is the moments, the unavailability mark and
        `last_ledoit_wolf`. The accumulation dtype is kept.
        """
        super().reset()
        self._shift = None
        self._weight_sum = None
        self._first_moment = None
        self._moments = None
        self._ledoit_wolf_available = True
        self.last_ledoit_wolf = None


class TensorStatiticWithEstimationError(TensorStatistic):
    """
    Extends TensorStatistic with estimated quadratic error.

    Extends TensorStatistic to compute an estimation of the quadratic error of the current
    estimate to the true expectation. This is done by computing the trace of the
    covariance matrix of the random variable averaged on a batch. The trace is computed
    incrementally using a stopping criterion based on a relative precision.

    Note that the precision of the trace computation can be controlled by the user, and
    the true precision of the trace
    will not be guaranteed to be below this value, indeed if trace_precision is set to
    eps, the expected relative precision
    on the trace computation will be of order sqrt(eps).

    Example:
        We want to compute the average of a set of tensors of shape (2, 3) in data
        loader `data_loader`. We can use the following code:

            ```python
            tensor_statistic = TensorStatisticWithEstimationError(
                update_function=lambda data: (data.sum(dim=0), data.size(0)),
                name="Average",
            )
            for data_batch in data_loader:
                tensor_statistic.updated = False
                tensor_statistic.update(data_batch)
                if tensor_statistic.error() < 0.01:
                    break
            print(tensor_statistic())
            print(tensor_statistic.error())
            ```

    Parameters
    ----------
    shape: tuple[int, ...] | None
        shape of the tensor to compute, if None use the shape of the first update
    update_function: Callable[[Any], tuple[torch.Tensor, int]] | Callable[[], tuple[torch.Tensor, int]]
        function to update the tensor and compute the batch covariance
    device : torch.device | str | None
        default device, by default None
    name: str | None
        used for debugging, by default None
    trace_precision: float
        relative precision for the trace computation, default 1e-3
    """

    def __init__(
        self,
        shape: tuple[int, ...] | None,
        update_function: (
            Callable[[Any], tuple[torch.Tensor, int]]
            | Callable[[], tuple[torch.Tensor, int]]
        ),
        device: torch.device | str | None = None,
        name: str | None = None,
        trace_precision: float = 1e-3,
    ) -> None:
        super().__init__(shape, update_function, device, name)
        self._square_norm_sum = 0
        self.trace_precision = trace_precision
        # relative precision stopping criterion for the trace computation
        self._compute_trace = True  # whether to continue computing the trace covariance
        self._batches = 0
        self._trace = None  # trace of the covariance matrix
        # (of the random variable obtain when averaging on a batch)

    def reset(self):
        """Reset the tensor"""
        super().reset()
        self._square_norm_sum = 0
        self._compute_trace = True
        self._batches = 0
        self._trace = None

    def error(self) -> float:
        """
        Returns an estimation of the quadratic error of the current estimate to the true
        expectation.
        If the trace has not been computed accurately enough, NO warning is
        raised and the error estimate may be inaccurate.
        If only one batch has been used to compute the statistic, returns infinity.

        Returns
        -------
        float
            estimation of the quadratic error of the current estimate to the true
            expectation
        """
        assert self._trace is not None, "The trace has not been computed yet."
        if self._batches == 1:
            return float("inf")
        return self._trace / self._batches

    @torch.no_grad()
    def update(
        self, count_samples: bool = True, **kwargs: Any
    ) -> tuple[torch.Tensor, int] | None:
        """Update tensor based on update_function

        Parameters
        ----------
        count_samples : bool
            if False, accumulate the update tensor without increasing the
            sample counter (see TensorStatistic.update) and without treating
            this call as a new batch for the trace-error estimation below.
        **kwargs : Any

        Returns
        -------
        tuple[torch.Tensor, int] | None
            the update tensor, number of samples used to compute the update
        """
        if self.updated is False:
            update, nb_sample = super().update(count_samples=count_samples, **kwargs)  # type: ignore (we are sure updated is False here)
            assert isinstance(
                self._tensor, torch.Tensor
            )  # self._tensor should not be None here

            if not count_samples:
                return update, nb_sample

            self._batches += 1

            if self._compute_trace:
                self._square_norm_sum += update.pow(2).sum().item() / (nb_sample**2)
                mu_n_norm = self._tensor.pow(2).sum().item() / (self.samples**2)
                trace_covariance = (self._square_norm_sum) / (self._batches) - mu_n_norm
                # trace_covariance := Ê[||X||^2] - ||mu_n||^2
                # where X is the random variable obtained by averaging on a batch
                # and mu_n is the current estimate of the expectation
                if self._trace is not None:
                    delta_trace_covariance = trace_covariance - self._trace
                    if abs(delta_trace_covariance) < self.trace_precision * abs(
                        trace_covariance
                    ):
                        self._compute_trace = False
                self._trace = trace_covariance

            return update, nb_sample
