"""
GrowRA module classes for gromo.

Defines :class:`GrowRALinear` and :class:`GrowRAConv2d`, which wrap
a frozen original layer and add a trainable low-rank adaptation::

    output = original(x) + scaling * B(A(x))

where A and B are growing modules from gromo.  The rank starts at 0 and grows
via the FOGRO pipeline (see :mod:`gromo.growra.container`).

.. note::

    GrowRA modules are primarily designed and tested with ``use_fisher=True``
    in :meth:`~gromo.modules.growing_module.GrowingModule.compute_optimal_updates`.
    Other growth strategies (covariance-based, projection-based, etc.) are
    available but receive less testing in the GrowRA context.
"""

import copy
import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, TypeAlias, cast

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812

from gromo.containers.growing_block import (
    Conv2dGrowingBlock,
    GrowingBlock,
    LinearGrowingBlock,
)
from gromo.modules.conv2d_growing_module import Conv2dGrowingModule
from gromo.modules.growing_module import SupportsExtendedForward
from gromo.modules.linear_growing_module import LinearGrowingModule


#: How a factor's target is reached: one scalar per new rank, or one for the
#: whole factor.  ``joint`` leaves the ranks' relative magnitudes -- and hence
#: the ``sqrt(sigma_i)`` weighting from the SVD -- intact.
Granularity: TypeAlias = Literal["per_rank", "joint"]

#: Default gain, matching ``torch.nn.init.calculate_gain("relu")``.
DEFAULT_GAIN = math.sqrt(2)

#: ``multiplier`` sentinel meaning "resolve against the block's ``lr_init``",
#: which is mutable state on the module rather than a constant.
LR_INIT: Literal["lr_init"] = "lr_init"


@dataclass(frozen=True)
class FactorScaling:
    """How one factor of the new ranks is rescaled.

    A and B are the same operation on a different axis -- the rank is dim 0 of A
    and dim 1 of B -- so one description covers both.  The fan (elements per
    rank: ``fan_in`` for A, ``fan_out`` for B) is read off the tensor rather
    than passed in.

    The target is

    .. code-block:: text

        var(W_ij) = gain**2 * multiplier / fan     when fan_normalized
                  = gain**2 * multiplier           otherwise

    applied as a norm per rank slice, ``||slice|| = sqrt(fan * var)``.

    Attributes
    ----------
    granularity : Granularity
        ``"per_rank"`` normalizes each new rank separately, which forces them all
        to the same magnitude and so discards the ``sqrt(sigma_i)`` weighting the
        SVD produced.  ``"joint"`` applies one scalar to the whole factor and
        meets the same target in the mean, keeping the ranks' relative sizes.
    gain : float
        Squared into the target variance, as ``torch.nn.init.calculate_gain``
        defines it.
    multiplier : float | Literal["lr_init"]
        Multiplies the target variance.  ``"lr_init"`` resolves to the block's
        current learning-rate hint; ``0.0`` zeroes the factor.
    fan_normalized : bool
        Whether the target variance is divided by the fan.  ``False`` fixes the
        per-weight variance; ``True`` fixes the per-rank slice norm, so the
        factor's contribution does not drift as the fan changes.
    """

    granularity: Granularity = "per_rank"
    gain: float = 1.0
    multiplier: float | Literal["lr_init"] = 1.0
    fan_normalized: bool = True


@dataclass(frozen=True)
class GrowRANormalization:
    """How both factors of the new ranks are rescaled, before the merge.

    Attributes
    ----------
    a : FactorScaling
        Defaults to ``var(A_ij) = 1/fan_in`` -- linear Kaiming, there being no
        nonlinearity between A and B.
    b : FactorScaling
        Defaults to ``var(B_ij) = lr_init``, the GrowRA paper Section A.5 rule.
    """

    a: FactorScaling = FactorScaling()
    b: FactorScaling = FactorScaling(multiplier=LR_INIT, fan_normalized=False)


#: What ``apply_change(normalization=...)`` accepts: a :class:`GrowRANormalization`,
#: one of its registered names, any name the base dispatch knows, a callable
#: taking the block, or ``None`` for "keep the magnitudes
#: ``compute_optimal_updates`` produced".
NormalizationSpec: TypeAlias = (
    "GrowRANormalization | str | Callable[[GrowRABlock], None] | None"
)


# Types accepted as the "original layer" for linear GrowRA
_LinearLayerType = nn.Linear | LinearGrowingModule
# Types accepted as the "original layer" for conv GrowRA
_Conv2dLayerType = nn.Conv2d | Conv2dGrowingModule


class Scaling(nn.Module, SupportsExtendedForward):
    """Scale a tensor before residual addition and during extended forward."""

    def __init__(
        self,
        scaling_fn: Callable[[int], float],
        rank_getter: Callable[[], int],
    ) -> None:
        super().__init__()
        self.scaling_fn = scaling_fn
        self.rank_getter = rank_getter

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply scaling to ``x``; returns ``x`` unchanged when rank is 0."""
        scale = 1.0 if self.rank_getter() == 0 else self.get_scaling(self.rank_getter())
        return x * scale

    def get_scaling(self, rank: int) -> float:
        """Return the scaling factor for the given rank."""
        return self.scaling_fn(rank)

    def extended_forward(
        self,
        x: torch.Tensor | None,
        x_ext: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Apply scaling to both ``x`` and ``x_ext`` using at least rank 1."""
        scale = self.get_scaling(max(1, self.rank_getter()))
        if x is not None:
            x = x * scale
        if x_ext is not None:
            x_ext = x_ext * scale
        return x, x_ext


def _deepcopy_growra_module(self, memo: dict):
    """``__deepcopy__`` for GrowRA modules.

    ``deepcopy`` treats callables (lambdas) as atomic, so the ``rank_getter``
    and ``scaling_fn`` stored on ``_scaling`` would still reference the
    *original* module after a plain copy.  This override re-wires them to the
    newly-created copy before returning it.
    """
    cls = self.__class__
    result = cls.__new__(cls)
    memo[id(self)] = result
    for k, v in self.__dict__.items():
        setattr(result, k, copy.deepcopy(v, memo))
    result._scaling.scaling_fn = result.scaling_fn
    result._scaling.rank_getter = lambda: result.rank
    return result


class GrowRABlock(GrowingBlock):
    """Behaviour shared by :class:`GrowRALinear` and :class:`GrowRAConv2d`.

    The two blocks differ only in tensor rank, never in structure.  In both, the
    rank axis is dim 0 of the A factor (``(rank, fan_in, ...)``) and dim 1 of the
    B factor (``(fan_out, rank, ...)``), every remaining axis being a fan axis.
    Reducing "every axis except the rank axis" therefore expresses the paper
    Section A.5 rescale once instead of once per layer type.

    Subclasses provide ``__init__`` and the layer-type-specific weight handling
    (``_compose``, ``_weight_norm``, ``_dora_output``, ``forward``, ``merge``,
    ...); everything that only needs ``first_layer`` / ``second_layer`` lives
    here.
    This is a base class, not a mixin, so that overrides of ``GrowingBlock``
    methods -- ``apply_change`` here, ``normalize_optimal_updates`` later -- are
    genuine overrides with compatible signatures rather than a second, unrelated
    definition of the same name.
    """

    #: Named shorthands for the combinations we actually run.  Anything not
    #: listed here is forwarded to ``GrowingBlock.normalize_optimal_updates``;
    #: anything listed can equally be spelled out as a ``GrowRANormalization``.
    GROWRA_NORMALIZATIONS: ClassVar[dict[str, GrowRANormalization]] = {
        # paper Section A.5: var(A) = 1/fan_in, var(B) = lr_init
        "growra": GrowRANormalization(),
        "growra_joint": GrowRANormalization(
            a=FactorScaling(granularity="joint"),
            b=FactorScaling(
                granularity="joint", multiplier=LR_INIT, fan_normalized=False
            ),
        ),
        # var(B) = gain**2 * lr / fan_out, so ||B col|| = gain * sqrt(lr)
        "growra_joint_gain": GrowRANormalization(
            a=FactorScaling(granularity="joint"),
            b=FactorScaling(granularity="joint", gain=DEFAULT_GAIN, multiplier=LR_INIT),
        ),
        "zero_b": GrowRANormalization(b=FactorScaling(multiplier=0.0)),
        "zero_b_joint": GrowRANormalization(
            a=FactorScaling(granularity="joint"),
            b=FactorScaling(multiplier=0.0),
        ),
    }

    # Set by the subclass ``__init__``; declared here for the methods below.
    lr_init: float
    use_dora: bool
    magnitude: nn.Parameter | None
    scaling_fn: Callable[[int], float]
    _scaling: Scaling
    # The frozen original layer, which the subclasses also alias as ``self.linear``
    # / ``self.conv``.  Narrowed from ``GrowingBlock.downsample: nn.Module`` so
    # that ``weight`` and ``bias`` below resolve to real attributes instead of
    # going through ``nn.Module.__getattr__``.
    downsample: _LinearLayerType | _Conv2dLayerType

    @property
    def weight(self) -> torch.Tensor:
        """Original weight (read-only)."""
        return self.downsample.weight

    @property
    def bias(self) -> torch.Tensor | None:
        """Original bias (read-only)."""
        return self.downsample.bias

    @property
    def rank(self) -> int:
        """Current rank: the number of hidden neurons of the adapter."""
        return self.hidden_neurons

    @property
    def scaling(self) -> float:
        """Effective scaling factor applied to the adapter output."""
        if self.rank == 0:
            return 0.0
        return self.scaling_fn(self.rank)

    # Layer-type-specific hooks used by the shared methods below.  They must be
    # declared here and not merely implemented by the subclasses: on an
    # ``nn.Module`` any undeclared attribute resolves through ``__getattr__`` to
    # ``Tensor | Module``, which makes calling it a type error.

    def _weight_norm(self, weight: torch.Tensor) -> torch.Tensor:
        """Return the per-output-unit norm of ``weight``, clamped away from zero.

        Parameters
        ----------
        weight : torch.Tensor
            Effective weight of the wrapped layer.

        Returns
        -------
        torch.Tensor
            One norm per output unit, shaped to broadcast over ``weight``.

        Raises
        ------
        NotImplementedError
            Always; subclasses must provide the layer-type-specific reduction.
        """
        raise NotImplementedError

    def _compose(self, b_weight: torch.Tensor, a_weight: torch.Tensor) -> torch.Tensor:
        """Return the weight of ``B ∘ A`` (no activation between them).

        Parameters
        ----------
        b_weight : torch.Tensor
            Weight of a layer like B, ``(fan_out, rank, ...)``.
        a_weight : torch.Tensor
            Weight of a layer like A, ``(rank, fan_in, ...)``.

        Returns
        -------
        torch.Tensor
            Weight with the shape of the wrapped layer's weight.

        Raises
        ------
        NotImplementedError
            Always; subclasses must provide the layer-type-specific product.
        """
        raise NotImplementedError

    def _dora_output(
        self, x: torch.Tensor, delta: torch.Tensor, norm: torch.Tensor
    ) -> torch.Tensor:
        """DoRA output for the weight ``W + delta``, rows scaled by ``m / norm``.

        Parameters
        ----------
        x : torch.Tensor
            Input of the layer.
        delta : torch.Tensor
            Change of the frozen weight ``W``.
        norm : torch.Tensor
            Row norms to divide by, as returned by ``_weight_norm``.

        Returns
        -------
        torch.Tensor
            Output of the layer.

        Raises
        ------
        NotImplementedError
            Always; subclasses must provide the layer-type-specific operation.
        """
        raise NotImplementedError

    def _delta_weight(self, detach_adapter: bool = False) -> torch.Tensor:
        """Return the adapter contribution ``scaling * B @ A`` as a weight delta.

        Parameters
        ----------
        detach_adapter : bool
            If ``True``, detach A and B so no gradient flows through the delta.

        Returns
        -------
        torch.Tensor
            Delta with the same shape as the wrapped layer's weight.
        """
        if self.rank == 0:
            return torch.zeros_like(self.weight)
        a_weight = self.first_layer.weight
        b_weight = self.second_layer.weight
        if detach_adapter:
            a_weight, b_weight = a_weight.detach(), b_weight.detach()
        return self.scaling * self._compose(b_weight, a_weight)

    def _growth_delta(self) -> torch.Tensor:
        """Return the change of ``_delta_weight`` that ``apply_change`` would make.

        With the stored scalings ``g_delta`` (``optimal_delta_scaling``),
        ``g_B`` (``input_extension_scaling``) and ``g_A``
        (``output_extension_scaling`` of A), ``apply_change`` replaces B by
        ``B - g_delta ΔB`` and appends the ranks ``g_A A_e`` to A and
        ``g_B B_e`` to B, so that ``B A`` becomes
        ``B A - g_delta ΔB A + g_B g_A B_e A_e``.  This returns ``s`` times that
        change, with ``s`` the scaling of ``Scaling.extended_forward``.  The
        pending extensions are taken as they are: the normalization that
        ``apply_change`` runs before the merge is not applied.

        Returns
        -------
        torch.Tensor
            Weight change, with the shape of the wrapped layer's weight (zeros
            when nothing is pending).
        """
        change = torch.zeros_like(self.weight)
        delta_layer = self.second_layer.optimal_delta_layer
        if delta_layer is not None:
            delta_b = self._extension_weight(delta_layer)
            change = change - self.second_layer.optimal_delta_scaling * self._compose(
                delta_b, self.first_layer.weight
            )
        if self._has_pending_extensions():
            a_ext = self._extension_weight(self.first_layer.extended_output_layer)
            b_ext = self._extension_weight(self.second_layer.extended_input_layer)
            ext_scaling = (
                self.second_layer.input_extension_scaling
                * self.first_layer.output_extension_scaling
            )
            change = change + ext_scaling * self._compose(b_ext, a_ext)
        return self._scaling.get_scaling(max(1, self.rank)) * change

    @staticmethod
    def _rank_norms(weight: torch.Tensor, rank_dim: int) -> torch.Tensor:
        """Return the L2 norm of each rank, reducing every axis but ``rank_dim``.

        Parameters
        ----------
        weight : torch.Tensor
            A or B factor, of any tensor rank.
        rank_dim : int
            Axis carrying the ranks: 0 for A, 1 for B.

        Notes
        -----
        Each rank is gathered into a contiguous row before reducing, rather than
        reducing in place over whatever strides the tensor happens to have.  That
        is not cosmetic: a float sum depends on its accumulation order, so the
        same values reduced along a strided axis and along a contiguous one can
        differ by an ulp (observed on a real extension: ``0.1378311515`` vs
        ``0.1378311664``).  Two things make that reachable here --
        ``sub_select_optimal_added_parameters`` leaves the pending extensions as
        strided views, and for B the rank axis is dim 1, so it is never the
        fastest-varying one. Reducing contiguous rows pins the result: it no
        longer depends on how many candidates were computed before trimming, nor
        on whether the extension has been merged yet, and it reproduces the
        per-rank ``.norm()`` calls this vectorization replaced.

        Returns
        -------
        torch.Tensor
            One norm per rank, of shape ``(weight.shape[rank_dim],)``.
        """
        per_rank = weight.transpose(0, rank_dim).contiguous().flatten(1)
        return torch.linalg.vector_norm(per_rank, dim=1)

    @classmethod
    def _rank_norms_for_scaling(cls, weight: torch.Tensor, rank_dim: int) -> torch.Tensor:
        """Per-rank norms shaped to broadcast over ``weight``, with zeros mapped to one.

        A rank that is exactly zero -- from ``alpha_zero`` / ``omega_zero``, or
        from a zero singular value -- must come out of normalization still zero
        rather than NaN.  Mapping its norm to one achieves that for both factors:
        dividing zero by one leaves zero, and multiplying zero by any target
        leaves zero.

        Parameters
        ----------
        weight : torch.Tensor
            A or B factor.
        rank_dim : int
            Axis carrying the ranks: 0 for A, 1 for B.

        Returns
        -------
        torch.Tensor
            Norms of shape ``(1, ..., rank, ..., 1)``, broadcastable over ``weight``.
        """
        norms = cls._rank_norms(weight, rank_dim)
        norms = torch.where(norms > 0, norms, torch.ones_like(norms))
        broadcast_shape = [1] * weight.dim()
        broadcast_shape[rank_dim] = weight.shape[rank_dim]
        return norms.view(broadcast_shape)

    @staticmethod
    def _extension_weight(layer: torch.nn.Module | None) -> torch.Tensor:
        """Return the weight tensor of a pending layer.

        Parameters
        ----------
        layer : torch.nn.Module | None
            ``extended_output_layer``, ``extended_input_layer`` or
            ``optimal_delta_layer``.

        Returns
        -------
        torch.Tensor
            Its weight.  The ``isinstance`` narrowing matches what
            ``GrowingModule.initialize_extensions`` does: on an ``nn.Module``,
            ``.weight`` is otherwise only known to be ``Tensor | Module``.
        """
        assert layer is not None, "no pending extension"
        weight = layer.weight
        assert isinstance(weight, torch.Tensor)
        return weight

    def _has_pending_extensions(self) -> bool:
        """Whether ``compute_optimal_updates`` has left candidate ranks to merge.

        Returns
        -------
        bool
            ``True`` when both the A and the B extension exist.
        """
        return (
            self.first_layer.extended_output_layer is not None
            and self.second_layer.extended_input_layer is not None
        )

    @staticmethod
    def _joint_scale(weight: torch.Tensor, target_norm: float) -> float:
        """Single factor bringing ``weight`` to Frobenius norm ``target_norm``.

        Parameters
        ----------
        weight : torch.Tensor
            Pending extension for one factor.
        target_norm : float
            Frobenius norm it should end up with.

        Returns
        -------
        float
            ``target_norm / ||weight||_F``, or ``1.0`` when the extension is all
            zeros -- the same "leave zeros alone" rule as the per-rank path.
        """
        # ``contiguous()`` for the reason in ``_rank_norms``: a strided reduction
        # accumulates in a different order and can move the result by an ulp.
        norm = torch.linalg.vector_norm(weight.contiguous()).item()
        return target_norm / norm if norm > 0 else 1.0

    @torch.no_grad()
    def _scale_factor(
        self, weight: torch.Tensor, rank_dim: int, spec: FactorScaling
    ) -> torch.Tensor | float:
        """Rescale one factor of the pending extension in place.

        The whole normalization API is this method, applied once per factor.

        Parameters
        ----------
        weight : torch.Tensor
            Pending extension, modified in place.
        rank_dim : int
            Axis carrying the new ranks: 0 for A, 1 for B.
        spec : FactorScaling
            Target and granularity.

        Returns
        -------
        torch.Tensor | float
            The factor actually applied: one scalar for ``"joint"``, one per rank
            for ``"per_rank"``.  Returned so the caller can keep
            ``eigenvalues_extension`` consistent.
        """
        fan = weight.numel() // weight.shape[rank_dim]
        multiplier = self.lr_init if spec.multiplier == LR_INIT else spec.multiplier
        # ||slice|| = sqrt(fan * var).  Computed in this form rather than via
        # ``var`` so the common targets stay exact: no fan * (1 / fan) round trip.
        slice_norm = spec.gain * (multiplier * (1 if spec.fan_normalized else fan)) ** 0.5
        if spec.granularity == "per_rank":
            scale = slice_norm / self._rank_norms_for_scaling(weight, rank_dim)
            weight.mul_(scale)
            return scale.flatten()
        else:  # spec.granularity == "joint"
            scale = self._joint_scale(weight, weight.shape[rank_dim] ** 0.5 * slice_norm)
            weight.mul_(scale)
            return scale

    def _update_eigenvalues_extension(
        self, scale_a: torch.Tensor | float, scale_b: torch.Tensor | float
    ) -> None:
        """Rescale ``eigenvalues_extension`` to match a rescale of the extensions.

        The first-order improvement is bilinear in the two extension scales, so
        the singular values move by ``(scale_a * scale_b) ** exponent`` -- the
        same rule as ``GrowingModule.scale_layer_extension``, and the same
        exponent convention, which depends on whether the singular values were
        applied to the weights in the first place.  Broadcasting makes this work
        per rank as well as globally.

        Parameters
        ----------
        scale_a : torch.Tensor | float
            Factor applied to the A extension, as returned by ``_scale_factor``.
        scale_b : torch.Tensor | float
            Factor applied to the B extension, as returned by ``_scale_factor``.
        """
        layer = self.second_layer
        if layer.eigenvalues_extension is None:
            return
        exponent = 0.5 if layer._first_order_uses_squared_singular_values else 1.0
        layer.eigenvalues_extension *= (scale_a * scale_b) ** exponent

    def _apply_normalization(self, spec: GrowRANormalization) -> None:
        """Rescale A, then B, then reconcile the singular values.

        Parameters
        ----------
        spec : GrowRANormalization
            The two factor scalings to apply.
        """
        scale_a = self._scale_factor(
            self._extension_weight(self.first_layer.extended_output_layer), 0, spec.a
        )
        scale_b = self._scale_factor(
            self._extension_weight(self.second_layer.extended_input_layer), 1, spec.b
        )
        self._update_eigenvalues_extension(scale_a, scale_b)

    def normalize_optimal_updates(self, **kwargs: Any) -> None:
        """Normalize the pending extensions, dispatching on ``normalization_type``.

        Accepts a :class:`GrowRANormalization`, one of its names in
        ``GROWRA_NORMALIZATIONS``, or a user-supplied callable; every other value
        is forwarded to ``GrowingBlock.normalize_optimal_updates`` unchanged, so
        the base strategies keep working through a GrowRA block.

        ``**kwargs`` mirrors ``GrowingBlock.normalize_optimal_updates``, whose
        signature is itself ``**kwargs``; spelling the parameters out here would
        *narrow* it and make this an invalid override.

        Parameters
        ----------
        **kwargs : Any
            ``normalization_type`` selects the strategy (default ``"growra"``).
            Remaining keys are only meaningful for the base strategies and are
            passed along with it.

        Raises
        ------
        TypeError
            If ``normalization_type`` is neither a ``GrowRANormalization``, a
            string, nor a callable.
        """
        normalization_type = kwargs.pop("normalization_type", "growra")
        if callable(normalization_type):
            # Same contract as the named strategies: the callable reshapes
            # weights in place, so it runs without autograd tracking.
            with torch.no_grad():
                normalization_type(self)
            return
        if isinstance(normalization_type, str):
            if normalization_type not in self.GROWRA_NORMALIZATIONS:
                super().normalize_optimal_updates(
                    normalization_type=normalization_type, **kwargs
                )
                return
            normalization_type = self.GROWRA_NORMALIZATIONS[normalization_type]
        if not isinstance(normalization_type, GrowRANormalization):
            raise TypeError(
                f"normalization_type must be a GrowRANormalization, one of "
                f"{sorted(self.GROWRA_NORMALIZATIONS)}, a name the base dispatch "
                f"knows, or a callable; got {normalization_type!r}."
            )
        if not self._has_pending_extensions():
            return
        self._apply_normalization(normalization_type)

    def _pending_rank(self) -> int:
        """Number of candidate ranks pending, read on the rank axis of B (dim 1).

        Returns
        -------
        int
            Number of columns of the pending B extension.
        """
        return self._extension_weight(self.second_layer.extended_input_layer).shape[1]

    def _merge_error(
        self, extension_size: int | None, scaling_factor: float | torch.Tensor | None
    ) -> str | None:
        """Why merging the pending candidates as asked must be refused, if it must.

        Three cases are refused:

        - ``extension_size`` is negative or exceeds the pending candidates;
        - it is smaller than their number while they have no singular values to
          order them (extensions made by ``allocate_layer_extensions`` or
          ``create_layer_extensions``);
        - a rank would be merged with a zero extension scaling.
          ``GrowingModule.apply_change`` multiplies the new B columns by the
          input extension scaling and the new A rows by the output extension
          scaling of ``first_layer``.  ``scaling_factor`` sets both; ``None``
          uses the stored values, which are 0 on a new block and after
          ``delete_update``.  A zero erases the computed extension of that
          factor, and with both at zero the new ranks have A = B = 0, where both
          gradients vanish.

        Parameters
        ----------
        extension_size : int | None
            Number of pending candidates to merge, ``None`` for all of them.
        scaling_factor : float | torch.Tensor | None
            The ``scaling_factor`` given to ``apply_change``.

        Returns
        -------
        str | None
            The reason for refusing, or ``None`` when the merge can proceed.
        """
        pending = self._pending_rank()
        if extension_size is not None:
            if not 0 <= extension_size <= pending:
                return (
                    f"{self.name}: extension_size={extension_size}, but {pending} "
                    f"candidate rank(s) are pending."
                )
            if extension_size < pending and self.eigenvalues_extension is None:
                return (
                    f"{self.name}: cannot keep {extension_size} of the {pending} "
                    f"pending candidate ranks without their singular values "
                    f"(eigenvalues_extension is None). Size the extensions to the "
                    f"ranks to merge instead."
                )
            if extension_size == 0:
                return None
        if scaling_factor is not None:
            scalings = {"scaling_factor": float(torch.as_tensor(scaling_factor).item())}
        else:
            scalings = {
                "input_extension_scaling": self.second_layer.input_extension_scaling.item(),
                "output_extension_scaling": (
                    self.first_layer.output_extension_scaling.item()
                ),
            }
        zeros = [name for name, value in scalings.items() if value == 0]
        if zeros:
            return (
                f"{self.name}: merging new ranks with {' and '.join(zeros)} = 0 "
                f"would zero their computed extension (A = B = 0 when both are 0: "
                f"the new ranks get no gradient and never train). Pass "
                f"scaling_factor (1.0 keeps the extensions as computed and "
                f"normalized) or call set_scaling_factor first; the stored factor "
                f"is 0 on a new block and after delete_update."
            )
        return None

    def apply_change(
        self,
        extension_size: int | None = None,
        scaling_factor: float | torch.Tensor | None = None,
        apply_delta: bool = True,
        apply_extension: bool = True,
        *,
        lr_init: float | None = None,
        normalization: NormalizationSpec = "growra",
    ) -> None:
        """Keep the first candidates, normalize them, then apply the change.

        When the extension is applied, the first ``extension_size`` pending
        candidates are kept (``sub_select_optimal_added_parameters``) and the
        others dropped, before the normalization: the joint normalizations see
        only the ranks that are merged.

        The normalization runs *before* the merge: the new ranks are then whole
        tensors instead of a slice, ``scaling_factor`` is applied on top of the
        normalized magnitudes rather than being erased by them, and the operation
        sits where the rest of the library's weight-shaping operations sit.
        With ``scaling_factor=1`` the result is bit-identical to normalizing
        after the merge.

        The first four parameters are those of ``GrowingBlock.apply_change``;
        the two keyword-only ones are GrowRA-specific and consumed here, the base
        method rejecting them.

        The adapter output is ``s(r) B A`` at rank ``r``.  When ranks are merged
        (``r`` to ``r + k``), B is multiplied by ``s(max(1, r)) / s(r + k)``, so
        that a rank-dependent scaling does not rescale the adapter: the existing
        ranks keep their output, and the new ranks enter at ``s(max(1, r))``,
        the scaling of the growth statistics and of ``extended_forward``.  The
        later training uses ``s(r + k)``.  Nothing changes for a constant
        scaling.

        With DoRA, the magnitude ``m`` is multiplied, row by row, by
        ``||W + ΔW'|| / ||W + ΔW||``, where ``ΔW = s B A`` before the change and
        ``ΔW'`` after.  The output becomes ``m (W + ΔW') / ||W + ΔW||``: the
        change of the weight goes through linearly, with the current norm, as
        ``extended_forward`` predicts.

        Parameters
        ----------
        extension_size : int | None
            Number of pending candidate ranks to merge: the first ones, which
            have the largest singular values.  ``None`` merges every pending
            candidate.
        scaling_factor : float | torch.Tensor | None
            Scaling of the new A rows and B columns (squared for the optimal
            delta), see ``GrowingBlock.apply_change``.  ``None`` uses the stored
            factor, which is 0 on a new block and after ``delete_update``: pass
            it here or set it with ``set_scaling_factor``.
        apply_delta : bool
            Whether to apply the optimal delta, see ``GrowingBlock.apply_change``.
        apply_extension : bool
            Whether to merge the extension, see ``GrowingBlock.apply_change``.
        lr_init : float | None
            Overrides ``self.lr_init``, the variance targeted for the new B
            columns.  ``None`` keeps the current value.
        normalization : NormalizationSpec
            Strategy applied to the pending extensions before merging; default
            ``"growra"`` (paper A.5, per-rank).  See ``GROWRA_NORMALIZATIONS``
            for the GrowRA strategies; any name the base dispatch knows also
            works, as does a callable taking this block.  ``None`` keeps the
            magnitudes ``compute_optimal_updates`` produced.

        Raises
        ------
        ValueError
            If new ranks would be merged with a zero extension scaling (see
            ``scaling_factor``), or if ``extension_size`` is negative, exceeds
            the pending candidates, or is smaller than their number while they
            have no singular values to order them.  Nothing is modified then.
        """
        if apply_extension and self._has_pending_extensions():
            error = self._merge_error(extension_size, scaling_factor)
            if error is not None:
                raise ValueError(error)
            pending = self._pending_rank()
            if extension_size is None:
                extension_size = pending
            elif extension_size < pending:
                self.sub_select_optimal_added_parameters(keep_neurons=extension_size)
        if lr_init is not None:
            self.lr_init = lr_init
        if (
            normalization is not None
            and apply_extension
            and self._has_pending_extensions()
        ):
            self.normalize_optimal_updates(normalization_type=normalization)
        rank_before = self.rank
        norm_before = self._dora_magnitude() if self.use_dora else None
        super().apply_change(
            extension_size=extension_size,
            scaling_factor=scaling_factor,
            apply_delta=apply_delta,
            apply_extension=apply_extension,
        )
        if self.rank != rank_before:
            # Keep the adapter at the scaling it had (see above); before the DoRA
            # rescale, which must see the final weight.
            ratio = self.scaling_fn(max(1, rank_before)) / self.scaling
            if ratio != 1.0:
                with torch.no_grad():
                    self.second_layer.weight.mul_(ratio)
        if norm_before is not None:
            assert self.magnitude is not None
            with torch.no_grad():
                self.magnitude.mul_(self._dora_magnitude() / norm_before)

    def extended_forward(
        self,
        x: torch.Tensor,
        mask: dict | None = None,
    ) -> torch.Tensor:
        """Forward with the pending changes: the optimal delta and the new ranks.

        Without DoRA, this is ``GrowingBlock.extended_forward``.  With DoRA,
        the weight is ``W + ΔW + G``, where ``ΔW = s B A`` is the current
        adapter and ``G`` the pending change (see ``_growth_delta``).  Its rows
        are scaled by ``m / ||W + ΔW||``, the current norm and not that of the
        new weight, so the output changes linearly with ``G``; ``apply_change``
        rescales ``m`` to keep this output.

        In both cases, the output is the forward after
        ``apply_change(normalization=None)`` with the stored scalings, merging
        every pending candidate (``apply_change`` keeps the scaling
        ``s(max(1, r))`` used here).  The default normalization of
        ``apply_change`` rescales the pending extensions before merging them:
        call ``normalize_optimal_updates`` first for ``extended_forward`` to see
        the normalized ranks.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor.
        mask : dict | None
            Passed to ``GrowingBlock.extended_forward``, which does not use it.

        Returns
        -------
        torch.Tensor
            Output with the pending changes applied.
        """
        if not self.use_dora:
            return super().extended_forward(x, mask)
        delta = self._delta_weight()
        norm = self._weight_norm(self.weight + delta).detach()
        return self._dora_output(x, delta + self._growth_delta(), norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``GrowingBlock.forward``, with the rank-0 statistics taken at ``s(1)``.

        At rank ``r > 0`` the pre-activity that B stores for the growth
        statistics goes through ``Scaling``, so its gradient is
        ``s(r) dL/dy``.  At rank 0, ``GrowingBlock.forward`` stores a zero
        pre-activity added to the output directly, whose gradient is
        ``dL/dy``.  Adding ``(s(1) - 1)`` times this zero tensor leaves the
        output unchanged and makes its gradient ``s(1) dL/dy``: the first ranks
        are then measured at the scaling they enter with (see
        ``apply_change``), as at rank > 0.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor.

        Returns
        -------
        torch.Tensor
            Output tensor.
        """
        out = super().forward(x)
        if self.rank == 0 and self.second_layer.store_pre_activity:
            scale = self.scaling_fn(1)
            if scale != 1.0:
                out = out + (scale - 1.0) * self.second_layer.pre_activity
        return out

    def _dora_magnitude(self) -> torch.Tensor:
        """Row norms of ``W + ΔW``: the DoRA magnitude that leaves the output unchanged.

        Returns
        -------
        torch.Tensor
            Norm of each output row of the adapted weight, shape ``(out,)``.
        """
        with torch.no_grad():
            return self._weight_norm(self.weight + self._delta_weight()).reshape(-1)

    def enable_dora(self) -> None:
        """Enable DoRA magnitude reparameterization.

        Raises
        ------
        ValueError
            If the activation between A and B is not the identity.  DoRA
            normalizes the rows of the weight ``W + s B A``, which only exists
            when ``B ∘ A`` is linear.
        """
        if self.use_dora:
            return
        activation = self.first_layer.post_layer_function
        if not isinstance(activation, nn.Identity):
            raise ValueError(
                f"{self.name}: DoRA needs the identity activation between A and B "
                f"(got {activation}). It normalizes the rows of the weight "
                f"W + s B A, which does not exist when an activation is applied "
                f"between A and B."
            )
        self.use_dora = True
        self.magnitude = nn.Parameter(self._dora_magnitude().clone())

    def reset_adapter(self) -> None:
        """Reset adapter to zero output."""
        nn.init.kaiming_uniform_(self.first_layer.weight)
        nn.init.zeros_(self.second_layer.weight)

    def growra_parameters(self) -> list[nn.Parameter]:
        """Return only the trainable adapter parameters (A and B layers).

        Returns
        -------
        list[nn.Parameter]
            Adapter parameters, including the DoRA magnitude when enabled.
        """
        params = list(self.first_layer.parameters()) + list(
            self.second_layer.parameters()
        )
        if self.use_dora and self.magnitude is not None:
            params.append(self.magnitude)
        return params

    __deepcopy__ = _deepcopy_growra_module


class GrowRALinear(GrowRABlock, LinearGrowingBlock):
    """GrowRA block for nn.Linear (or LinearGrowingModule).

    The decomposition is ``W_original + scaling * B @ A`` where A and B
    are the two internal layers of this ``LinearGrowingBlock``. The frozen
    original layer is used as the residual/downsample path.

    Parameters
    ----------
    linear : nn.Linear | LinearGrowingModule
        Original linear layer (will be frozen).
    rank : int
        Initial rank. Default 0 (no adaptation).
    scaling : float | Callable[[int], float]
        Scaling factor applied to the adapter output. A float gives a fixed
        scaling regardless of rank (default ``1.0``, rank-invariant). A
        callable receives the current rank and returns the scaling factor —
        useful for rank-adaptive schedules such as RSLoRA
        (``lambda r: r ** -0.5``).  ``apply_change`` rescales B when ranks are
        added, so that the change of rank does not rescale the output.
    dropout : float
        Dropout probability applied to the input before the adapter path.
        Disabled (``p=0.0``) by default.
    use_dora : bool
        If ``True``, use DoRA-style magnitude reparameterization on top of the
        adapter direction update.  Needs the identity ``activation``
        (``ValueError`` otherwise).
    target_rank : int | None
        Target rank for the growing block.
    activation : torch.nn.Module | None
        Activation between A and B. Default ``nn.Identity()``.
    device : torch.device | None
        Device for parameters.
    name : str
        Name for the growing block.
    lr_init : float
        Initial learning rate hint stored on the module. Default ``1e-3``.
    """

    def __init__(
        self,
        linear: nn.Linear | LinearGrowingModule,
        rank: int = 0,
        scaling: float | Callable[[int], float] = 1.0,
        dropout: float = 0.0,
        use_dora: bool = False,
        target_rank: int | None = None,
        activation: torch.nn.Module | None = None,
        device: torch.device | None = None,
        name: str = "growra_block",
        lr_init: float = 1e-3,
    ):
        linear.requires_grad_(False)
        self._raw_scaling: float | Callable[[int], float] = scaling
        # Excluding numbers lets the type checker narrow ``scaling`` to the callable.
        if callable(scaling) and not isinstance(scaling, (int, float)):
            self.scaling_fn: Callable[[int], float] = scaling
        else:
            _s = float(scaling)
            self.scaling_fn = lambda _: _s
        if device is None:
            device = linear.weight.device

        if activation is None:
            activation = nn.Identity()

        dropout_module = nn.Dropout(p=dropout)

        _scaling = Scaling(self.scaling_fn, lambda: self.rank)

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Initializing zero-element tensors is a no-op",
                category=UserWarning,
            )
            super().__init__(
                in_features=linear.in_features,
                out_features=linear.out_features,
                hidden_features=rank,
                target_hidden_features=target_rank,
                activation=activation,
                pre_activation=dropout_module,
                pre_addition_function=_scaling,
                name=name,
                kwargs_layer={"use_bias": False},
                downsample=linear,
                device=device,
            )
        self._scaling = _scaling
        self.linear = linear
        self.lr_init = lr_init
        self.dropout = dropout_module
        self.use_dora = False
        self.magnitude: nn.Parameter | None = None
        # A seed rank must not perturb the pretrained model: Kaiming A, zero B.
        # This has to happen before enable_dora, which snapshots ||W + BA||.
        if rank > 0:
            self.reset_adapter()
        if use_dora:
            self.enable_dora()

    def _weight_norm(self, weight: torch.Tensor) -> torch.Tensor:
        return weight.norm(dim=1, keepdim=True).clamp_min(torch.finfo(weight.dtype).eps)

    def _compose(self, b_weight: torch.Tensor, a_weight: torch.Tensor) -> torch.Tensor:
        return b_weight @ a_weight

    def _dora_output(
        self, x: torch.Tensor, delta: torch.Tensor, norm: torch.Tensor
    ) -> torch.Tensor:
        assert self.magnitude is not None
        mns = self.magnitude / norm.squeeze(1)
        if self.training and self.dropout.p > 0:
            # PEFT parity: base path sees clean x; dropped input flows through
            # the DoRA-scaled direction with a (mns - 1) * W0 correction on x_d.
            x_d = self.dropout(x)
            base_clean = F.linear(x, self.linear.weight, self.linear.bias)
            base_dropped = F.linear(x_d, self.linear.weight)
            delta_dropped = F.linear(x_d, delta)
            return base_clean + (mns - 1) * base_dropped + mns * delta_dropped
        eff_w = mns[:, None] * (self.linear.weight + delta)
        return F.linear(x, eff_w, self.linear.bias)

    def _effective_weight(self) -> torch.Tensor:
        weight = self.linear.weight + self._delta_weight()
        if not self.use_dora:
            return weight
        assert self.magnitude is not None
        return self.magnitude[:, None] * (weight / self._weight_norm(weight).detach())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward: ``original(x) + scaling * B(A(x))``.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape ``(..., in_features)``.

        Returns
        -------
        torch.Tensor
            Output of shape ``(..., out_features)``.
        """
        if not self.use_dora:
            return super().forward(x)
        gathering = bool(self.first_layer.store_input)
        delta = self._delta_weight(detach_adapter=gathering)
        norm = self._weight_norm(self.linear.weight + delta).detach()
        out = self._dora_output(x, delta, norm)
        if gathering:
            # x is detached so the shadow's backward does not reach the layer
            # input; only A/B get their gradients through this path.
            shadow = super().forward(x.detach())
            out = out + (shadow - shadow.detach())
        return out

    def merge(self) -> nn.Linear:
        """Merge adapter into the original layer.

        Returns
        -------
        nn.Linear
            New linear layer with merged weights.
        """
        merged = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.linear.bias is not None,
            device=self.linear.weight.device,
            dtype=self.linear.weight.dtype,
        )
        with torch.no_grad():
            merged.weight.copy_(self._effective_weight())
            if self.linear.bias is not None:
                merged.bias.copy_(self.linear.bias)
        return merged

    def extra_repr(self) -> str:
        """Return extra representation string."""
        dropout_p = self.dropout.p
        scaling_str = "adaptive" if callable(self._raw_scaling) else self._raw_scaling
        s = (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, scaling={scaling_str}"
        )
        if self.use_dora:
            s += ", use_dora=True"
        if dropout_p > 0.0:
            s += f", dropout={dropout_p}"
        return s


class GrowRAConv2d(GrowRABlock, Conv2dGrowingBlock):
    """GrowRA wrapper for nn.Conv2d (or Conv2dGrowingModule).

    The decomposition is ``Conv_original(x) + scaling * B(A(x))``
    where A and B are ``Conv2dGrowingModule`` instances composed via a
    ``Conv2dGrowingBlock``. The hidden channels equal the rank and
    start at 0 by default.

    Parameters
    ----------
    conv : nn.Conv2d | Conv2dGrowingModule
        Original convolution layer (will be frozen).
    rank : int
        Initial rank (hidden channels). Default 0.
    scaling : float | Callable[[int], float]
        Scaling factor applied to the adapter output. A float gives a fixed
        scaling regardless of rank (default ``1.0``, rank-invariant). A
        callable receives the current rank and returns the scaling factor.
        ``apply_change`` rescales B when ranks are added, so that the change of
        rank does not rescale the output.
    dropout : float
        Dropout probability applied to the input before the adapter path.
        Disabled (``p=0.0``) by default.
    use_dora : bool
        If ``True``, use DoRA-style magnitude reparameterization on top of the
        adapter direction update.  Needs the identity ``activation``
        (``ValueError`` otherwise).
    target_rank : int | None
        Target rank for the growing block.
    activation : torch.nn.Module | None
        Activation between A and B. Default ``nn.Identity()``.
    device : torch.device | None
        Device for parameters.
    name : str
        Name for the growing block.
    lr_init : float
        Initial learning rate hint stored on the module. Default ``1e-3``.

    Raises
    ------
    ValueError
        If ``conv`` uses ``groups > 1``. Grouped convolutions are not supported
        because the LoRA adapter assumes a standard (groups=1) weight layout.
        Also if ``conv`` uses a ``padding_mode`` other than ``"zeros"``: the
        adapter convolution, the DoRA path and :meth:`merge` pad with zeros.
    """

    def __init__(
        self,
        conv: nn.Conv2d | Conv2dGrowingModule,
        rank: int = 0,
        scaling: float | Callable[[int], float] = 1.0,
        dropout: float = 0.0,
        use_dora: bool = False,
        target_rank: int | None = None,
        activation: torch.nn.Module | None = None,
        device: torch.device | None = None,
        name: str = "growra_conv_block",
        lr_init: float = 1e-3,
    ):
        if isinstance(conv, Conv2dGrowingModule):
            underlying = conv.layer
        else:
            underlying = conv
        if underlying.groups > 1:
            raise ValueError(
                f"GrowRAConv2d does not support grouped convolutions (groups={underlying.groups}). "
                "The LoRA adapter assumes a standard (groups=1) convolution."
            )
        if underlying.padding_mode != "zeros":
            raise ValueError(
                "GrowRAConv2d only supports padding_mode='zeros' "
                f"(got {underlying.padding_mode!r}): the adapter, the DoRA path "
                "and merge() pad with zeros."
            )
        if device is None:
            device = underlying.weight.device
        self.in_channels: int = int(underlying.in_channels)
        self.out_channels: int = int(underlying.out_channels)
        self._raw_scaling: float | Callable[[int], float] = scaling
        # Excluding numbers lets the type checker narrow ``scaling`` to the callable.
        if callable(scaling) and not isinstance(scaling, (int, float)):
            self.scaling_fn: Callable[[int], float] = scaling
        else:
            _s = float(scaling)
            self.scaling_fn = lambda _: _s

        conv.requires_grad_(False)

        if activation is None:
            activation = nn.Identity()

        dropout_module = nn.Dropout(p=dropout)
        _scaling = Scaling(self.scaling_fn, lambda: self.rank)

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Initializing zero-element tensors is a no-op",
                category=UserWarning,
            )
            super().__init__(
                in_channels=self.in_channels,
                out_channels=self.out_channels,
                hidden_channels=rank,
                target_hidden_channels=target_rank,
                activation=activation,
                pre_activation=dropout_module,
                pre_addition_function=_scaling,
                name=name,
                kwargs_first_layer={
                    "use_bias": False,
                    "kernel_size": underlying.kernel_size,
                    "stride": underlying.stride,
                    "padding": underlying.padding,
                    "dilation": underlying.dilation,
                },
                kwargs_second_layer={
                    "use_bias": False,
                    "kernel_size": 1,
                    "stride": 1,
                    "padding": 0,
                },
                downsample=conv,
                device=device,
            )
        self._scaling = _scaling
        self.conv = conv
        self.dropout = dropout_module
        self.use_dora = False
        self.magnitude: nn.Parameter | None = None
        self.lr_init = lr_init
        # A seed rank must not perturb the pretrained model: Kaiming A, zero B.
        # This has to happen before enable_dora, which snapshots ||W + BA||.
        if rank > 0:
            self.reset_adapter()
        if use_dora:
            self.enable_dora()

    def _conv_base(self) -> nn.Conv2d:
        if isinstance(self.conv, Conv2dGrowingModule):
            return self.conv.layer
        return self.conv

    def _weight_norm(self, weight: torch.Tensor) -> torch.Tensor:
        return (
            weight.flatten(1)
            .norm(dim=1, keepdim=True)
            .clamp_min(torch.finfo(weight.dtype).eps)[:, None, None]
        )

    def _compose(self, b_weight: torch.Tensor, a_weight: torch.Tensor) -> torch.Tensor:
        assert b_weight.shape[-2:] == (1, 1), (
            f"_compose assumes a 1x1 B kernel, got {b_weight.shape}"
        )
        product = b_weight.flatten(1) @ a_weight.flatten(1)
        return product.view(b_weight.shape[0], *a_weight.shape[1:])

    def _dora_output(
        self, x: torch.Tensor, delta: torch.Tensor, norm: torch.Tensor
    ) -> torch.Tensor:
        assert self.magnitude is not None
        orig = self._conv_base()

        def conv(
            inp: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
        ) -> torch.Tensor:
            return F.conv2d(
                inp,
                weight,
                bias,
                stride=orig.stride,
                padding=orig.padding,
                dilation=orig.dilation,
                groups=orig.groups,
            )

        if self.training and self.dropout.p > 0:
            x_d = self.dropout(x)
            mns = self.magnitude.reshape(1, -1, 1, 1) / norm.reshape(1, -1, 1, 1)
            base_clean = conv(x, orig.weight, orig.bias)
            base_dropped = conv(x_d, orig.weight, None)
            delta_dropped = conv(x_d, delta, None)
            return base_clean + (mns - 1) * base_dropped + mns * delta_dropped
        eff_w = self.magnitude[:, None, None, None] * ((orig.weight + delta) / norm)
        return conv(x, eff_w, orig.bias)

    def _effective_weight(self) -> torch.Tensor:
        orig = self._conv_base()
        weight = orig.weight + self._delta_weight()
        if not self.use_dora:
            return weight
        assert self.magnitude is not None
        return self.magnitude[:, None, None, None] * (
            weight / self._weight_norm(weight).detach()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward: ``conv(x) + scaling * B(A(x))``.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape ``(N, C_in, H, W)``.

        Returns
        -------
        torch.Tensor
            Output of shape ``(N, C_out, H_out, W_out)``.
        """
        if not self.use_dora:
            return super().forward(x)
        gathering = bool(self.first_layer.store_input)
        delta = self._delta_weight(detach_adapter=gathering)
        norm = self._weight_norm(self._conv_base().weight + delta).detach()
        out = self._dora_output(x, delta, norm)
        if gathering:
            # x is detached so the shadow's backward does not reach the layer
            # input; only A/B get their gradients through this path.
            shadow = super().forward(x.detach())
            out = out + (shadow - shadow.detach())
        return out

    def merge(self) -> nn.Conv2d:
        """Merge adapter into the original convolution layer.

        With the identity activation between A and B (the default), the merge
        is exact: A has the kernel size, stride, padding and dilation
        of the original convolution and B is a 1x1 convolution, so ``B(A(x))``
        is the convolution of ``x`` with the kernel ``B A`` (the 1x1 kernel of B
        applied to the channels of the kernel of A).

        Returns
        -------
        nn.Conv2d
            New conv layer with merged weights.
        """
        orig = self._conv_base()
        # torch types these attributes as ``tuple[int, ...]``: a Conv2d has two of each.
        merged = nn.Conv2d(
            self.in_channels,
            self.out_channels,
            kernel_size=cast("tuple[int, int]", orig.kernel_size),
            stride=cast("tuple[int, int]", orig.stride),
            padding=cast("str | tuple[int, int]", orig.padding),
            dilation=cast("tuple[int, int]", orig.dilation),
            groups=orig.groups,
            bias=orig.bias is not None,
            device=orig.weight.device,
            dtype=orig.weight.dtype,
        )
        with torch.no_grad():
            merged.weight.copy_(self._effective_weight())
            if orig.bias is not None:
                assert merged.bias is not None  # created with bias=True
                merged.bias.copy_(orig.bias)
        return merged

    def extra_repr(self) -> str:
        """Return extra representation string."""
        dropout_p = self.dropout.p
        scaling_str = "adaptive" if callable(self._raw_scaling) else self._raw_scaling
        s = (
            f"in_channels={self.in_channels}, out_channels={self.out_channels}, "
            f"rank={self.rank}, scaling={scaling_str}"
        )
        if self.use_dora:
            s += ", use_dora=True"
        if dropout_p > 0.0:
            s += f", dropout={dropout_p}"
        return s


# Union type for any GrowRA adapter
_GrowRATypes = (GrowRALinear, GrowRAConv2d)
