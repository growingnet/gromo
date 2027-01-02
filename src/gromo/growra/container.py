"""
Container-level GrowRA utilities for gromo.

Provides :class:`GrowRAModel` and :func:`get_growra_model` to inject growing
adapters into a pretrained model, as well as utilities for extracting,
saving, and loading adapter parameters.

Typical usage::

    from gromo.growra.container import get_growra_model
    import torch.nn as nn

    pretrained = nn.Sequential(nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 5))
    model = get_growra_model(pretrained)
    # ... train model a few steps using model.growra_parameters() as optimizer params ...
"""

from collections.abc import Callable
from types import UnionType
from typing import Any

import torch
import torch.nn as nn

from gromo.containers.sequential_growing_container import SequentialGrowingModel
from gromo.growra.module import (
    GrowRAConv2d,
    GrowRALinear,
    _Conv2dLayerType,
    _GrowRATypes,
    _LinearLayerType,
)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _infer_features(model: nn.Module) -> tuple[int, int]:
    """Infer in_features and out_features from the first and last layers.

    Parameters
    ----------
    model : nn.Module
        Model to inspect.

    Returns
    -------
    tuple[int, int]
        ``(in_features, out_features)`` inferred from the first and last layer.

    Raises
    ------
    ValueError
        If no linear or conv layer is found.
    """
    first: nn.Module | None = None
    last: nn.Module | None = None
    for m in model.modules():
        if isinstance(m, (_LinearLayerType, _Conv2dLayerType)):
            if first is None:
                first = m
            last = m

    if first is None or last is None:
        raise ValueError(
            "Cannot infer in_features / out_features from the model. "
            "Pass them explicitly to get_growra_model()."
        )

    in_f = first.in_features if isinstance(first, _LinearLayerType) else first.in_channels
    out_f = last.out_features if isinstance(last, _LinearLayerType) else last.out_channels
    return in_f, out_f


def _matches_target(
    name: str,
    module: nn.Module,
    target_modules: list[str] | None,
    target_types: UnionType,
) -> bool:
    """Check if a module matches the target criteria.

    Parameters
    ----------
    name : str
        Full dotted name of the module.
    module : nn.Module
        The module instance.
    target_modules : list[str] | None
        If provided, only modules whose name contains one of these strings are
        targeted. If None, all modules of target_types are targeted.
    target_types : UnionType
        Layer types to match.

    Returns
    -------
    bool
    """
    if not isinstance(module, target_types):
        return False
    if target_modules is None:
        return True
    return any(t in name for t in target_modules)


def _inject_growra_inplace(
    model: nn.Module,
    scaling: float | Callable[[int], float],
    dropout: float,
    use_dora: bool,
    target_modules: list[str] | None,
    initial_rank: int = 0,
) -> None:
    """Replace targeted layers with GrowRA wrappers in-place.

    Parameters
    ----------
    model : nn.Module
        Model to modify.
    scaling : float | Callable[[int], float]
        Scaling factor.
    dropout : float
        Dropout probability for the adapter path.
    use_dora : bool
        Whether to enable DoRA magnitude reparameterization.
    target_modules : list[str] | None
        Name filter; ``None`` wraps all linear / conv layers.
    initial_rank : int
        Rank each injected adapter starts at. Default ``0`` (no adaptation
        until the first growth step). A seed rank ``> 0`` is initialized to a
        no-op adapter (Kaiming A, zero B) by the wrapper constructors.

    Raises
    ------
    ValueError
        If ``model`` is itself a layer to wrap: the wrapper cannot replace the
        model in its parent.
    """
    all_types: UnionType = _LinearLayerType | _Conv2dLayerType
    replacements: list[tuple[nn.Module, str, nn.Module]] = []
    wrapped_names: set[str] = set()

    all_named = list(model.named_modules())
    named_dict = dict(all_named)

    for full_name, module in all_named:
        if not isinstance(module, all_types):
            continue
        if not _matches_target(full_name, module, target_modules, all_types):
            continue
        if any(full_name.startswith(wn + ".") for wn in wrapped_names):
            continue
        if not full_name:
            raise ValueError(
                f"The model is itself a layer to wrap ({type(module).__name__}). "
                "Put it in a container, e.g. nn.Sequential(layer), or wrap it "
                "directly with GrowRALinear / GrowRAConv2d."
            )

        parts = full_name.rsplit(".", 1)
        if len(parts) == 1:
            parent = model
            attr_name = parts[0]
        else:
            parent = named_dict[parts[0]]
            attr_name = parts[1]

        if isinstance(module, _LinearLayerType):
            replacement: nn.Module = GrowRALinear(
                module,
                rank=initial_rank,
                scaling=scaling,
                dropout=dropout,
                use_dora=use_dora,
                name=f"growra_{full_name}",
            )
        else:
            replacement = GrowRAConv2d(
                module,
                rank=initial_rank,
                scaling=scaling,
                dropout=dropout,
                use_dora=use_dora,
                name=f"growra_{full_name}",
            )
        replacements.append((parent, attr_name, replacement))
        wrapped_names.add(full_name)

    for parent, attr_name, replacement in replacements:
        setattr(parent, attr_name, replacement)


# ---------------------------------------------------------------------------
# GrowRAModel
# ---------------------------------------------------------------------------


class GrowRAModel(SequentialGrowingModel):
    """Growing model wrapping a pretrained network with GrowRA adapters.

    All targeted linear and convolutional layers are replaced in-place with
    :class:`~gromo.growra.module.GrowRALinear` /
    :class:`~gromo.growra.module.GrowRAConv2d` wrappers
    whose rank starts at 0. Original weights are frozen.

    The adapter layers are registered as ``_growable_layers`` /
    ``_growing_layers`` so that all
    :class:`~gromo.containers.growing_container.GrowingContainer` growth
    methods (``init_computation``, ``compute_optimal_updates``,
    ``set_growing_layers``, …) work directly on this object.

    Prefer the factory function :func:`get_growra_model` over instantiating this
    class directly.

    Parameters
    ----------
    model : nn.Module
        Fully trained model to adapt. Modified in-place.
    scaling : float | Callable[[int], float]
        Scaling factor applied to every adapter output. A float gives a fixed
        scaling (default ``1.0``, rank-invariant). A callable receives the
        current rank and returns the scaling factor.
    dropout : float
        Dropout probability applied to the input before the adapter path.
        Default ``0.0`` (no dropout).
    use_dora : bool
        Whether to enable DoRA magnitude reparameterization.
    target_modules : list[str] | None
        If provided, only wrap layers whose full name contains one of these
        strings. Wraps all linear / conv layers when ``None``.
    initial_rank : int
        Rank each adapter starts at. Default ``0`` — the adapters grow from
        nothing via the FOGRO pipeline. A seed rank ``> 0`` starts every
        adapter as a no-op (Kaiming A, zero B), so the wrapped model still
        reproduces the backbone exactly before any training.
    in_features : int | None
        Input feature size (inferred from the first layer when ``None``).
    out_features : int | None
        Output feature size (inferred from the last layer when ``None``).
    device : torch.device | str | None
        Device for the container metadata.
    use_attention_mask : bool
        Whether the growth statistics exclude the padded positions, by default
        True. Each forward records its ``attention_mask`` keyword argument, cast
        to bool, as ``position_mask`` (``None`` when the forward has no such
        keyword, e.g. for images); a non-zero entry marks a valid position.
        ``update_computation`` and ``update_covariance_loss_gradient``, and hence
        the true-Fisher methods, use the recorded mask when no ``position_mask``
        is given. Layers with 2-D inputs ignore it.

        Limitation: a layer stores the input of its last call. If a targeted
        layer is called a second time per forward on a tensor whose leading
        shape is not the batch's ``(N, R)`` (e.g. ``query_proj`` and
        ``key_proj`` of DeBERTa-v3, also applied to the relative-position
        table), the mask does not fit what the layer stored and the update
        raises a ``ValueError``; with a 2-D tensor, the mask is ignored and the
        statistics are those of that tensor. In that case, target only layers
        called once per forward (e.g. the FFN layers), or set
        ``use_attention_mask=False``.
    """

    def __init__(
        self,
        model: nn.Module,
        scaling: float | Callable[[int], float] = 1.0,
        dropout: float = 0.0,
        use_dora: bool = False,
        target_modules: list[str] | None = None,
        initial_rank: int = 0,
        in_features: int | None = None,
        out_features: int | None = None,
        device: torch.device | str | None = None,
        use_attention_mask: bool = True,
    ) -> None:
        # Infer I/O dimensions before freezing so a ValueError doesn't leave
        # the caller's model silently frozen.
        if in_features is None or out_features is None:
            inf, outf = _infer_features(model)
            if in_features is None:
                in_features = inf
            if out_features is None:
                out_features = outf

        super().__init__(
            in_features=in_features, out_features=out_features, device=device
        )

        for p in model.parameters():
            p.requires_grad = False

        # Inject GrowRA wrappers into the model, at ``initial_rank``
        _inject_growra_inplace(
            model,
            scaling=scaling,
            dropout=dropout,
            use_dora=use_dora,
            target_modules=target_modules,
            initial_rank=initial_rank,
        )
        self.model = model
        self._raw_scaling: float | Callable[[int], float] = scaling
        self.dropout = dropout
        self.use_dora = use_dora
        self.use_attention_mask = use_attention_mask
        # Plain attribute (not a buffer): it must not enter the state_dict.
        self.position_mask: torch.Tensor | None = None

        # Register adapter modules as growable / growing layers
        growra_mods: list[GrowRALinear | GrowRAConv2d] = [
            m for m in model.modules() if isinstance(m, _GrowRATypes)
        ]
        self._growable_layers = growra_mods  # type: ignore
        self._growing_layers = []
        self.set_growing_layers(scheduling_method="all")

    # ------------------------------------------------------------------
    # nn.Module interface
    # ------------------------------------------------------------------

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Forward pass delegating to the wrapped model.

        Records ``position_mask``: the ``attention_mask`` keyword argument cast
        to bool when ``use_attention_mask`` is true and the keyword is given,
        ``None`` otherwise. Every forward overwrites it.

        Parameters
        ----------
        *args : Any
            Positional arguments of the wrapped model.
        **kwargs : Any
            Keyword arguments of the wrapped model.

        Returns
        -------
        Any
            Output of the wrapped model.
        """
        attention_mask = kwargs.get("attention_mask")
        if self.use_attention_mask and attention_mask is not None:
            self.position_mask = attention_mask.bool()
        else:
            self.position_mask = None
        return self.model(*args, **kwargs)

    def update_computation(
        self,
        update_covariance_loss_gradient: bool = True,
        position_mask: torch.Tensor | None = None,
    ) -> None:
        """Update statistics computations for growth procedure.

        Parameters
        ----------
        update_covariance_loss_gradient : bool
            if False, skip the gradient-covariance statistic (see
            GrowingModule.update_computation).
        position_mask : torch.Tensor | None
            mask of the valid positions (see
            ``GrowingContainer.update_computation``). None, by default, uses the
            mask recorded by the last forward (see ``use_attention_mask``).
        """
        if position_mask is None:
            position_mask = self.position_mask
        super().update_computation(
            update_covariance_loss_gradient=update_covariance_loss_gradient,
            position_mask=position_mask,
        )

    def update_covariance_loss_gradient(
        self,
        count_samples: bool = True,
        position_mask: torch.Tensor | None = None,
    ) -> None:
        """Update only the gradient-covariance statistics of the growing layers.

        Parameters
        ----------
        count_samples : bool
            count the batch into the sample counter of the statistic (see
            GrowingModule.update_covariance_loss_gradient).
        position_mask : torch.Tensor | None
            mask of the valid positions (see
            ``GrowingContainer.update_covariance_loss_gradient``). None, by
            default, uses the mask recorded by the last forward (see
            ``use_attention_mask``).
        """
        if position_mask is None:
            position_mask = self.position_mask
        super().update_covariance_loss_gradient(
            count_samples=count_samples, position_mask=position_mask
        )

    def extended_forward(  # type: ignore[override]
        self,
        x: torch.Tensor,
        mask: dict | None = None,  # noqa: ARG002
    ) -> torch.Tensor:
        """Run the wrapped model with each GrowRA adapter in extended mode.

        Uses forward hooks to replace each adapter's ``forward`` output with its
        ``extended_forward`` output (which includes the optimal-delta correction
        and the proposed new neurons) while leaving the rest of the wrapped model
        untouched.  Hooks are always removed, even if the forward pass raises.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor forwarded to ``self.model``.
        mask : dict | None
            Unused; present for ``GrowingContainer`` interface compatibility.

        Returns
        -------
        torch.Tensor
            Model output computed with extended adapter activations.
        """
        handles = []
        for m in self.growra_modules():

            def _hook(_mod, inp, _out, _m=m):
                return _m.extended_forward(inp[0])

            handles.append(m.register_forward_hook(_hook))
        try:
            return self.model(x)
        finally:
            for h in handles:
                h.remove()

    # ------------------------------------------------------------------
    # Convenience accessors
    # ------------------------------------------------------------------

    def growra_modules(self) -> list[GrowRALinear | GrowRAConv2d]:
        """Return all adapter modules in the wrapped model."""
        return [m for m in self.model.modules() if isinstance(m, _GrowRATypes)]

    def growra_parameters(self) -> list[nn.Parameter]:
        """Return all trainable adapter parameters (A and B weight matrices)."""
        params: list[nn.Parameter] = []
        for m in self.growra_modules():
            params.extend(m.growra_parameters())
        return params

    def merge(self) -> "GrowRAModel":
        """Merge all adapters back into the original layers.

        After merging, the model no longer has any growable layers.

        Returns
        -------
        GrowRAModel
            Self, with adapter wrappers replaced by merged plain layers.
        """
        merge_all_growra(self.model)
        self._growable_layers = []
        self._growing_layers = []
        return self

    def growra_state_dict(self) -> dict[str, torch.Tensor]:
        """Extract adapter parameters as a portable state dict.

        Returns
        -------
        dict[str, torch.Tensor]
            :func:`get_growra_state_dict` of the wrapped model: the keys are
            relative to ``self.model`` (no ``model.`` prefix).
        """
        return get_growra_state_dict(self.model)

    def load_growra_state_dict(
        self, state: dict[str, torch.Tensor], strict: bool = True
    ) -> None:
        """Load adapter parameters from a state dict.

        See :func:`load_growra_state_dict`, applied to the wrapped model.

        Parameters
        ----------
        state : dict[str, torch.Tensor]
            State dict from :meth:`growra_state_dict` (keys relative to
            ``self.model``).
        strict : bool
            Whether every adapter must be in ``state`` and every key of
            ``state`` must belong to an adapter, by default True.
        """
        load_growra_state_dict(self.model, state, strict=strict)

    def extra_repr(self) -> str:
        """Return extra representation string."""
        n = len(self.growra_modules())
        scaling_str = "adaptive" if callable(self._raw_scaling) else self._raw_scaling
        s = (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"scaling={scaling_str}, growra_modules={n}"
        )
        if self.use_dora:
            s += ", use_dora=True"
        if self.dropout > 0.0:
            s += f", dropout={self.dropout}"
        return s


# ---------------------------------------------------------------------------
# Factory function
# ---------------------------------------------------------------------------


def get_growra_model(
    model: nn.Module,
    scaling: float | Callable[[int], float] = 1.0,
    dropout: float = 0.0,
    use_dora: bool = False,
    target_modules: list[str] | None = None,
    initial_rank: int = 0,
    in_features: int | None = None,
    out_features: int | None = None,
    device: torch.device | str | None = None,
    use_attention_mask: bool = True,
) -> GrowRAModel:
    """Wrap a pretrained model with growing GrowRA adapters.

    Analogous to PEFT's ``get_peft_model`` but returns a
    :class:`GrowRAModel` (a
    :class:`~gromo.containers.sequential_growing_container.SequentialGrowingModel`).
    Rank starts at ``initial_rank`` (0 by default) and grows via the FOGRO
    pipeline, so no ``rank`` argument is needed in the usual case.

    Parameters
    ----------
    model : nn.Module
        Pretrained model to adapt. Modified in-place. Its targeted layers are
        replaced in their parent module, so ``model`` cannot be a targeted
        layer itself (``ValueError``): pass ``nn.Sequential(layer)`` instead.
    scaling : float | Callable[[int], float]
        Scaling factor applied to every adapter output. A float gives a fixed
        scaling regardless of rank (default ``1.0``, rank-invariant). A
        callable receives the current rank and returns the scaling factor.
    dropout : float
        Dropout probability applied to the input before the adapter path.
        Default ``0.0`` (no dropout).
    use_dora : bool
        Whether to enable DoRA magnitude reparameterization.
    target_modules : list[str] | None
        Name filter for which layers to wrap. ``None`` wraps all linear / conv
        layers.
    initial_rank : int
        Rank each adapter starts at. Default ``0`` — the adapters grow from
        nothing via the FOGRO pipeline. A seed rank ``> 0`` starts every
        adapter as a no-op (Kaiming A, zero B), so the wrapped model still
        reproduces the backbone exactly before any training.
    in_features : int | None
        Override for the model input dimension (inferred when ``None``).
    out_features : int | None
        Override for the model output dimension (inferred when ``None``).
    device : torch.device | str | None
        Device for the container metadata.
    use_attention_mask : bool
        Whether the growth statistics exclude the padded positions, by default
        True. Each forward records its ``attention_mask`` keyword argument, cast
        to bool, as the default ``position_mask`` of ``update_computation`` and
        ``update_covariance_loss_gradient`` (hence of the true-Fisher methods);
        a non-zero entry marks a valid position. Layers with 2-D inputs ignore
        it. A targeted layer called a second time per forward on a tensor whose
        leading shape is not the batch's ``(N, R)`` (e.g. ``query_proj`` and
        ``key_proj`` of DeBERTa-v3, also applied to the relative-position
        table) makes the update raise a ``ValueError``: target only layers
        called once per forward (e.g. the FFN layers), or set
        ``use_attention_mask=False``. See :class:`GrowRAModel`.

    Returns
    -------
    GrowRAModel

    Examples
    --------
    >>> import torch.nn as nn
    >>> from gromo.growra.container import get_growra_model
    >>> base = nn.Sequential(nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 5))
    >>> model = get_growra_model(base, scaling=1.0)
    """
    return GrowRAModel(
        model=model,
        scaling=scaling,
        dropout=dropout,
        use_dora=use_dora,
        target_modules=target_modules,
        initial_rank=initial_rank,
        in_features=in_features,
        out_features=out_features,
        device=device,
        use_attention_mask=use_attention_mask,
    )


# ---------------------------------------------------------------------------
# Standalone utilities (work on any nn.Module containing GrowRA adapters)
# ---------------------------------------------------------------------------


def get_growra_parameters(model: nn.Module) -> list[nn.Parameter]:
    """Collect all trainable adapter parameters from a model.

    Parameters
    ----------
    model : nn.Module

    Returns
    -------
    list[nn.Parameter]
    """
    params: list[nn.Parameter] = []
    for module in model.modules():
        if isinstance(module, _GrowRATypes):
            params.extend(module.growra_parameters())
    return params


def get_growra_modules(
    model: nn.Module,
) -> list[GrowRALinear | GrowRAConv2d]:
    """Collect all GrowRA adapter modules from a model.

    Parameters
    ----------
    model : nn.Module

    Returns
    -------
    list[GrowRALinear | GrowRAConv2d]
    """
    return [m for m in model.modules() if isinstance(m, _GrowRATypes)]


def merge_all_growra(model: nn.Module) -> nn.Module:
    """Merge all adapter weights back into the original model layers.

    Replaces each adapter wrapper with a plain ``nn.Linear`` or ``nn.Conv2d``
    whose weights incorporate the learned low-rank adaptation.

    Parameters
    ----------
    model : nn.Module
        Model containing GrowRA adapters. It cannot be an adapter itself: merge
        a bare adapter with its ``merge`` method.

    Returns
    -------
    nn.Module
        Same object with adapter wrappers replaced by merged layers.

    Raises
    ------
    ValueError
        If ``model`` is itself a GrowRA adapter, which cannot be replaced in
        place.
    """
    if isinstance(model, _GrowRATypes):
        raise ValueError(
            f"The model is itself a GrowRA adapter ({type(model).__name__}): "
            "use model.merge(), which returns the merged layer."
        )
    replacements: list[tuple[nn.Module, str, nn.Module]] = []
    named_dict = dict(model.named_modules())

    for full_name, module in named_dict.items():
        if isinstance(module, _GrowRATypes):
            parts = full_name.rsplit(".", 1)
            if len(parts) == 1:
                parent = model
                attr_name = parts[0]
            else:
                parent = named_dict[parts[0]]
                attr_name = parts[1]
            replacements.append((parent, attr_name, module.merge()))

    for parent, attr_name, merged in replacements:
        setattr(parent, attr_name, merged)

    return model


def get_growra_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Extract only the adapter parameters from the model state dict.

    Parameters
    ----------
    model : nn.Module

    Returns
    -------
    dict[str, torch.Tensor]
        State dict containing adapter-related keys (weights, rank, scaling).
    """
    growra_state: dict[str, torch.Tensor] = {}
    for name, module in model.named_modules():
        if isinstance(module, _GrowRATypes):
            prefix = f"{name}." if name else ""
            growra_state[f"{prefix}first_layer.weight"] = (
                module.first_layer.weight.data.clone()
            )
            growra_state[f"{prefix}second_layer.weight"] = (
                module.second_layer.weight.data.clone()
            )
            growra_state[f"{prefix}rank"] = torch.tensor(module.rank)
            growra_state[f"{prefix}scaling"] = torch.tensor(
                module.scaling_fn(max(1, module.rank))
            )
            growra_state[f"{prefix}use_dora"] = torch.tensor(module.use_dora)
            if module.use_dora and module.magnitude is not None:
                growra_state[f"{prefix}magnitude"] = module.magnitude.data.clone()
    return growra_state


# Keys that get_growra_state_dict writes for each adapter (after its prefix).
_STATE_KEYS = (
    "first_layer.weight",
    "second_layer.weight",
    "rank",
    "scaling",
    "use_dora",
    "magnitude",
)


def _state_uses_dora(state: dict[str, torch.Tensor], prefix: str) -> bool:
    """Whether the state saved the adapter of ``prefix`` with DoRA.

    Parameters
    ----------
    state : dict[str, torch.Tensor]
        State dict from :func:`get_growra_state_dict`.
    prefix : str
        Key prefix of the adapter (its module name followed by a dot).

    Returns
    -------
    bool
        Value of the ``use_dora`` entry, ``False`` when it is absent.
    """
    key = f"{prefix}use_dora"
    return key in state and bool(state[key].item())


def _load_adapter_state(
    module: GrowRALinear | GrowRAConv2d, prefix: str, state: dict[str, torch.Tensor]
) -> None:
    """Load the checked state of one adapter (see :func:`load_growra_state_dict`).

    Parameters
    ----------
    module : GrowRALinear | GrowRAConv2d
        Adapter to load into.
    prefix : str
        Key prefix of the adapter (its module name followed by a dot).
    state : dict[str, torch.Tensor]
        State dict, already checked for this adapter.
    """
    A_data = state[f"{prefix}first_layer.weight"]
    B_data = state[f"{prefix}second_layer.weight"]
    _s = state[f"{prefix}scaling"].item()
    # NOTE: callable scaling (e.g. RSLoRA) is replaced with the scalar
    # evaluated at the saved rank. The adaptive schedule is not preserved.
    module._raw_scaling = _s
    module.scaling_fn = lambda _, s=_s: s
    module._scaling.scaling_fn = module.scaling_fn
    state_dora = _state_uses_dora(state, prefix)
    if state_dora:
        module.enable_dora()
    rank = module.rank
    if A_data.shape[0] > rank:
        # New ranks: the rows of A and the columns of B past the current rank,
        # created on the device and dtype of the current weights (the device
        # attribute of the layers can be stale after ``model.to(...)``).
        module.first_layer.layer_out_extension(
            A_data[rank:].to(module.first_layer.weight)
        )
        module.second_layer.layer_in_extension(
            B_data[:, rank:].to(module.second_layer.weight)
        )
    with torch.no_grad():
        module.first_layer.weight.copy_(A_data)
        module.second_layer.weight.copy_(B_data)
        if module.magnitude is not None:
            module.magnitude.copy_(
                state[f"{prefix}magnitude"] if state_dora else module._dora_magnitude()
            )


def load_growra_state_dict(
    model: nn.Module, state: dict[str, torch.Tensor], strict: bool = True
) -> None:
    """Load adapter parameters into a model.

    The keys are relative to ``model``: load a state saved from the same kind of
    module. :meth:`GrowRAModel.growra_state_dict` and
    :meth:`GrowRAModel.load_growra_state_dict` use keys relative to
    ``GrowRAModel.model``, while ``get_growra_state_dict(growra_model)`` adds the
    prefix ``model.``.

    All checks run before any adapter is modified, so a refused state leaves the
    model unchanged. An adapter saved with DoRA switches a module without DoRA
    to DoRA. A module with DoRA loaded from a state without DoRA gets the
    magnitude ``||W + ΔW||`` (per output row) of the loaded weights, at which
    its output equals the output of the saved adapter.

    Parameters
    ----------
    model : nn.Module
        Model with GrowRA layers (must have matching structure).
    state : dict[str, torch.Tensor]
        State dict from :func:`get_growra_state_dict`.
    strict : bool
        Whether every adapter of ``model`` must be in ``state`` and every key of
        ``state`` must belong to an adapter of ``model``, by default True. With
        ``False``, the adapters missing from ``state`` are left unchanged and
        the other keys are ignored.

    Raises
    ------
    KeyError
        If ``strict`` and some adapters are missing from ``state`` or some keys
        of ``state`` belong to no adapter. Also, whatever ``strict``, if an
        adapter has ``first_layer.weight`` but not ``second_layer.weight`` or
        ``scaling``, or ``use_dora`` without ``magnitude`` (malformed state).
    ValueError
        If the stored A and B do not have the shapes of the adapter at the
        stored rank, or if the stored rank is smaller than the adapter's
        current rank (rank reduction is not supported).
    """
    to_load: list[tuple[GrowRALinear | GrowRAConv2d, str]] = []
    expected_keys: set[str] = set()
    missing: list[str] = []
    for name, module in model.named_modules():
        if not isinstance(module, _GrowRATypes):
            continue
        prefix = f"{name}." if name else ""
        expected_keys.update(prefix + key for key in _STATE_KEYS)
        key_a = f"{prefix}first_layer.weight"
        if key_a not in state:
            missing.append(key_a)
            continue
        required = [f"{prefix}second_layer.weight", f"{prefix}scaling"]
        if _state_uses_dora(state, prefix):
            required.append(f"{prefix}magnitude")
        absent = [key for key in required if key not in state]
        if absent:
            raise KeyError(
                f"State dict has '{key_a}' but is missing {absent}. "
                "State dict is malformed."
            )
        A_data = state[key_a]
        B_data = state[f"{prefix}second_layer.weight"]
        new_rank = A_data.shape[0]
        a_shape = (new_rank, *module.first_layer.weight.shape[1:])
        b_weight = module.second_layer.weight
        b_shape = (b_weight.shape[0], new_rank, *b_weight.shape[2:])
        if A_data.shape != a_shape or B_data.shape != b_shape:
            raise ValueError(
                f"Module '{name}': the stored A {tuple(A_data.shape)} and "
                f"B {tuple(B_data.shape)} do not fit the adapter, which expects "
                f"{a_shape} and {b_shape} at rank {new_rank}."
            )
        if new_rank < module.rank:
            raise ValueError(
                f"Cannot load rank {new_rank} into module '{name}' which already "
                f"has rank {module.rank}. Rank reduction is not supported."
            )
        to_load.append((module, prefix))
    unexpected = sorted(set(state) - expected_keys)
    if strict and (missing or unexpected):
        raise KeyError(
            "State dict does not match the GrowRA adapters of the model: "
            f"{len(missing)} adapter(s) missing (e.g. {missing[:3]}), "
            f"{len(unexpected)} unexpected key(s) (e.g. {unexpected[:3]}). "
            "Keys are relative to the module passed (GrowRAModel.growra_state_dict "
            "is relative to GrowRAModel.model). Pass strict=False to load the "
            "matching adapters only."
        )
    for module, prefix in to_load:
        _load_adapter_state(module, prefix, state)
