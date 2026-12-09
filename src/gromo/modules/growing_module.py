import warnings
from collections.abc import Callable, Iterator
from functools import partial
from typing import (
    Any,
    ClassVar,
    Literal,
    Protocol,
    get_args,
    overload,
    runtime_checkable,
)

import numpy as np
import torch
import torch.nn.modules.activation as activation_mod
import torch.nn.modules.dropout as dropout_mod

from gromo.config.loader import load_config
from gromo.utils.kfac import KFACVariant
from gromo.utils.shrinkage import ShrinkageOption, check_shrinkage, fixed_shrinkage
from gromo.utils.tensor_statistic import KroneckerFactorStatistic, TensorStatistic
from gromo.utils.tools import (
    KnownThresholdRuleName,
    SpectrumThreshold,
    ThresholdRule,
    compute_optimal_added_parameters,
    optimal_delta,
    resolve_threshold_rule,
)
from gromo.utils.utils import (
    check_prune_indices,
    compute_tensor_stats,
    get_correct_device,
    known_activations_zero_plus_gradient,
)


# Constants for gradient computation
GRADIENT_COMPUTATION_EPSILON = 1e-5  # Small perturbation for gradient computation

# Signature of the layer extension initializations, see
# `GrowingModule.KNOWN_EXTENSION_INITS`.
ExtensionInit = Callable[[torch.Tensor, torch.Tensor | None, int], None]


@overload
def _bind_threshold(threshold: None, statistic: TensorStatistic) -> None: ...


@overload
def _bind_threshold(
    threshold: float | KnownThresholdRuleName | ThresholdRule,
    statistic: TensorStatistic,
) -> float | SpectrumThreshold: ...


def _bind_threshold(
    threshold: float | KnownThresholdRuleName | ThresholdRule | None,
    statistic: TensorStatistic,
) -> float | SpectrumThreshold | None:
    """Bind a threshold rule to the statistic the thresholded matrix was estimated from.

    Parameters
    ----------
    threshold: float | KnownThresholdRuleName | ThresholdRule | None
        None, a value, the name of a rule of `KNOWN_THRESHOLD_RULES`, or a rule
    statistic: TensorStatistic
        statistic the thresholded matrix was estimated from

    Returns
    -------
    float | SpectrumThreshold | None
        None or the value unchanged, or the rule partially applied with the
        statistic
    """
    if not isinstance(threshold, str) and not callable(threshold):
        return threshold
    # threshold is a name or a rule here; ty keeps "a callable float" in the union.
    return partial(
        resolve_threshold_rule(threshold),  # ty: ignore[invalid-argument-type]
        statistic,
    )


def _read_factor(
    statistic: TensorStatistic, shrinkage: ShrinkageOption
) -> tuple[torch.Tensor, dict[str, Any] | None]:
    """Read a curvature factor for the growth, with the record of its shrinkage.

    The Ledoit-Wolf estimate is computed by the statistic. A fixed intensity is not
    applied here: the caller shrinks the matrix after casting it to the dtype of the
    computation.

    Parameters
    ----------
    statistic: TensorStatistic
        statistic of the factor, S or E
    shrinkage: ShrinkageOption
        shrinkage asked for the factor, already checked

    Returns
    -------
    torch.Tensor
        ``statistic.estimate("ledoit_wolf")`` for ``"ledoit_wolf"``,
        ``statistic()`` otherwise
    dict[str, Any] | None
        record of the shrinkage for ``growth_spectra["shrinkage"]``: None without
        shrinkage, ``{"method": "fixed", "intensity": ...}`` for a fixed intensity,
        and for Ledoit-Wolf the method and the scalars of the estimate
    """
    if isinstance(shrinkage, str):
        matrix = statistic.estimate(shrinkage)
        # only a KroneckerFactorStatistic returns a Ledoit-Wolf estimate
        assert isinstance(statistic, KroneckerFactorStatistic)
        estimate = statistic.last_ledoit_wolf
        assert estimate is not None
        return matrix, {
            "method": "ledoit_wolf",
            "intensity": estimate.intensity,
            "mean_eigenvalue": estimate.mean_eigenvalue,
            "beta2": estimate.beta2,
            "delta2": estimate.delta2,
            "effective_samples": estimate.effective_samples,
        }
    record = {"method": "fixed", "intensity": shrinkage} if shrinkage > 0 else None
    return statistic(), record


def _cast_spectra(spectra: dict[str, Any], dtype: torch.dtype) -> dict[str, Any]:
    """Cast the tensors of a spectra dictionary back to a given dtype.

    Parameters
    ----------
    spectra: dict[str, Any]
        nested dictionary as filled by `compute_optimal_added_parameters`
    dtype: torch.dtype
        dtype to cast the recorded tensors to

    Returns
    -------
    dict[str, Any]
        the same dictionary, with its tensors cast
    """
    for entry in spectra.values():
        if not isinstance(entry, dict):
            continue
        for key, value in entry.items():
            if isinstance(value, torch.Tensor):
                entry[key] = value.to(dtype=dtype)
    return spectra


class MergeGrowingModule(torch.nn.Module):
    """
    Module to connect multiple modules with an merge operation.
    This module does not perform the merge operation, it is done by the user.
    """

    def __init__(
        self,
        post_merge_function: torch.nn.Module = torch.nn.Identity(),
        previous_modules: list["MergeGrowingModule | GrowingModule"] | None = None,
        next_modules: list["MergeGrowingModule | GrowingModule"] | None = None,
        allow_growing: bool = False,
        tensor_s_shape: tuple[int, int] | None = None,
        device: torch.device | None = None,
        name: str | None = None,
    ) -> None:
        super(MergeGrowingModule, self).__init__()
        self._name = name
        self.name = (
            self.__class__.__name__
            if name is None
            else f"{self.__class__.__name__}({name})"
        )
        self._config_data, _ = load_config()
        self.device = get_correct_device(self, device)

        self.post_merge_function: torch.nn.Module = post_merge_function
        if self.post_merge_function:
            self.post_merge_function = self.post_merge_function.to(self.device)
        self._allow_growing = allow_growing

        self.store_input = 0
        self.input = None

        self.store_activity = 0
        self.activity = None

        self.tensor_s = TensorStatistic(
            tensor_s_shape,
            update_function=self.compute_s_update,
            device=self.device,
            name=f"S({self.name})",
        )

        self.previous_tensor_s: TensorStatistic | None = None
        self.previous_tensor_m: TensorStatistic | None = None

        self.previous_modules: list[MergeGrowingModule | GrowingModule] = []
        self.set_previous_modules(previous_modules)
        self.next_modules: list[MergeGrowingModule | GrowingModule] = []
        self.set_next_modules(next_modules)

    @property
    def input_volume(self) -> int:
        """Expected input volume

        Returns
        -------
        int
            input volume

        Raises
        ------
        NotImplementedError
            abstract method
        """
        raise NotImplementedError

    @property
    def output_volume(self) -> int:
        """Expected output volume

        Returns
        -------
        int
            output volume

        Raises
        ------
        NotImplementedError
            abstract method
        """
        raise NotImplementedError

    @property
    def number_of_successors(self) -> int:
        """Get the number of succeeding modules

        Returns
        -------
        int
            number of next modules
        """
        return len(self.next_modules)

    @property
    def number_of_predecessors(self) -> int:
        """Get the number of preceding modules

        Returns
        -------
        int
            number of previous modules
        """
        return len(self.previous_modules)

    def grow(self):
        """
        Function to call after growing previous or next modules.
        """
        # mainly used to reset the shape of the tensor S, M, prev S and prev M
        self.set_next_modules(self.next_modules)
        self.set_previous_modules(self.previous_modules)

    def add_next_module(self, module: "MergeGrowingModule | GrowingModule") -> None:
        """
        Add a module to the next modules of the current module.

        Parameters
        ----------
        module: MergeGrowingModule | GrowingModule
            next module to add
        """
        self.next_modules.append(module)
        self.set_next_modules(
            self.next_modules
        )  # TODO: maybe it is possible to avoid this

    def add_previous_module(self, module: "MergeGrowingModule | GrowingModule") -> None:
        """
        Add a module to the previous modules of the current module.

        Parameters
        ----------
        module: MergeGrowingModule | GrowingModule
            previous module to add
        """
        self.previous_modules.append(module)
        self.set_previous_modules(self.previous_modules)

    def set_next_modules(
        self, next_modules: list["MergeGrowingModule | GrowingModule"]
    ) -> None:
        """
        Set the next modules of the current module.

        Parameters
        ----------
        next_modules: list[MergeGrowingModule | GrowingModule]
            list of next modules

        Raises
        ------
        NotImplementedError
            abstract method
        """
        raise NotImplementedError

    def set_previous_modules(
        self, previous_modules: list["MergeGrowingModule | GrowingModule"]
    ) -> None:
        """
        Set the previous modules of the current module.

        Parameters
        ----------
        previous_modules: list[MergeGrowingModule | GrowingModule]
            list of previous modules

        Raises
        ------
        NotImplementedError
            abstract method
        """
        raise NotImplementedError

    def __str__(self, verbose=1):
        if verbose == 0:
            return f"{self.__class__.__name__} module."
        elif verbose == 1:
            previous_modules = (
                len(self.previous_modules) if self.previous_modules else "no"
            )
            next_modules = len(self.next_modules) if self.next_modules else "no"
            return (
                f"{self.__class__.__name__} module with {previous_modules} "
                f"previous modules and {next_modules} next modules."
            )
        elif verbose >= 2:
            txt = [
                f"{self.__class__.__name__} module.",
                f"\tPrevious modules: {self.previous_modules}",
                f"\tNext modules: {self.next_modules}",
                f"\tPost merge function: {self.post_merge_function}",
                f"\tAllow growing: {self._allow_growing}",
                f"\tStore input: {self.store_input}",
                f"\tStore activity: {self.store_activity}",
                f"\tTensor S: {self.tensor_s}",
                f"\tPrevious tensor S: {self.previous_tensor_s}",
                f"\tPrevious tensor M: {self.previous_tensor_m}",
            ]
            return "\n".join(txt)
        else:
            raise ValueError(f"verbose={verbose} is not a valid value.")

    def __repr__(self, *args: Any, **kwargs: Any):
        return self.__str__(*args, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the module.
        If needed, store the activity and pre-activity tensors.

        Parameters
        ----------
        x: torch.Tensor
            input tensor

        Returns
        -------
        torch.Tensor
            output tensor
        """
        for t in (self.tensor_s, self.previous_tensor_s, self.previous_tensor_m):
            if t:
                t.updated = False

        if self.store_input > 0:
            self.input = x
            self.input.retain_grad()

        if self.post_merge_function and (x is not None):
            y = self.post_merge_function(x)
        else:
            y = x

        if self.store_activity > 0:
            self.activity = y.detach()
            self.tensor_s.updated = False  # reset the update flag

        return y

    @property
    def pre_activity(self) -> torch.Tensor:
        """Get the pre activity of the layer

        Returns
        -------
        torch.Tensor
            pre activity tensor
        """
        return self.input

    def projected_v_goal(self) -> torch.Tensor:
        """
        Compute the projected gradient of the goal with respect to the activity of the layer.

        dLoss/dA_proj := dLoss/dA - dW B[-1] where A is the pre-activation vector of the
        layer, and dW the optimal delta for all the previous layers

        Returns
        -------
        torch.Tensor
            projected gradient of the goal with respect to the activity of the next layer
            dLoss/dA - dW B[-1]
        """
        v_proj = self.pre_activity.grad.clone().detach()
        for module in self.previous_modules:
            if isinstance(module, GrowingModule):
                v_proj -= module.optimal_delta_layer(module.input)
            elif isinstance(module, MergeGrowingModule):
                for prev_module in module.previous_modules:
                    v_proj -= prev_module.optimal_delta_layer(prev_module.input)

        return v_proj

    def compute_s_update(
        self, position_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, int]:
        """
        Compute the update of the tensor S. Should be added to the type of layer.

        Parameters
        ----------
        position_mask : torch.Tensor | None
            mask of the valid positions, of shape ``input.shape[:-1]``, e.g. (N, R)
            for an input of shape (N, R, d); a non-zero entry marks a valid
            position. The statistics sum over the valid positions only, but the
            sample count stays the number of sequences N. Ignored for 2-D inputs.
            None, by default, uses every position.

        Returns
        -------
        torch.Tensor
            update of the tensor S
        int
            number of samples used to compute the update

        Raises
        ------
        NotImplementedError
            abstract method
        """
        raise NotImplementedError

    def compute_previous_s_update(
        self, position_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, int]:
        """
        Compute the update of the tensor S for the input of all previous modules.

        Parameters
        ----------
        position_mask : torch.Tensor | None
            mask of the valid positions, of shape ``input.shape[:-1]``, e.g. (N, R)
            for an input of shape (N, R, d); a non-zero entry marks a valid
            position. The statistics sum over the valid positions only, but the
            sample count stays the number of sequences N. Ignored for 2-D inputs.
            None, by default, uses every position.

        Returns
        -------
        torch.Tensor
            update of the tensor S
        int
            number of samples used to compute the update

        Raises
        ------
        NotImplementedError
            abstract method
        """
        raise NotImplementedError

    def compute_previous_m_update(
        self, position_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, int]:
        """
        Compute the update of the tensor M for the input of all previous modules.

        Parameters
        ----------
        position_mask : torch.Tensor | None
            mask of the valid positions, of shape ``input.shape[:-1]``, e.g. (N, R)
            for an input of shape (N, R, d); a non-zero entry marks a valid
            position. The statistics sum over the valid positions only, but the
            sample count stays the number of sequences N. Ignored for 2-D inputs.
            None, by default, uses every position.

        Returns
        -------
        torch.Tensor
            update of the tensor M
        int
            number of samples used to compute the update

        Raises
        ------
        NotImplementedError
            abstract method
        """
        raise NotImplementedError

    def init_computation(self, accumulation_dtype: torch.dtype | None = None) -> None:
        """
        Initialize the computation of the optimal added parameters.

        Parameters
        ----------
        accumulation_dtype : torch.dtype | None
            dtype of the running sums of the statistics (see `TensorStatistic.init`);
            None sums in the dtype of the updates
        """
        self.store_input = True
        self.store_activity = True
        self.tensor_s.init(accumulation_dtype)
        for module in self.previous_modules:
            module.store_input = True
            module.store_pre_activity = True
        if self.previous_tensor_s is not None:
            self.previous_tensor_s.init(accumulation_dtype)
        if self.previous_tensor_m is not None:
            self.previous_tensor_m.init(accumulation_dtype)

    def update_computation(
        self,
        update_covariance_loss_gradient: bool = True,  # noqa: ARG002
        position_mask: torch.Tensor | None = None,
    ) -> None:
        """
        Update the computation of the optimal added parameters.

        Parameters
        ----------
        update_covariance_loss_gradient: bool
            accepted for interface compatibility; merge modules have no
            gradient-covariance statistic.
        position_mask : torch.Tensor | None
            mask of the valid positions; not supported by merge modules, must be None

        Raises
        ------
        NotImplementedError
            if a position mask is given
        """
        if position_mask is not None:
            raise NotImplementedError(
                f"The position mask is not supported by {type(self).__name__}. "
                f"(error in {self.name})"
            )
        self.tensor_s.update()
        if self.previous_tensor_s is not None:
            self.previous_tensor_s.update()
        if self.previous_tensor_m is not None:
            self.previous_tensor_m.update()

    def update_covariance_loss_gradient(
        self,
        count_samples: bool = True,  # noqa: ARG002
        position_mask: torch.Tensor | None = None,
    ) -> None:
        """
        No-op: merge modules have no gradient-covariance statistic.

        Parameters
        ----------
        count_samples : bool
            accepted for interface compatibility
        position_mask : torch.Tensor | None
            mask of the valid positions; not supported by merge modules, must be None

        Raises
        ------
        NotImplementedError
            if a position mask is given
        """
        if position_mask is not None:
            raise NotImplementedError(
                f"The position mask is not supported by {type(self).__name__}. "
                f"(error in {self.name})"
            )

    def clear_pre_activity_grad(self) -> None:
        """Clear the retained gradient of the stored input (this module's pre-activity).

        ``forward`` calls ``self.input.retain_grad()`` whenever ``store_input``
        is set, so — unlike a plain ``GrowingModule`` — the merge node's own
        input tensor is where the gradient accumulates across backward passes.
        """
        if self.input is not None and self.input.grad is not None:
            self.input.grad = None

    def reset_computation(self) -> None:
        """
        Reset the computation of the optimal added parameters.
        """
        self.store_input = False
        self.store_activity = False
        self.tensor_s.reset()
        for module in self.previous_modules:
            module.store_input = False
            module.store_pre_activity = False
        if self.previous_tensor_s is not None:
            self.previous_tensor_s.reset()
        if self.previous_tensor_m is not None:
            self.previous_tensor_m.reset()

    def delete_update(self, include_previous: bool = False) -> None:
        """
        Delete the update of the optimal added parameters.
        """
        self.activity = None
        self.input = None

        if include_previous:
            for previous_module in self.previous_modules:
                if isinstance(previous_module, GrowingModule):
                    previous_module.delete_update(
                        include_previous=False, delete_output=True
                    )

    def compute_optimal_delta(
        self,
        update: bool = True,
        return_deltas: bool = False,
        force_pseudo_inverse: bool = False,
        dtype: torch.dtype = torch.float32,
        worst_case_numerical_floor: bool = True,
    ) -> list[tuple[torch.Tensor, torch.Tensor]] | None:
        """
        Compute the optimal delta for each previous layer using current S and M tensors.
        dW* = M S[-1]^-1 (if needed we use the pseudo-inverse)
        Compute dW* (and dBias* if needed) and update the optimal_delta_layer attribute.

        Parameters
        ----------
        update: bool
            if True update the optimal delta layer attribute, by default True
        return_deltas: bool
            if True return the deltas, by default False
        force_pseudo_inverse: bool
            if True, use the pseudo-inverse to compute the optimal delta even if the, by default False
            matrix is invertible
        dtype: torch.dtype
            dtype for S and M during the computation
        worst_case_numerical_floor: bool
            whether the numerical floor of the pseudo-inverse includes its
            worst-case term (see `optimal_delta`)

        Returns
        -------
        list[tuple[torch.Tensor, torch.Tensor]] | None
            optimal delta for the weights and the biases if needed
        """
        assert self.previous_tensor_s is not None, (
            f"No previous tensor S for {self.name}."
        )
        assert self.previous_tensor_m is not None, (
            f"No previous tensor M for {self.name}."
        )
        previous_tensor_s = self.previous_tensor_s()
        previous_tensor_m = self.previous_tensor_m()
        assert previous_tensor_s.shape[0] == self.total_in_features, (
            f"The inverse of S should have the same number of features as the input "
            f"of all previous modules. Expected {self.total_in_features}. Got {previous_tensor_s.shape[0]}."
        )
        assert previous_tensor_m.shape == (self.total_in_features, self.in_features), (
            f"The tensor M should have shape ({self.total_in_features}, {self.in_features}). "
            f"Got {previous_tensor_m.shape}."
        )
        delta, self.parameter_update_decrease = optimal_delta(
            previous_tensor_s,
            previous_tensor_m,
            dtype=dtype,
            force_pseudo_inverse=force_pseudo_inverse,
            worst_case_numerical_floor=worst_case_numerical_floor,
        )

        deltas = []
        current_index = 0
        for module in self.previous_modules:
            if isinstance(module, MergeGrowingModule):
                continue
            delta_w = delta[:, current_index : current_index + module.in_features]
            if module.use_bias:
                delta_b = delta[:, current_index + module.in_features]
            else:
                delta_b = None

            # change the shape of the delta_w and delta_b to match the layer
            delta_w = delta_w.reshape(*module.weight.shape)
            if update:
                module.optimal_delta_layer = module.layer_of_tensor(delta_w, delta_b)
            # elif isinstance(module, MergeGrowingModule):
            #     if update:
            #         if module.post_merge_function.is_non_linear():
            #             warnings.warn(
            #                 f"The previous module {module.name} is a MergeGrowingModule with a non-linear post merge function. "
            #                 f"The optimal delta may not be accurate.",
            #                 UserWarning,
            #             )
            #         else:
            #             module.set_optimal_delta_layers(delta_w, delta_b)

            if return_deltas:
                deltas.append((delta_w, delta_b))

            current_index += module.in_features + module.use_bias

        if return_deltas:
            return deltas
        else:
            return None

    def _grow_post_merge_function(self, extension_size: int) -> None:
        """Apply growth to sized activation functions

        Parameters
        ----------
        extension_size: int
            size of extension
        """
        if isinstance(self.post_merge_function, torch.nn.Sequential):
            for module in self.post_merge_function:
                if hasattr(module, "grow"):
                    module.grow(extension_size)  # type: ignore
        elif hasattr(self.post_merge_function, "grow"):
            self.post_merge_function.grow(extension_size)  # type: ignore

    def update_size(self) -> None:
        """
        Update the size of the module
        Check number of previous modules and update input channels and tensor sizes
        """
        if len(self.previous_modules) > 0:
            new_size: int = self.previous_modules[0].out_features
            self.in_features = new_size
        self.total_in_features = self.sum_in_features(with_bias=True)

        tensor_s_shape = (
            self.in_features + int(self.use_bias),
            self.in_features + int(self.use_bias),
        )
        if self.tensor_s._shape != tensor_s_shape:
            self.tensor_s = TensorStatistic(
                tensor_s_shape,
                update_function=self.compute_s_update,
                device=self.device,
                name=f"S({self.name})",
            )

        if self.total_in_features > 0:
            if self.previous_tensor_s._shape != (
                self.total_in_features,
                self.total_in_features,
            ):
                self.previous_tensor_s = TensorStatistic(
                    (
                        self.total_in_features,
                        self.total_in_features,
                    ),
                    device=self.device,
                    name=f"S[-1]({self.name})",
                    update_function=self.compute_previous_s_update,
                )
            if self.previous_tensor_m._shape != (
                self.total_in_features,
                self.in_features,
            ):
                self.previous_tensor_m = TensorStatistic(
                    (self.total_in_features, self.in_features),
                    device=self.device,
                    name=f"M[-1]({self.name})",
                    update_function=self.compute_previous_m_update,
                )
        else:
            self.previous_tensor_s = None
            self.previous_tensor_m = None

    @property
    def number_of_parameters(self) -> int:
        """Get the number of parameters of the layer

        Returns
        -------
        int
            number of parameters
        """
        return 0

    def parameters(
        self,
        recurse: bool = True,  # noqa: ARG002
    ) -> Iterator[torch.nn.Parameter]:
        """Parameter iterator

        Parameters
        ----------
        recurse: bool
            use recursion, by default True

        Returns
        -------
        Iterator[torch.nn.Parameter]
            parameters iterator
        """
        return iter([])

    def sum_in_features(self, with_bias: bool = False) -> int:
        """Count total in_features of previous modules

        Parameters
        ----------
        with_bias: bool
            add bias to the sum, by default False

        Returns
        -------
        int
            sum of previous in_features
        """
        if with_bias:
            return sum(
                module.in_features + int(module.use_bias)
                for module in self.previous_modules
                if isinstance(module, GrowingModule)
            )
        return sum(
            module.in_features
            for module in self.previous_modules
            if isinstance(module, GrowingModule)
        )

    def sum_out_features(self) -> int:
        """Count total out_features of next modules

        Returns
        -------
        int
            sum of next out_features
        """
        return np.sum([module.out_features for module in self.next_modules])

    def update_scaling_factor(self, scaling_factor: torch.Tensor | float) -> None:
        """
        Update the scaling factor of all next modules and
        the output_extension_scaling of the previous modules.
        Does only work if previous and next modules are GrowingModule.

        Parameters
        ----------
        scaling_factor: torch.Tensor | float
            scaling factor to apply to the optimal delta

        Raises
        ------
        TypeError
            if the previous and next modules are not of type GrowingModule
        """
        if isinstance(scaling_factor, torch.Tensor):
            scaling_factor = scaling_factor.item()
        for module in self.previous_modules:
            if isinstance(module, GrowingModule):
                module.output_extension_scaling = scaling_factor  # type: ignore
            else:
                raise TypeError(
                    f"Previous module must be a GrowingModule, got {type(module)}"
                )
        for module in self.next_modules:
            if isinstance(module, GrowingModule):
                # Use the legacy aggregated setter to fan out to all sub-factors
                # (matching the historical behaviour of update_scaling_factor).
                module.scaling_factor = scaling_factor  # type: ignore
            else:
                raise TypeError(
                    f"Next module must be a GrowingModule, got {type(module)}"
                )

    def __del__(self) -> None:
        # Delete previous GrowingModules
        for prev_module in list(self.previous_modules):
            if isinstance(prev_module, GrowingModule):
                prev_module.__del__()
            elif isinstance(prev_module, MergeGrowingModule):
                if self in prev_module.next_modules:
                    prev_module.next_modules.remove(self)
                    prev_module.update_size()
        self.previous_modules = []
        # Delete next GrowingModules
        for next_module in list(self.next_modules):
            if isinstance(next_module, GrowingModule):
                next_module.__del__()
            elif isinstance(next_module, MergeGrowingModule):
                if self in next_module.previous_modules:
                    next_module.previous_modules.remove(self)
                    next_module.update_size()
        self.next_modules = []


@runtime_checkable
class SupportsExtendedForward(Protocol):
    """Protocol for modules that provide an extended_forward method.

    Modules implementing this protocol can be used inside ``post_layer_function``
    of a :class:`GrowingModule` without requiring a separate
    ``extended_post_layer_function``.

    :meth:`extended_forward` receives both the *main* pre-activation ``x`` (N
    channels / features) and the *extension* pre-activation ``x_ext`` (M channels
    / features), and must return both processed tensors.  This mirrors the
    ``(activity, supplementary_activity)`` convention of
    :meth:`GrowingModule.extended_forward`.
    """

    def extended_forward(
        self, x: torch.Tensor | None, x_ext: torch.Tensor | None
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Apply the module to both the main and extension pre-activations.

        Parameters
        ----------
        x: torch.Tensor | None
            Main pre-activation tensor (N channels / features), or ``None``
            when the main path is irrelevant.
        x_ext: torch.Tensor | None
            Extension pre-activation tensor (M channels / features), or ``None``
            when there is no extension.

        Returns
        -------
        tuple[torch.Tensor | None, torch.Tensor | None]
            ``(processed_x, processed_x_ext)`` — both tensors after applying
            the module, retaining their respective shapes.  ``None`` inputs
            propagate as ``None`` outputs.
        """
        ...


def is_passthrough(module: torch.nn.Module) -> bool:
    """Check if a module is a passthrough layer (no learnable parameters/buffers)."""
    cls = module.__class__
    if cls is torch.nn.Identity:
        return True
    if cls.__module__ == dropout_mod.__name__:
        return True
    return (
        cls.__module__ == activation_mod.__name__
        and len(list(module.parameters(recurse=False))) == 0
        and len(list(module.buffers(recurse=False))) == 0
        and not isinstance(
            module, (torch.nn.PReLU, torch.nn.MultiheadAttention, torch.nn.GLU)
        )
    )


class GrowingModule(torch.nn.Module):
    """
    Abstract class for a Module of dynamic size

    Parameters
    ----------
    layer: torch.nn.Module
        layer of the module
    tensor_s_shape: tuple[int, int] | None
        shape of the tensor S
    tensor_m_shape: tuple[int, int] | None
        shape of the tensor M
    post_layer_function: torch.nn.Module
        function to apply after the layer, by default torch.nn.Identity()
    extended_post_layer_function: torch.nn.Module | None
        extended function to apply after the layer, by default None
    allow_growing: bool
        if True, the module can grow (require a previous GrowingModule)
    previous_module: torch.nn.Module | None
        previous module
    next_module: torch.nn.Module | None
        next module
    device: torch.device | None
        device to use
    name: str | None
        name of the module
    target_in_neurons: int | None
        target fan-in size, by default None
    initial_in_neurons: int | None
        initial fan-in size, by default None

    Attributes
    ----------
    KNOWN_EXTENSION_INITS: ClassVar[dict[str, ExtensionInit]]
        Initializations available by name for the layer extensions.

        Each value is applied to the extension weight tensor and to the extension
        bias tensor, if the layer has a bias, with the signature ``ExtensionInit``:

        tensor: torch.Tensor
            Tensor of the weight/bias extension, to initialize.
        reference_tensor: torch.Tensor | None
            Weight/bias tensor from the layer before extension.
        fan_in: int
            The fan_in of the layer, after including the extension.

        An initialization may also modify the existing weights/biases, by mutating
        ``reference_tensor``.
    """

    def __init__(
        self,
        layer: torch.nn.Module,
        tensor_s_shape: tuple[int, int] | None = None,
        tensor_m_shape: tuple[int, int] | None = None,
        post_layer_function: torch.nn.Module = torch.nn.Identity(),
        extended_post_layer_function: torch.nn.Module | None = None,
        allow_growing: bool = True,
        previous_module: torch.nn.Module | None = None,
        next_module: torch.nn.Module | None = None,
        device: torch.device | None = None,
        name: str | None = None,
        target_in_neurons: int | None = None,
        initial_in_neurons: int | None = None,
    ) -> None:
        if tensor_s_shape is None:
            warnings.warn(
                "The tensor S shape is not provided."
                "It will automatically be determined but we encourage to provide it.",
                UserWarning,
            )
        else:
            assert len(tensor_s_shape) == 2, "The shape of the tensor S must be 2D."
            assert tensor_s_shape[0] == tensor_s_shape[1], "The tensor S must be square."
            if tensor_m_shape is not None:
                assert tensor_s_shape[0] == tensor_m_shape[0], (
                    f"The input matrices S and M must have compatible shapes."
                    f"(got {tensor_s_shape=} and {tensor_m_shape=})"
                )

        super(GrowingModule, self).__init__()
        self._name = name
        self.name = (
            self.__class__.__name__
            if name is None
            else f"{self.__class__.__name__}({name})"
        )
        self.target_in_neurons = target_in_neurons
        self._initial_in_neurons = initial_in_neurons
        self._config_data, _ = load_config()
        self.device = get_correct_device(self, device)

        self.layer: torch.nn.Module = layer.to(self.device)
        # TODO: don't allow non-linearity if prev module is merge
        self.post_layer_function: torch.nn.Module = post_layer_function.to(self.device)
        if extended_post_layer_function is not None:
            self._has_explicit_extended_post_layer_function: bool = True
            warnings.warn(
                "The `extended_post_layer_function` parameter is deprecated and will be "
                "removed in a future version. Implement `extended_forward` on the modules "
                "used in `post_layer_function` instead (see `SupportsExtendedForward`).",
                DeprecationWarning,
                stacklevel=2,
            )
            self.extended_post_layer_function: torch.nn.Module = (
                extended_post_layer_function.to(self.device)
            )
        else:
            self._has_explicit_extended_post_layer_function = False
            self.extended_post_layer_function = self.post_layer_function

        self._allow_growing = allow_growing
        assert not self._allow_growing or isinstance(
            previous_module, (GrowingModule, MergeGrowingModule)
        ), (
            f"to grow previous_module must be an instance of GrowingModule"
            f"or MergeGrowingModule, but got {type(previous_module)}"
        )

        self.next_module: torch.nn.Module | None = next_module
        self.previous_module: torch.nn.Module | None = previous_module

        self.__dict__["store_input"] = False
        self.__dict__["store_pre_activity"] = False
        # self.store_activity = False

        self._internal_store_input = False
        self._internal_store_pre_activity = False
        # self._internal_store_activity = False

        self._input: torch.Tensor | None = None
        self._pre_activity: torch.Tensor | None = None
        self._input_size: tuple[int, ...] | None = None

        # K-FAC variant of tensor_s and covariance_loss_gradient, see set_kfac_variant
        self._kfac_variant: KFACVariant | None = None
        self._tensor_s = TensorStatistic(
            tensor_s_shape,
            update_function=self.compute_s_update,
            device=self.device,
            name=f"S({self.name})",
        )
        self.tensor_m = TensorStatistic(
            tensor_m_shape,
            update_function=self.compute_m_update,
            device=self.device,
            name=f"M({self.name})",
        )

        # the optimal update used to compute v_projected
        self.optimal_delta_layer: torch.nn.Module | None = None
        # Three independent scaling tensors:
        #  * optimal_delta_scaling scales optimal_delta_layer
        #  * input_extension_scaling scales extended_input_layer (this layer)
        #  * output_extension_scaling scales extended_output_layer (this layer's
        #    output extension, consumed by the next module's extended_forward)
        self.optimal_delta_scaling: torch.Tensor = torch.zeros(1, device=self.device)
        self.optimal_delta_scaling.requires_grad = True
        self.input_extension_scaling: torch.Tensor = torch.zeros(1, device=self.device)
        self.input_extension_scaling.requires_grad = True
        self.output_extension_scaling: torch.Tensor = torch.zeros(1, device=self.device)
        self.output_extension_scaling.requires_grad = True
        # Legacy aggregated scalar; kept in sync by the scaling_factor setter so old
        # callers reading `module.scaling_factor` keep working.
        self.scaling_factor: torch.Tensor = torch.zeros(1, device=self.device)
        self.scaling_factor.requires_grad = True

        self.extended_input_layer: torch.nn.Module | None = None
        self.extended_output_layer: torch.nn.Module | None = None

        # when updating a layer with t * optimal_delta_layer having a change of activity
        # of dA we have L(A + dA) = L(A) - t * parameter_update_decrease + o(t)
        self.parameter_update_decrease: torch.Tensor | None = None

        # when increasing this layer with sqrt(t) * extended_input_layer and
        # the previous with sqrt(t) * extended_output_layer having a change of activity
        # of dA we have (with sigma the activation function in post_layer_function):
        # L(A + dA) = L(A) - t * sigma'(0) * (eigenvalues_extension ** 2).sum() + o(t)
        # The squared form above holds when the singular values are applied to the
        # extension weights. When they are ignored (unit-scaled alpha and omega) the
        # contribution is linear and the square must be dropped (see
        # _first_order_uses_squared_singular_values and first_order_improvement).
        self.eigenvalues_extension: torch.Tensor | None = None
        # True when first_order_improvement must square eigenvalues_extension, i.e. when
        # sqrt(singular value) is baked into the extension weights; False in the
        # ignore_singular_values regime where alpha and omega are unit-scaled.
        self._first_order_uses_squared_singular_values: bool = True
        # Spectra recorded at the last collecting compute_optimal_updates call. It is a
        # snapshot: later changes to the update (sub-selection, rescaling) do not
        # update it.
        self.growth_spectra: dict[str, Any] | None = None
        self._activation_gradient_previous_module: torch.Tensor | None = None

        self.delta_raw: torch.Tensor | None = None

        # if self._allow_growing: # FIXME: should we add this condition?
        self.tensor_m_prev = TensorStatistic(
            None,
            update_function=self.compute_m_prev_update,
            device=self.device,
            name=f"M_prev({self.name})",
        )
        self.cross_covariance = TensorStatistic(
            None,
            update_function=self.compute_cross_covariance_update,
            device=self.device,
            name=f"C({self.name})",
        )
        # Empirical Fisher / gradient covariance of the pre-activity on the
        # output-channel axis: E[g g^T] for per-sample gradient vectors g,
        # equivalently E[dA^T dA] for batched dA. Shape (cp, cp).
        self.covariance_loss_gradient = TensorStatistic(
            None,
            update_function=self.compute_covariance_loss_gradient_update,
            device=self.device,
            name=f"E({self.name})",
        )

    @property
    def in_neurons(self) -> int:
        """Number of input neurons

        Returns
        -------
        int
            number of input neurons

        Raises
        ------
        NotImplementedError
            abstract method
        """
        raise NotImplementedError

    @property
    def in_features(self) -> int:
        """Fan-in size

        Returns
        -------
        int
            fan-in size

        Raises
        ------
        NotImplementedError
            abstract method
        """
        raise NotImplementedError

    @property
    def out_features(self) -> int:
        """Fan-out size

        Returns
        -------
        int
            fan-out size

        Raises
        ------
        NotImplementedError
            abstract method
        """
        raise NotImplementedError

    # Parameters
    @property
    def input_volume(self) -> int:
        """Expected input volume

        Returns
        -------
        int
            input volume

        Raises
        ------
        NotImplementedError
            abstract method
        """
        raise NotImplementedError

    @property
    def output_volume(self) -> int:
        """Expected output volume

        Returns
        -------
        int
            output volume

        Raises
        ------
        NotImplementedError
            abstract method
        """
        raise NotImplementedError

    # Information functions
    @property
    def weight(self) -> torch.Tensor:
        """Get the weight of the layer

        Returns
        -------
        torch.Tensor
            weight tensor
        """
        return self.layer.weight

    @property
    def bias(self) -> torch.Tensor:
        """Get the bias of the layer

        Returns
        -------
        torch.Tensor
            bias tensor
        """
        return self.layer.bias

    @property
    def activation_gradient(self) -> torch.Tensor:
        """
        Return the derivative of the activation function before this layer at 0+.

        /!/ A caching mechanism is used to avoid recomputing the value multiple times.
        Therefore, if the previous module changes its post layer function,
        the cache must be cleared manually by setting
        _activation_gradient_previous_module to None.

        Returns
        -------
        torch.Tensor
            derivative of the activation function before this layer at 0+

        Raises
        ------
        NotImplementedError
            abstract method
        """
        if self._activation_gradient_previous_module is None:
            if isinstance(self.previous_module, GrowingModule):
                inspected_function = self.previous_module.post_layer_function
            elif isinstance(self.previous_module, MergeGrowingModule):
                inspected_function = self.previous_module.post_merge_function
            else:
                raise NotImplementedError(
                    f"The computation of the activation gradient is not implemented yet "
                    f"for {type(self.previous_module)} as previous module."
                )

            if type(inspected_function) in known_activations_zero_plus_gradient:
                self._activation_gradient_previous_module = torch.tensor(
                    known_activations_zero_plus_gradient[type(inspected_function)],
                    device=self.device,
                )
            elif isinstance(inspected_function, torch.nn.Sequential):
                value = torch.tensor(1.0, device=self.device)
                for module in inspected_function:
                    if type(module) in known_activations_zero_plus_gradient:
                        value *= known_activations_zero_plus_gradient[type(module)]
                    elif isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                        pass
                    else:
                        warnings.warn(
                            f"The computation of the activation gradient does not work "
                            f"necessarily with {type(module)} in a Sequential. "
                            f"We will try to compute it numerically.",
                            UserWarning,
                        )

                        value *= torch.func.grad(  # pyright: ignore[reportPrivateImportUsage]
                            module
                        )(torch.tensor(GRADIENT_COMPUTATION_EPSILON, device=self.device))
                self._activation_gradient_previous_module = value

            else:
                warnings.warn(
                    f"The computation of the activation gradient does not work "
                    f"necessarily with {type(inspected_function)}. "
                    f"We will try to compute it numerically.",
                    UserWarning,
                )
                self._activation_gradient_previous_module = torch.func.grad(  # pyright: ignore[reportPrivateImportUsage]
                    inspected_function
                )(torch.tensor(GRADIENT_COMPUTATION_EPSILON, device=self.device))
        assert self._activation_gradient_previous_module is not None
        return self._activation_gradient_previous_module

    def parameters(self, recurse: bool = True) -> Iterator[torch.nn.Parameter]:
        """
        Return the parameters of the layer.

        Parameters
        ----------
        recurse: bool
            if True, return the parameters of the submodules

        Returns
        -------
        Iterator[torch.nn.Parameter]
            iterator over the parameters of the layer
        """
        return self.layer.parameters(recurse=recurse)

    def number_of_parameters(self) -> int:
        """
        Return the number of parameters of the layer.

        Returns
        -------
        int
            number of parameters
        """
        return sum(p.numel() for p in self.parameters())

    def set_scaling_factor(self, factor: float) -> None:
        """Assign scaling factor to all growing layers

        Parameters
        ----------
        factor: float
            scaling factor
        """
        self.scaling_factor = factor  # type: ignore

    def __str__(self, verbose=0):
        if verbose == 0:
            return f"{self.name} module with {self.number_of_parameters()} parameters."
        elif verbose == 1:
            return (
                f"{self.name} module with {self.number_of_parameters()} parameters "
                f"({self._allow_growing=}, {self.store_input=}, "
                f"{self.store_pre_activity=})."
            )
        elif verbose >= 2:
            txt = [
                f"{self.name} module with {self.number_of_parameters()} parameters.",
                f"\tLayer: {self.layer}",
                f"\tPost layer function: {self.post_layer_function}",
                f"\tAllow growing: {self._allow_growing}",
                f"\tStore input: {self.store_input}",
                f"\t{self._internal_store_input=}",
                f"\tStore pre-activity: {self.store_pre_activity}",
                f"\t{self._internal_store_pre_activity=}",
                f"\tTensor S (internal): {self._tensor_s}",
                f"\tTensor S: {self.tensor_s}",
                f"\tTensor M: {self.tensor_m}",
                f"\tOptimal delta layer: {self.optimal_delta_layer}",
                f"\tExtended input layer: {self.extended_input_layer}",
                f"\tExtended output layer: {self.extended_output_layer}",
            ]
            return "\n".join(txt)
        else:
            raise ValueError(f"verbose={verbose} is not a valid value.")

    def __repr__(self, *args: Any, **kwargs: Any):
        return self.__str__(*args, **kwargs)

    def __setattr__(self, key, value):
        if key == "store_input" and value is not self.store_input:
            self.__dict__["store_input"] = value
            if isinstance(self.previous_module, MergeGrowingModule):
                # As a MergeGrowingModule may have multiple next modules we need to
                # keep track of the number of modules that require the activity to be
                # stored. Hence we store it as long as one of the module requires it.
                self.previous_module.store_activity += 1 if value else -1
            else:
                self._internal_store_input = value
        elif key == "store_pre_activity" and value is not self.store_pre_activity:
            self.__dict__["store_pre_activity"] = value
            if isinstance(self.next_module, MergeGrowingModule):
                self.next_module.store_input += 1 if value else -1
            else:
                self._internal_store_pre_activity = value
        elif key == "previous_module" or key == "next_module":
            self.__dict__[key] = value
        elif key in (
            "scaling_factor",
            "optimal_delta_scaling",
            "input_extension_scaling",
            "output_extension_scaling",
        ):
            if isinstance(value, torch.Tensor):
                assert value.shape == (1,), f"{key} must be a scalar tensor."
                torch.nn.Module.__setattr__(self, key, value)
            else:
                assert isinstance(value, (int, float)), f"{key} must be a scalar."
                if key in self.__dict__:
                    self.__dict__[key].data[0] = value
                else:
                    torch.nn.Module.__setattr__(
                        self, key, torch.tensor([float(value)], device=self.device)
                    )
            if key == "scaling_factor":
                # Legacy API: fan out to the three sub-factors with the historical
                # coupling (delta scaled by value**2, extensions by value).
                value_f = (
                    value.item() if isinstance(value, torch.Tensor) else float(value)
                )
                self.__dict__["optimal_delta_scaling"].data[0] = value_f**2
                self.__dict__["input_extension_scaling"].data[0] = value_f
                if self.previous_module is None:
                    pass
                elif isinstance(self.previous_module, GrowingModule):
                    self.previous_module.__dict__["output_extension_scaling"].data[0] = (
                        value_f
                    )
                elif isinstance(self.previous_module, MergeGrowingModule):
                    pass
                else:
                    raise TypeError(
                        f"Previous module must be a GrowingModule or "
                        f"MergeGrowingModule, got {type(self.previous_module)}"
                    )
        elif key == "weight":
            self.layer.weight = value
        elif key == "bias":
            self.layer.bias = value
        else:
            # Warning: if you use __dict__ to set an attribute instead of
            # Module.__setattr__, the attribute will not be registered as a
            # parameter of the module ie .parameters() will not return it.
            torch.nn.Module.__setattr__(self, key, value)

    # Forward and storing
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the module.
        If needed, store the activity and pre-activity tensors.

        Parameters
        ----------
        x: torch.Tensor
            input tensor

        Returns
        -------
        torch.Tensor
            output tensor
        """
        self._tensor_s.updated = False
        self.tensor_m.updated = False
        self.tensor_m_prev.updated = False
        self.cross_covariance.updated = False
        self.covariance_loss_gradient.updated = False
        if isinstance(self.previous_module, GrowingModule):
            # TODO: change this condition by using self._allow_growing
            self.tensor_s_growth.updated = False

        if self._internal_store_input:
            self._input = x.detach()

        pre_activity: torch.Tensor = self.layer(x)

        if self._internal_store_pre_activity:
            self._pre_activity = pre_activity
            self._pre_activity.retain_grad()

        return self.post_layer_function(pre_activity)

    def _apply_extended_post_layer_function(
        self,
        pre_activity: torch.Tensor | None,
        supplementary_pre_activity: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Apply the post-layer function to both main and extension pre-activations.

        When ``extended_post_layer_function`` was provided explicitly (deprecated),
        the two functions are applied separately for backward compatibility.

        Otherwise ``post_layer_function`` is queried:

        * If it implements :class:`SupportsExtendedForward`, its
          ``extended_forward(x, x_ext)`` method is called unconditionally;
          ``None`` handling is delegated to the implementation.
        * If it is a ``nn.Sequential``, each sub-module is applied in turn,
          threading ``(x, x_ext)`` through.  Sub-modules that implement
          :class:`SupportsExtendedForward` use ``extended_forward``; the rest
          are applied independently to each non-``None`` tensor (valid for
          stateless modules such as ``nn.ReLU``).
        * Fallback: the module is applied independently to each non-``None``
          tensor.

        ``None`` inputs propagate as ``None`` outputs for the corresponding
        element of the returned tuple.

        Parameters
        ----------
        pre_activity: torch.Tensor | None
            Main pre-activation tensor (N channels / features), or ``None``
            when the main path is irrelevant (e.g. zero hidden neurons).
        supplementary_pre_activity: torch.Tensor | None
            Extension pre-activation tensor (M channels / features) produced by
            ``extended_output_layer``, or ``None`` when there is no extension.

        Returns
        -------
        tuple[torch.Tensor | None, torch.Tensor | None]
            ``(activity, supplementary_activity)``.  Each element is ``None``
            when the corresponding input was ``None``.
        """
        fn = self.post_layer_function
        if self._has_explicit_extended_post_layer_function:
            return (
                fn(pre_activity) if pre_activity is not None else None,
                (
                    self.extended_post_layer_function(supplementary_pre_activity)
                    if supplementary_pre_activity is not None
                    else None
                ),
            )
        elif isinstance(fn, SupportsExtendedForward):
            return fn.extended_forward(pre_activity, supplementary_pre_activity)
        elif isinstance(fn, torch.nn.Sequential):
            x: torch.Tensor | None = pre_activity
            x_ext: torch.Tensor | None = supplementary_pre_activity
            for module in fn:
                if isinstance(module, SupportsExtendedForward):
                    x, x_ext = module.extended_forward(x, x_ext)
                else:
                    if x is not None:
                        x = module(x)
                    if x_ext is not None:
                        x_ext = module(x_ext)
            return x, x_ext
        else:
            return (
                fn(pre_activity) if pre_activity is not None else None,
                (
                    fn(supplementary_pre_activity)
                    if supplementary_pre_activity is not None
                    else None
                ),
            )

    def extended_forward(
        self,
        x: torch.Tensor,
        x_ext: torch.Tensor | None = None,
        use_optimal_delta: bool = True,
        use_extended_input: bool = True,
        use_extended_output: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Forward pass of the module with layer extension and layer update scaled
        according to the scaling factors:
        - `optimal_delta_layer` is scaled by `optimal_delta_scaling`
        - `extended_input_layer` is scaled by `input_extension_scaling`
        - `extended_output_layer` is scaled by `output_extension_scaling`
        WARNING: does not store the input and pre-activity tensors.
        WARNING: the scaling factor is squared for the optimal delta and
        linear for the extension. (Instead of linear for the optimal delta and
        root squared for the extension as in the theory).

        Parameters
        ----------
        x: torch.Tensor
            input tensor
        x_ext: torch.Tensor | None
            extension tensor
        use_optimal_delta: bool
            if True, use the optimal delta layer, default True
        use_extended_input: bool
            if True, use the extended input layer, default True
        use_extended_output: bool
            if True, use the extended output layer, default True

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor | None]
            output tensor and extension tensor

        Raises
        ------
        ValueError
            if the input is extended and x_ext is not provided
        """
        pre_activity = self.layer(x)

        if self.optimal_delta_layer is not None and use_optimal_delta:
            pre_activity -= self.optimal_delta_scaling * self.optimal_delta_layer(x)

        if use_extended_input:
            if self.extended_input_layer:
                if x_ext is None:
                    raise ValueError(
                        f"x_ext must be provided got None for {self.name}."
                        f"As the input is extended, an extension is needed."
                    )
                pre_activity += self.input_extension_scaling * self.extended_input_layer(
                    x_ext
                )
            else:
                if x_ext is not None:  # TODO: and is not empty
                    warnings.warn(
                        f"x_ext must be None got {x_ext} for {self.name}. As the input "
                        f"is not extended, no extension is needed.",
                        UserWarning,
                    )

        if self.extended_output_layer and use_extended_output:
            supplementary_pre_activity = (
                self.output_extension_scaling * self.extended_output_layer(x)
            )
            activity, supplementary_activity = self._apply_extended_post_layer_function(
                pre_activity, supplementary_pre_activity
            )
            assert activity is not None  # pre_activity is always a Tensor here
        else:
            activity = self.post_layer_function(pre_activity)
            supplementary_activity = None

        return activity, supplementary_activity

    def update_input_size(
        self,
        input_size: tuple[int, ...] | None = None,
        compute_from_previous: bool = False,
        force_update: bool = True,
    ) -> tuple[int, ...] | None:
        """
        Update the input size of the layer. Either according to the parameter or
        the input currently stored.

        Parameters
        ----------
        input_size: tuple[int, ...] | None
            new input size
        compute_from_previous: bool
            whether to compute the input size from the previous module
            assuming its output size won't be affected by the post-layer function
        force_update: bool
            whether to force the update even if the input size is already set
            (_input_size is not None)

        Returns
        -------
        tuple[int, ...] | None
            updated input size if it could be computed, None otherwise

        Raises
        ------
        NotImplementedError
            abstract method
        """
        raise NotImplementedError

    @property
    def input_size(self) -> tuple[int, ...]:
        """Get the expected shape of the input excluding batch size and channels

        Returns
        -------
        tuple[int, ...]
            input shape

        Raises
        ------
        ValueError
            if the input size is not given and cannot be calculated
        """
        if self._input_size is None:
            self.update_input_size()
            if self._input_size is None:
                raise ValueError(
                    f"The input size of the layer {self.name} is not defined."
                )
        return self._input_size

    @input_size.setter
    def input_size(self, value: tuple[int, ...] | None) -> None:
        if value is not None:
            self.update_input_size(value)
        else:
            self._input_size = None

    @property
    def input(self) -> torch.Tensor:
        """Get the input of the layer

        Returns
        -------
        torch.Tensor
            input tensor

        Raises
        ------
        ValueError
            if the input is not stored
        """
        if self.store_input:
            if self._internal_store_input:
                assert self._input is not None, (
                    "The input is not stored. Apparently it was not computed yet."
                )
                return self._input
            else:
                assert self.previous_module, (
                    "A previous module is needed to store the input."
                    "Otherwise self._internal_store_input must be set to True."
                )
                return self.previous_module.activity
        else:
            raise ValueError("The input is not stored.")

    @property
    def input_extended(self) -> torch.Tensor:
        """
        Return the input extended ones if the bias is used.

        Returns
        -------
        torch.Tensor
            input extended

        Raises
        ------
        NotImplementedError
            abstract method if bias is used
        """
        if self.use_bias:
            raise NotImplementedError
        else:
            return self.input

    @property
    def pre_activity(self) -> torch.Tensor:
        """Get the pre activity of the layer

        Returns
        -------
        torch.Tensor
            pre activity tensor

        Raises
        ------
        ValueError
            if the pre activity is not stored
        """
        if self.store_pre_activity:
            if self._internal_store_pre_activity:
                assert self._pre_activity is not None, (
                    "The pre-activity is not stored. Apparently it was not computed yet."
                )
                return self._pre_activity
            else:
                assert self.next_module, (
                    "A next module is needed to store the input."
                    "Otherwise self._internal_store_pre_activity must be set to True."
                )
                return self.next_module.input
        else:
            raise ValueError(f"The pre-activity is not stored for {self.name}.")

    # Statistics computation
    def projected_v_goal(self, input_vector: torch.Tensor) -> torch.Tensor:
        """
        Compute the projected gradient of the goal with respect to the activity
        of the layer.

        dLoss/dA_proj := dLoss/dA - dW B[-1] where A is the pre-activation vector of the
        layer, and dW the optimal delta for the layer

        Parameters
        ----------
        input_vector: torch.Tensor
            input vector B[-1] of shape (n_samples, in_features)

        Returns
        -------
        torch.Tensor
            projected gradient of the goal with respect to the activity of the next layer
            dLoss/dA - dW B[-1]
        """
        assert self.optimal_delta_layer, (
            "The optimal delta layer is not computed."
            "Therefore the projected gradient cannot be computed."
        )
        return self.pre_activity.grad - self.optimal_delta_layer(input_vector)

    def compute_s_update(
        self, position_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, int]:
        """
        Compute the update of the tensor S. Should be added to the type of layer.

        Parameters
        ----------
        position_mask : torch.Tensor | None
            mask of the valid positions, of shape ``input.shape[:-1]``, e.g. (N, R)
            for an input of shape (N, R, d); a non-zero entry marks a valid
            position. The statistics sum over the valid positions only, but the
            sample count stays the number of sequences N. Ignored for 2-D inputs.
            None, by default, uses every position.

        Returns
        -------
        torch.Tensor
            update of the tensor S
        int
            number of samples used to compute the update

        Raises
        ------
        NotImplementedError
            abstract method
        """
        raise NotImplementedError

    @property
    def tensor_s(self) -> TensorStatistic:
        """
        Return the tensor S of the layer.
        Either the tensor S computed locally or the tensor S of the previous merge layer.

        Returns
        -------
        TensorStatistic
            tensor S
        """
        if isinstance(self.previous_module, MergeGrowingModule):
            return self.previous_module.tensor_s
        else:
            return self._tensor_s

    @property
    def tensor_s_growth(self):
        """
        Redirect to the tensor S of the previous module.
        """
        if self.previous_module is None:
            raise ValueError(
                f"No previous module for {self.name}. Thus S growth is not defined."
            )
        elif isinstance(self.previous_module, GrowingModule):
            return self.previous_module.tensor_s
        elif isinstance(self.previous_module, MergeGrowingModule):
            raise NotImplementedError(
                f"S growth is not implemented for module preceded by an "
                f"MergeGrowingModule. (error in {self.name})"
            )
        else:
            raise NotImplementedError(
                f"S growth is not implemented yet for {type(self.previous_module)} "
                f"as previous module."
            )

    @tensor_s_growth.setter
    def tensor_s_growth(self, value) -> None:  # noqa: ARG002
        """
        Allow to set the tensor_s_growth but has no effect.
        """
        raise AttributeError(
            f"You tried to set tensor_s_growth of a GrowingModule (name={self.name})."
            f"This is not allowed because tensor_s_growth refers to the previous module's"
            f" tensor_s, not the current module's tensor_s."
        )

    @property
    def kfac_variant(self) -> KFACVariant | None:
        """K-FAC variant of ``tensor_s`` and ``covariance_loss_gradient``.

        None, by default, for the plain statistics S and E. Set it with
        `set_kfac_variant`.

        Returns
        -------
        KFACVariant | None
            the K-FAC variant, or None
        """
        return self._kfac_variant

    def set_kfac_variant(self, variant: KFACVariant | None) -> None:
        """Choose the statistics behind ``tensor_s`` and ``covariance_loss_gradient``.

        With a variant, they become the K-FAC factors A and B of this variant (see
        `KroneckerFactorStatistic`). The inputs have a large mean (the column of
        ones of the bias, non-centred features), so A is not assumed centred
        (``assume_centered=False``): it is accumulated about a shift and its
        Ledoit-Wolf estimate shrinks the centred A. The gradients have a mean close
        to zero, so B is assumed centred (``assume_centered=True``): no shift, and
        its Ledoit-Wolf estimate shrinks B as it is; to centre B instead, build it
        with ``assume_centered=False`` below. With None, the plain statistics S and E.
        The other statistics are unchanged. As
        ``tensor_s_growth`` is the previous
        module's ``tensor_s``, the S used to grow this layer follows the variant of
        the previous module.

        Call it before ``init_computation``: the statistics are rebuilt, so the
        values already accumulated are discarded. Nothing happens when the variant
        does not change.

        Parameters
        ----------
        variant: KFACVariant | None
            the K-FAC variant, or None for the plain statistics

        Raises
        ------
        NotImplementedError
            if a variant is given and the previous module is a MergeGrowingModule,
            which owns ``tensor_s``
        """
        if variant == self._kfac_variant:
            return
        if variant is not None and isinstance(self.previous_module, MergeGrowingModule):
            raise NotImplementedError(
                f"K-FAC variants are not supported after a MergeGrowingModule, which "
                f"owns tensor_s. (error in {self.name})"
            )
        self._kfac_variant = variant
        self._tensor_s = self._new_tensor_s()
        if variant is None:
            self.covariance_loss_gradient = TensorStatistic(
                None,
                update_function=self.compute_covariance_loss_gradient_update,
                device=self.device,
                name=self.covariance_loss_gradient.name,
            )
        else:
            self.covariance_loss_gradient = KroneckerFactorStatistic(
                variant,
                "gradient",
                self._gradient_positions,
                assume_centered=True,
                device=self.device,
                name=self.covariance_loss_gradient.name,
            )

    def _new_tensor_s(self) -> TensorStatistic:
        """Build an empty statistic for ``_tensor_s``, following the K-FAC variant.

        Returns
        -------
        TensorStatistic
            the plain S, of shape (in_features + use_bias, in_features + use_bias),
            without variant; the factor A of the variant otherwise. It keeps the
            name of the current ``_tensor_s``.
        """
        if self._kfac_variant is None:
            size = self.in_features + (1 if self.use_bias else 0)
            return TensorStatistic(
                (size, size),
                update_function=self.compute_s_update,
                device=self.device,
                name=self._tensor_s.name,
            )
        return KroneckerFactorStatistic(
            self._kfac_variant,
            "input",
            self._input_positions,
            assume_centered=False,
            device=self.device,
            name=self._tensor_s.name,
        )

    def _input_positions(self) -> torch.Tensor:
        """Input of the layer, bias column included: the positions of the factor A.

        Returns
        -------
        torch.Tensor
            ``input_extended``, of shape (N, *, in_features + use_bias)
        """
        return self.input_extended

    def _gradient_positions(self) -> torch.Tensor:
        """Gradient of the loss with respect to the pre-activation: the positions of
        the factor B.

        Returns
        -------
        torch.Tensor
            ``pre_activity.grad``, of shape (N, *, out_features)
        """
        assert self.store_pre_activity, (
            f"The pre-activity must be stored to compute the gradient factor. "
            f"(error in {self.name})"
        )
        gradient = self.pre_activity.grad
        assert gradient is not None, (
            f"The gradient of the pre-activity must be available to compute the "
            f"gradient factor. (error in {self.name})"
        )
        return gradient

    def compute_m_update(
        self,
        desired_activation: torch.Tensor | None = None,
        position_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, int]:
        """
        Compute the update of the tensor M. Should be added to the type of layer.

        Parameters
        ----------
        desired_activation: torch.Tensor | None
            desired variation direction of the output  of the layer
        position_mask : torch.Tensor | None
            mask of the valid positions, of shape ``input.shape[:-1]``, e.g. (N, R)
            for an input of shape (N, R, d); a non-zero entry marks a valid
            position. The statistics sum over the valid positions only, but the
            sample count stays the number of sequences N. Ignored for 2-D inputs.
            None, by default, uses every position.

        Returns
        -------
        torch.Tensor
            update of the tensor M
        int
            number of samples used to compute the update

        Raises
        ------
        NotImplementedError
            abstract method
        """
        raise NotImplementedError

    def compute_m_prev_update(
        self,
        desired_activation: torch.Tensor | None = None,
        position_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, int]:
        """
        Compute the update of the tensor M_{-2} := dA B[-2]^T.

        Parameters
        ----------
        desired_activation: torch.Tensor | None
            desired variation direction of the output  of the layer
        position_mask : torch.Tensor | None
            mask of the valid positions, of shape ``input.shape[:-1]``, e.g. (N, R)
            for an input of shape (N, R, d); a non-zero entry marks a valid
            position. The statistics sum over the valid positions only, but the
            sample count stays the number of sequences N. Ignored for 2-D inputs.
            None, by default, uses every position.

        Returns
        -------
        torch.Tensor
            update of the tensor M_{-2}
        int
            number of samples used to compute the update

        Raises
        ------
        NotImplementedError
            abstract method
        """
        raise NotImplementedError

    def compute_cross_covariance_update(
        self, position_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, int]:
        """
        Compute the update of the tensor C := B[-1] B[-2]^T.

        Parameters
        ----------
        position_mask : torch.Tensor | None
            mask of the valid positions, of shape ``input.shape[:-1]``, e.g. (N, R)
            for an input of shape (N, R, d); a non-zero entry marks a valid
            position. The statistics sum over the valid positions only, but the
            sample count stays the number of sequences N. Ignored for 2-D inputs.
            None, by default, uses every position.

        Returns
        -------
        torch.Tensor
            update of the tensor C
        int
            number of samples used to compute the update

        Raises
        ------
        NotImplementedError
            abstract method
        """
        raise NotImplementedError

    def compute_n_update(self) -> tuple[torch.Tensor, int]:
        """
        Compute the update of the tensor N. Should be added to the type of layer.

        Returns
        -------
        torch.Tensor
            update of the tensor N
        int
            number of samples used to compute the update

        Raises
        ------
        NotImplementedError
            abstract method
        """
        raise NotImplementedError

    def compute_covariance_loss_gradient_update(
        self,
        position_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, int]:
        """
        Compute the update of the empirical Fisher / gradient covariance
        :math:`E_s = dA^T dA` summed over the batch (and over spatial positions
        for convolutional layers), i.e. the sum of per-sample outer products.
        Should be implemented by each layer type.

        Parameters
        ----------
        position_mask : torch.Tensor | None
            mask of the valid positions, of shape ``input.shape[:-1]``, e.g. (N, R)
            for an input of shape (N, R, d); a non-zero entry marks a valid
            position. The statistics sum over the valid positions only, but the
            sample count stays the number of sequences N. Ignored for 2-D inputs.
            None, by default, uses every position.

        Returns
        -------
        torch.Tensor
            update of the gradient covariance, shape (cp, cp)
        int
            number of samples used to compute the update

        Raises
        ------
        NotImplementedError
            abstract method
        """
        raise NotImplementedError

    @property
    def tensor_n(self) -> torch.Tensor:
        """
        Compute the tensor N for the layer with the current M_{-2}, C and optimal delta.

        Returns
        -------
        torch.Tensor
            N

        Raises
        ------
        NotImplementedError
            abstract method
        """
        raise NotImplementedError

    # Layer addition
    def layer_of_tensor(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        force_bias: bool = True,
    ) -> torch.nn.Module:
        """
        Create a layer with the same characteristics (excepted the shape)
         with weight as parameter and bias as bias.

        Parameters
        ----------
        weight: torch.Tensor
            weight of the layer
        bias: torch.Tensor | None
            bias of the layer
        force_bias: bool
            if True, the created layer require a bias
            if `self.use_bias` is True

        Returns
        -------
        torch.nn.Module
            layer with the same characteristics

        Raises
        ------
        NotImplementedError
            abstract method
        """
        raise NotImplementedError

    def add_parameters(self, **kwargs: Any) -> None:
        """
        Grow the module by adding new parameters to the layer.

        Parameters
        ----------
        **kwargs: Any
            typically include the values of the new parameters to add to the layer

        Raises
        ------
        NotImplementedError
            abstract method
        """
        raise NotImplementedError

    def layer_in_extension(self, weight: torch.Tensor) -> None:
        """
        Extend the layer with the parameters of layer assuming
        that the input of the layer is extended but not the output.

        Parameters
        ----------
        weight: torch.Tensor
            weight of the extension

        Raises
        ------
        NotImplementedError
            abstract method
        """
        raise NotImplementedError

    def layer_out_extension(
        self, weight: torch.Tensor, bias: torch.Tensor | None = None
    ) -> None:
        """
        Extend the layer with the parameters of layer assuming
        that the output of the layer is extended but not the input.

        Parameters
        ----------
        weight: torch.Tensor
            weight of the extension
        bias: torch.Tensor | None
            bias of the extension if needed

        Raises
        ------
        NotImplementedError
            abstract method
        """
        raise NotImplementedError

    def parameter_step(
        self, delta_weights: torch.Tensor, delta_biases: torch.Tensor | None = None
    ) -> None:
        """
        Update the parameters of the layer with the given deltas.

        Parameters
        ----------
        delta_weights: torch.Tensor
            delta values for the weights
        delta_biases: torch.Tensor | None
            delta values for the biases, if None, the biases are not updated
        """
        self.layer.weight.data += delta_weights
        if delta_biases is not None:
            self.layer.bias.data += delta_biases

    def _sub_select_added_output_dimension(
        self, keep_neurons: int, zeros_if_not_enough: bool = False
    ) -> None:
        """
        Select the first `keep_neurons` neurons of the optimal added output dimension.

        Parameters
        ----------
        keep_neurons: int
            number of neurons to keep
        zeros_if_not_enough: bool
            if True, will keep the all neurons and set the non selected ones to zero
        """
        assert self.extended_output_layer is not None, (
            f"The layer {self.name} should have an extended output layer to "
            f"sub-select the output dimension."
        )
        if not zeros_if_not_enough:
            if keep_neurons == 0:
                self.extended_output_layer = None
            else:
                self.extended_output_layer = self.layer_of_tensor(
                    self.extended_output_layer.weight[:keep_neurons],
                    bias=(
                        self.extended_output_layer.bias[:keep_neurons]
                        if self.extended_output_layer.bias is not None
                        else None
                    ),
                )
        else:
            self.extended_output_layer.weight.data[keep_neurons:] = 0.0
            if self.extended_output_layer.bias is not None:
                self.extended_output_layer.bias.data[keep_neurons:] = 0.0

    def sub_select_optimal_added_parameters(
        self,
        keep_neurons: int | None = None,
        threshold: float | None = None,
        sub_select_previous: bool = True,
        zeros_if_not_enough: bool = False,
        zeros_fan_in: bool = True,
        zeros_fan_out: bool = False,
    ) -> None:
        """
        Select the first keep_neurons neurons of the optimal added parameters
        linked to this layer.

        Parameters
        ----------
        keep_neurons: int | None
            number of neurons to keep, if None, the number of neurons
            is determined by the threshold
        threshold: float | None
            threshold to determine the number of neurons to keep, if None,
            keep_neurons must be provided
        sub_select_previous: bool
            if True, sub-select the previous layer added parameters as well
        zeros_if_not_enough: bool
            if True, will keep all the neurons and set the non selected ones to zero
            (either first or last depending on zeros_fan_in and zeros_fan_out)
        zeros_fan_in: bool
            if True and zeros_if_not_enough is True, will set the non selected
            fan-in parameters to zero
        zeros_fan_out: bool
            if True and zeros_if_not_enough is True, will set the non selected
            fan-out parameters to zero

        Raises
        ------
        ValueError
            if there is no previous module
        NotImplementedError
            if the previous module is not the same class
        """
        assert self.eigenvalues_extension is not None, (
            f"The eigenvalues of the extension should be computed before "
            f"sub-selecting the optimal added parameters for {self.name}."
        )
        if keep_neurons is None:
            keep_neurons = int(torch.sum(self.eigenvalues_extension >= threshold).item())
        zeros_fan_in = zeros_fan_in and zeros_if_not_enough

        if self.extended_input_layer is not None:
            if not zeros_if_not_enough:
                if keep_neurons == 0:
                    self.extended_input_layer = None
                    self.eigenvalues_extension = None
                else:
                    self.eigenvalues_extension = self.eigenvalues_extension[:keep_neurons]
                    self.extended_input_layer = self.layer_of_tensor(
                        self.extended_input_layer.weight[:, :keep_neurons],
                        bias=self.extended_input_layer.bias,
                        force_bias=False,
                    )
            else:
                self.eigenvalues_extension[keep_neurons:] = 0.0
                assert zeros_fan_in or zeros_fan_out, (
                    "At least one of zeros_fan_in or zeros_fan_out must be True "
                    "if zeros_if_not_enough is True."
                )
                if zeros_fan_out:
                    self.extended_input_layer.weight.data[:, keep_neurons:] = 0.0

        if sub_select_previous:
            if self.previous_module is None:
                raise ValueError(
                    f"No previous module for {self.name}. "
                    "Therefore new neurons cannot be sub-selected."
                )
            elif isinstance(self.previous_module, GrowingModule):
                if isinstance(self.previous_module, self.__class__):
                    self.previous_module._sub_select_added_output_dimension(
                        keep_neurons, zeros_if_not_enough=zeros_fan_in
                    )
                else:
                    raise NotImplementedError(
                        f"The sub-selection of the optimal added parameters "
                        f"is not implemented yet for a connection from "
                        f"{type(self.previous_module)} to {type(self)}."
                    )
            elif isinstance(self.previous_module, MergeGrowingModule):
                raise NotImplementedError("TODO")
            else:
                raise NotImplementedError(
                    f"The sub-selection of the optimal added parameters "
                    f"is not implemented yet for {type(self.previous_module)} "
                    f"as previous module."
                )

    def _apply_output_changes(
        self, scaling_factor: float | torch.Tensor | None = None, extension_size: int = 0
    ) -> None:
        """
        Extend the layer output with the current layer output extension,
        with `self.output_extension_scaling` if no scaling factor is provided.

        Parameters
        ----------
        scaling_factor: float | torch.Tensor | None
            override for the output extension scale; defaults to
            `self.output_extension_scaling`.
        extension_size: int
            size of extension, by default 0
        """
        if scaling_factor is None:
            scaling_factor = self.output_extension_scaling
        else:
            if isinstance(scaling_factor, (int, float, np.number)):
                scaling_factor = torch.tensor(scaling_factor, device=self.device)
            if not (
                abs(scaling_factor.item() - self.output_extension_scaling.item()) < 1e-4
            ):
                warnings.warn(
                    f"Scaling factor {scaling_factor} is different from the one used"
                    f" during the extended_forward {self.output_extension_scaling}."
                )
        if extension_size > 0 or self.extended_output_layer is not None:
            assert isinstance(self.extended_output_layer, torch.nn.Module), (
                f"The layer {self.name} has no output extension but an"
                f" extension of size {extension_size} was requested."
            )
            self.layer_out_extension(
                weight=scaling_factor * self.extended_output_layer.weight,
                bias=(
                    scaling_factor * self.extended_output_layer.bias
                    if self.extended_output_layer.bias is not None
                    else None
                ),
            )

            # Grow potential BatchNorm parameters
            self._grow_post_layer_function(extension_size=extension_size)

            # Update the size of the next module
            if isinstance(self.next_module, MergeGrowingModule):
                self.next_module.update_size()
                self.next_module._grow_post_merge_function(extension_size=extension_size)

    def _grow_post_layer_function(self, extension_size: int) -> None:
        """Apply growth to sized activation functions

        Parameters
        ----------
        extension_size: int
            size of extension
        """
        if isinstance(self.post_layer_function, torch.nn.Sequential):
            for module in self.post_layer_function:
                if hasattr(module, "grow"):
                    module.grow(extension_size)  # type: ignore
        elif hasattr(self.post_layer_function, "grow"):
            self.post_layer_function.grow(extension_size)  # type: ignore

    def apply_change(
        self,
        scaling_factor: float | torch.Tensor | None = None,
        apply_previous: bool = True,
        apply_delta: bool = True,
        apply_extension: bool = True,
        extension_size: int | None = None,
        optimal_delta_scaling: float | torch.Tensor | None = None,
        input_extension_scaling: float | torch.Tensor | None = None,
        output_extension_scaling: float | torch.Tensor | None = None,
    ) -> None:
        """
        Apply the optimal delta and extend the layer with current
        optimal delta and layer extension with the current scaling factors.
        This means that the layer input is extended with the current layer output
        extension and the previous layer output is extended with the previous layer
        output extension both scaled by the relevant extension scaling factors.
        This also means that the layer output is not extended.

        Parameters
        ----------
        scaling_factor: float | torch.Tensor | None
            legacy aggregated scaling factor; sets `optimal_delta_scaling = value**2`
            and both extension scalings to `value` (mirrors the historical coupling).
        apply_previous: bool
            if True apply the change to the previous layer, by default True
        apply_delta: bool
            if True apply the optimal delta to the layer, by default True
        apply_extension: bool
            if True apply the extension to the layer, by default True
        extension_size: int | None
            size of the extension to apply, by default None and get automatically
            determined using `self.eigenvalues_extension.shape[0]`
        optimal_delta_scaling: float | torch.Tensor | None
            override for `self.optimal_delta_scaling` for this call (and
            persisted on the module). When `None`, the current attribute is used.
        input_extension_scaling: float | torch.Tensor | None
            override for `self.input_extension_scaling`.
        output_extension_scaling: float | torch.Tensor | None
            override for `self.previous_module.output_extension_scaling`.

        Raises
        ------
        ValueError
            if the layer has no extension but an extension_size above zero was requested
        NotImplementedError
            if the previous module is not of type GrowingModule
        """
        if scaling_factor is not None:
            self.scaling_factor = scaling_factor  # type: ignore
        if optimal_delta_scaling is not None:
            self.optimal_delta_scaling = optimal_delta_scaling  # type: ignore
        if input_extension_scaling is not None:
            self.input_extension_scaling = input_extension_scaling  # type: ignore
        if output_extension_scaling is not None and isinstance(
            self.previous_module, GrowingModule
        ):
            self.previous_module.output_extension_scaling = output_extension_scaling  # type: ignore

        delta_scale = self.optimal_delta_scaling
        in_ext_scale = self.input_extension_scaling

        if apply_delta and self.optimal_delta_layer is not None:
            self.parameter_step(
                delta_weights=-delta_scale * self.optimal_delta_layer.weight.data,
                delta_biases=(
                    -delta_scale * self.optimal_delta_layer.bias.data
                    if self.optimal_delta_layer.bias is not None
                    else None
                ),
            )
        if apply_extension:
            if self.extended_input_layer:
                assert self.extended_input_layer.bias is None or torch.allclose(
                    self.extended_input_layer.bias,
                    torch.zeros_like(self.extended_input_layer.bias),
                ), "The bias of the input extension must be null."
                if in_ext_scale.item() == 0:
                    warnings.warn(
                        "input_extension_scaling is null. "
                        "The input extension will have no effect."
                    )
                self.layer_in_extension(
                    weight=in_ext_scale * self.extended_input_layer.weight
                )

            if apply_previous and self.previous_module is not None:
                if isinstance(self.previous_module, GrowingModule):
                    if self.previous_module.extended_output_layer is not None:
                        if extension_size is None:
                            assert self.eigenvalues_extension is not None, (
                                "We need to determine the size of the extension but "
                                "it was not given as parameter nor could be automatically"
                                " determined as self.eigenvalues_extension is None"
                                f"(Error occurred in {self.name})"
                            )
                            extension_size = self.eigenvalues_extension.shape[0]
                    else:
                        if extension_size is None:
                            extension_size = 0
                        elif extension_size > 0:
                            raise ValueError(
                                f"The layer {self.name} has no input extension but an"
                                f" extension of size {extension_size} was requested."
                            )
                    self.previous_module._apply_output_changes(
                        extension_size=extension_size,
                    )
                elif isinstance(self.previous_module, MergeGrowingModule):
                    raise NotImplementedError  # TODO
                else:
                    raise NotImplementedError

            # Update the size of the previous and next modules
            if isinstance(self.previous_module, MergeGrowingModule):
                self.previous_module.update_size()
            if isinstance(self.next_module, MergeGrowingModule):
                self.next_module.update_size()

    # Optimal update computation
    def compute_optimal_delta(
        self,
        update: bool = True,
        dtype: torch.dtype = torch.float32,
        force_pseudo_inverse: bool = False,
        use_fisher: bool = False,
        fisher_shrinkage: ShrinkageOption = 0.0,
        collect_delta_spectrum: bool = False,
        worst_case_numerical_floor: bool = True,
        covariance_shrinkage: ShrinkageOption = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | float]:
        r"""
        Compute the optimal delta for the layer using current S and M tensors.

        With ``tensor_m`` shaped ``(in_features(+bias), out_features)``, the raw
        optimal update returned by ``optimal_delta`` corresponds to
        :math:`(S^-1 M)^T`, using the pseudo-inverse of ``S`` when needed.
        When ``use_fisher`` is True, the empirical Fisher / gradient covariance
        :math:`E_s = \mathbb{E}[dA dA^T]` is used as an output-feature left preconditioner, so
        the update is correspondingly preconditioned on the output side.

        Compute dW* (and dBias* if needed) and update the optimal_delta_layer attribute.
        L(A + gamma * B * dW) = L(A) - gamma * d + o(gamma)
        where d is the first order decrease and gamma the scaling factor.

        Parameters
        ----------
        update: bool
            if True update the optimal delta layer attribute and the first order decrease
        dtype: torch.dtype
            dtype for S and M during the computation
        force_pseudo_inverse: bool
            if True, use the pseudo-inverse to compute the optimal delta even if the
            matrix is invertible
        use_fisher: bool
            if True, use the empirical Fisher / gradient covariance as a left
            preconditioner. Relies on the independence hypothesis from the math
            notes (`@hyp:independence`).
        fisher_shrinkage: ShrinkageOption
            shrinkage of the gradient covariance E (see `TensorStatistic.estimate`):
            0.0 for none; an intensity alpha in (0, 1] for
            (1 - alpha) * E + alpha * tr(E)/d * I; ``"ledoit_wolf"`` for the
            Ledoit-Wolf estimate, which needs a K-FAC variant. A shrunk E is
            invertible, so it does not force the pseudo-inverse fallback below.
            Only has an effect when ``use_fisher`` is True.
        collect_delta_spectrum: bool
            if True, record the singular values of the optimal delta under the
            ``"delta"`` key of ``self.growth_spectra``. This is an additional
            decomposition, hence opt-in.
        worst_case_numerical_floor: bool
            whether the numerical floor of the pseudo-inverses includes its
            worst-case term (see `optimal_delta`)
        covariance_shrinkage: ShrinkageOption
            shrinkage of the input covariance S, with the same values as
            ``fisher_shrinkage``. An invalid shrinkage option raises ValueError
            (see `check_shrinkage`), even when it has no effect, and so does
            ``"ledoit_wolf"`` for a statistic without K-FAC variant.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | float]
            optimal delta for the weights, the biases if needed and
            the first order decrease
        """
        check_shrinkage(covariance_shrinkage)
        check_shrinkage(fisher_shrinkage)
        tensor_s = self.tensor_s.estimate(covariance_shrinkage)
        tensor_m = self.tensor_m()
        tensor_covariance_loss_gradient = (
            self.covariance_loss_gradient.estimate(fisher_shrinkage)
            if use_fisher
            else None
        )

        delta_spectra: dict[str, Any] | None = {} if collect_delta_spectrum else None
        self.delta_raw, parameter_update_decrease = optimal_delta(
            tensor_s,
            tensor_m,
            dtype=dtype,
            force_pseudo_inverse=force_pseudo_inverse,
            tensor_covariance_loss_gradient=tensor_covariance_loss_gradient,
            spectra=delta_spectra,
            worst_case_numerical_floor=worst_case_numerical_floor,
        )
        if delta_spectra is not None:
            self.growth_spectra = (self.growth_spectra or {}) | {"delta": delta_spectra}

        if self.use_bias:
            delta_weight = self.delta_raw[:, :-1]
            delta_bias = self.delta_raw[:, -1]
        else:
            delta_weight = self.delta_raw
            delta_bias = None

        delta_weight = delta_weight.reshape(*self.weight.shape)

        if update:
            self.optimal_delta_layer = self.layer_of_tensor(delta_weight, delta_bias)
            self.parameter_update_decrease = parameter_update_decrease
        return delta_weight, delta_bias, parameter_update_decrease

    def _auxiliary_compute_alpha_omega(
        self,
        numerical_threshold: float | KnownThresholdRuleName | ThresholdRule | None = None,
        statistical_threshold: float | KnownThresholdRuleName | ThresholdRule = 1e-3,
        maximum_added_neurons: int | None = None,
        dtype: torch.dtype = torch.float32,
        use_covariance: bool = True,
        alpha_zero: bool = False,
        omega_zero: bool = False,
        use_projection: bool = True,
        ignore_singular_values: bool = False,
        use_fisher: bool = False,
        fisher_shrinkage: ShrinkageOption = 0.0,
        collect_spectra: bool = False,
        worst_case_numerical_floor: bool = True,
        covariance_shrinkage: ShrinkageOption = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Auxiliary function to compute the optimal added parameters (alpha, omega, k)

        This function operates on primitive options, not method names.

        Parameters
        ----------
        numerical_threshold: float | KnownThresholdRuleName | ThresholdRule | None
            threshold to consider an eigenvalue as zero in the square root of
            the inverse of S.
            None for the numerical floor only (see `numerical_floor_terms`); a
            value or a rule can only raise the floor. When a rule is given it is
            bound to the previous module's ``tensor_s``. Known rule names are
            ``"mean_over_sqrt_n"`` and ``"operator_norm_noise_threshold"``.
        statistical_threshold: float | KnownThresholdRuleName | ThresholdRule
            threshold to consider an eigenvalue as zero in the SVD of S{-1/2} N.
            When a rule is given it is bound to ``tensor_m_prev``.
        maximum_added_neurons: int | None
            maximum number of added neurons, if None all significant neurons are kept
        dtype: torch.dtype
            dtype for S and N during the computation
        use_covariance: bool
            if True, use S matrix (covariance preconditioning), else use Identity
        alpha_zero: bool
            if True, set alpha (incoming weights) to zero, else compute from SVD
        omega_zero: bool
            if True, set omega (outgoing weights) to zero, else compute from SVD
        use_projection: bool
            if True, use projected gradient (tensor_n), else use raw gradient (-tensor_m_prev)
        ignore_singular_values: bool
            if True, ignore singular values and treat them as 1, only using singular
            vectors for the update direction
        use_fisher: bool
            if True, use the covariance of the loss gradient as an additional
            preconditioner when computing the neuron extension
        fisher_shrinkage: ShrinkageOption
            shrinkage of E (see `TensorStatistic.estimate`): 0.0 for none; an
            intensity alpha in (0, 1] for the convex combination
            (1 - alpha) * E + alpha * tr(E)/d * I; ``"ledoit_wolf"`` for the
            Ledoit-Wolf estimate, which needs a K-FAC variant. A shrunk E is
            whitened at the numerical floor without its worst-case term, which
            could cut the shrunk eigenvalues, and without ``numerical_threshold``.
            In bfloat16, the precision term of the floor (eps * lambda_1, about
            7.8e-3 * lambda_1) still truncates E when its shrunk eigenvalues fall
            below it. Only has an effect when ``use_fisher`` is True.
        collect_spectra: bool
            if True, record the whitening spectra of S and E, the singular values
            of the SVD target and the shrinkage of S and E under the
            ``"matrix_s"``, ``"matrix_e"``, ``"extension"`` and ``"shrinkage"`` keys
            of ``self.growth_spectra``
        worst_case_numerical_floor: bool
            whether the numerical floor includes its worst-case term, the default
            tolerance of `torch.linalg.pinv` (see `numerical_floor_terms`)
        covariance_shrinkage: ShrinkageOption
            shrinkage of S, with the same values and the same whitening as
            ``fisher_shrinkage``. Only has an effect when ``use_covariance`` is
            True. An invalid shrinkage option raises ValueError (see
            `check_shrinkage`), even when it has no effect, and so does
            ``"ledoit_wolf"`` for a statistic without K-FAC variant.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            optimal added weights alpha, omega and eigenvalues lambda
        """
        assert self.previous_module, (
            f"No previous module for {self.name}."
            "Therefore neuron addition is not possible."
        )
        check_shrinkage(covariance_shrinkage)
        check_shrinkage(fisher_shrinkage)

        # Determine matrix_n based on use_projection
        if use_projection:
            matrix_n = self.tensor_n
        else:
            matrix_n = -self.tensor_m_prev()

        # Determine matrix_s based on use_covariance, and matrix_e based on use_fisher
        # (current layer's gradient covariance). A fixed shrinkage is applied after
        # the cast below.
        shrinkage_records: dict[str, dict[str, Any] | None] = dict.fromkeys(
            ("matrix_s", "matrix_e")
        )
        matrix_s: torch.Tensor | None = None
        if use_covariance:
            matrix_s, shrinkage_records["matrix_s"] = _read_factor(
                self.tensor_s_growth, covariance_shrinkage
            )
        matrix_e: torch.Tensor | None = None
        if use_fisher:
            matrix_e, shrinkage_records["matrix_e"] = _read_factor(
                self.covariance_loss_gradient, fisher_shrinkage
            )

        saved_dtype = matrix_n.dtype
        # The statistics share the dtype they were accumulated in, which bounds their
        # precision even after the cast below.
        source_dtype = (matrix_s if matrix_s is not None else matrix_n).dtype
        if matrix_n.dtype != dtype:
            matrix_n = matrix_n.to(dtype=dtype)
        if matrix_s is not None and matrix_s.dtype != dtype:
            matrix_s = matrix_s.to(dtype=dtype)
        if matrix_e is not None and matrix_e.dtype != dtype:
            matrix_e = matrix_e.to(dtype=dtype)

        # A shrunk matrix is whitened at the numerical floor only: threshold 0.0 (None
        # would fall back to the threshold of S) and no worst-case term, which could
        # cut the shrunk eigenvalues. The other matrix keeps the user's settings.
        # Bind each threshold to the statistic its matrix was estimated from, and only
        # when that matrix is used: tensor_s_growth raises when there is none.
        numerical_threshold_covariance: float | SpectrumThreshold | None = 0.0
        s_worst_case_numerical_floor = worst_case_numerical_floor
        if matrix_s is not None and covariance_shrinkage != 0:
            if not isinstance(covariance_shrinkage, str):
                matrix_s = fixed_shrinkage(matrix_s, covariance_shrinkage)
            s_worst_case_numerical_floor = False
        elif matrix_s is not None:
            numerical_threshold_covariance = _bind_threshold(
                numerical_threshold, self.tensor_s_growth
            )
        e_numerical_threshold: float | SpectrumThreshold | None = None
        e_worst_case_numerical_floor = worst_case_numerical_floor
        if matrix_e is not None and fisher_shrinkage != 0:
            if not isinstance(fisher_shrinkage, str):
                matrix_e = fixed_shrinkage(matrix_e, fisher_shrinkage)
            e_numerical_threshold = 0.0
            e_worst_case_numerical_floor = False
        elif matrix_e is not None:
            e_numerical_threshold = _bind_threshold(
                numerical_threshold, self.covariance_loss_gradient
            )

        # Call tools function with primitive options.
        spectra: dict[str, Any] | None = {} if collect_spectra else None
        alpha, omega, eigenvalues_extension = compute_optimal_added_parameters(
            matrix_s=matrix_s,
            matrix_n=matrix_n,
            numerical_threshold=numerical_threshold_covariance,
            statistical_threshold=_bind_threshold(
                statistical_threshold, self.tensor_m_prev
            ),
            maximum_added_neurons=maximum_added_neurons,
            alpha_zero=alpha_zero,
            omega_zero=omega_zero,
            ignore_singular_values=ignore_singular_values,
            matrix_covariance_loss_gradient=matrix_e,
            e_numerical_threshold=e_numerical_threshold,
            spectra=spectra,
            source_dtype=source_dtype,
            worst_case_numerical_floor=s_worst_case_numerical_floor,
            e_worst_case_numerical_floor=e_worst_case_numerical_floor,
        )

        alpha = alpha.to(dtype=saved_dtype)
        omega = omega.to(dtype=saved_dtype)
        eigenvalues_extension = eigenvalues_extension.to(dtype=saved_dtype)

        if spectra is not None:
            spectra["shrinkage"] = shrinkage_records
            self.growth_spectra = (self.growth_spectra or {}) | _cast_spectra(
                spectra, saved_dtype
            )

        # Record how the singular values enter the extension so first_order_improvement
        # and scale_layer_extension know whether to square eigenvalues_extension.
        self._first_order_uses_squared_singular_values = not ignore_singular_values

        return alpha, omega, eigenvalues_extension

    def _compute_optimal_added_parameters(
        self,
        numerical_threshold: float | KnownThresholdRuleName | ThresholdRule | None = None,
        statistical_threshold: float | KnownThresholdRuleName | ThresholdRule = 1e-3,
        maximum_added_neurons: int | None = None,
        update_previous: bool = True,
        dtype: torch.dtype = torch.float32,
        use_covariance: bool = True,
        alpha_zero: bool = False,
        omega_zero: bool = False,
        use_projection: bool = True,
        ignore_singular_values: bool = False,
        use_fisher: bool = False,
        fisher_shrinkage: ShrinkageOption = 0.0,
        collect_spectra: bool = False,
        worst_case_numerical_floor: bool = True,
        covariance_shrinkage: ShrinkageOption = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
        """
        Compute the optimal added parameters to extend the input layer.
        Update the extended_input_layer and the eigenvalues_extension.

        This is a private method that operates on primitive options, not method names.

        Parameters
        ----------
        numerical_threshold: float | KnownThresholdRuleName | ThresholdRule | None
            threshold to consider an eigenvalue as zero in the square root of
            the inverse of S.
            None for the numerical floor only (see `numerical_floor_terms`); a
            value or a rule can only raise the floor. When a rule is given it is
            bound to the previous module's ``tensor_s``. Known rule names are
            ``"mean_over_sqrt_n"`` and ``"operator_norm_noise_threshold"``.
        statistical_threshold: float | KnownThresholdRuleName | ThresholdRule
            threshold to consider an eigenvalue as zero in the SVD of S{-1/2} N.
            When a rule is given it is bound to ``tensor_m_prev``.
        maximum_added_neurons: int | None
            maximum number of added neurons, if None all significant neurons are kept
        update_previous: bool
            whether to change the previous layer extended_output_layer
        dtype: torch.dtype
            dtype for S and N during the computation
        use_covariance: bool
            if True, use S matrix (covariance preconditioning), else use Identity
        alpha_zero: bool
            if True, set alpha (incoming weights) to zero, else compute from SVD
        omega_zero: bool
            if True, set omega (outgoing weights) to zero, else compute from SVD
        use_projection: bool
            if True, use projected gradient (tensor_n), else use raw gradient (-tensor_m_prev)
        ignore_singular_values: bool
            if True, ignore singular values and treat them as 1, only using singular
            vectors for the update direction
        use_fisher: bool
            if True, use the covariance of the loss gradient as an additional
            preconditioner when computing the neuron extension
        fisher_shrinkage: ShrinkageOption
            shrinkage of E: 0.0 for none, an intensity in (0, 1], or
            ``"ledoit_wolf"`` (see `_auxiliary_compute_alpha_omega`). A shrunk E is
            whitened at the numerical floor without its worst-case term. Only has
            an effect when ``use_fisher`` is True.
        collect_spectra: bool
            if True, record the growth spectra in ``self.growth_spectra``
        worst_case_numerical_floor: bool
            whether the numerical floor includes its worst-case term, the default
            tolerance of `torch.linalg.pinv` (see `numerical_floor_terms`)
        covariance_shrinkage: ShrinkageOption
            shrinkage of S, with the same values and the same whitening as
            ``fisher_shrinkage``. Only has an effect when ``use_covariance`` is
            True.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]
            optimal added weights alpha weights, alpha bias, omega and eigenvalues lambda

        Raises
        ------
        NotImplementedError
            abstract method
        """
        raise NotImplementedError

    @property
    def new_neurons_fo_improvement(self) -> torch.Tensor:
        """
        Get the part of the first order improvement due to the new neurons.

        This is the contribution of the extension (added neurons) to
        ``first_order_improvement``. The singular values stored in
        ``eigenvalues_extension`` are squared when they are applied to the extension
        weights and summed as-is otherwise (see
        ``_first_order_uses_squared_singular_values``).

        Returns
        -------
        torch.Tensor
            first order improvement due to the new neurons, or zero if no extension
            has been computed
        """
        if self.eigenvalues_extension is None:
            return torch.zeros((), device=self.device, dtype=self.weight.dtype)
        if self._first_order_uses_squared_singular_values:
            extension_improvement = (self.eigenvalues_extension**2).sum()
        else:
            extension_improvement = self.eigenvalues_extension.sum()
        return self.activation_gradient * extension_improvement

    @property
    def first_order_improvement(self) -> torch.Tensor:
        """
        Get the first order improvement of the block.

        Returns
        -------
        torch.Tensor
            first order improvement
        """
        assert self.parameter_update_decrease is not None, (
            "The first order improvement is not computed. "
            "Use compute_optimal_delta before."
        )
        return self.parameter_update_decrease + self.new_neurons_fo_improvement

    def compute_optimal_updates(
        self,
        numerical_threshold: float | KnownThresholdRuleName | ThresholdRule | None = None,
        statistical_threshold: float | KnownThresholdRuleName | ThresholdRule = 1e-3,
        maximum_added_neurons: int | None = None,
        update_previous: bool = True,
        dtype: torch.dtype = torch.float32,
        compute_delta: bool = True,
        use_covariance: bool = True,
        alpha_zero: bool = False,
        omega_zero: bool = False,
        use_projection: bool = True,
        ignore_singular_values: bool = False,
        use_fisher: bool = False,
        fisher_shrinkage: ShrinkageOption = 0.0,
        collect_spectra: bool = False,
        collect_delta_spectrum: bool = False,
        worst_case_numerical_floor: bool = True,
        covariance_shrinkage: ShrinkageOption = 0.0,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """
        Compute the optimal update and additional neurons.

        This method computes optimal weight updates for growing neural networks
        by analyzing gradient statistics and covariance information.

        Hyper-parameters to reproduce papers:
        -------------------------------------

        - TINY (Growing Tiny Networks: Spotting Expressivity Bottlenecks and Fixing Them Optimally)
        compute_delta: bool = False,
        use_covariance: bool = True,
        alpha_zero: bool = False,
        omega_zero: bool = False,
        use_projection: bool = True,
        ignore_singular_values: bool = False,

        - GradMax (GradMax: Growing Neural Networks using Gradient Information)
        compute_delta: bool = False,
        use_covariance: bool = False,
        alpha_zero: bool = True,
        omega_zero: bool = False,
        use_projection: bool = False,
        ignore_singular_values: bool = True,

        Parameters
        ----------
        numerical_threshold: float | KnownThresholdRuleName | ThresholdRule | None
            Threshold to consider an eigenvalue as zero in the square root of
            the inverse of S (covariance matrix).
            None for the numerical floor only (see `numerical_floor_terms`); a
            value or a rule can only raise the floor. When a rule is given it is
            bound to the previous module's ``tensor_s``. Known rule names are
            ``"mean_over_sqrt_n"`` and ``"operator_norm_noise_threshold"``.
        statistical_threshold: float | KnownThresholdRuleName | ThresholdRule
            Threshold to consider an eigenvalue as zero in the SVD of S^{-1/2} N.
            When a rule is given it is bound to ``tensor_m_prev``.
        maximum_added_neurons: int | None
            Maximum number of added neurons. If None, all significant neurons are kept.
        update_previous: bool
            Whether to change the previous layer's extended_output_layer.
        dtype: torch.dtype
            Data type for the computation of the optimal delta and added parameters.
        compute_delta: bool
            Whether to compute optimal delta for existing weights. When True, updates
            existing parameters before computing new neuron additions.
        use_covariance: bool
            Whether to use the S matrix (covariance preconditioning). When False,
            S is treated as the identity matrix.
        alpha_zero: bool
            Whether to set alpha (incoming weights to new neurons) to zero. When True,
            new neurons start with zero incoming weights.
        omega_zero: bool
            Whether to set omega (outgoing weights from new neurons) to zero. When True,
            new neurons start with zero outgoing weights.
        use_projection: bool
            Whether to use projected gradient (tensor_n) versus raw gradient
            (-tensor_m_prev) for computing new neuron parameters.
        ignore_singular_values: bool
            Whether to ignore singular values and treat them as 1. When True, only the
            singular vectors are used for the update direction.
        use_fisher: bool
            Whether to use the covariance of the loss gradient as an additional
            preconditioner for delta and neuron-extension computations.
        fisher_shrinkage: ShrinkageOption
            Shrinkage of the gradient covariance E, towards the multiple of the
            identity of same trace: 0.0 for none; an intensity alpha in (0, 1] for
            (1 - alpha) * E + alpha * tr(E)/d * I; ``"ledoit_wolf"`` for the
            Ledoit-Wolf estimate of the intensity, which needs a K-FAC variant (see
            `set_kfac_variant` and `KroneckerFactorStatistic`). In the growth, a
            shrunk E is whitened at the numerical floor without its worst-case
            term and without ``numerical_threshold``. Only has an effect when
            ``use_fisher`` is True.
        collect_spectra: bool
            Whether to record the growth spectra in ``self.growth_spectra``: the
            whitening spectra of S and E and the singular values of the SVD
            target, with the thresholds applied and the resulting counts, and the
            shrinkage of S and E in the growth.
        collect_delta_spectrum: bool
            Whether to also record the singular values of the optimal delta.
            Requires an additional decomposition, hence a separate flag.
        worst_case_numerical_floor: bool
            Whether the numerical floor includes its worst-case term, the default
            tolerance of `torch.linalg.pinv` (see `numerical_floor_terms`). It
            applies to the whitening of S and E and to the pseudo-inverses of the
            optimal delta.
        covariance_shrinkage: ShrinkageOption
            Shrinkage of the input covariance S, with the same values as
            ``fisher_shrinkage``. It applies to the S of the delta (this layer's
            ``tensor_s``) and to the S of the growth (``tensor_s_growth``); a
            shrunk S is whitened in the growth as a shrunk E. It has no effect
            where S is not used: in the growth when ``use_covariance`` is False,
            and in the delta when neither ``compute_delta`` nor ``use_projection``
            is True.

        Returns
        -------
        tuple[torch.Tensor | None, torch.Tensor | None]
            Optimal extension for the previous layer (weights and biases).
            Returns (None, None) when previous_module is None.

        Raises
        ------
        NotImplementedError
            If the previous module is not of type GrowingModule.
        """
        # Keep side effects coherent across configurations:
        # - compute_delta=True: compute and store full delta update.
        # - compute_delta=False/use_projection=True: compute delta statistics only
        #   (needed for tensor_n), but do not create optimal_delta_layer.
        # - compute_delta=False/use_projection=False: no natural-gradient step,
        #   so set the corresponding first-order term to zero.
        self.growth_spectra = (
            dict.fromkeys(("delta", "matrix_s", "matrix_e", "extension", "shrinkage"))
            if collect_spectra or collect_delta_spectrum
            else None
        )
        if compute_delta:
            self.compute_optimal_delta(
                update=True,
                dtype=dtype,
                use_fisher=use_fisher,
                fisher_shrinkage=fisher_shrinkage,
                collect_delta_spectrum=collect_delta_spectrum,
                worst_case_numerical_floor=worst_case_numerical_floor,
                covariance_shrinkage=covariance_shrinkage,
            )
        else:
            self.optimal_delta_layer = None
            self.parameter_update_decrease = torch.tensor(
                0.0,
                device=self.device,
                dtype=self.weight.dtype,
            )
            if use_projection and self.previous_module is not None:
                self.compute_optimal_delta(
                    update=False,
                    dtype=dtype,
                    use_fisher=use_fisher,
                    fisher_shrinkage=fisher_shrinkage,
                    collect_delta_spectrum=collect_delta_spectrum,
                    worst_case_numerical_floor=worst_case_numerical_floor,
                    covariance_shrinkage=covariance_shrinkage,
                )
            else:
                self.delta_raw = None
                self.parameter_update_decrease = torch.tensor(
                    0.0,
                    device=self.device,
                    dtype=self.weight.dtype,
                )

        if self.previous_module is None:
            return None, None
        elif isinstance(self.previous_module, GrowingModule):
            alpha_weight, alpha_bias, _, _ = self._compute_optimal_added_parameters(
                numerical_threshold=numerical_threshold,
                statistical_threshold=statistical_threshold,
                maximum_added_neurons=maximum_added_neurons,
                update_previous=update_previous,
                dtype=dtype,
                use_covariance=use_covariance,
                alpha_zero=alpha_zero,
                omega_zero=omega_zero,
                use_projection=use_projection,
                ignore_singular_values=ignore_singular_values,
                use_fisher=use_fisher,
                fisher_shrinkage=fisher_shrinkage,
                collect_spectra=collect_spectra,
                worst_case_numerical_floor=worst_case_numerical_floor,
                covariance_shrinkage=covariance_shrinkage,
            )
            return alpha_weight, alpha_bias
        elif isinstance(self.previous_module, MergeGrowingModule):
            raise NotImplementedError  # TODO
        else:
            raise NotImplementedError

    def init_computation(self, accumulation_dtype: torch.dtype | None = None) -> None:
        """
        Initialize the computation of the optimal added parameters.

        Parameters
        ----------
        accumulation_dtype : torch.dtype | None
            dtype of the running sums of the statistics (see `TensorStatistic.init`);
            None sums in the dtype of the updates. ``tensor_s_growth`` is the
            previous module's ``tensor_s``, which that module also initializes:
            give both modules the same value.

        Raises
        ------
        NotImplementedError
            If the previous module is neither a GrowingModule nor a
            MergeGrowingModule and is not None.
        """
        self.store_input = True
        self.store_pre_activity = True
        self.tensor_s.init(accumulation_dtype)
        self.tensor_m.init(accumulation_dtype)
        self.covariance_loss_gradient.init(accumulation_dtype)
        if self.previous_module is None:
            return
        elif isinstance(self.previous_module, GrowingModule):
            self.previous_module.store_input = True
            self.tensor_m_prev.init(accumulation_dtype)
            self.cross_covariance.init(accumulation_dtype)
            self.tensor_s_growth.init(accumulation_dtype)
        elif isinstance(self.previous_module, MergeGrowingModule):
            self.previous_module.init_computation(accumulation_dtype)
        else:
            raise NotImplementedError

    def update_computation(
        self,
        update_covariance_loss_gradient: bool = True,
        position_mask: torch.Tensor | None = None,
    ) -> None:
        """
        Update the computation of the optimal added parameters.

        Parameters
        ----------
        update_covariance_loss_gradient: bool
            if False, skip the gradient-covariance statistic. Used by
            multi-backward accumulation schemes (e.g. the true Fisher) where
            E is accumulated separately via update_covariance_loss_gradient
            while S and M keep the real-label gradient.
        position_mask : torch.Tensor | None
            mask of the valid positions, of shape ``input.shape[:-1]``, e.g. (N, R)
            for an input of shape (N, R, d); a non-zero entry marks a valid
            position. The statistics sum over the valid positions only, but the
            sample count stays the number of sequences N. Ignored for 2-D inputs.
            None, by default, uses every position.

        Raises
        ------
        NotImplementedError
            if the previous module is neither a GrowingModule nor a
            MergeGrowingModule.
        """
        self.tensor_s.update(position_mask=position_mask)
        self.tensor_m.update(position_mask=position_mask)
        if update_covariance_loss_gradient:
            self.covariance_loss_gradient.update(position_mask=position_mask)
        if self.previous_module is None:
            return
        elif isinstance(self.previous_module, GrowingModule):
            self.tensor_m_prev.update(position_mask=position_mask)
            self.cross_covariance.update(position_mask=position_mask)
            self.tensor_s_growth.update(position_mask=position_mask)
        elif isinstance(self.previous_module, MergeGrowingModule):
            self.previous_module.update_computation(position_mask=position_mask)
        else:
            raise NotImplementedError

    def update_covariance_loss_gradient(
        self,
        count_samples: bool = True,
        position_mask: torch.Tensor | None = None,
    ) -> None:
        """
        Update only the gradient-covariance statistic from the current
        pre-activity gradient.

        Building block for exact ('true') Fisher accumulation — see
        GrowingContainer.accumulate_true_fisher_covariance for the full
        protocol. Call ``clear_pre_activity_grad`` before each backward:
        retained gradients accumulate across passes. This method bypasses the
        once-per-forward update guard, so the caller must run a fresh
        backward between calls — calling it twice on the same gradient
        double-counts it.

        Parameters
        ----------
        count_samples: bool
            count the batch into the statistic's sample counter. Pass True on
            the first accumulation pass of a batch and False on the others so
            the passes average as one batch.
        position_mask : torch.Tensor | None
            mask of the valid positions, of shape ``input.shape[:-1]``, e.g. (N, R)
            for an input of shape (N, R, d); a non-zero entry marks a valid
            position. The statistics sum over the valid positions only, but the
            sample count stays the number of sequences N. Ignored for 2-D inputs.
            None, by default, uses every position.
        """
        self.covariance_loss_gradient.updated = False
        self.covariance_loss_gradient.update(
            count_samples=count_samples, position_mask=position_mask
        )

    def clear_pre_activity_grad(self) -> None:
        """
        Clear the retained gradient of the stored pre-activity.

        Retained gradients accumulate across backward passes on the same
        graph; multi-backward schemes must clear them between passes. When
        ``next_module`` is a ``MergeGrowingModule``, this module's own
        ``_pre_activity`` is never populated (storage is delegated to the
        merge node's input, see the ``pre_activity`` property); in that case
        delegate the clearing to ``next_module``.
        """
        if self._internal_store_pre_activity:
            if self._pre_activity is not None and self._pre_activity.grad is not None:
                self._pre_activity.grad = None
        elif self.next_module is not None:
            self.next_module.clear_pre_activity_grad()

    def reset_computation(self) -> None:
        """
        Reset the computation of the optimal added parameters.
        """
        self.store_input = False
        self.store_pre_activity = False
        self.tensor_s.reset()
        self.tensor_m.reset()
        self.covariance_loss_gradient.reset()
        if self.previous_module is None:
            return
        elif isinstance(self.previous_module, GrowingModule):
            self.tensor_m_prev.reset()
            self.cross_covariance.reset()
            self.tensor_s_growth.reset()
        elif isinstance(self.previous_module, MergeGrowingModule):
            self.previous_module.reset_computation()
        else:
            raise NotImplementedError

    def delete_update(
        self,
        include_previous: bool = True,
        delete_delta: bool = True,
        delete_input: bool = True,
        delete_output: bool = False,
    ) -> None:
        """
        Delete the updates of the layer:
        - optimal_delta_layer
        - extended_input_layer and associated extensions

        By default, we do not delete the extended_output_layer of this layer because it
        could be required by the next layer.

        Parameters
        ----------
        include_previous: bool
            delete the extended_output_layer of the previous layer, by default True
        delete_delta: bool
            delete the optimal_delta_layer of the module, by default True
        delete_input: bool
            delete the extended_input_layer of this module, by default True
        delete_output: bool
            delete the extended_output_layer of this layer, by default False
            warning: this does not delete the extended_input_layer of the next layer

        Raises
        ------
        NotImplementedError
            if include_previous is True and the previous module is of type MergeGrowingModule
        TypeError
            if previous module is not of type GrowingModule or MergeGrowingModule
        """
        if delete_delta:
            self.optimal_delta_layer = None
        self.scaling_factor = 0.0  # type: ignore
        # this type problem is due to the use of the setter to change the scaling factor
        self.parameter_update_decrease = None
        self.eigenvalues_extension = None
        self.growth_spectra = None
        self._first_order_uses_squared_singular_values = True
        self._pre_activity = None
        self._input = None

        # delete extended_output_layer
        if delete_output:
            self.extended_output_layer = None

        # delete previous module extended_output_layer
        if self.extended_input_layer is not None and delete_input:
            # delete extended_input_layer
            self.extended_input_layer = None
            if self.previous_module is not None:
                # normal behavior
                if include_previous:
                    if isinstance(self.previous_module, GrowingModule):
                        self.previous_module.extended_output_layer = None
                    elif isinstance(self.previous_module, MergeGrowingModule):
                        raise NotImplementedError  # TODO
                        # two options for future implementation:
                        # 1. Do nothing(ie replace raise NotImplementedError by return or
                        # a warning) and let the user fully in charge of deleting the
                        # associated extensions.
                        # 2. Delete associated extension ie all previous extended output,
                        # all parallel extended input and maybe more as we could have
                        # skip connections...

                    else:
                        raise TypeError(
                            f"Unexpected type for previous_module of {self.name}"
                            f"got {type(self.previous_module)} instead of GrowingModule "
                            f"or MergeGrowingModule."
                        )
                # risky behavior
                else:  # include_previous is False
                    if isinstance(self.previous_module, GrowingModule):
                        if self.previous_module.extended_output_layer is not None:
                            warnings.warn(
                                f"The extended_input_layer of {self.name} has been"
                                f" deleted. However, the extended_output_layer associated "
                                f"stored in the previous module named "
                                f"{self.previous_module.name} has not been deleted."
                                "This may lead to errors when using extended_forward.",
                                UserWarning,
                            )
                        # otherwise it is ok as user already deleted
                        # the extended_output_layer
                    elif isinstance(self.previous_module, MergeGrowingModule):
                        return
                        # the user intentionally decided to take care of deletion of the
                        # other extensions we do not raise a warning (in contrast with the
                        # GrowingModule case) as  this is way more likely to happen
                        # with MergeGrowingModule
                    else:
                        raise TypeError(
                            f"Unexpected type for previous_module of {self.name}"
                            f"got {type(self.previous_module)} instead of GrowingModule "
                            f"or MergeGrowingModule."
                        )
            # incorrect behavior
            else:  # self.previous_module is None
                warnings.warn(
                    f"The extended_input_layer of {self.name} has been deleted."
                    "However, no previous module is associated with this layer."
                    "Therefore, no extended_output_layer has been deleted."
                    "This is not supposed to happen as to grow a layer a previous "
                    "module is needed.",
                    UserWarning,
                )

    def __del__(self) -> None:
        # Unset next module of self.previous_module
        if hasattr(self, "previous_module") and self.previous_module is not None:
            if isinstance(self.previous_module, GrowingModule):
                self.previous_module.next_module = None
            elif isinstance(self.previous_module, MergeGrowingModule):
                if self in self.previous_module.next_modules:
                    self.previous_module.next_modules.remove(self)
                    self.previous_module.update_size()
            self.previous_module = None
        # Unset previous module of self.next_module
        if hasattr(self, "next_module") and self.next_module is not None:
            if isinstance(self.next_module, GrowingModule):
                self.next_module.previous_module = None
            elif isinstance(self.next_module, MergeGrowingModule):
                if self in self.next_module.previous_modules:
                    self.next_module.previous_modules.remove(self)
                    self.next_module.update_size()
            self.next_module = None

    def weights_statistics(self) -> dict[str, dict[str, float]]:
        """
        Get the statistics of the weights in the growing layer.

        Returns
        -------
        dict[str, dict[str, float]]
            A dictionary where keys are weights names and
            values are dictionaries of weight statistics.
        """
        layer_stats = {
            "weight": compute_tensor_stats(self.layer.weight),
        }
        if self.layer.bias is not None:
            layer_stats["bias"] = compute_tensor_stats(self.layer.bias)

        return layer_stats

    def scale_parameter_update(self, scale: float) -> None:
        """
        Scale the parameter update by a given factor.
        This means scaling the optimal delta and the parameter_update_decrease.

        Parameters
        ----------
        scale: float
            The factor by which to scale the parameter update.
        """
        if self.optimal_delta_layer is not None:
            self.scale_layer(self.optimal_delta_layer, scale)
            if self.parameter_update_decrease is not None:
                self.parameter_update_decrease *= scale

    @staticmethod
    def scale_layer(layer: torch.nn.Module, scale: float) -> torch.nn.Module:
        """
        Scale the weights and biases of a given layer by a specified factor.

        Parameters
        ----------
        layer: torch.nn.Module
            The layer whose parameters are to be scaled.
        scale: float
            The factor by which to scale the layer's parameters.

        Returns
        -------
        torch.nn.Module
            The layer with scaled parameters.
        """
        if hasattr(layer, "weight") and layer.weight is not None:
            layer.weight.data *= scale
        if hasattr(layer, "bias") and layer.bias is not None:
            layer.bias.data *= scale
        return layer

    def scale_layer_extension(
        self,
        scale: float | None,
        scale_output: float | None,
        scale_input: float | None,
    ) -> None:
        """
        Scale the layer extension by a given factor.
        This means scaling the extended_input_layer, the extended_output_layer and
        the eigenvalues_extension.
        The first-order improvement is bilinear in the extension scales, so it is
        multiplied by scale_input * scale_output. When the singular values are applied
        to the weights, eigenvalues_extension is squared in first_order_improvement and
        is therefore scaled by sqrt(scale_input * scale_output); in the
        ignore_singular_values regime it is used linearly and scaled by
        scale_input * scale_output instead.

        Parameters
        ----------
        scale: float | None
            The factor by which to scale the layer extension.
            If not None, replace both scale_input and scale_output
            if they are not None.
        scale_output: float | None
            The factor by which to scale the layer output extension.
        scale_input: float | None
            The factor by which to scale the layer input extension.
            If not None, scale must be None.

        Raises
        ------
        ValueError
            Cannot scale layer extension if one of the extensions is None
        """
        scales: list[float | None] = [scale_output, scale_input]  # type: ignore
        for i, specific_scale in enumerate(scales):
            if specific_scale is None:
                assert scale is not None, (
                    "scale can't be None if scale_input or scale_output is None."
                )
                scales[i] = scale
        assert all(isinstance(s, float) for s in scales)
        scales: list[float]

        if (
            self.extended_input_layer is None
            or self.previous_module is None
            or self.previous_module.extended_output_layer is None
        ):
            raise ValueError(
                "Cannot scale layer extension as one of the extensions is None."
            )
        self.scale_layer(self.extended_input_layer, scales[1])
        self.scale_layer(self.previous_module.extended_output_layer, scales[0])
        if self.eigenvalues_extension is not None:
            exponent = 0.5 if self._first_order_uses_squared_singular_values else 1.0
            self.eigenvalues_extension *= (scales[0] * scales[1]) ** exponent

    def get_fan_in_from_layer(
        self, layer: torch.nn.Module | None = None, num_neurons: int | None = None
    ) -> int:
        """
        Get the fan_in (number of input features) from a given layer
        or from a given number of neurons.

        Parameters
        ----------
        layer: torch.nn.Module | None
            layer to get the fan_in from
        num_neurons: int | None
            number of neurons in the layer

        Returns
        -------
        int
            fan_in of the layer

        Raises
        ------
        NotImplementedError
            abstract method
        """
        raise NotImplementedError

    def normalize_optimal_updates(
        self,
        std_target: float | None = None,
        normalization_type: str = "legacy_normalization",
        gradmax_scale: float = 1.0,
    ) -> None:
        r"""
        Normalize optimal update to target standard deviation

        Normalize the optimal updates so that the standard deviation of the
        weights of the updates is equal to std_target.
        If std_target is None, we automatically determine it.
        We use the standard deviation of the weights of the layer if it has weights.
        If the layer has no weights, we aim to have a std of 1 / sqrt(in_features).

        If normalization_type is "equalize_second_layer":
        Let s be the target standard deviation then:
        - optimal_delta_layer is scaled to have a std of s (so
        by s / std(optimal_delta_layer))
        - extended_input_layer is scaled to have a std of s (so
        by s / std(extended_input_layer))
        - extended_output_layer is scaled to match the scaling of the extended_input_layer
        and the optimal_delta_layer
        (so by std(extended_input_layer) / std(optimal_delta_layer))

        If normalization_type is "equalize_extensions":
        Let s be the target standard deviation then:
        - extended_input_layer is scaled to have a std of s (so
        by s / std(extended_input_layer))
        - extended_output_layer is scaled to have a std of s (so
        by s / std(extended_output_layer))
        - optimal_delta_layer is scaled to match the scaling of the extended_input_layer
        and the extended_output_layer
        (so by s ** 2 / (std(extended_input_layer) * std(extended_output_layer)))
        Note that the goal here is to give both extensions the same scale; for the
        output extension this is not the std of the layer it extends (that layer
        belongs to ``self.previous_module``), so the result is *not* scale-matched
        to the target layer. Use "match_extending_layer" for that behaviour.

        If normalization_type is "match_extending_layer":
        Each update component is scaled to match the std of the layer it modifies:
        - extended_input_layer is scaled to std(self.layer.weight)
        - previous_module.extended_output_layer is scaled to
        std(previous_module.layer.weight)
        - optimal_delta_layer is scaled to std(self.layer.weight)
        In this mode ``std_target`` is ignored; each component uses the std of its
        target layer. A previous GrowingModule with a ``.layer`` exposing weights
        is required.

        If normalization_type is "gradmax_normalization":
        Let ``gradmax_scale`` be :math:`s` (default 1). Let :math:`c = s \cdot \text{mean}_i \|W_i\|`
        where :math:`\|W_i\|` are the L2 (or Frobenius per channel) norms of the existing
        slices of ``self.layer.weight`` along the input / fan-in axis (axis 1 for ``nn.Linear``).
        Each new column (added neuron) w of ``extended_input_layer.weight`` is rescaled as
        ``w <- w / ||w|| * c`` when ``||w|| > 0``.

        For each such column j, let r_j be the factor applied (target norm divided by
        the column norm before scaling). If ``eigenvalues_extension`` is present and
        has one entry per added neuron, it is updated as
        ``eigenvalues_extension[j] *= sqrt(r_j)``, matching the one-sided analogue of
        ``scale_layer_extension`` (which uses ``*= sqrt(scale_output * scale_input)``)
        when only the input extension is rescaled.

        Parameters
        ----------
        std_target: float | None
            target standard deviation for the weights of the updates. Ignored
            when ``normalization_type == "match_extending_layer"``.
        normalization_type: str
            type of normalization to use, one of 'equalize_second_layer',
            'equalize_extensions', 'match_extending_layer', 'weird_normalization',
            'legacy_normalization', 'gradmax_normalization'
        gradmax_scale: float
            For ``gradmax_normalization`` only: scalar :math:`s` in :math:`c = s \\cdot \\text{mean}(\\|W_i\\|)`.
            Must be positive. Default ``1.0``.

        Raises
        ------
        ValueError
            if there is no previous module or the normalization_type is invalid
        """
        existing_normalizations = [
            "equalize_second_layer",
            "equalize_extensions",
            "match_extending_layer",
            "weird_normalization",
            "legacy_normalization",
            "gradmax_normalization",
        ]

        if normalization_type == "gradmax_normalization":
            if gradmax_scale <= 0:
                raise ValueError(f"gradmax_scale must be positive, got {gradmax_scale}.")
            if (
                self.extended_input_layer is None
                or not hasattr(self.extended_input_layer, "weight")
                or not hasattr(self.layer, "weight")
            ):
                raise ValueError(
                    "gradmax_normalization requires extended_input_layer and layer "
                    "with weights."
                )

            with torch.no_grad():
                layer_weight = self.layer.weight
                extension_weight = self.extended_input_layer.weight

                # Added neurons correspond to axis 1 in extension weight.
                # Guard: if tensor rank leaves no dims to reduce, norm is ill-defined.
                reduced_dims_extension = tuple(
                    dim for dim in range(extension_weight.dim()) if dim != 1
                )
                if len(reduced_dims_extension) == 0:
                    warnings.warn(
                        "gradmax_normalization: extension weight has no reducible "
                        "dimensions, skipping.",
                        UserWarning,
                    )
                    return

                # Existing neurons also correspond to axis 1 in base layer weight.
                # Guard: same check for the base layer weight.
                reduced_dims_existing = tuple(
                    dim for dim in range(layer_weight.dim()) if dim != 1
                )
                if len(reduced_dims_existing) == 0:
                    warnings.warn(
                        "gradmax_normalization: layer weight has no reducible "
                        "dimensions, skipping.",
                        UserWarning,
                    )
                    return

                # Guard: empty axis (e.g. shape [out, 0]), mean() would return NaN.
                existing_norms = (layer_weight**2).sum(dim=reduced_dims_existing).sqrt()
                if existing_norms.numel() == 0:
                    warnings.warn(
                        "gradmax_normalization: no existing neurons to compute "
                        "reference norm, skipping.",
                        UserWarning,
                    )
                    return

                # Guard: if all existing weights are zero, normalizing would
                # collapse extension weights to zero, which is undesirable.
                target_norm = existing_norms.mean() * float(gradmax_scale)
                if target_norm <= 0:
                    warnings.warn(
                        "gradmax_normalization: target norm is zero (all existing "
                        "weights are zero), skipping.",
                        UserWarning,
                    )
                    return

                extension_norms = (
                    (extension_weight**2).sum(dim=reduced_dims_extension).sqrt()
                )
                non_zero_mask = extension_norms > 0
                if non_zero_mask.any():
                    reshape_shape = [1] * extension_weight.dim()
                    reshape_shape[1] = extension_weight.shape[1]
                    scales = torch.ones_like(extension_norms)
                    scales[non_zero_mask] = target_norm / extension_norms[non_zero_mask]
                    extension_weight.mul_(scales.view(*reshape_shape))
                    if self.eigenvalues_extension is not None:
                        self.eigenvalues_extension.mul_(
                            torch.sqrt(
                                scales.to(
                                    device=self.eigenvalues_extension.device,
                                    dtype=self.eigenvalues_extension.dtype,
                                )
                            )
                        )
            return

        # Determine target standard deviation (not used by match_extending_layer,
        # which computes per-target stds below).
        if std_target is None:
            if (
                hasattr(self.layer, "weight")
                and self.layer.weight is not None
                and self.layer.weight.numel() > 0
                and (std_target := self.layer.weight.std().item()) > 0
            ):
                std_target = std_target
            else:
                # Use 1 / sqrt(in_features) as default
                assert self.extended_input_layer is not None, (
                    "Cannot determine std_target automatically as the layer has no "
                    "weights and there is no extended_input_layer to get the "
                    "number of input features from."
                )
                std_target = 1.0 / (
                    self.get_fan_in_from_layer(self.extended_input_layer) ** 0.5
                )
        assert isinstance(std_target, float) and std_target > 0, (
            "std_target must be a positive float."
        )

        def _std_of_layer(layer: torch.nn.Module | None) -> float | None:
            """
            Return the std of ``layer.weight``, or a kaiming-like fallback.

            Returns ``None`` when ``layer`` is missing or has no weights;
            returns ``layer.weight.std().item()`` when positive; otherwise
            returns ``get_fan_in_from_layer(layer) ** -0.5``.

            Parameters
            ----------
            layer : torch.nn.Module | None
                Layer whose ``.weight`` std we want.

            Returns
            -------
            float | None
                The std, the fallback, or ``None`` when no weights exist.
            """
            if (
                layer is None
                or not hasattr(layer, "weight")
                or layer.weight is None
                or layer.weight.numel() == 0
            ):
                return None
            else:
                std = layer.weight.std().item()
                if std > 0:
                    return std
                else:
                    return self.get_fan_in_from_layer(layer) ** (-0.5)

        def _scale_to(layer: torch.nn.Module | None, target_std: float) -> float:
            """
            Scaling factor that brings ``layer``'s std to ``target_std``.

            Returns 1.0 when ``layer`` has no weights to scale.

            Parameters
            ----------
            layer : torch.nn.Module | None
                Layer being scaled.
            target_std : float
                Desired std after scaling.

            Returns
            -------
            float
                Multiplicative factor to apply to ``layer.weight``.
            """
            current_std = _std_of_layer(layer)
            return 1.0 if current_std is None else target_std / current_std

        if normalization_type == "equalize_second_layer":
            delta_scale = _scale_to(self.optimal_delta_layer, std_target)
            input_extension_scale = _scale_to(self.extended_input_layer, std_target)
            output_extension_scale = delta_scale / input_extension_scale
        elif normalization_type == "match_extending_layer":
            if not isinstance(self.previous_module, GrowingModule):
                raise ValueError(
                    "match_extending_layer requires a previous GrowingModule "
                    "with a .layer attribute."
                )
            # Target std for each component = std of the layer it modifies.
            # When the target layer has no weights (e.g. an identity/empty
            # layer), fall back to a kaiming-like std computed from the
            # extension's fan-in.
            prev_ext = self.previous_module.extended_output_layer
            self_std = _std_of_layer(self.layer)
            if self_std is None and self.extended_input_layer is not None:
                self_std = self.get_fan_in_from_layer(self.extended_input_layer) ** -0.5
            prev_std = _std_of_layer(self.previous_module.layer)
            assert isinstance(self_std, float), f"{type(self_std)} is not float"
            if prev_std is None and prev_ext is not None:
                prev_std = self.get_fan_in_from_layer(prev_ext) ** -0.5
            assert isinstance(prev_std, float), f"{type(prev_std)} is not float"
            input_extension_scale = _scale_to(self.extended_input_layer, self_std)
            output_extension_scale = _scale_to(prev_ext, prev_std)
            delta_scale = _scale_to(self.optimal_delta_layer, self_std)
        elif normalization_type == "equalize_extensions":
            if self.previous_module is None:
                raise ValueError(
                    "Cannot use equalize_extensions normalization "
                    "as there is no previous module."
                )
            assert isinstance(self.previous_module, GrowingModule)
            input_extension_scale = _scale_to(self.extended_input_layer, std_target)
            output_extension_scale = _scale_to(
                self.previous_module.extended_output_layer, std_target
            )
            delta_scale = input_extension_scale * output_extension_scale
        elif normalization_type in ("legacy_normalization", "weird_normalization"):
            delta_scale = _scale_to(self.optimal_delta_layer, std_target)
            output_extension_scale = _scale_to(self.extended_input_layer, std_target)
            input_extension_scale = 1.0
        else:
            raise ValueError(
                f"normalization_type must be one of {existing_normalizations}, "
                f"got {normalization_type} instead."
            )

        # Apply scaling using existing methods
        if self.optimal_delta_layer is not None and delta_scale != 1.0:
            self.scale_parameter_update(delta_scale)

        if (
            self.extended_input_layer is not None
            and self.previous_module is not None
            and hasattr(self.previous_module, "extended_output_layer")
            and self.previous_module.extended_output_layer is not None
        ):
            self.scale_layer_extension(
                scale=None,
                scale_output=output_extension_scale,
                scale_input=input_extension_scale,
            )

    def create_layer_in_extension(self, extension_size: int) -> None:
        """
        Create the layer input extension of given size.

        Parameters
        ----------
        extension_size: int
            size of the extension to create

        Raises
        ------
        NotImplementedError
            abstract method
        """
        raise NotImplementedError

    def create_layer_out_extension(self, extension_size: int) -> None:
        """
        Create the layer output extension of given size.

        Parameters
        ----------
        extension_size: int
            size of the extension to create

        Raises
        ------
        NotImplementedError
            abstract method
        """
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Variance-transfer rescaling and neuron pairing
    # ------------------------------------------------------------------

    _KNOWN_RESCALING_STRATEGIES_TYPE = Literal[
        "default_vt", "vt_constraint_old_shape", "vt_constraint_new_shape"
    ]
    _KNOWN_NEURON_PAIRINGS_TYPE = Literal["vv_z_negz"]

    @staticmethod
    @torch.no_grad()
    def _rescale_post_layer_function(
        post_layer_fn: torch.nn.Module,
        scale: float,
    ) -> None:
        """Rescale BatchNorm running statistics to match a weight scaling.

        When existing weights are multiplied by *scale*, the BatchNorm
        running mean must be multiplied by *scale* and the running variance
        by *scale*^2 so that the normalised output remains consistent.

        Parameters
        ----------
        post_layer_fn: torch.nn.Module
            The post-layer function (may contain BatchNorm sub-modules).
        scale: float
            Multiplicative factor that was applied to the preceding layer's
            weights.
        """
        for m in post_layer_fn.modules():
            if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
                if m.running_mean is not None:
                    m.running_mean.mul_(scale)
                if m.running_var is not None:
                    m.running_var.mul_(scale**2)

    @torch.no_grad()
    def apply_rescaling(
        self,
        rescaling: _KNOWN_RESCALING_STRATEGIES_TYPE | None = None,
        neuron_pairing: _KNOWN_NEURON_PAIRINGS_TYPE | None = None,
        extension_size: int | None = None,
    ) -> None:
        """Rescale existing weights in-place before extension concatenation.

        Implements three variance-transfer strategies from [1]_:

        * ``"default_vt"`` (Strategy A): beta = sqrt(fan_in_old / fan_in_new),
          alpha = 1 (the previous layer input is not extended).
        * ``"vt_constraint_old_shape"`` (Strategy B): alpha and beta chosen so
          that V[W] = 1 / fan_in_old after rescaling.
        * ``"vt_constraint_new_shape"`` (Strategy C): alpha and beta chosen so
          that V[W] = 1 / fan_in_new after rescaling.

        ``"none"`` is a no-op.

        The current layer (*self*) is the one whose fan_in grows (Conv2 in a
        block context).  The previous layer has its fan_out grow (Conv1).

        Parameters
        ----------
        rescaling: _KNOWN_RESCALING_STRATEGIES_TYPE | None
            Rescaling strategy.  One of ``"default_vt"``,
            ``"vt_constraint_old_shape"``, ``"vt_constraint_new_shape"``.
        neuron_pairing: _KNOWN_NEURON_PAIRINGS_TYPE | None
            Neuron-pairing strategy that will be applied *after* rescaling.
            Validated for unknown values but no longer influences the
            fan-in computation — ``extension_size`` is the final size.
            One of ``"none"``, ``"vv_z_negz"``.
        extension_size: int | None
            Final number of neurons in the extension (pairing included).
            If ``None``, the size is read from the existing
            ``extended_input_layer``.

        Raises
        ------
        ValueError
            If *rescaling* or *neuron_pairing* is not a recognised strategy.

        References
        ----------
        .. [1] Yuan et al., "Accelerated Training via Incrementally
           Growing Neural Networks using Variance Transfer and Learning Rate
           Adaptation", 2024.
        """
        if rescaling is None:
            return
        if rescaling not in get_args(GrowingModule._KNOWN_RESCALING_STRATEGIES_TYPE):
            raise ValueError(
                f"Unknown rescaling strategy '{rescaling}'. "
                f"Available: {get_args(GrowingModule._KNOWN_RESCALING_STRATEGIES_TYPE)}."
            )
        if neuron_pairing is not None and neuron_pairing not in get_args(
            GrowingModule._KNOWN_NEURON_PAIRINGS_TYPE
        ):
            raise ValueError(
                f"Unknown neuron pairing '{neuron_pairing}'. "
                f"Available: {get_args(GrowingModule._KNOWN_NEURON_PAIRINGS_TYPE)}."
            )

        # When in_neurons == 0 (e.g. hidden_channels=0), there are no
        # existing weights to rescale — nothing to do.
        if self.in_neurons == 0:
            return

        # --- Determine extension size ---
        if extension_size is not None:
            ext_size = extension_size
        elif self.extended_input_layer is not None:
            # Input extension shape: (out, ext_channels, *kernel)
            ext_size = self.extended_input_layer.weight.shape[1]
        else:
            ext_size = 0

        # --- Fan-in values ---
        fan_in_self_old = self.get_fan_in_from_layer(self.layer)

        # --- Extended Fan-in values --
        # ext_size is the final extension size, pairing included
        fan_in_extension = self.get_fan_in_from_layer(num_neurons=ext_size)

        fan_in_self_new = fan_in_self_old + fan_in_extension

        assert isinstance(self.previous_module, GrowingModule), (
            f"apply_rescaling requires a GrowingModule as previous_module, "
            f"got {type(self.previous_module)}."
        )
        fan_in_prev = self.previous_module.get_fan_in_from_layer(
            self.previous_module.layer
        )

        # --- Compute alpha (previous layer) and beta (current layer) ---
        if rescaling == "default_vt":
            alpha = 1.0
            beta = (fan_in_self_old / fan_in_self_new) ** 0.5

        elif rescaling == "vt_constraint_old_shape":
            var_w_prev = self.previous_module.weight.var().item()
            var_w_self = self.weight.var().item()
            alpha = (1.0 / (fan_in_prev * var_w_prev) if var_w_prev > 0 else 1.0) ** 0.5
            beta = (
                1.0 / (fan_in_self_old * var_w_self) if var_w_self > 0 else 1.0
            ) ** 0.5

        elif rescaling == "vt_constraint_new_shape":
            var_w_prev = self.previous_module.weight.var().item()
            var_w_self = self.weight.var().item()
            alpha = (1.0 / (fan_in_prev * var_w_prev) if var_w_prev > 0 else 1.0) ** 0.5
            beta = (
                1.0 / (fan_in_self_new * var_w_self) if var_w_self > 0 else 1.0
            ) ** 0.5
        else:
            # this should not be reached
            raise ValueError(
                f"Unknown rescaling strategy '{rescaling}'. "
                f"Available: {get_args(GrowingModule._KNOWN_RESCALING_STRATEGIES_TYPE)}."
            )

        # --- Mutate weights in-place ---
        if alpha != 1.0:
            self.previous_module.weight.data.mul_(alpha)
            if self.previous_module.bias is not None:
                self.previous_module.bias.data.mul_(alpha)
            self._rescale_post_layer_function(
                self.previous_module.post_layer_function, alpha
            )

        if beta != 1.0:
            self.weight.data.mul_(beta)
            if self.bias is not None:
                self.bias.data.mul_(beta)
            self._rescale_post_layer_function(self.post_layer_function, beta)

    @torch.no_grad()
    def apply_neuron_pairing(
        self,
        neuron_pairing: _KNOWN_NEURON_PAIRINGS_TYPE | None = None,
        noise_ratio: float = 0.001,
    ) -> None:
        """Fill the second half of the extensions according to the pairing rule.

        The extension layers are expected to already have their **final**
        (even) size.  Only the first half (``[: dh // 2]`` rows / columns)
        must be initialised; the second half is overwritten in place:

        * Output extension (previous layer): V -> (V, V).
          The first ``dh // 2`` rows are left untouched; the second
          ``dh // 2`` rows are copies of the first half.
        * Input extension (current layer): Z -> (Z, -Z).
          The first ``dh_in // 2`` columns are left untouched; the second
          ``dh_in // 2`` columns are negated copies of the first half.

        At initialisation this ensures the net contribution of new neurons is
        zero, preserving the function represented by the network.  A small
        amount of noise is then added to the full input extension weight to
        break the symmetry between paired neurons, allowing them to learn
        different features during training.

        Must be called **after** extensions are created and initialised.

        Parameters
        ----------
        neuron_pairing: _KNOWN_NEURON_PAIRINGS_TYPE | None
            Pairing strategy.  One of ``"none"``, ``"vv_z_negz"``.
        noise_ratio: float
            Fraction of the standard deviation of the input extension weights
            used as the noise level for symmetry breaking.  Set to ``0`` to
            disable noise (exact function preservation).  Default ``0.001``.

        Raises
        ------
        ValueError
            If *neuron_pairing* is not a recognised strategy, or if one of
            the extensions has an odd leading dimension.
        RuntimeError
            If the required extension layers do not exist.
        """
        if neuron_pairing is None:
            return

        if neuron_pairing not in get_args(GrowingModule._KNOWN_NEURON_PAIRINGS_TYPE):
            raise ValueError(
                f"Unknown neuron pairing '{neuron_pairing}'. "
                f"Available: {get_args(GrowingModule._KNOWN_NEURON_PAIRINGS_TYPE)}."
            )
        assert isinstance(self.previous_module, GrowingModule), (
            f"apply_neuron_pairing requires a GrowingModule as "
            f"previous_module, got {type(self.previous_module)}."
        )

        # --- Output extension: V -> (V, V) ---
        ext_out = self.previous_module.extended_output_layer
        if ext_out is None:
            raise RuntimeError(
                "Cannot apply neuron pairing: previous module has "
                "no extended_output_layer."
            )
        dh = ext_out.weight.shape[0]
        if dh % 2 != 0:
            raise ValueError(
                f"apply_neuron_pairing requires an even-sized output "
                f"extension, got dh={dh}."
            )
        half_out = dh // 2
        ext_out.weight.data[half_out:].copy_(ext_out.weight.data[:half_out])
        if ext_out.bias is not None:
            ext_out.bias.data[half_out:].copy_(ext_out.bias.data[:half_out])

        # --- Input extension: Z -> (Z, -Z) ---
        ext_in = self.extended_input_layer
        if ext_in is None:
            raise RuntimeError(
                "Cannot apply neuron pairing: current module has no extended_input_layer."
            )
        dh_in = ext_in.weight.shape[1]
        if dh_in % 2 != 0:
            raise ValueError(
                f"apply_neuron_pairing requires an even-sized input "
                f"extension, got dh_in={dh_in}."
            )
        half_in = dh_in // 2
        ext_in.weight.data[:, half_in:].copy_(-ext_in.weight.data[:, :half_in])
        # Input extension bias is always False (no bias on fan-in side)

        # --- Symmetry-breaking noise on input extension ---
        if noise_ratio > 0:
            noise_std = noise_ratio * ext_in.weight.data.std()
            ext_in.weight.data.add_(torch.randn_like(ext_in.weight.data) * noise_std)

    # ------------------------------------------------------------------
    # Extension initialization
    # ------------------------------------------------------------------

    _KNOWN_EXTENSION_INITS_TYPE = Literal[
        "copy_uniform", "copy_normal", "kaiming", "kaiming_normal", "zeros"
    ]

    @staticmethod
    @torch.no_grad()
    def copy_initialization_variance(
        tensor: torch.Tensor,
        reference_tensor: torch.Tensor | None,
        fan_in: int,
        distribution: Literal["uniform", "normal"] = "uniform",
    ) -> None:
        """
        Initialize tensor with the empirical variance of the reference.

        Initialize the tensor with a law whose standard deviation matches
        std(W), the empirical standard deviation of the reference_tensor, when
        the reference_tensor has a non-zero variance:
        - ``distribution="uniform"``: uniform law on
          ``[-sqrt(3) * std(W), sqrt(3) * std(W)]`` (variance ``std(W)**2``);
        - ``distribution="normal"``: normal law ``N(0, std(W)**2)``.
        Otherwise (missing reference or zero variance), fall back to
        ``kaiming_initialization`` with the same ``distribution``.

        Parameters
        ----------
        tensor: torch.Tensor
            tensor to initialize
        reference_tensor: torch.Tensor | None
            tensor to get the standard deviation from or None to use Kaiming init
        fan_in: int
            number of input features of the base tensor + extension
        distribution: Literal["uniform", "normal"]
            sampling law to use, default ``"uniform"``.

        Raises
        ------
        ValueError
            If ``distribution`` is not ``"uniform"`` or ``"normal"``.
        """
        # Fallback to Kaiming initialization (same distribution)
        if (
            reference_tensor is None
            or reference_tensor.numel() < 2
            or (std_dev := reference_tensor.std().item()) == 0
        ):
            GrowingModule.kaiming_initialization(
                tensor, reference_tensor, fan_in, distribution=distribution
            )
        elif distribution == "normal":
            torch.nn.init.normal_(tensor, mean=0.0, std=std_dev)
        elif distribution == "uniform":
            bound = 3.0**0.5 * std_dev
            torch.nn.init.uniform_(tensor, -bound, bound)
        else:
            raise ValueError(
                f"Unknown distribution {distribution!r}, expected 'uniform' or 'normal'."
            )

    @staticmethod
    @torch.no_grad()
    def kaiming_initialization(
        tensor: torch.Tensor,
        reference_tensor: torch.Tensor | None,
        fan_in: int,
        distribution: Literal["uniform", "normal"] = "uniform",
    ) -> None:
        """
        Initialize tensor with Kaiming (variance ``2 / fan_in``, ReLU gain).

        Parameters
        ----------
        tensor: torch.Tensor
            tensor to initialize
        reference_tensor: torch.Tensor | None
            Unused
        fan_in: int
            number of input features of the base tensor + extension
        distribution: Literal["uniform", "normal"]
            sampling law to use, default ``"uniform"``:
            - ``"uniform"``: ``U(-sqrt(6 / fan_in), sqrt(6 / fan_in))``;
            - ``"normal"``: ``N(0, 2 / fan_in)``.

        Raises
        ------
        ValueError
            If ``distribution`` is not ``"uniform"`` or ``"normal"``.
        """
        del reference_tensor
        if distribution == "normal":
            torch.nn.init.normal_(tensor, mean=0.0, std=(2.0 / fan_in) ** 0.5)
        elif distribution == "uniform":
            bound = (2.0 * 3.0 / fan_in) ** 0.5
            torch.nn.init.uniform_(tensor, -bound, bound)
        else:
            raise ValueError(
                f"Unknown distribution {distribution!r}, expected 'uniform' or 'normal'."
            )

    @staticmethod
    @torch.no_grad()
    def zeros_initialization(
        tensor: torch.Tensor,
        reference_tensor: torch.Tensor | None,
        fan_in: int,
    ) -> None:
        """
        Initialize tensor with zeros.

        Parameters
        ----------
        tensor: torch.Tensor
            tensor to initialize
        reference_tensor: torch.Tensor | None
            Unused
        fan_in: int
            Unused
        """
        del reference_tensor, fan_in
        torch.nn.init.zeros_(tensor)

    KNOWN_EXTENSION_INITS: ClassVar[dict[str, ExtensionInit]] = {
        "copy_uniform": partial(copy_initialization_variance, distribution="uniform"),
        "copy_normal": partial(copy_initialization_variance, distribution="normal"),
        "kaiming": partial(kaiming_initialization, distribution="uniform"),
        "kaiming_normal": partial(kaiming_initialization, distribution="normal"),
        "zeros": zeros_initialization,
        # Future initializations can be added here
    }

    @classmethod
    def _resolve_extension_init(
        cls, init: _KNOWN_EXTENSION_INITS_TYPE | ExtensionInit
    ) -> ExtensionInit:
        """
        Get the initialization associated with a name.

        Parameters
        ----------
        init: _KNOWN_EXTENSION_INITS_TYPE | ExtensionInit
            Name of a known initialization (a key of ``KNOWN_EXTENSION_INITS``)
            or an initialization following the ``ExtensionInit`` signature.

        Returns
        -------
        ExtensionInit
            The initialization to apply.

        Raises
        ------
        ValueError
            If *init* is neither a callable nor a known initialization name.
        """
        if callable(init):
            return init
        if init not in cls.KNOWN_EXTENSION_INITS:
            raise ValueError(
                f"Unknown initialization method '{init}'. "
                f"Available methods are: {list(cls.KNOWN_EXTENSION_INITS.keys())}."
            )
        return cls.KNOWN_EXTENSION_INITS[init]

    def allocate_layer_extensions(
        self,
        extension_size: int,
        output_extension_size: int | None = None,
        input_extension_size: int | None = None,
    ) -> None:
        """
        Create the input and output extension layers, without initializing them.

        The extensions are created with the default values of the underlying
        torch layers, use ``initialize_extensions`` to set their values.

        Parameters
        ----------
        extension_size: int
            Size of the extension to create.
        output_extension_size: int | None
            Size of the output extension to create, if ``None`` use
            *extension_size*.
        input_extension_size: int | None
            Size of the input extension to create, if ``None`` use
            *extension_size*.
        """
        if output_extension_size is None:
            output_extension_size = extension_size
        if input_extension_size is None:
            input_extension_size = extension_size
        assert isinstance(self.previous_module, GrowingModule), (
            f"The layer {self.name} has no previous module."
            "Therefore, neuron addition is not possible."
        )
        self.previous_module.create_layer_out_extension(output_extension_size)
        self.create_layer_in_extension(input_extension_size)

    @torch.no_grad()
    def initialize_extensions(
        self,
        output_extension_init: _KNOWN_EXTENSION_INITS_TYPE
        | ExtensionInit = "copy_uniform",
        input_extension_init: _KNOWN_EXTENSION_INITS_TYPE
        | ExtensionInit = "copy_uniform",
        neuron_pairing: _KNOWN_NEURON_PAIRINGS_TYPE | None = None,
        noise_ratio: float = 0.001,
    ) -> None:
        """
        Initialize the values of already created layer extensions.

        The extensions must have been created beforehand, for example with
        ``allocate_layer_extensions``.  Their sizes are read from the existing
        extension layers.

        When *neuron_pairing* is active only the first half of each extension
        is initialized, the second half is then filled in place by
        ``apply_neuron_pairing``.

        Parameters
        ----------
        output_extension_init: _KNOWN_EXTENSION_INITS_TYPE | ExtensionInit
            Initialization for the output extension.  Either a key of
            ``KNOWN_EXTENSION_INITS`` (``"copy_uniform"``, ``"copy_normal"``,
            ``"kaiming"``, ``"kaiming_normal"``, ``"zeros"``) or a callable
            following the ``ExtensionInit`` signature, default
            ``"copy_uniform"``.
        input_extension_init: _KNOWN_EXTENSION_INITS_TYPE | ExtensionInit
            Initialization for the input extension, same values as
            *output_extension_init*, default ``"copy_uniform"``.
        neuron_pairing: _KNOWN_NEURON_PAIRINGS_TYPE | None
            Neuron-pairing strategy applied after initialization.
            ``None`` (default) or ``"vv_z_negz"``.
        noise_ratio: float
            Fraction of the standard deviation of the input extension weights
            used as the noise level for symmetry breaking after neuron
            pairing.  Set to ``0`` for exact function preservation.
            Default ``0.001``.

        Raises
        ------
        RuntimeError
            If the input or output extension does not exist.
        ValueError
            If an initialization is unknown, or if *neuron_pairing* is active
            and an extension has an odd size.
        """
        assert isinstance(self.previous_module, GrowingModule), (
            f"The layer {self.name} has no previous module."
            "Therefore, neuron addition is not possible."
        )
        output_init_fn = self._resolve_extension_init(output_extension_init)
        input_init_fn = self._resolve_extension_init(input_extension_init)

        input_extension = self.extended_input_layer
        if input_extension is None:
            raise RuntimeError(
                f"Cannot initialize extensions: the layer {self.name} has no "
                "extended_input_layer."
            )
        assert isinstance(input_extension, torch.nn.Module)
        assert isinstance(input_extension.weight, torch.Tensor)
        output_extension = self.previous_module.extended_output_layer
        if output_extension is None:
            raise RuntimeError(
                "Cannot initialize extensions: the previous layer "
                f"{self.previous_module.name} has no extended_output_layer."
            )
        assert isinstance(output_extension, torch.nn.Module)
        assert isinstance(output_extension.weight, torch.Tensor)

        # Extension sizes are read from the existing extensions: the input
        # extension weight is (out, size, *kernel) and the output extension
        # weight is (size, in, *kernel).
        input_extension_size = input_extension.weight.shape[1]
        output_extension_size = output_extension.weight.shape[0]
        if neuron_pairing is not None:
            for extension_name, value in (
                ("input", input_extension_size),
                ("output", output_extension_size),
            ):
                if value % 2 != 0:
                    raise ValueError(
                        f"neuron_pairing={neuron_pairing!r} requires an even "
                        f"{extension_name} extension, got {value}."
                    )
        half_in = input_extension_size // 2 if neuron_pairing else None
        half_out = output_extension_size // 2 if neuron_pairing else None

        # Initialize input extension
        extension_fan_in = self.get_fan_in_from_layer(input_extension)
        existing_fan_in = self.get_fan_in_from_layer(self.layer)
        new_fan_in = extension_fan_in + existing_fan_in

        weight_view: torch.Tensor = (
            input_extension.weight[:, :half_in]
            if half_in is not None
            else input_extension.weight
        )
        input_init_fn(weight_view, self.weight, new_fan_in)
        if input_extension.bias is not None:
            assert isinstance(input_extension.bias, torch.Tensor)
            bias_view: torch.Tensor = (
                input_extension.bias[:half_in]
                if half_in is not None
                else input_extension.bias
            )
            input_init_fn(bias_view, self.bias, new_fan_in)

        # Initialize output extension
        prev_fan_in = self.previous_module.get_fan_in_from_layer(
            self.previous_module.layer
        )

        weight_view: torch.Tensor = (
            output_extension.weight[:half_out]
            if half_out is not None
            else output_extension.weight
        )
        output_init_fn(weight_view, self.previous_module.weight, prev_fan_in)
        if output_extension.bias is not None:
            assert isinstance(output_extension.bias, torch.Tensor)
            bias_view: torch.Tensor = (
                output_extension.bias[:half_out]
                if half_out is not None
                else output_extension.bias
            )
            output_init_fn(bias_view, self.previous_module.bias, prev_fan_in)

        # Neuron pairing - fill the second halves in place
        self.apply_neuron_pairing(
            neuron_pairing=neuron_pairing,
            noise_ratio=noise_ratio,
        )

    @torch.no_grad()
    def create_layer_extensions(
        self,
        extension_size: int,
        output_extension_size: int | None = None,
        input_extension_size: int | None = None,
        output_extension_init: _KNOWN_EXTENSION_INITS_TYPE
        | ExtensionInit = "copy_uniform",
        input_extension_init: _KNOWN_EXTENSION_INITS_TYPE
        | ExtensionInit = "copy_uniform",
        neuron_pairing: _KNOWN_NEURON_PAIRINGS_TYPE | None = None,
        rescaling: _KNOWN_RESCALING_STRATEGIES_TYPE | None = None,
        noise_ratio: float = 0.001,
    ) -> None:
        """
        Create extension for layer input and output.

        Create the layer input and output extensions of given sizes,
        optionally rescaling existing weights and applying neuron pairing.

        Allow to have different sizes for input and output extensions,
        this is useful for example if you connect a convolutional layer
        to a linear layer.

        The execution order is:

        1. **Rescaling** (``apply_rescaling``) — existing weights are rescaled
           in-place (before extensions are created, so that ``copy_uniform``
           init reads the rescaled weights as reference).
        2. **Allocation** (``allocate_layer_extensions``) — physical extension
           layers are allocated at their final (post-pairing) size.
        3. **Initialization** (``initialize_extensions``) — the first half of
           each extension is initialized when ``neuron_pairing`` is active, the
           full extension otherwise.
        4. **Neuron pairing** (``apply_neuron_pairing``) — the already-allocated
           second half of each extension is filled in place via (V,V)/(Z,-Z).

        Steps 3 and 4 are performed by ``initialize_extensions``, that can be
        used on its own to re-initialize already created extensions.

        Parameters
        ----------
        extension_size: int
            Size of the extension to create.
        output_extension_size: int | None
            Size of the output extension to create, if ``None`` use
            *extension_size*.
        input_extension_size: int | None
            Size of the input extension to create, if ``None`` use
            *extension_size*.
        output_extension_init: _KNOWN_EXTENSION_INITS_TYPE | ExtensionInit
            Initialization for the output extension.  Either a key of
            ``KNOWN_EXTENSION_INITS`` (``"copy_uniform"``, ``"copy_normal"``,
            ``"kaiming"``, ``"kaiming_normal"``, ``"zeros"``) or a callable
            following the ``ExtensionInit`` signature, default
            ``"copy_uniform"``.
        input_extension_init: _KNOWN_EXTENSION_INITS_TYPE | ExtensionInit
            Initialization for the input extension, same values as
            *output_extension_init*, default ``"copy_uniform"``.
        neuron_pairing: _KNOWN_NEURON_PAIRINGS_TYPE | None
            Neuron-pairing strategy applied after initialization.
            ``None`` (default) or ``"vv_z_negz"``.
            /!/ When ``neuron_pairing`` is active, ``extension_size`` (and
            ``output_extension_size`` / ``input_extension_size``) is the
            **final** size, pairing included, and must be even. A
            ``ValueError`` is raised otherwise.
        rescaling: _KNOWN_RESCALING_STRATEGIES_TYPE | None
            Variance-transfer rescaling strategy applied before extension
            creation.  ``"none"`` (default), ``"default_vt"``,
            ``"vt_constraint_old_shape"``, or ``"vt_constraint_new_shape"``.
        noise_ratio: float
            Fraction of the standard deviation of the input extension weights
            used as the noise level for symmetry breaking after neuron
            pairing.  Set to ``0`` for exact function preservation.
            Default ``0.001``.

        Notes
        -----
        Additional initialization methods can be added by registering them in
        the ``KNOWN_EXTENSION_INITS`` registry, or passed directly as a
        callable.  See ``KNOWN_EXTENSION_INITS`` for their signature.

        Raises
        ------
        ValueError
            If unknown initialization method, rescaling strategy, or neuron
            pairing.
        """
        if output_extension_size is None:
            output_extension_size = extension_size
        if input_extension_size is None:
            input_extension_size = extension_size

        if neuron_pairing is not None:
            for param_name, value in (
                ("extension_size", extension_size),
                ("output_extension_size", output_extension_size),
                ("input_extension_size", input_extension_size),
            ):
                if value % 2 != 0:
                    raise ValueError(
                        f"neuron_pairing={neuron_pairing!r} requires an even "
                        f"{param_name}, got {value}."
                    )

        # Step 1: Rescaling (before extensions, so copy_uniform reads
        # rescaled weights as reference)
        self.apply_rescaling(
            rescaling=rescaling,
            neuron_pairing=neuron_pairing,
            extension_size=input_extension_size,
        )

        # Step 2: Create extension layers at their final size
        self.allocate_layer_extensions(
            extension_size=extension_size,
            output_extension_size=output_extension_size,
            input_extension_size=input_extension_size,
        )

        # Steps 3 and 4: Initialize the extensions and apply neuron pairing
        self.initialize_extensions(
            output_extension_init=output_extension_init,
            input_extension_init=input_extension_init,
            neuron_pairing=neuron_pairing,
            noise_ratio=noise_ratio,
        )

    @torch.no_grad()
    def prune_neurons_in(
        self,
        indices_to_remove: list[int] | np.ndarray,
    ) -> None:
        """
        Remove neurons between the previous module and this one.

        The neurons are removed from the outputs of ``previous_module`` (rows of
        its weight and bias), from its ``post_layer_function`` and from the
        inputs of this module (columns of its weight). Each module of the
        post-layer function must either have no parameters (activations,
        dropout) or a ``prune`` method (growing normalisations).

        The pruned weights are new ``torch.nn.Parameter`` objects: an optimizer
        created before the pruning must be created again. Statistics whose shape
        depends on the pruned neurons are emptied.

        Parameters
        ----------
        indices_to_remove : list[int] | np.ndarray
            Indices of the neurons to remove, between 0 and
            ``previous_module.out_features - 1``. Validated by
            ``check_prune_indices``, which raises TypeError, IndexError or
            ValueError. An empty list does nothing.

        Raises
        ------
        TypeError
            If the previous module is not a GrowingModule, or a module of its
            post-layer function cannot be pruned.
        NotImplementedError
            If the inputs of this module are reshaped outputs of the previous
            one (e.g. a flatten), or a convolution uses ``groups != 1``.
        """
        # Need a previous GrowingModule to coordinate with.
        if not isinstance(self.previous_module, GrowingModule):
            raise TypeError(
                f"prune_neurons_in requires a previous GrowingModule, "
                f"got {type(self.previous_module)}"
            )

        indices = check_prune_indices(
            indices_to_remove, self.previous_module.out_features
        )
        if indices.size == 0:
            return
        # e.g. a convolution followed by a flatten and a linear layer
        if self.layer.weight.shape[1] != self.previous_module.layer.weight.shape[0]:
            raise NotImplementedError(
                "Pruning requires the inputs of this layer to be the outputs of the "
                "previous one, with no reshaping in between."
            )
        # Checked here too so that nothing is pruned before the layers reject it.
        if any(getattr(m.layer, "groups", 1) != 1 for m in (self.previous_module, self)):
            raise NotImplementedError(
                "Pruning is only supported for Conv2d layers with groups == 1."
            )

        # Drop matching dims on both sides.
        # The post-layer goes first: it is the only step that can reject the pruning.
        self._prune_post_layer_function(indices)  # post-layer of the previous module
        self.previous_module.prune_layer_out(indices)  # rows of W_prev
        self.prune_layer_in(indices)  # cols of W_self

        # These statistics take their shape at their first update, so they must be
        # emptied for the next update to use the pruned size.
        stale = [
            self.previous_module.tensor_m_prev,
            self.previous_module.covariance_loss_gradient,
            self.cross_covariance,
        ]
        if isinstance(self.next_module, GrowingModule):
            stale += [self.next_module.tensor_m_prev, self.next_module.cross_covariance]
        for statistic in stale:
            statistic.reset()

    @torch.no_grad()
    def _prune_layer(
        self, indices_to_remove: np.ndarray | list[int], dim: int, size_name: str
    ) -> None:
        """Drop outputs (``dim=0``) or inputs (``dim=1``) of ``self.layer`` in place."""
        size = self.layer.weight.shape[dim]
        indices = check_prune_indices(indices_to_remove, size)
        if indices.size == 0:
            return
        keep = np.setdiff1d(np.arange(size), indices)
        keep_idx = torch.from_numpy(keep).to(self.layer.weight.device)

        weight = self.layer.weight
        self.layer.weight = torch.nn.Parameter(
            weight.index_select(dim, keep_idx), requires_grad=weight.requires_grad
        )
        setattr(self.layer, size_name, len(keep))  # e.g. in_features, out_channels
        if dim == 0 and self.layer.bias is not None:
            bias = self.layer.bias
            self.layer.bias = torch.nn.Parameter(
                bias.index_select(0, keep_idx), requires_grad=bias.requires_grad
            )
        if dim == 1:
            self._tensor_s = self._new_tensor_s()
        self.tensor_m = TensorStatistic(
            (self.in_features + self.use_bias, self.out_features),
            update_function=self.compute_m_update,
            device=self.device,
            name=self.tensor_m.name,
        )

    @torch.no_grad()
    def _prune_post_layer_function(self, indices: np.ndarray) -> None:
        """Prune the post-layer function of the previous module, if it exists.

        Parameters
        ----------
        indices : np.ndarray
            Clean prune list, already validated and sorted.

        Raises
        ------
        TypeError
            If the module is not a passthrough module and does not support pruning.
        """
        post_fn = self.previous_module.post_layer_function
        if post_fn is not None:
            sub_modules = (
                list(post_fn) if isinstance(post_fn, torch.nn.Sequential) else [post_fn]
            )
            to_prune = [m for m in sub_modules if not is_passthrough(m)]
            # Check every module before pruning any, so a failure changes nothing.
            for m in to_prune:
                if not callable(getattr(m, "prune", None)):
                    raise TypeError(
                        f"Module {type(m)} is not a passthrough module and does not support pruning (no prune method)."
                    )
            for m in to_prune:
                m.prune(indices)

    def missing_neurons(self) -> int:
        """
        Get the number of missing neurons to reach the target hidden features.

        Returns
        -------
        int
            number of missing neurons

        Raises
        ------
        ValueError
            if target_in_neurons are not set
        """
        if self.target_in_neurons is None:
            raise ValueError(
                "Target in neurons is not set, cannot compute missing neurons."
            )
        return self.target_in_neurons - self.in_neurons

    def number_of_neurons_to_add(
        self,
        method: str = "fixed_proportional",
        number_of_growth_steps: int = 1,
    ) -> int:
        """Get the number of neurons to add in the next growth step.

        Parameters
        ----------
        method: str
            Method to use for determining the number of neurons to add.
            Options are:
                - "fixed_proportional": add a fixed proportion of the total number of neurons
                to add at each growth step. The amount to add is computed as
                an integer division as a consequence a few neurons may remain to be added
                after all growth steps have been performed.

        number_of_growth_steps: int
            Number of growth steps planned, used only if method is "fixed_proportional".

        Returns
        -------
        int
            Number of neurons to add.

        Raises
        ------
        ValueError
            if target_in_neurons or initial_in_neurons are not set or the method is unknown
        """
        if method == "fixed_proportional":
            if self.target_in_neurons is None:
                raise ValueError(
                    "Target in neurons is not set, cannot compute neurons to add."
                )
            if self._initial_in_neurons is None:
                raise ValueError(
                    "Initial in neurons is not set, cannot compute neurons to add."
                )
            total_to_add = self.target_in_neurons - self._initial_in_neurons
            return total_to_add // number_of_growth_steps
        else:
            raise ValueError(f"Unknown method: {method}.")

    def complete_growth(self, extension_kwargs: Any) -> None:
        """
        Complete the growth to the target size.

        Parameters
        ----------
        extension_kwargs: Any
            Additional arguments for creating layer extensions.
        """
        neurons_to_add = self.missing_neurons()
        if neurons_to_add > 0:
            self.create_layer_extensions(
                extension_size=neurons_to_add,
                **extension_kwargs,
            )
            self.apply_change(extension_size=neurons_to_add, scaling_factor=1.0)
            self.delete_update(include_previous=True)


if __name__ == "__main__":
    help(GrowingModule)
