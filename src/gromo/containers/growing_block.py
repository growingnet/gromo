"""
Module to define a two layer block similar to a BasicBlock in ResNet.
"""

from typing import Any
from warnings import catch_warnings, filterwarnings, warn

import torch
from deprecated import deprecated

from gromo.containers.growing_container import GrowingContainer
from gromo.modules.conv2d_growing_module import (
    Conv2dGrowingModule,
    RestrictedConv2dGrowingModule,
)
from gromo.modules.growing_module import ExtensionInit, GrowingModule
from gromo.modules.linear_growing_module import LinearGrowingModule
from gromo.utils.shrinkage import ShrinkageOption
from gromo.utils.tools import KnownThresholdRuleName, ThresholdRule


class GrowingBlock(GrowingContainer):
    """
    Represents a block of a growing network.

    Sequence of layers:
    - Activation pre
    - Layer first
    - Activation mid
    - Layer second

    Parameters
    ----------
    first_layer: GrowingModule
        first layer of the block
    second_layer: GrowingModule
        second layer of the block
    in_features: int
        number of input features, in case of convolutional layer,
        the number of channels
    out_features: int
        number of output features
    pre_activation: torch.nn.Module
        activation function to use before the first layer
    name: str
        name of the block
    downsample: torch.nn.Module
        operation to apply on the residual stream
    device: torch.device | None
        device to use for the block
    """

    def __init__(
        self,
        first_layer: GrowingModule,
        second_layer: GrowingModule,
        in_features: int,
        out_features: int,
        pre_activation: torch.nn.Module = torch.nn.Identity(),
        name: str = "block",
        downsample: torch.nn.Module = torch.nn.Identity(),
        device: torch.device | None = None,
    ) -> None:
        assert in_features == out_features or not isinstance(
            downsample, torch.nn.Identity
        ), (
            f"Incompatible dimensions: in_features ({in_features}) must match "
            f"out_features ({out_features}) or downsample ({downsample}) "
            f"must be a non-identity module."
        )
        super(GrowingBlock, self).__init__(
            in_features=in_features,
            out_features=out_features,
            device=device,
        )
        self.name = name

        self.pre_activation: torch.nn.Module = pre_activation
        self.first_layer: GrowingModule = first_layer
        self.second_layer: GrowingModule = second_layer
        self.downsample = downsample

        # self.activation_derivative = torch.func.grad(mid_activation)(torch.tensor(1e-5))
        # TODO: FIX this
        self.activation_derivative = 1

    def __str__(self, verbose: int = 0) -> str:
        if verbose == 0:
            return (
                f"{self.name} ({self.first_layer.__str__()} -> "
                f"{self.second_layer.__str__()})"
            )
        elif verbose == 1:
            return (
                f"{self.name}:\n"
                f"{self.first_layer.__str__(verbose=1)}"
                f"\n->\n"
                f"{self.second_layer.__str__(verbose=1)}"
            )
        elif verbose >= 2:
            return (
                f"{self.name}:\n"
                f"Pre-activation: {self.pre_activation}\n"
                f"Downsample: {self.downsample}\n"
                f"{self.first_layer.__str__(verbose=2)}"
                f"\n->\n"
                f"{self.second_layer.__str__(verbose=2)}"
            )
        else:
            raise ValueError("verbose must be a non-negative integer.")

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "optimal_delta_layer":
            # We can't use directly @optimal_delta_layer.setter because of
            # inheritance issues. But we want to be able to set this attribute
            # so we use a @.setter to indicate it to the linter and redirect here.
            GrowingBlock.optimal_delta_layer.fset(self, value)  # type: ignore
        else:
            return super().__setattr__(name, value)

    @property
    def optimal_delta_layer(self) -> torch.nn.Module | None:
        """
        Get the optimal delta layer of the block.
        """
        return self.second_layer.optimal_delta_layer

    @optimal_delta_layer.setter
    def optimal_delta_layer(self, value: torch.nn.Module | None):
        """
        Set the optimal delta layer of the block.
        """
        self.second_layer.optimal_delta_layer = value

    @property
    def hidden_features(self) -> int:
        """Fan-in size of the second layer

        Returns
        -------
        int
            fan-in size
        """
        warn(
            "hidden_features is deprecated, use hidden_neurons instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.second_layer.in_neurons

    @property
    def hidden_neurons(self) -> int:
        """Number of hidden neurons.

        Returns
        -------
        int
            fan-in size
        """
        return self.second_layer.in_neurons

    @property
    def eigenvalues_extension(self) -> torch.Tensor | None:
        """Get the eigenvalues extension of block

        Returns
        -------
        torch.Tensor | None
            eigenvalues extension
        """
        return self.second_layer.eigenvalues_extension

    @property
    def growth_spectra(self) -> dict[str, Any] | None:
        """Get the growth spectra recorded by the second layer.

        Returns
        -------
        dict[str, Any] | None
            growth spectra of the second layer
        """
        return self.second_layer.growth_spectra

    @property
    def parameter_update_decrease(self) -> torch.Tensor | None:
        """Get the parameter update decrease of the block

        Returns
        -------
        torch.Tensor | None
            parameter update decrease
        """
        return self.second_layer.parameter_update_decrease

    @parameter_update_decrease.setter
    def parameter_update_decrease(self, value: torch.Tensor | float):
        """
        Set the parameter update decrease for the block.
        """
        if isinstance(value, float):
            value = torch.tensor(value, device=self.device)
        elif not isinstance(value, torch.Tensor):
            raise TypeError(
                "parameter_update_decrease must be a float or a torch.Tensor."
            )

        self.second_layer.parameter_update_decrease = value

    @property
    def scaling_factor(self) -> torch.Tensor:
        """Get the scaling factor of the block

        Returns
        -------
        torch.Tensor
            scaling factor
        """
        return self.second_layer.scaling_factor

    @scaling_factor.setter
    def scaling_factor(self, value: float):
        """
        Set the scaling factor for the second layer.
        """
        self.second_layer.scaling_factor = value  # type: ignore

    @staticmethod
    def set_default_values(
        activation: torch.nn.Module | None = None,
        pre_activation: torch.nn.Module | None = None,
        mid_activation: torch.nn.Module | None = None,
        kwargs_layer: dict | None = None,
        kwargs_first_layer: dict | None = None,
        kwargs_second_layer: dict | None = None,
    ) -> tuple[torch.nn.Module, torch.nn.Module, dict, dict]:
        """
        Set default values for the block.
        """
        if activation is None:
            activation = torch.nn.Identity()
        if pre_activation is None:
            pre_activation = activation
        if mid_activation is None:
            mid_activation = activation
        if kwargs_layer is None:
            kwargs_layer = dict()
        if kwargs_first_layer is None:
            kwargs_first_layer = kwargs_layer.copy()
        if kwargs_second_layer is None:
            kwargs_second_layer = kwargs_layer.copy()
        return pre_activation, mid_activation, kwargs_first_layer, kwargs_second_layer

    def extended_forward(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        x: torch.Tensor,
        mask: dict | None = None,  # noqa: ARG002
    ) -> torch.Tensor:
        """
        Forward pass of the block with the current modifications.

        Parameters
        ----------
        x: torch.Tensor
            input tensor
        mask: dict | None
            mask tensor (not used), by default None

        Returns
        -------
        torch.Tensor
            output tensor
        """
        identity: torch.Tensor = self.downsample(x)
        x = self.pre_activation(x)
        if self.hidden_neurons > 0:
            x, x_ext = self.first_layer.extended_forward(x)
            x, _ = self.second_layer.extended_forward(x, x_ext)
            assert _ is None, (
                f"The output of layer 2 {self.second_layer.name} should not be extended."
            )

            return x + identity
        elif self.first_layer.extended_output_layer is not None:
            suppl_pre_activity_first_layer = (
                self.scaling_factor * self.first_layer.extended_output_layer(x)
            )
            _, ext_first_layer = self.first_layer._apply_extended_post_layer_function(
                None, suppl_pre_activity_first_layer
            )
            assert (
                ext_first_layer is not None
            )  # suppl_pre_activity_first_layer is always a Tensor
            assert self.second_layer.extended_input_layer is not None, (
                f"Second layer {self.second_layer.name} should have an "
                f"extended input layer."
            )
            suppl_pre_activity_second_layer = (
                self.scaling_factor
                * self.second_layer.extended_input_layer(ext_first_layer)
            )
            _, ext_second_layer = self.second_layer._apply_extended_post_layer_function(
                None, suppl_pre_activity_second_layer
            )
            assert (
                ext_second_layer is not None
            )  # suppl_pre_activity_second_layer is always a Tensor
            return ext_second_layer + identity
        else:
            return identity

    def _pre_activation_updates_running_stats(self) -> bool:
        """
        Tell whether running ``pre_activation`` would update running statistics.

        Returns
        -------
        bool
            True if a module of ``pre_activation`` tracks running statistics
            (e.g. BatchNorm) and is in training mode.
        """
        return any(
            module.training and getattr(module, "track_running_stats", False)
            for module in self.pre_activation.modules()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the block.

        Parameters
        ----------
        x: torch.Tensor
            input tensor

        Returns
        -------
        torch.Tensor
            output tensor
        """
        identity: torch.Tensor = self.downsample(x)
        if self.hidden_neurons == 0:
            # The residual branch is zero, so pre_activation is only needed to
            # store the input for the growth statistics. It also runs when it
            # would update running statistics (e.g. a BatchNorm in training
            # mode), as in a block with hidden neurons. Otherwise they would keep
            # their initial values until the first growth, and a growth computed
            # in eval mode would see unnormalized inputs.
            if (
                self.first_layer.store_input
                or self._pre_activation_updates_running_stats()
            ):
                pre_activated_input = self.pre_activation(x).detach()
                if self.first_layer.store_input:
                    self.first_layer._input = pre_activated_input

            out = torch.zeros_like(identity)
            if self.second_layer.store_pre_activity:
                self.second_layer._pre_activity = out
                self.second_layer._pre_activity.requires_grad_(True)
                self.second_layer._pre_activity.retain_grad()
            self.second_layer.tensor_s_growth.updated = False
            self.second_layer.tensor_m_prev.updated = False
            self.second_layer.cross_covariance.updated = False
            self.second_layer.covariance_loss_gradient.updated = False
        else:
            out = self.pre_activation(x)
            out = self.first_layer(out)
            out = self.second_layer(out)
        return out + identity

    def init_computation(self, accumulation_dtype: torch.dtype | None = None) -> None:
        """
        Initialise the computation of the block.

        Parameters
        ----------
        accumulation_dtype : torch.dtype | None
            dtype of the running sums of the statistics (see `TensorStatistic.init`);
            None sums in the dtype of the updates
        """
        # growth part
        self.first_layer.store_input = True
        self.second_layer.store_pre_activity = True
        self.second_layer.tensor_m_prev.init(accumulation_dtype)
        self.second_layer.tensor_s_growth.init(accumulation_dtype)
        self.second_layer.covariance_loss_gradient.init(accumulation_dtype)

        if self.hidden_neurons > 0:
            self.second_layer.cross_covariance.init(accumulation_dtype)

            # natural gradient part
            self.second_layer.store_input = True
            self.second_layer.tensor_s.init(accumulation_dtype)
            self.second_layer.tensor_m.init(accumulation_dtype)

    def update_computation(
        self,
        update_covariance_loss_gradient: bool = True,
        position_mask: torch.Tensor | None = None,
    ):
        """
        Update the computation of the block.

        Parameters
        ----------
        update_covariance_loss_gradient: bool
            if False, skip the gradient-covariance statistic (see
            GrowingModule.update_computation).
        position_mask : torch.Tensor | None
            mask of the valid positions, of shape ``input.shape[:-1]`` of each layer,
            e.g. (N, R) for inputs of shape (N, R, d); a non-zero entry marks a valid
            position. The statistics sum over the valid positions only, but the
            sample count stays the number of sequences N. Ignored by layers with 2-D
            inputs. None, by default, uses every position.
        """
        # growth part
        self.second_layer.tensor_m_prev.update(position_mask=position_mask)
        self.second_layer.tensor_s_growth.update(position_mask=position_mask)
        if update_covariance_loss_gradient:
            self.second_layer.covariance_loss_gradient.update(position_mask=position_mask)

        if self.hidden_neurons > 0:
            self.second_layer.cross_covariance.update(position_mask=position_mask)

            # natural gradient part
            self.second_layer.tensor_m.update(position_mask=position_mask)
            self.second_layer.tensor_s.update(position_mask=position_mask)

    def update_covariance_loss_gradient(
        self,
        count_samples: bool = True,
        position_mask: torch.Tensor | None = None,
    ) -> None:
        """Update only the gradient-covariance statistic of the second layer.

        Parameters
        ----------
        count_samples : bool
            count the batch into the sample counter of the statistic (see
            GrowingModule.update_covariance_loss_gradient).
        position_mask : torch.Tensor | None
            mask of the valid positions, of shape ``input.shape[:-1]`` of each layer,
            e.g. (N, R) for inputs of shape (N, R, d); a non-zero entry marks a valid
            position. The statistics sum over the valid positions only, but the
            sample count stays the number of sequences N. Ignored by layers with 2-D
            inputs. None, by default, uses every position.
        """
        self.second_layer.update_covariance_loss_gradient(
            count_samples=count_samples, position_mask=position_mask
        )

    def clear_pre_activity_grad(self) -> None:
        """Clear retained pre-activity gradients of the block's layers."""
        self.first_layer.clear_pre_activity_grad()
        self.second_layer.clear_pre_activity_grad()

    def reset_computation(self):
        """
        Reset the computation of the block.
        """
        self.first_layer.store_input = False
        self.second_layer.store_input = False
        self.second_layer.store_pre_activity = False
        self.second_layer.tensor_s.reset()
        self.second_layer.tensor_m.reset()
        self.second_layer.tensor_m_prev.reset()
        self.second_layer.cross_covariance.reset()
        self.second_layer.tensor_s_growth.reset()
        self.second_layer.covariance_loss_gradient.reset()

    def delete_update(self, **kwargs: Any):
        """
        Delete the update of the block.
        """
        self.second_layer.delete_update(**kwargs)

    def set_scaling_factor(self, factor: float) -> None:
        """Assign scaling factor to all growing layers

        Parameters
        ----------
        factor: float
            scaling factor
        """
        self.second_layer.set_scaling_factor(factor)

    def compute_optimal_updates(
        self,
        numerical_threshold: float | KnownThresholdRuleName | ThresholdRule | None = None,
        statistical_threshold: float | KnownThresholdRuleName | ThresholdRule = 1e-3,
        maximum_added_neurons: int | None = None,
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
    ) -> None:
        """
        Compute the optimal update for second layer and additional neurons.

        This method delegates to the second layer's compute_optimal_updates method,
        using the specified primitive options.

        Parameters
        ----------
        numerical_threshold: float | KnownThresholdRuleName | ThresholdRule | None
            threshold to consider an eigenvalue as zero in the square root
            of the inverse of S.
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
            dtype for the computation of the optimal delta and added parameters
        compute_delta: bool
            If True, compute and store parameter_update_decrease (delta).
            Default is True.
        use_covariance: bool
            If True, use covariance-based computation for added parameters.
            Default is True.
        alpha_zero: bool
            If True, initialize alpha (added neuron weights) to zero.
            Default is False.
        omega_zero: bool
            If True, initialize omega (outgoing weights) to zero.
            Default is False.
        use_projection: bool
            If True, use projection-based gradient for added parameters.
            Default is True.
        ignore_singular_values: bool
            If True, ignore singular values and treat them as 1, only using singular
            vectors for the update direction. Default is False.
        use_fisher: bool
            If True, use the empirical Fisher / gradient covariance as
            preconditioner on the output side. Default is False.
        fisher_shrinkage: ShrinkageOption
            Shrinkage of the gradient covariance E, towards the multiple of the
            identity of same trace: 0.0 for none (the default); an intensity alpha
            in (0, 1] for (1 - alpha) * E + alpha * tr(E)/d * I; ``"ledoit_wolf"``
            for the Ledoit-Wolf estimate of the intensity, which needs a K-FAC
            variant (see `GrowingModule.compute_optimal_updates`).
        collect_spectra: bool
            If True, record the growth spectra in the second layer's
            ``growth_spectra``. Default is False.
        collect_delta_spectrum: bool
            If True, also record the singular values of the optimal delta.
            Requires an additional decomposition. Default is False.
        worst_case_numerical_floor: bool
            Whether the numerical floor includes its worst-case term, the default
            tolerance of `torch.linalg.pinv` (see `numerical_floor_terms`).
            Default is True.
        covariance_shrinkage: ShrinkageOption
            Shrinkage of the input covariance S, with the same values as
            ``fisher_shrinkage``. Default is 0.0 (no shrinkage).

        Note
        ----
        When ``hidden_neurons == 0``, tensor statistics are not initialized,
        so ``compute_optimal_delta()`` cannot be called. This means that
        ``tensor_n`` (required for projection) cannot be computed. In this case,
        ``use_projection`` is automatically set to ``False`` regardless of the
        parameter value, and the raw gradient (``-tensor_m_prev()``) is used
        instead of the projected gradient.

        """
        # When hidden_neurons == 0, tensor statistics aren't initialized, so we need
        # special handling: set parameter_update_decrease and call
        # _compute_optimal_added_parameters directly to avoid compute_optimal_delta()
        # call in compute_optimal_updates()
        # Note: use_projection must be False when hidden_neurons == 0 because tensor_n
        # requires delta_raw which is only set by compute_optimal_delta()
        if self.hidden_neurons == 0:
            # In the empty-block path there is no natural-gradient update term.
            # We explicitly set side-effect attributes so first_order_improvement
            # remains available for all configurations.
            self.second_layer.optimal_delta_layer = None
            self.second_layer.delta_raw = None
            self.second_layer.growth_spectra = (
                dict.fromkeys(("delta", "matrix_s", "matrix_e", "extension", "shrinkage"))
                if collect_spectra
                else None
            )
            self.second_layer.parameter_update_decrease = torch.tensor(
                0.0,
                device=self.device,
                dtype=self.second_layer.weight.dtype,
            )

            # Call private method directly to avoid compute_optimal_delta() call
            # With hidden_neurons == 0 we cannot compute tensor_n (delta_raw from
            # compute_optimal_delta() is unavailable). We force use_projection=False
            # here; the gradient is the correct direction in this case (null-space manifold).
            self.second_layer._compute_optimal_added_parameters(
                numerical_threshold=numerical_threshold,
                statistical_threshold=statistical_threshold,
                maximum_added_neurons=maximum_added_neurons,
                update_previous=True,
                dtype=dtype,
                use_covariance=use_covariance,
                alpha_zero=alpha_zero,
                omega_zero=omega_zero,
                use_projection=False,  # Must be False when hidden_neurons == 0
                ignore_singular_values=ignore_singular_values,
                use_fisher=use_fisher,
                fisher_shrinkage=fisher_shrinkage,
                collect_spectra=collect_spectra,
                worst_case_numerical_floor=worst_case_numerical_floor,
                covariance_shrinkage=covariance_shrinkage,
            )
        else:
            # When hidden_neurons > 0, delegate to second layer's
            # compute_optimal_updates method. This will handle compute_optimal_delta()
            # internally if needed
            self.second_layer.compute_optimal_updates(
                numerical_threshold=numerical_threshold,
                statistical_threshold=statistical_threshold,
                maximum_added_neurons=maximum_added_neurons,
                update_previous=True,
                dtype=dtype,
                compute_delta=compute_delta,
                use_covariance=use_covariance,
                alpha_zero=alpha_zero,
                omega_zero=omega_zero,
                use_projection=use_projection,
                ignore_singular_values=ignore_singular_values,
                use_fisher=use_fisher,
                fisher_shrinkage=fisher_shrinkage,
                collect_spectra=collect_spectra,
                collect_delta_spectrum=collect_delta_spectrum,
                worst_case_numerical_floor=worst_case_numerical_floor,
                covariance_shrinkage=covariance_shrinkage,
            )

    def apply_change(
        self,
        extension_size: int | None = None,
        scaling_factor: float | torch.Tensor | None = None,
        apply_delta: bool = True,
        apply_extension: bool = True,
    ) -> None:
        """
        Apply the optimal delta and extend the layer with current
        optimal delta and layer extension with the current scaling factor.
        """
        self.second_layer.apply_change(
            scaling_factor=scaling_factor,
            extension_size=extension_size,
            apply_delta=apply_delta,
            apply_extension=apply_extension,
        )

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
            if True, will keep the all neurons and set the non selected ones to zero
            (either first or last depending on zeros_fan_in and zeros_fan_out)
        zeros_fan_in: bool
            if True and zeros_if_not_enough is True, will set the non selected
            fan-in parameters to zero
        zeros_fan_out: bool
            if True and zeros_if_not_enough is True, will set the non selected
            fan-out parameters to zero
        """
        assert self.eigenvalues_extension is not None, (
            "No optimal added parameters computed."
        )
        self.second_layer.sub_select_optimal_added_parameters(
            keep_neurons=keep_neurons,
            threshold=threshold,
            sub_select_previous=sub_select_previous,
            zeros_if_not_enough=zeros_if_not_enough,
            zeros_fan_in=zeros_fan_in,
            zeros_fan_out=zeros_fan_out,
        )

    @property
    def first_order_improvement(self) -> torch.Tensor:
        """
        Get the first order improvement of the block.

        Returns
        -------
        torch.Tensor
            first order improvement
        """
        return self.second_layer.first_order_improvement

    def create_layer_extensions(
        self,
        extension_size: int,
        output_extension_size: int | None = None,
        input_extension_size: int | None = None,
        output_extension_init: GrowingModule._KNOWN_EXTENSION_INITS_TYPE
        | ExtensionInit = "copy_uniform",
        input_extension_init: GrowingModule._KNOWN_EXTENSION_INITS_TYPE
        | ExtensionInit = "copy_uniform",
        neuron_pairing: GrowingModule._KNOWN_NEURON_PAIRINGS_TYPE | None = None,
        rescaling: GrowingModule._KNOWN_RESCALING_STRATEGIES_TYPE | None = None,
        noise_ratio: float = 0.001,
    ) -> None:
        """
        Create the layer input and output extensions of given sizes.

        Allow to have different sizes for input and output extensions,
        this is useful for example if you connect a convolutional layer
        to a linear layer.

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
        output_extension_init: GrowingModule._KNOWN_EXTENSION_INITS_TYPE | ExtensionInit
            Initialisation for the output extension.  Either a key of
            ``GrowingModule.KNOWN_EXTENSION_INITS`` (``"copy_uniform"``,
            ``"copy_normal"``, ``"kaiming"``, ``"kaiming_normal"``, ``"zeros"``)
            or a callable following the ``ExtensionInit`` signature.
        input_extension_init: GrowingModule._KNOWN_EXTENSION_INITS_TYPE | ExtensionInit
            Initialisation for the input extension, same values as
            *output_extension_init*.
        neuron_pairing: GrowingModule._KNOWN_NEURON_PAIRINGS_TYPE | None
            Neuron-pairing strategy.  ``None`` (default) or
            ``"vv_z_negz"``.
        rescaling: GrowingModule._KNOWN_RESCALING_STRATEGIES_TYPE | None
            Variance-transfer rescaling strategy.  ``None`` (default),
            ``"default_vt"``, ``"vt_constraint_old_shape"``, or
            ``"vt_constraint_new_shape"``.
        noise_ratio: float
            Fraction of the standard deviation of the input extension weights
            used as noise for symmetry breaking after neuron pairing.
            Default ``0.001``.
        """
        self.second_layer.create_layer_extensions(
            extension_size=extension_size,
            output_extension_size=output_extension_size,
            input_extension_size=input_extension_size,
            output_extension_init=output_extension_init,
            input_extension_init=input_extension_init,
            neuron_pairing=neuron_pairing,
            rescaling=rescaling,
            noise_ratio=noise_ratio,
        )

    def allocate_layer_extensions(
        self,
        extension_size: int,
        output_extension_size: int | None = None,
        input_extension_size: int | None = None,
    ) -> None:
        """Create the extension layers, without initializing them.

        Delegates to ``self.second_layer.allocate_layer_extensions``.
        Intended for the FOGRO path, where allocation is called separately
        from initialization.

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
        self.second_layer.allocate_layer_extensions(
            extension_size=extension_size,
            output_extension_size=output_extension_size,
            input_extension_size=input_extension_size,
        )

    def initialize_extensions(
        self,
        output_extension_init: GrowingModule._KNOWN_EXTENSION_INITS_TYPE
        | ExtensionInit = "copy_uniform",
        input_extension_init: GrowingModule._KNOWN_EXTENSION_INITS_TYPE
        | ExtensionInit = "copy_uniform",
        neuron_pairing: GrowingModule._KNOWN_NEURON_PAIRINGS_TYPE | None = None,
        noise_ratio: float = 0.001,
    ) -> None:
        """Initialize already created extensions via the second layer.

        Delegates to ``self.second_layer.initialize_extensions``.  Intended
        for the FOGRO path, where initialization is called separately from
        extension creation, or to re-initialize existing extensions.

        Parameters
        ----------
        output_extension_init: GrowingModule._KNOWN_EXTENSION_INITS_TYPE | ExtensionInit
            Initialisation for the output extension.  Either a key of
            ``GrowingModule.KNOWN_EXTENSION_INITS`` (``"copy_uniform"``,
            ``"copy_normal"``, ``"kaiming"``, ``"kaiming_normal"``, ``"zeros"``)
            or a callable following the ``ExtensionInit`` signature.
        input_extension_init: GrowingModule._KNOWN_EXTENSION_INITS_TYPE | ExtensionInit
            Initialisation for the input extension, same values as
            *output_extension_init*.
        neuron_pairing: GrowingModule._KNOWN_NEURON_PAIRINGS_TYPE | None
            Neuron-pairing strategy applied after initialization.
        noise_ratio: float
            Fraction of the standard deviation of the input extension weights
            used as the noise level for symmetry breaking.  Default ``0.001``.
        """
        self.second_layer.initialize_extensions(
            output_extension_init=output_extension_init,
            input_extension_init=input_extension_init,
            neuron_pairing=neuron_pairing,
            noise_ratio=noise_ratio,
        )

    def apply_rescaling(
        self,
        rescaling: GrowingModule._KNOWN_RESCALING_STRATEGIES_TYPE | None = None,
        neuron_pairing: GrowingModule._KNOWN_NEURON_PAIRINGS_TYPE | None = None,
        extension_size: int | None = None,
    ) -> None:
        """Rescale existing weights via the second layer.

        Delegates to ``self.second_layer.apply_rescaling``.  Intended for
        the FOGRO path, where rescaling is called separately from extension
        creation.

        Parameters
        ----------
        rescaling: GrowingModule._KNOWN_RESCALING_STRATEGIES_TYPE | None
            Rescaling strategy.
        neuron_pairing: GrowingModule._KNOWN_NEURON_PAIRINGS_TYPE | None
            Neuron-pairing strategy (needed to compute effective extension
            size).
        extension_size: int | None
            Extension size override.
        """
        self.second_layer.apply_rescaling(
            rescaling=rescaling,
            neuron_pairing=neuron_pairing,
            extension_size=extension_size,
        )

    def apply_neuron_pairing(
        self,
        neuron_pairing: GrowingModule._KNOWN_NEURON_PAIRINGS_TYPE | None = None,
        noise_ratio: float = 0.001,
    ) -> None:
        """Apply neuron pairing via the second layer.

        Delegates to ``self.second_layer.apply_neuron_pairing``.  Intended
        for the FOGRO path, where pairing is called separately from
        extension creation.

        Parameters
        ----------
        neuron_pairing: GrowingModule._KNOWN_NEURON_PAIRINGS_TYPE | None
            Pairing strategy.
        noise_ratio: float
            Fraction of the standard deviation of the input extension weights
            used as the noise level for symmetry breaking.  Default ``0.001``.
        """
        self.second_layer.apply_neuron_pairing(
            neuron_pairing=neuron_pairing,
            noise_ratio=noise_ratio,
        )

    def normalize_optimal_updates(self, **kwargs: Any) -> None:
        """
        Normalize the optimal updates.
        """
        self.second_layer.normalize_optimal_updates(**kwargs)

    def missing_neurons(self) -> int:
        """
        Get the number of missing neurons to reach the target hidden features.

        Returns
        -------
        int
            number of missing neurons
        """
        return self.second_layer.missing_neurons()

    def number_of_neurons_to_add(
        self,
        **kwargs: Any,
    ) -> int:
        """Get the number of neurons to add in the next growth step.

        Parameters
        ----------
        **kwargs: Any
            method: str
                Method to use for determining the number of neurons to add.
                Options are "fixed_proportional".
            number_of_growth_steps: int
                Number of growth steps planned, used only if method is "proportional".

        Returns
        -------
        int
            Number of neurons to add.
        """
        return self.second_layer.number_of_neurons_to_add(**kwargs)

    def complete_growth(self, **extension_kwargs: Any) -> None:
        """Complete the growth procedure for the block.

        Parameters
        ----------
        **extension_kwargs: Any
            Keyword arguments for the extension procedure.
        """
        self.second_layer.complete_growth(**extension_kwargs)


class LinearGrowingBlock(GrowingBlock):
    """
    Represent a linear growing block.

    Parameters
    ----------
    in_features: int
        number of input channels
    out_features: int
        number of output channels
    hidden_features: int
        number of hidden features, if zero the block is the zero function
    target_hidden_features: int | None
        target hidden features, by default None
    activation: torch.nn.Module | None
        activation function to use, if None use the identity function
    pre_activation: torch.nn.Module | None
        activation function to use before the first layer,
        if None use the activation function
    mid_activation: torch.nn.Module | None
        activation function to use between the two layers,
        if None use the activation function
    pre_addition_function: torch.nn.Module
        activation function to use before the addition with the identity,
        if None use the identity function
    name: str
        name of the block
    kwargs_layer: dict | None
        dictionary of arguments for the layers (e.g. bias, ...)
    kwargs_first_layer: dict | None
        dictionary of arguments for the first layer, if None use kwargs_layer
    kwargs_second_layer: dict | None
        dictionary of arguments for the second layer, if None use kwargs_layer
    downsample: torch.nn.Module
        operation to apply on the residual stream
    device: torch.device | None
        device to use for the block
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        hidden_features: int = 0,
        target_hidden_features: int | None = None,
        activation: torch.nn.Module | None = torch.nn.Identity(),
        pre_activation: torch.nn.Module | None = None,
        mid_activation: torch.nn.Module | None = None,
        pre_addition_function: torch.nn.Module = torch.nn.Identity(),
        name: str = "block",
        kwargs_layer: dict | None = None,
        kwargs_first_layer: dict | None = None,
        kwargs_second_layer: dict | None = None,
        downsample: torch.nn.Module = torch.nn.Identity(),
        device: torch.device | None = None,
    ) -> None:
        pre_activation, mid_activation, kwargs_first_layer, kwargs_second_layer = (
            self.set_default_values(
                activation=activation,
                pre_activation=pre_activation,
                mid_activation=mid_activation,
                kwargs_layer=kwargs_layer,
                kwargs_first_layer=kwargs_first_layer,
                kwargs_second_layer=kwargs_second_layer,
            )
        )
        with catch_warnings():  # category=UserWarning requires python 3.11
            # Ignore warnings about the initialization of zero neurons:
            # UserWarning: Initializing zero-element tensors is a no-op
            filterwarnings(
                "ignore",
                message="Initializing zero-element tensors is a no-op",
                category=UserWarning,
            )
            first_layer = LinearGrowingModule(
                in_features=in_features,
                out_features=hidden_features,
                name=f"{name}(first_layer)",
                post_layer_function=mid_activation,
                device=device,
                **kwargs_first_layer,
            )
            second_layer = LinearGrowingModule(
                in_features=hidden_features,
                out_features=out_features,
                name=f"{name}(second_layer)",
                post_layer_function=pre_addition_function,
                target_in_features=target_hidden_features,
                previous_module=first_layer,
                device=device,
                **kwargs_second_layer,
            )
        super(LinearGrowingBlock, self).__init__(
            in_features=in_features,
            out_features=out_features,
            pre_activation=pre_activation,
            name=name,
            first_layer=first_layer,
            second_layer=second_layer,
            downsample=downsample,
            device=device,
        )


class Conv2dGrowingBlock(GrowingBlock):
    """
    Conv2dGrowingBlock is a GrowingBlock for
    Conv2dGrowingModule layers.

    This creates a two-layer block similar to LinearGrowingBlock but using
    RestrictedConv2dGrowingModule layers instead of LinearGrowingModule layers.

    Parameters
    ----------
    in_channels: int
        number of input channels
    out_channels: int
        number of output channels
    kernel_size: int | tuple[int, int] | None
        size of the convolutional kernel
    hidden_channels: int
        number of hidden channels, if zero the block is the zero function
    target_hidden_channels: int | None
        target hidden channels, by default None
    activation: torch.nn.Module | None
        activation function to use, if None use the identity function
    pre_activation: torch.nn.Module | None
        activation function to use before the first layer,
        if None use the activation function
    mid_activation: torch.nn.Module | None
        activation function to use between the two layers,
        if None use the activation function
    pre_addition_function: torch.nn.Module
        activation function to use before the addition with the identity,
        if None use the identity function
    name: str
        name of the block
    kwargs_layer: dict | None
        dictionary of arguments for the layers (e.g. use_bias, ...)
    kwargs_first_layer: dict | None
        dictionary of arguments for the first layer, if None use kwargs_layer
    kwargs_second_layer: dict | None
        dictionary of arguments for the second layer, if None use kwargs_layer
    downsample: torch.nn.Module
        operation to apply on the residual stream
    growing_conv_type: type[Conv2dGrowingModule]
        type of convolutional growing module to use, default is RestrictedConv2dGrowingModule
    device: torch.device | None
        device to use for the block

    Raises
    ------
    ValueError
        if argument kernel_size is None and also not specified in kwargs_first_layer or kwargs_second_layer
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int] | None = None,
        hidden_channels: int = 0,
        target_hidden_channels: int | None = None,
        activation: torch.nn.Module | None = None,
        pre_activation: torch.nn.Module | None = None,
        mid_activation: torch.nn.Module | None = None,
        pre_addition_function: torch.nn.Module = torch.nn.Identity(),
        name: str = "conv_block",
        kwargs_layer: dict | None = None,
        kwargs_first_layer: dict | None = None,
        kwargs_second_layer: dict | None = None,
        downsample: torch.nn.Module = torch.nn.Identity(),
        growing_conv_type: type[Conv2dGrowingModule] = RestrictedConv2dGrowingModule,
        device: torch.device | None = None,
    ) -> None:
        pre_activation, mid_activation, kwargs_first_layer, kwargs_second_layer = (
            self.set_default_values(
                activation=activation,
                pre_activation=pre_activation,
                mid_activation=mid_activation,
                kwargs_layer=kwargs_layer,
                kwargs_first_layer=kwargs_first_layer,
                kwargs_second_layer=kwargs_second_layer,
            )
        )

        for kwargs in (kwargs_first_layer, kwargs_second_layer):
            if "kernel_size" not in kwargs:
                if kernel_size is None:
                    raise ValueError(f"kernel_size must be specified for {name}.")
                kwargs["kernel_size"] = kernel_size
            elif kernel_size is not None:
                warn(
                    f"kernel_size specified in both arguments and kwargs for {name}, "
                    f"using value from kwargs."
                )
        with catch_warnings():  # category=UserWarning requires python 3.11
            # Ignore warnings about the initialization of zero neurons:
            # UserWarning: Initializing zero-element tensors is a no-op
            filterwarnings(
                "ignore",
                message="Initializing zero-element tensors is a no-op",
                category=UserWarning,
            )
            first_layer = growing_conv_type(
                in_channels=in_channels,
                out_channels=hidden_channels,
                name=f"{name}(first_layer)",
                post_layer_function=mid_activation,
                device=device,
                **kwargs_first_layer,
            )
            second_layer = growing_conv_type(
                in_channels=hidden_channels,
                out_channels=out_channels,
                name=f"{name}(second_layer)",
                post_layer_function=pre_addition_function,
                target_in_channels=target_hidden_channels,
                previous_module=first_layer,
                device=device,
                **kwargs_second_layer,
            )

        super(Conv2dGrowingBlock, self).__init__(
            in_features=in_channels,
            out_features=out_channels,
            pre_activation=pre_activation,
            name=name,
            first_layer=first_layer,
            second_layer=second_layer,
            downsample=downsample,
            device=device,
        )


@deprecated(
    "Use instead Conv2dGrowingBlock with "
    "growing_conv_type=RestrictedConv2dGrowingModule (which is the default)."
)
class RestrictedConv2dGrowingBlock(Conv2dGrowingBlock):
    """
    RestrictedConv2dGrowingBlock is a GrowingBlock for
    RestrictedConv2dGrowingModule layers.

    This creates a two-layer block similar to Conv2dGrowingBlock but using
    RestrictedConv2dGrowingModule layers instead of Conv2dGrowingModule layers.
    """
