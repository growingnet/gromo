import types
from math import prod
from warnings import warn

import numpy as np
import torch

from gromo.modules.growing_module import GrowingModule, MergeGrowingModule
from gromo.modules.linear_growing_module import (
    LinearGrowingModule,
    LinearMergeGrowingModule,
)
from gromo.utils.kfac import KFACVariant
from gromo.utils.shrinkage import ShrinkageOption
from gromo.utils.tensor_statistic import TensorStatistic
from gromo.utils.tools import (
    KnownThresholdRuleName,
    ThresholdRule,
    apply_border_effect_on_unfolded,
    compute_mask_tensor_t,
    compute_output_shape_conv,
    create_bordering_effect_weight,
)


class Conv2dMergeGrowingModule(MergeGrowingModule):
    """
    Module to connect multiple convolutional modules with an merge operation.
    It can also connect to LinearMergeModules.
    This module does not perform the merge operation, it is done by the user.

    Parameters
    ----------
    in_channels : int
        input channels
    input_size : int | tuple[int, int]
        the expected shape of the input excluding batch size and channels
    next_kernel_size : int | tuple[int, int]
        kernel size fo the next modules
    post_merge_function : torch.nn.Module
        activation function after the merge, by default torch.nn.Identity()
    reshape_function : torch.nn.Module
        function that potentially reshapes the output of the module, by default torch.nn.Identity()
    previous_modules : list[GrowingModule  |  MergeGrowingModule] | None
        list of preceding modules, by default None
    next_modules : list[GrowingModule  |  MergeGrowingModule] | None
        list of succeeding modules, by default None
    allow_growing : bool
        allow growth of the module, by default False
    input_volume : int | None
        expected input volume, by default None
    device : torch.device | None
        default device, by default None
    name : str | None
        name of the module, by default None
    """

    def __init__(
        self,
        in_channels: int,
        input_size: int | tuple[int, int],
        next_kernel_size: int | tuple[int, int],
        post_merge_function: torch.nn.Module = torch.nn.Identity(),
        reshape_function: torch.nn.Module = torch.nn.Identity(),
        previous_modules: list[GrowingModule | MergeGrowingModule] | None = None,
        next_modules: list[GrowingModule | MergeGrowingModule] | None = None,
        allow_growing: bool = False,
        input_volume: int | None = None,
        device: torch.device | None = None,
        name: str | None = None,
    ) -> None:
        self.use_bias = True
        self.in_channels: int = in_channels
        self._input_volume = input_volume
        if isinstance(input_size, int):
            input_size = (input_size, input_size)
        self.input_size: tuple[int, int] = input_size
        if isinstance(next_kernel_size, int):
            next_kernel_size = (next_kernel_size, next_kernel_size)
        self.kernel_size: tuple[int, int] = next_kernel_size
        super(Conv2dMergeGrowingModule, self).__init__(
            post_merge_function=post_merge_function,
            previous_modules=previous_modules,
            next_modules=next_modules,
            allow_growing=allow_growing,
            tensor_s_shape=(
                in_channels * next_kernel_size[0] * next_kernel_size[1] + self.use_bias,
                in_channels * next_kernel_size[0] * next_kernel_size[1] + self.use_bias,
            ),
            device=device,
            name=name,
        )
        self.reshape_function = reshape_function

    @property
    def input_volume(self) -> int:
        """Get the expected input volume

        Returns
        -------
        int
            input volume
        """
        if self._input_volume is not None:
            return self._input_volume
        if self.input_size is not None:
            return self.input_size[0] * self.input_size[1] * self.in_channels
        if len(self.previous_modules) <= 0:
            warn(
                "Cannot derive the number of features of Conv2dMergeGrowingModule "
                "without setting at least one previous module"
            )
            return -1
        return self.previous_modules[0].output_volume

    @property
    def output_volume(self) -> int:
        """Get the expected output volume.
        For merge modules it reduces to the input volume

        Returns
        -------
        int
            output volume
        """
        if self.input_size is not None:
            with torch.no_grad():
                x = torch.zeros(1, self.in_channels, *self.input_size, device=self.device)
                x = self.post_merge_function(x)
                x = self.reshape_function(x)
                return prod(x.shape)
        return self.input_volume

    @property
    def out_channels(self) -> int:
        """Get the output channels.
        For merge modules it reduces to the input channels

        Returns
        -------
        int
            output channels
        """
        return self.in_channels

    @property
    def in_features(self) -> int:
        """Get the fan-in size, input channels

        Returns
        -------
        int
            input channels
        """
        return self.in_channels

    @property
    def out_features(self) -> int:
        """Get the fan-out size, output channels

        Returns
        -------
        int
            output channels
        """
        return self.in_channels

    @property
    def output_size(self) -> tuple[int, int]:
        """Get the expected shape of the output excluding batch size and channels.
        For merge modules it reduces to the input size

        Returns
        -------
        tuple[int, int]
            output size
        """
        return self.input_size  # TODO: check for exceptions!

    @property
    def padding(self) -> tuple[int, int]:
        """Get the layer padding

        Returns
        -------
        tuple[int, int]
            padding

        Raises
        ------
        NotImplementedError
            if the next module is not of type Conv2dGrowingModule, Conv2dMergeGrowingModule, LinearGrowingModule or LinearMergeGrowingModule
        """
        if len(self.next_modules) <= 0:
            warn(
                "Cannot derive the padding of Conv2dMergeGrowingModule without setting "
                "at least one next module"
            )
            return (0, 0)
        elif isinstance(self.next_modules[0], Conv2dGrowingModule):
            return self.next_modules[0].layer.padding
        elif isinstance(self.next_modules[0], Conv2dMergeGrowingModule):
            return self.next_modules[0].padding
        elif isinstance(
            self.next_modules[0], (LinearGrowingModule, LinearMergeGrowingModule)
        ):
            return ((self.kernel_size[0] - 1) // 2, (self.kernel_size[1] - 1) // 2)
        else:
            raise NotImplementedError

    @property
    def stride(self) -> tuple[int, int]:
        """Get the layer stride

        Returns
        -------
        tuple[int, int]
            stride

        Raises
        ------
        NotImplementedError
            if the next module is not of type Conv2dGrowingModule, Conv2dMergeGrowingModule, LinearGrowingModule or LinearMergeGrowingModule
        """
        if len(self.next_modules) <= 0:
            warn(
                "Cannot derive the stride of Conv2dMergeGrowingModule without setting "
                "at least one next module"
            )
            return (1, 1)
        elif isinstance(self.next_modules[0], Conv2dGrowingModule):
            return self.next_modules[0].layer.stride
        elif isinstance(self.next_modules[0], Conv2dMergeGrowingModule):
            return self.next_modules[0].stride
        elif isinstance(
            self.next_modules[0], (LinearGrowingModule, LinearMergeGrowingModule)
        ):
            return (1, 1)
        else:
            raise NotImplementedError

    @property
    def dilation(self) -> tuple[int, int]:
        """Get the layer dilation

        Returns
        -------
        tuple[int, int]
            dilation

        Raises
        ------
        NotImplementedError
            if the next module is not of type Conv2dGrowingModule, Conv2dMergeGrowingModule, LinearGrowingModule or LinearMergeGrowingModule
        """
        if len(self.next_modules) <= 0:
            warn(
                "Cannot derive the dilation of Conv2dMergeGrowingModule without setting "
                "at least one next module"
            )
            return (1, 1)
        elif isinstance(self.next_modules[0], Conv2dGrowingModule):
            return self.next_modules[0].layer.dilation
        elif isinstance(self.next_modules[0], Conv2dMergeGrowingModule):
            return self.next_modules[0].dilation
        elif isinstance(
            self.next_modules[0], (LinearGrowingModule, LinearMergeGrowingModule)
        ):
            return (1, 1)
        else:
            raise NotImplementedError

    @property
    def unfolded_extended_activity(self) -> torch.Tensor:
        """
        Return the unfolded activity extended with a channel of ones if the bias is used.
        Shape := (batch_size, D, L) where
        D = in_channels * kernel_size[0] * kernel_size[1] [+1 if bias]
        L = number of output spatial locations (e.g., H x W)

        Returns
        -------
        torch.Tensor
            unfolded activity extended
        """
        unfolded_activity = torch.nn.functional.unfold(
            self.activity,
            self.kernel_size,
            padding=self.padding,
            stride=self.stride,
            dilation=self.dilation,
        )
        if self.use_bias:
            return torch.cat(
                (
                    unfolded_activity,
                    torch.ones(
                        unfolded_activity.shape[0],
                        1,
                        unfolded_activity.shape[2],
                        device=self.device,
                    ),
                ),
                dim=1,
            )
        else:
            return unfolded_activity

    def set_next_modules(
        self, next_modules: list[GrowingModule | MergeGrowingModule]
    ) -> None:
        """Set the next modules of the current module

        Parameters
        ----------
        next_modules : list[GrowingModule  |  MergeGrowingModule]
            list of next modules

        Raises
        ------
        NotImplementedError
            if the next modules are not of type Conv2dGrowingModule, Conv2dMergeGrowingModule, LinearGrowingModule or LinearMergeGrowingModule
        """
        if self.tensor_s is not None and self.tensor_s.samples > 0:
            warn(
                f"You are setting the next modules of {self.name} with a "
                f"non-empty tensor S."
            )

        self.next_modules = next_modules if next_modules else []

        # For Conv2d modules, check kernel size compatibility
        for module in self.next_modules:
            if isinstance(module, Conv2dGrowingModule):
                assert tuple(module.kernel_size) == tuple(self.kernel_size), (
                    f"Kernel size of next Conv2d modules {module.kernel_size} must match "
                    f"this module's kernel_size {self.kernel_size} (error in {self.name})"
                )

            if isinstance(module, (Conv2dGrowingModule, Conv2dMergeGrowingModule)):
                assert module.in_channels == self.out_channels, (
                    f"Next module input channels {module.in_channels} should match "
                    f"{self.out_channels=}"
                )
                # assert module.input_volume == self.output_volume, f"Next module input
                # volume {module.input_volume} should match {self.output_volume=}"
            elif isinstance(module, (LinearGrowingModule, LinearMergeGrowingModule)):
                assert module.in_features == self.output_volume, (
                    f"Next module input features {module.in_features} should match "
                    f"{self.output_volume=}"
                )
            else:
                raise NotImplementedError(
                    f"All next modules must be instances of Conv2dGrowingModule, "
                    f"Conv2dMergeGrowingModule, LinearGrowingModule or "
                    f"LinearMergeGrowingModule (error in {self.name})."
                )

    def set_previous_modules(
        self, previous_modules: list[MergeGrowingModule | GrowingModule]
    ) -> None:
        """Set the previous modules of the current module

        Parameters
        ----------
        previous_modules : list[MergeGrowingModule  |  GrowingModule]
            list of previous modules

        Raises
        ------
        TypeError
            if the previous modules are not of type Conv2dGrowingModule or Conv2dMergeGrowingModule
        ValueError
            if the input channels do not match the output channels of the previous modules
            or the input volume does not match the output volume of the previous modules
        """
        if self.previous_tensor_s is not None and self.previous_tensor_s.samples > 0:
            warn(
                f"You are setting the previous modules of {self.name} with a "
                f"non-empty previous tensor S."
            )
        if self.previous_tensor_m is not None and self.previous_tensor_m.samples > 0:
            warn(
                f"You are setting the previous modules of {self.name} with a "
                f"non-empty previous tensor M."
            )

        self.previous_modules = previous_modules if previous_modules else []

        # Then check kernel size constraints for all Conv2d modules
        # if len(prev_list) > 0:
        # first_ks = tuple(prev_list[0].kernel_size)
        # assert all(
        #     tuple(m.kernel_size) == first_ks for m in prev_list
        # ), (
        #     f"All previous modules must have the same kernel_size "
        #     f"(error in {self.name}). Got {[m.kernel_size for m in prev_list]}"
        # )
        # assert (
        #     tuple(self.kernel_size) == first_ks
        # ), (
        #     f"Kernel size of previous modules {first_ks} must match "
        #     f"this module's kernel_size {self.kernel_size} (error in {self.name})."
        # )

        self.total_in_features = 0
        for module in self.previous_modules:
            if not isinstance(module, (Conv2dGrowingModule, Conv2dMergeGrowingModule)):
                raise TypeError(
                    "The previous modules must be Conv2dGrowingModule or "
                    "Conv2dMergeGrowingModule."
                )

            if module.out_channels != self.in_channels:
                raise ValueError(
                    "The input channels must match the output channels of "
                    "the previous modules."
                )
            if isinstance(module, Conv2dGrowingModule):
                if module.output_volume != self.input_volume:
                    raise ValueError(
                        f"The output volume of the previous modules "
                        f"{module.output_volume} should match the "
                        f"input volume {self.input_volume=}."
                    )
                self.total_in_features += module.in_features + module.use_bias

        if self.total_in_features > 0:
            if self.input_size is None:
                self.input_size = (
                    self.previous_modules[0].out_width,
                    self.previous_modules[0].out_height,
                )
            self.previous_tensor_s = TensorStatistic(
                (
                    self.total_in_features,
                    self.total_in_features,
                ),
                device=self.device,
                name=f"S[-1]({self.name})",
                update_function=self.compute_previous_s_update,
            )
            self.previous_tensor_m = TensorStatistic(
                (self.total_in_features, self.in_channels),
                device=self.device,
                name=f"M[-1]({self.name})",
                update_function=self.compute_previous_m_update,
            )
        else:
            self.previous_tensor_s = None
            self.previous_tensor_m = None

    def construct_full_activity(self) -> torch.Tensor:
        """Construct the full activity tensor B from the unfolded inputs of all previous modules.
        B = (B_1, B_2, ..., B_k) concatenated along the per-patch feature dimension (dim 1),
        where each B_i has shape (n, in_channels_i * kH * kW [+1 if bias], nb_patch).
        The result has shape (n, total_in_features, nb_patch).

        Returns
        -------
        torch.Tensor
            full activity tensor B concatenated along the per-batch feature dimension

        Raises
        ------
        AssertionError
            if the module has no previous modules (previous_modules is empty or falsy)
        """
        if not self.previous_modules:
            raise AssertionError(f"No previous modules for {self.name}.")
        n = self.previous_modules[0].input.shape[0]
        nb_patch = int(self.previous_modules[0].output_volume / self.in_channels)
        full_activity = torch.ones(
            (
                n,
                self.total_in_features,
                nb_patch,
            ),
            device=self.device,
        )
        current_index = 0
        for module in self.previous_modules:
            full_activity[
                :, current_index : current_index + module.in_features + module.use_bias, :
            ] = module.unfolded_extended_input
            # (n, in_channels*ks0*ks1+bias, w_out*h_out)
            current_index += module.in_features + module.use_bias
        return full_activity

    def compute_previous_s_update(
        self, position_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, int]:
        """Compute the update of the tensor S for the input of all previous modules.

        Parameters
        ----------
        position_mask: torch.Tensor | None
            mask of the valid positions; not supported by convolutional modules,
            must be None

        Returns
        -------
        torch.Tensor
            update of the tensor S
        int
            number of samples used to compute the update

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
        full_activity = self.construct_full_activity()
        return (
            torch.einsum(
                "iam, ibm -> ab",
                full_activity,
                full_activity,
            ),
            full_activity.shape[0],
        )

    def compute_previous_m_update(
        self, position_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, int]:
        """
        Compute the update of the tensor M for the input of all previous modules.
        B: full activity tensor
        M = dLoss/dA^T B

        Parameters
        ----------
        position_mask: torch.Tensor | None
            mask of the valid positions; not supported by convolutional modules,
            must be None

        Returns
        -------
        torch.Tensor
            update of the tensor M
        int
            number of samples used to compute the update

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
        full_activity = (
            self.construct_full_activity()
        )  # (n, total_in_parameters, W_out*H_out)
        desired_activation = self.pre_activity.grad.flatten(start_dim=-2)
        return (
            torch.einsum("iam, icm -> ac", full_activity, desired_activation),
            self.input.shape[0],
        )

    def compute_s_update(
        self, position_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, int]:
        """
        Compute the update of tensor S based on the unfolded activity tensor.

        This method captures the second-order statistics from the output
        activity of the previous convolutional layers, formatted as an unfolded tensor.

        Depending on the type of the following (next) module, the tensor S is computed
        as follows:

        - If the next module is a `Conv2dGrowingModule`:
            The unfolded activity tensor is 3D: (batch_size, D, L), where
                - D = output_channels * kernel_size^2 [+1 if bias]
                - L = number of output spatial locations (e.g., H x W)
            Then S is computed via:
                S = ∑_{i,m} A[i,:,m] A[i,:,m]^T = einsum("iam, ibm -> ab", A, A)

        - If the next module is a `LinearGrowingModule`:
            The unfolded activity is treated as a flattened matrix of
            shape (batch_size, D), and S is computed via:
                S = ∑_{i} A[i]^T A[i] = einsum("ij, ik -> jk", A, A)

        Parameters
        ----------
        position_mask: torch.Tensor | None
            mask of the valid positions; not supported by convolutional modules,
            must be None

        Returns
        -------
        torch.Tensor
            second-order update matrix S of shape (D, D), where D depends on whether
            the next module is convolutional or linear.
        int
            batch size used in the computation.

        Raises
        ------
        AssertionError
            if the activity is not stored
        NotImplementedError
            if a position mask is given
        """
        if position_mask is not None:
            raise NotImplementedError(
                f"The position mask is not supported by {type(self).__name__}. "
                f"(error in {self.name})"
            )
        if not self.store_activity or self.activity is None:
            raise AssertionError(
                f"The activity must be stored to compute the update of S. "
                f"(error in {self.name})"
            )

        batch_size = self.activity.shape[0]
        unfolded_activity = self.unfolded_extended_activity

        update = torch.einsum("iam, ibm -> ab", unfolded_activity, unfolded_activity)

        return update, batch_size

    def update_size(self) -> None:
        """
        Update the size of the module
        Check number of previous modules and update input channels and tensor sizes
        """
        if len(self.previous_modules) > 0:
            new_channels = self.previous_modules[0].out_channels
            self.in_channels = new_channels
        self.total_in_features = self.sum_in_features(with_bias=True)

        if self.total_in_features > 0:
            if self._input_volume is not None:
                self._input_volume = None  # reset calculation of input volume
            if self.tensor_s is None or self.tensor_s._shape != (
                self.in_channels * self.kernel_size[0] * self.kernel_size[1]
                + self.use_bias,
                self.in_channels * self.kernel_size[0] * self.kernel_size[1]
                + self.use_bias,
            ):
                self.tensor_s = TensorStatistic(
                    (
                        self.in_channels * self.kernel_size[0] * self.kernel_size[1]
                        + self.use_bias,
                        self.in_channels * self.kernel_size[0] * self.kernel_size[1]
                        + self.use_bias,
                    ),
                    update_function=self.compute_s_update,
                    name=f"S({self.name})",
                )
            if self.previous_tensor_s is None or self.previous_tensor_s._shape != (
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
            if self.previous_tensor_m is None or self.previous_tensor_m._shape != (
                self.total_in_features,
                self.in_channels,
            ):
                self.previous_tensor_m = TensorStatistic(
                    (self.total_in_features, self.in_channels),
                    device=self.device,
                    name=f"M[-1]({self.name})",
                    update_function=self.compute_previous_m_update,
                )
        else:
            self.previous_tensor_s = None
            self.previous_tensor_m = None


class Conv2dGrowingModule(GrowingModule):
    """
    Conv2dGrowingModule is a GrowingModule for a Conv2d layer.
    For the parameters in_channels, out_channels, kernel_size, stride, padding, dilation,
    use_bias they are the same as in torch.nn.Conv2d.

    Parameters
    ----------
    in_channels : int
    out_channels : int
    kernel_size : int | tuple[int, int]
    stride : int | tuple[int, int]
        by default 1
    padding : int | tuple[int, int]
        by default 0
    dilation : int | tuple[int, int]
        by default 1
    input_size : tuple[int, int] | None
        the expected shape of the input excluding batch size and channels, by default None
    use_bias : bool
        use bias, by default True
    post_layer_function : torch.nn.Module
        function applied after the layer (e.g. activation function)
    extended_post_layer_function :  torch.nn.Module | None
        extended function applied after the layer (e.g. activation function)
    previous_module : GrowingModule | MergeGrowingModule | None
        previous module in the network (None if the first module),
        needed to extend the layer
    next_module : GrowingModule | MergeGrowingModule | None
        next module in the network (None if the last module)
    allow_growing : bool
        whether the layer can grow in input size
    device : torch.device | None
        device for the layer
    name : str | None
        name of the layer used for debugging purpose
    target_in_channels: int | None
        target number of input channels for the layer when growing is performed
    """

    _layer_type = torch.nn.Conv2d

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        dilation: int | tuple[int, int] = 1,
        input_size: tuple[int, int] | None = None,
        # groups: int = 1,
        use_bias: bool = True,
        post_layer_function: torch.nn.Module = torch.nn.Identity(),
        extended_post_layer_function: torch.nn.Module | None = None,
        previous_module: GrowingModule | MergeGrowingModule | None = None,
        next_module: GrowingModule | MergeGrowingModule | None = None,
        allow_growing: bool = False,
        device: torch.device | None = None,
        name: str | None = None,
        target_in_channels: int | None = None,
    ) -> None:
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        super(Conv2dGrowingModule, self).__init__(
            layer=torch.nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                bias=use_bias,
                device=device,
            ),
            post_layer_function=post_layer_function,
            extended_post_layer_function=extended_post_layer_function,
            previous_module=previous_module,
            next_module=next_module,
            allow_growing=allow_growing,
            tensor_s_shape=(
                use_bias + in_channels * kernel_size[0] * kernel_size[1],
                use_bias + in_channels * kernel_size[0] * kernel_size[1],
            ),
            tensor_m_shape=(
                use_bias + in_channels * kernel_size[0] * kernel_size[1],
                out_channels,
            ),
            device=device,
            name=name,
            target_in_neurons=target_in_channels,
            initial_in_neurons=in_channels,
        )
        self.layer: torch.nn.Conv2d
        self.kernel_size = self.layer.kernel_size

        self._input_size: tuple[int, int] | None = input_size
        self.use_bias = use_bias

        self.layer.forward = types.MethodType(self.__make_safe_forward(), self.layer)

    def set_kfac_variant(self, variant: KFACVariant | None) -> None:
        """K-FAC variants are not supported by convolutional modules.

        Parameters
        ----------
        variant: KFACVariant | None
            must be None (see `GrowingModule.set_kfac_variant`)

        Raises
        ------
        NotImplementedError
            if a variant is given
        """
        if variant is not None:
            raise NotImplementedError(
                f"K-FAC variants are not supported by {type(self).__name__}. "
                f"(error in {self.name})"
            )
        super().set_kfac_variant(variant)

    # Information functions
    # TODO: implement activation_gradient ?
    # this function is used to estimate the F.O. improvement of the loss after the
    # extension of the network however this won't work if we do not have only the
    # activation function as the post_layer_function

    @property
    def in_neurons(self) -> int:
        """Get the input channels of the layer

        Returns
        -------
        int
            input channels
        """
        return self.in_channels

    @property
    def in_channels(self) -> int:
        """Get the input channels of the layer

        Returns
        -------
        int
            input channels
        """
        return self.layer.in_channels

    @property
    def out_channels(self) -> int:
        """Get the output channels of the layer

        Returns
        -------
        int
            output channels
        """
        return self.layer.out_channels

    @property
    def padding(self) -> tuple[int, int]:
        """Get the layer padding

        Returns
        -------
        tuple[int, int]
            padding
        """
        return self.layer.padding  # type: ignore

    @padding.setter
    def padding(self, value: tuple[int, int]):
        """Set the layer padding

        Parameters
        ----------
        value : tuple[int, int]
            padding
        """
        self.layer.padding = value  # type: ignore

    @property
    def dilation(self) -> tuple[int, int]:
        """Get the layer dilation

        Returns
        -------
        tuple[int, int]
            dilation
        """
        return self.layer.dilation  # type: ignore

    @property
    def stride(self) -> tuple[int, int]:
        """Get the layer stride

        Returns
        -------
        tuple[int, int]
            stride
        """
        return self.layer.stride  # type: ignore

    def __out_dimension(self, dim: int) -> int:
        return (
            int(
                (self.input_size[dim] - self.kernel_size[dim] + 2 * self.padding[dim])
                / self.stride[dim]
            )
            + 1
        )

    @property
    def out_width(self) -> int:
        """Compute the width of the output feature map.

        Returns
        -------
        int
            output feature map width
        """
        return self.__out_dimension(0)

    @property
    def out_height(self) -> int:
        """Compute the height of the output feature map.

        Returns
        -------
        int
            output feature map height
        """
        return self.__out_dimension(1)

    @property
    def input_volume(self) -> int:
        """Calculate total number of elements in the input tensor.

        Returns
        -------
        int
            total number of input elements
        """
        return self.in_channels * self.input_size[0] * self.input_size[1]

    @property
    def output_volume(self) -> int:
        """Compute total number of elements in the output tensor

        Returns
        -------
        int
            total number of output elements
        """
        return self.out_channels * self.out_width * self.out_height

    @property
    def in_features(self) -> int:
        """
        Return the number of input features (fan-in) of this convolutional layer when
        cast as a linear layer.

        Concretely, this integer equals:

            in_channels * kernel_height * kernel_width

        It represents the size of the input vector obtained by unfolding the convolutional
        input (i.e. the 'fan_in' for a flattened convolution). We use the name
        ``in_features`` (instead of ``fan_in``) to remain consistent with the naming
        conventions used in :class:`LinearGrowingModule`.

        Returns
        -------
        int
            number of input features (fan-in)
        """
        return self.in_channels * self.kernel_size[0] * self.kernel_size[1]

    @property
    def out_features(self) -> int:
        """
        Return the number of output features (fan-out) of this convolutional layer when
        cast as a linear layer.

        Concretely, this integer equals:

            out_channels

        Returns
        -------
        int
            number of output features (fan-out)
        """
        return self.out_channels

    @property
    def unfolded_extended_input(self) -> torch.Tensor:
        """
        Return the unfolded input extended with a channel of ones if the bias is used.

        Returns
        -------
        torch.Tensor
            unfolded input extended
        """
        # TODO: maybe we could compute it only once if we use it multiple times
        # (e.g. in S, S_prev, M, M_prev, P...)
        unfolded_input = torch.nn.functional.unfold(
            self.input,
            self.kernel_size,
            padding=self.padding,  # pyright: ignore[reportArgumentType]
            stride=self.stride,
            dilation=self.dilation,
        )
        if self.use_bias:
            return torch.cat(
                (
                    unfolded_input,
                    torch.ones(
                        unfolded_input.shape[0],
                        1,
                        unfolded_input.shape[2],
                        device=self.device,
                    ),
                ),
                dim=1,
            )
        else:
            return unfolded_input

    def number_of_parameters(self) -> int:
        """
        Return the number of parameters of the layer.

        Returns
        -------
        int
            number of parameters
        """
        return (
            self.layer.in_channels
            * self.layer.out_channels
            * self.layer.kernel_size[0]
            * self.layer.kernel_size[1]
            + self.layer.out_channels * self.use_bias
        )

    def __str__(self, verbose: int = 0) -> str:
        if verbose == 0:
            return (
                f"Conv2dGrowingModule({self.name if self.name else ' '})"
                f"(in_channels={self.in_channels}, "
                f"out_channels={self.out_channels}, "
                f"use_bias={self.use_bias})"
            )
        else:
            return super(Conv2dGrowingModule, self).__str__(verbose=verbose)

    def __make_safe_forward(self):
        def _forward(conv_self, x: torch.Tensor) -> torch.Tensor:
            if self.out_channels == 0:
                n = x.shape[0]
                return torch.zeros(
                    n,
                    0,
                    self.out_width,
                    self.out_height,
                    device=self.device,
                    requires_grad=True,
                )
            if self.in_channels == 0:
                n = x.shape[0]
                return torch.zeros(
                    n,
                    self.out_channels,
                    self.out_width,
                    self.out_height,
                    device=self.device,
                    requires_grad=True,
                )
            return torch.nn.Conv2d.forward(conv_self, x)

        return _forward

    # Statistics computation
    def compute_s_update(
        self, position_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, int]:
        r"""
        Compute the update of the tensor S.
        With the input tensor B, the update is
        S := (B^c_F)^T B^c_F \in (C d[+1]d[+1], C d[+1]d[+1]).

        Parameters
        ----------
        position_mask: torch.Tensor | None
            mask of the valid positions; not supported by convolutional modules,
            must be None

        Returns
        -------
        torch.Tensor
            update of the tensor S
        int
            number of samples used to compute the update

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
        assert self.store_input, (
            f"The input must be stored to compute the update of S. (error in {self.name})"
        )
        assert self.input is not None, (
            f"The input must be stored to compute the update of S. (error in {self.name})"
        )
        unfolded_extended_input = self.unfolded_extended_input
        return (
            torch.einsum(
                "iam, ibm -> ab",
                unfolded_extended_input,
                unfolded_extended_input,
            ),
            self.input.shape[0],
        )

    def compute_m_update(
        self,
        desired_activation: torch.Tensor | None = None,
        position_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, int]:
        """
        Compute the update of the tensor M.
        With the input tensor X and dLoss/dA the gradient of the loss
        with respect to the pre-activity:
        M = B[-1]^T dA

        Parameters
        ----------
        desired_activation: torch.Tensor | None
            desired variation direction of the output  of the layer
        position_mask: torch.Tensor | None
            mask of the valid positions; not supported by convolutional modules,
            must be None

        Returns
        -------
        torch.Tensor
            update of the tensor M
        int
            number of samples used to compute the update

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
        if desired_activation is None:
            desired_activation = self.pre_activity.grad
            assert isinstance(desired_activation, torch.Tensor), (
                f"The gradient of the pre-activity must be a torch.Tensor "
                f"(error in {self.name})."
            )
        desired_activation = desired_activation.flatten(start_dim=-2)

        return (
            torch.einsum(
                "iam, icm -> ac", self.unfolded_extended_input, desired_activation
            ),
            self.input.shape[0],
        )

    def compute_covariance_loss_gradient_update(
        self, position_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, int]:
        """
        Compute the update of the empirical Fisher / gradient covariance
        E_s := sum_{i,h,w} dA_{i,a,h,w} dA_{i,b,h,w} on the output-channel axis.

        Parameters
        ----------
        position_mask: torch.Tensor | None
            mask of the valid positions; not supported by convolutional modules,
            must be None

        Returns
        -------
        torch.Tensor
            update of the gradient covariance, shape (out_channels, out_channels)
        int
            number of samples used to compute the update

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
        assert self.store_pre_activity, (
            f"The pre-activity must be stored to compute the update of the "
            f"gradient covariance. (error in {self.name})"
        )
        desired_activation = self.pre_activity.grad
        assert isinstance(desired_activation, torch.Tensor), (
            f"The gradient of the pre-activity must be a torch.Tensor "
            f"(error in {self.name})."
        )
        return (
            torch.einsum("iahw,ibhw->ab", desired_activation, desired_activation),
            desired_activation.shape[0],
        )

    # Layer edition
    def layer_of_tensor(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        force_bias: bool = True,
    ) -> torch.nn.Conv2d:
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
        torch.nn.Conv2d
            layer with the same characteristics
        """
        if force_bias:
            assert self.use_bias is (bias is not None), (
                f"The new layer should have a bias ({bias is not None=}) if and only if "
                f"the main layer bias ({self.use_bias =}) is not None."
            )
        for i in (0, 1):
            assert weight.shape[2 + i] == self.layer.kernel_size[i], (
                f"{weight.shape[2 + i]=} should be equal to {self.layer.kernel_size[i]=}"
            )

        new_layer = torch.nn.Conv2d(
            weight.shape[1],
            weight.shape[0],
            bias=self.use_bias,
            device=self.device,
            kernel_size=self.kernel_size,  # pyright: ignore[reportArgumentType]
            stride=self.stride,  # pyright: ignore[reportArgumentType]
            padding=self.padding,  # pyright: ignore[reportArgumentType]
            dilation=self.dilation,  # pyright: ignore[reportArgumentType]
        )
        new_layer.weight = torch.nn.Parameter(weight)
        if bias is not None:
            new_layer.bias = torch.nn.Parameter(bias)
        return new_layer

    # FIXME: should we implement .add_parameters

    def layer_in_extension(self, weight: torch.Tensor) -> None:
        """
        Extend the layer with the parameters of layer assuming
        that the input of the layer is extended but not the output.

        Parameters
        ----------
        weight: torch.Tensor
            weight of the extension of shape (out_channels, K, kernel_size[0], kernel_size[1])
        """
        assert weight.shape[0] == self.out_channels, (
            f"{weight.shape[0]=} should be equal to {self.out_channels=}"
        )
        for i in (0, 1):
            assert weight.shape[2 + i] == self.layer.kernel_size[i], (
                f"{weight.shape[2 + i]=} should be equal to {self.layer.kernel_size[i]=}"
            )

        # TODO: check this is working
        self.layer = self.layer_of_tensor(
            weight=torch.cat((self.weight, weight), dim=1), bias=self.bias
        )

        self._tensor_s = TensorStatistic(
            (
                (self.in_channels + self.use_bias)
                * self.layer.kernel_size[0]
                * self.layer.kernel_size[1],
                (self.in_channels + self.use_bias)
                * self.layer.kernel_size[0]
                * self.layer.kernel_size[1],
            ),
            update_function=self.compute_s_update,
            name=self.tensor_s.name,
        )
        self.tensor_m = TensorStatistic(
            (
                (self.in_channels + self.use_bias)
                * self.layer.kernel_size[0]
                * self.layer.kernel_size[1],
                self.out_channels,
            ),
            update_function=self.compute_m_update,
            name=self.tensor_m.name,
        )

    def layer_out_extension(
        self, weight: torch.Tensor, bias: torch.Tensor | None = None
    ) -> None:
        """
        Extend the layer with the parameters of layer assuming
        that the output of the layer is extended but not the input.

        Parameters
        ----------
        weight: torch.Tensor
            weight of the extension of shape (K, in_features)
        bias: torch.Tensor | None
            bias of the extension of shape (K) if needed
        """
        assert weight.shape[1] == self.in_channels, (
            f"{weight.shape[1]=} should be equal to {self.in_channels=}"
        )
        assert bias is None or bias.shape[0] == weight.shape[0], (
            f"{bias.shape[0]=} should be equal to {weight.shape[0]=}"
        )

        if self.use_bias:
            assert bias is not None, (
                "The bias of the extension should be provided because the layer has a bias"
            )
            assert self.layer.bias is not None, (
                "The bias of the current layer should not be None because the layer has a bias"
            )
            self.layer = self.layer_of_tensor(
                weight=torch.cat((self.weight, weight), dim=0),
                bias=torch.cat((self.layer.bias, bias), dim=0),
            )
        else:
            if bias is not None:
                warn(
                    "The bias of the extension should not be provided "
                    "because the layer has no bias.",
                    UserWarning,
                )
            self.layer = self.layer_of_tensor(  # type: ignore
                weight=torch.cat((self.weight, weight), dim=0), bias=None
            )

        self.tensor_m = TensorStatistic(
            (self.in_channels + self.use_bias, self.out_channels),
            update_function=self.compute_m_update,
            name=self.tensor_m.name,
        )

    @torch.no_grad()
    def prune_layer_in(self, indices_to_remove: np.ndarray | list[int]) -> None:
        """Shrink "self.layer" by dropping the input channels."""
        if self.layer.groups != 1:
            raise NotImplementedError(
                "Pruning is only supported for Conv2d layers with groups == 1."
            )
        self._prune_layer(indices_to_remove, dim=1, size_name="in_channels")

    @torch.no_grad()
    def prune_layer_out(self, indices_to_remove: np.ndarray | list[int]) -> None:
        """Shrink "self.layer" by dropping the output channels."""
        if self.layer.groups != 1:
            raise NotImplementedError(
                "Pruning is only supported for Conv2d layers with groups == 1."
            )
        self._prune_layer(indices_to_remove, dim=0, size_name="out_channels")

    def update_input_size(  # type: ignore
        self,
        input_size: tuple[int, int] | torch.Size | None = None,
        compute_from_previous: bool = False,
        force_update: bool = True,
    ) -> tuple[int, int] | None:
        """
        Update the input size of the layer.

        Either according to the parameter or the input currently stored.

        Parameters
        ----------
        input_size: tuple[int, int] | torch.Size | None
            new input size
        compute_from_previous: bool
            whether to compute the input size from the previous module
            assuming its output size won't be affected by the post-layer function
        force_update: bool
            whether to force the update even if the input size is already set
            (_input_size is not None)

        Returns
        -------
        tuple[int, int] | None
            updated input size if it could be computed, None otherwise
        """
        if input_size is not None:
            new_size = tuple(input_size)
        elif self.store_input and self.input is not None:
            new_size: tuple[int, ...] = tuple(self.input.shape[2:])
        elif not force_update and self._input_size is not None:
            return self._input_size
        elif (
            compute_from_previous
            and self.previous_module
            and (
                prev_input_size := self.previous_module.update_input_size(
                    force_update=False
                )
            )
        ):
            # we get it this way instead of self.previous_module.input_size
            # to avoid errors if the previous module input size can't be computed
            new_size = compute_output_shape_conv(
                prev_input_size, self.previous_module.layer
            )
        else:
            # if we cannot compute it, just return the current value
            return self._input_size

        if self._input_size is not None and new_size != self._input_size:
            warn(
                f"The input size of the layer {self.name} has changed "
                f"from {self._input_size} to {new_size}."
                f"This may lead to errors if the size of the tensor statistics "
                f"and of the mask tensor T are not updated."
            )

        assert len(new_size) == 2, (
            f"The input size should be a tuple of two integers, but got {new_size=}."
        )
        self._input_size = new_size
        return self._input_size

    def update_computation(
        self,
        update_covariance_loss_gradient: bool = True,
        position_mask: torch.Tensor | None = None,
    ) -> None:
        """
        Update the computation of the layer.

        Parameters
        ----------
        update_covariance_loss_gradient: bool
            if False, skip the gradient-covariance statistic (see
            GrowingModule.update_computation).
        position_mask: torch.Tensor | None
            mask of the valid positions; not supported by convolutional modules,
            must be None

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
        self.update_input_size()
        super(Conv2dGrowingModule, self).update_computation(
            update_covariance_loss_gradient=update_covariance_loss_gradient
        )

    def get_fan_in_from_layer(  # type: ignore
        self, layer: torch.nn.Conv2d | None = None, num_neurons: int | None = None
    ) -> int:
        """
        Get the fan_in (number of input features) from a given layer
        or from the number of neurons (input channels).

        Parameters
        ----------
        layer: torch.nn.Conv2d | None
            layer to get the fan_in from
        num_neurons: int | None
            number of neurons in the layer

        Returns
        -------
        int
            fan_in of the layer
        """
        if layer is not None:
            assert isinstance(layer, torch.nn.Conv2d), (
                f"The layer should be a torch.nn.Conv2d but got {type(layer)}."
            )
            return layer.in_channels * layer.kernel_size[0] * layer.kernel_size[1]
        else:
            assert num_neurons is not None, (
                "Either layer or num_neurons should be provided."
            )
            return num_neurons * self.kernel_size[0] * self.kernel_size[1]

    def create_layer_in_extension(self, extension_size: int) -> None:
        """
        Create the layer input extension of given size.

        Parameters
        ----------
        extension_size: int
            size of the extension to create
        """
        # Create a conv2d layer for input extension
        self.extended_input_layer = torch.nn.Conv2d(
            extension_size,
            self.out_channels,
            kernel_size=self.kernel_size,  # pyright: ignore[reportArgumentType]
            stride=self.stride,  # pyright: ignore[reportArgumentType]
            padding=self.padding,  # pyright: ignore[reportArgumentType]
            dilation=self.dilation,  # pyright: ignore[reportArgumentType]
            bias=False,
            device=self.device,
        )

    def create_layer_out_extension(self, extension_size: int) -> None:
        """
        Create the layer output extension of given size.

        Parameters
        ----------
        extension_size: int
            size of the extension to create
        """
        # Create a conv2d layer for output extension
        self.extended_output_layer = torch.nn.Conv2d(
            self.in_channels,
            extension_size,
            kernel_size=self.kernel_size,  # pyright: ignore[reportArgumentType]
            stride=self.stride,  # pyright: ignore[reportArgumentType]
            padding=self.padding,  # pyright: ignore[reportArgumentType]
            dilation=self.dilation,  # pyright: ignore[reportArgumentType]
            bias=self.use_bias,
            device=self.device,
        )


class RestrictedConv2dGrowingModule(Conv2dGrowingModule):
    """
    Conv2dGrowingModule for a Conv2d layer with a growth scheme Conv -> Conv 1x1.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        dilation: int | tuple[int, int] = 1,
        input_size: tuple[int, int] | None = None,
        # groups: int = 1,
        use_bias: bool = True,
        post_layer_function: torch.nn.Module = torch.nn.Identity(),
        extended_post_layer_function: torch.nn.Module | None = None,
        previous_module: GrowingModule | MergeGrowingModule | None = None,
        next_module: GrowingModule | MergeGrowingModule | None = None,
        allow_growing: bool = False,
        device: torch.device | None = None,
        name: str | None = None,
        target_in_channels: int | None = None,
    ) -> None:
        super(RestrictedConv2dGrowingModule, self).__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            input_size=input_size,
            use_bias=use_bias,
            post_layer_function=post_layer_function,
            extended_post_layer_function=extended_post_layer_function,
            previous_module=previous_module,
            next_module=next_module,
            allow_growing=allow_growing,
            device=device,
            name=name,
            target_in_channels=target_in_channels,
        )
        # Constant kernel simulating the border effect of the equivalent 1x1
        # convolution. Stored as a non-persistent buffer so that it is not counted
        # as a parameter (see number_of_parameters) nor saved in the state_dict,
        # while still following the module on `.to(device)`.
        self.register_buffer("bordering_weight", None, persistent=False)

    def linear_layer_of_tensor(
        self, weight: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.nn.Conv2d:
        """
        Create a layer with the same characteristics (excepted the shape)
        with `weight` as parameter for the central weights and bias as bias
        i.e. `weight` are the parameters of 1x1 convolution.

        Parameters
        ----------
        weight: torch.Tensor
            weight of the layer of size (out_channels, in_channels) or
            (out_channels, in_channels, 1, 1)
        bias: torch.Tensor | None
            bias of the layer

        Returns
        -------
        torch.nn.Conv2d
            layer with the same characteristics
        """
        assert self.use_bias is (bias is not None), (
            f"The new layer should have a bias ({bias is not None=}) if and only if "
            f"the main layer bias ({self.use_bias =}) is not None."
        )

        assert weight.dim() in (
            2,
            4,
        ), f"weight should have 2 or 4 dimensions, but got {weight.dim()=}."
        assert weight.dim() == 2 or weight.shape[2:] == (1, 1), (
            f"weight should have 2 dimensions or the last two dimensions "
            f"should be (1, 1), but got {weight.shape=}."
        )

        if weight.dim() == 2:
            weight = weight.unsqueeze(-1).unsqueeze(-1)

        full_weight = torch.zeros(
            weight.shape[0],
            weight.shape[1],
            self.kernel_size[0],
            self.kernel_size[1],
            device=self.device,
        )
        mid = (self.kernel_size[0] // 2, self.kernel_size[1] // 2)
        full_weight[:, :, mid[0] : mid[0] + 1, mid[1] : mid[1] + 1] = weight

        new_layer = torch.nn.Conv2d(
            weight.shape[1],
            weight.shape[0],
            bias=(bias is not None),
            device=self.device,
            kernel_size=self.kernel_size,  # pyright: ignore[reportArgumentType]
            stride=self.stride,  # pyright: ignore[reportArgumentType]
            padding=self.padding,  # pyright: ignore[reportArgumentType]
            dilation=self.dilation,  # pyright: ignore[reportArgumentType]
        )
        new_layer.weight = torch.nn.Parameter(full_weight)
        if self.use_bias:
            new_layer.bias = torch.nn.Parameter(bias)
        return new_layer

    @property
    def bordered_unfolded_extended_prev_input(self) -> torch.Tensor:
        """
        Return the unfolded input extended with a channel of ones if the bias is used of
        the previous layer and with border effect of the current layer already applied.
        """
        if self.previous_module is None:
            raise ValueError(
                f"Cannot compute the bordered unfolded input without a previous "
                f"module for {self.name}."
            )
        if self.bordering_weight is None:
            if isinstance(self.previous_module, Conv2dGrowingModule):
                self.bordering_weight = create_bordering_effect_weight(
                    self.previous_module.in_channels
                    * self.previous_module.kernel_size[0]
                    * self.previous_module.kernel_size[1]
                    + self.previous_module.use_bias,
                    convolution=self.layer,
                )
            elif isinstance(self.previous_module, Conv2dMergeGrowingModule):
                raise NotImplementedError
            else:
                raise NotImplementedError
        input_size = self.update_input_size(compute_from_previous=True)
        assert input_size is not None, (
            f"The input size should be known to compute the bordered unfolded "
            f"input for {self.name}."
        )
        return apply_border_effect_on_unfolded(
            unfolded_tensor=self.previous_module.unfolded_extended_input,
            original_size=input_size,
            border_effect_conv=self.layer,
            identity_weight=self.bordering_weight,
        )

    def compute_m_prev_update(
        self,
        desired_activation: torch.Tensor | None = None,
        position_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, int]:
        """
        Compute the update of the tensor M_{-2} := B[-2] <x> dA.
        Precisely: M_{-2}(bca) = Bt[-2](ixab) dA(icx)
        where Bt[-2] is the masked unfolded input of the previous layer.

        Parameters
        ----------
        desired_activation: torch.Tensor | None
            desired variation direction of the output  of the layer
        position_mask: torch.Tensor | None
            mask of the valid positions; not supported by convolutional modules,
            must be None

        Returns
        -------
        torch.Tensor
            update of the tensor M_{-2}
        int
            number of samples used to compute the update

        Raises
        ------
        ValueError
            if there is no previous module
        NotImplementedError
            if the previous module is not of type Conv2dGrowingModule, or if a
            position mask is given
        """
        if position_mask is not None:
            raise NotImplementedError(
                f"The position mask is not supported by {type(self).__name__}. "
                f"(error in {self.name})"
            )
        if desired_activation is None:
            desired_activation = self.pre_activity.grad
            assert isinstance(desired_activation, torch.Tensor), (
                f"The gradient of the pre-activity must be a torch.Tensor "
                f"(error in {self.name})."
            )
        desired_activation = desired_activation.flatten(start_dim=-2)

        if self.previous_module is None:
            raise ValueError(
                f"No previous module for {self.name}. Thus M_{-2} is not defined."
            )
        elif isinstance(self.previous_module, LinearGrowingModule):
            raise NotImplementedError("TODO: implement M_prev for LinearGrowingModule")
        elif isinstance(self.previous_module, LinearMergeGrowingModule):
            raise NotImplementedError(
                "TODO: implement M_prev for LinearMergeGrowingModule"
            )
        elif isinstance(self.previous_module, Conv2dGrowingModule):
            unfolded_extended_input = self.bordered_unfolded_extended_prev_input
            assert unfolded_extended_input.shape[0] == desired_activation.shape[0], (
                f"The number of samples is incoherent: "
                f"{unfolded_extended_input.shape[0]=} "
                f"and {desired_activation.shape[0]=} should be equal."
            )
            assert unfolded_extended_input.shape[2] == desired_activation.shape[2], (
                f"The number of features is incoherent: "
                f"{unfolded_extended_input.shape[2]=} "
                f"and {desired_activation.shape[2]=} should be equal."
            )
            return (
                torch.einsum(
                    "iax, icx -> ac",
                    unfolded_extended_input,
                    desired_activation,
                ),
                desired_activation.shape[0],
            )
        elif isinstance(self.previous_module, Conv2dMergeGrowingModule):
            raise NotImplementedError("TODO: implement this")
        else:
            raise NotImplementedError(
                f"The computation of M_{-2} is not implemented yet "
                f"for {type(self.previous_module)} as previous module."
            )

    def compute_cross_covariance_update(
        self, position_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, int]:
        """
        Compute the update of the tensor P := B[-2] <x> B[-1].
        Precisely: P(ab) = Bc[-2](iax) Bc[-1](ibx)
        where Bc[-2] is the unfolded input of the previous layer
        and Bc[-1] is the unfolded input of the current layer.

        Parameters
        ----------
        position_mask: torch.Tensor | None
            mask of the valid positions; not supported by convolutional modules,
            must be None

        Returns
        -------
        torch.Tensor
            update of the tensor P
        int
            number of samples used to compute the update

        Raises
        ------
        ValueError
            if there is no previous module
        NotImplementedError
            if the previous module is not of type Conv2dGrowingModule, or if a
            position mask is given
        """
        if position_mask is not None:
            raise NotImplementedError(
                f"The position mask is not supported by {type(self).__name__}. "
                f"(error in {self.name})"
            )
        if self.previous_module is None:
            raise ValueError(
                f"No previous module for {self.name}. Thus the cross covariance is "
                f"not defined."
            )
        elif isinstance(self.previous_module, LinearGrowingModule):
            raise NotImplementedError("TODO: implement cross cov for LinearGrowingModule")
        elif isinstance(self.previous_module, LinearMergeGrowingModule):
            raise NotImplementedError(
                "TODO: implement cross cov for LinearMergeGrowingModule"
            )
        elif isinstance(self.previous_module, Conv2dGrowingModule):
            return (
                torch.einsum(
                    "iax, ibx -> ab",
                    self.bordered_unfolded_extended_prev_input,
                    self.unfolded_extended_input,
                ),
                self.input.shape[0],
            )
        elif isinstance(self.previous_module, Conv2dMergeGrowingModule):
            raise NotImplementedError("TODO: implement this")
        else:
            raise NotImplementedError(
                f"The computation of P is not implemented yet "
                f"for {type(self.previous_module)} as previous module."
            )

    @property
    def tensor_n(self) -> torch.Tensor:
        """
        Compute the tensor N for the layer with the current M_-2, C and optimal delta.

        Returns
        -------
        torch.Tensor
            N
        """
        assert self.tensor_m_prev() is not None, (
            f"The tensor M_{-2} should be computed before the tensor N for {self.name}."
        )
        assert self.cross_covariance() is not None, (
            f"The cross covariance should be computed before the "
            f"tensor N for {self.name}."
        )
        assert isinstance(self.cross_covariance(), torch.Tensor), (
            f"The cross covariance should be a tensor for {self.name}, is "
            f"{type(self.cross_covariance())}."
        )
        assert (
            self.cross_covariance().shape[1]
            == self.in_channels * self.kernel_size[0] * self.kernel_size[1]
            + self.use_bias
        ), (
            f"The cross covariance should have shape "
            f"(..., {self.in_channels * self.kernel_size[0] * self.kernel_size[1] + self.use_bias})"
            f" but got {self.cross_covariance().shape}."
        )
        assert self.delta_raw is not None, (
            f"The optimal delta should be computed before the tensor N for {self.name}."
        )
        assert isinstance(self.delta_raw, torch.Tensor), (
            f"The optimal delta should be a tensor for {self.name}, "
            f"is {type(self.delta_raw)}."
        )
        _expected_delta_shape_1 = (
            self.in_channels * self.kernel_size[0] * self.kernel_size[1] + self.use_bias
        )
        assert self.delta_raw.shape[1] == _expected_delta_shape_1, (
            f"Expected delta_raw.shape[1] == "
            f"{_expected_delta_shape_1}, but got {self.delta_raw.shape[1]} "
            f"(full shape: {self.delta_raw.shape})."
        )
        assert self.delta_raw.shape[0] == self.out_channels, (
            f"Expected delta_raw.shape[0] == {self.out_channels}, "
            f"but got {self.delta_raw.shape[0]}."
        )
        return -self.tensor_m_prev() + torch.einsum(
            "ab, cb -> ac", self.cross_covariance(), self.delta_raw
        )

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

        This is a private method that operates on primitive options.

        Parameters
        ----------
        numerical_threshold: float | KnownThresholdRuleName | ThresholdRule | None
            threshold to consider an eigenvalue as zero in the square root of the
            inverse of S.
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
            if True, use the empirical Fisher / gradient covariance as
            preconditioner on the output side.
        fisher_shrinkage: ShrinkageOption
            shrinkage of E: 0.0 for none, an intensity in (0, 1], or
            ``"ledoit_wolf"`` (see `GrowingModule._auxiliary_compute_alpha_omega`).
            A shrunk E is whitened at the numerical floor without its worst-case
            term. Only has an effect when ``use_fisher`` is True.
        collect_spectra: bool
            if True, record the growth spectra in ``self.growth_spectra``
        worst_case_numerical_floor: bool
            whether the numerical floor includes its worst-case term, the default
            tolerance of `torch.linalg.pinv` (see `numerical_floor_terms`)
        covariance_shrinkage: ShrinkageOption
            shrinkage of S, with the same values and the same whitening as
            ``fisher_shrinkage``. ``"ledoit_wolf"`` needs a K-FAC variant, which
            convolutions do not support. Only has an effect when
            ``use_covariance`` is True.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]
            optimal added weights (alpha weights, alpha bias, omega) and
            eigenvalues lambda

        Raises
        ------
        NotImplementedError
            if the previous module is not of type Conv2dGrowingModule
        """
        alpha, omega, self.eigenvalues_extension = self._auxiliary_compute_alpha_omega(
            numerical_threshold=numerical_threshold,
            statistical_threshold=statistical_threshold,
            maximum_added_neurons=maximum_added_neurons,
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

        k = self.eigenvalues_extension.shape[0]
        assert alpha.shape[0] == omega.shape[1] == k, (
            f"alpha and omega should have the same number of added neurons {k}."
            f"but got {alpha.shape} and {omega.shape}."
        )
        assert omega.shape[0] == self.out_channels, (
            "omega should have the same number of output features as the layer."
        )
        assert isinstance(self.previous_module, GrowingModule)

        if self.previous_module.use_bias:
            alpha_weight = alpha[:, :-1]
            alpha_bias = alpha[:, -1]
        else:
            alpha_weight = alpha
            alpha_bias = None

        if isinstance(self.previous_module, LinearGrowingModule):
            raise NotImplementedError("TODO: should we implement Lin -> Conv")
        elif isinstance(self.previous_module, Conv2dGrowingModule):
            alpha_weight = alpha_weight.reshape(
                k,
                self.previous_module.in_channels,
                self.previous_module.kernel_size[0],
                self.previous_module.kernel_size[1],
            )
        elif isinstance(self.previous_module, Conv2dMergeGrowingModule):
            raise NotImplementedError("TODO: implement this: Conv Add -> Conv")
        elif isinstance(self.previous_module, LinearMergeGrowingModule):
            raise NotImplementedError("TODO: should we implement Lin Add -> Conv")
        else:
            raise NotImplementedError

        assert omega.shape == (
            self.out_channels,
            k,
        ), (
            f"omega should have shape ({k}, {self.out_channels}, {self.kernel_size[0]}, "
            f"{self.kernel_size[1]}) but got {omega.shape}."
        )
        assert alpha.shape[0] == k, (
            f"alpha should have shape ({k}, ...) but got {alpha.shape}."
        )

        self.extended_input_layer = self.linear_layer_of_tensor(
            omega,
            bias=(
                torch.zeros(self.out_channels, device=self.device)
                if self.use_bias
                else None
            ),
        )

        if update_previous:
            if isinstance(
                self.previous_module, LinearGrowingModule | Conv2dGrowingModule
            ):
                self.previous_module.extended_output_layer = (
                    self.previous_module.layer_of_tensor(alpha_weight, alpha_bias)
                )
            elif isinstance(
                self.previous_module,
                LinearMergeGrowingModule | Conv2dMergeGrowingModule,
            ):
                raise NotImplementedError("TODO: implement this")
            else:
                raise NotImplementedError(
                    f"The computation of the optimal added parameters is not implemented "
                    f"yet for {type(self.previous_module)} as previous module."
                )

        return alpha_weight, alpha_bias, omega, self.eigenvalues_extension


class FullConv2dGrowingModule(Conv2dGrowingModule):
    """Conv2dGrowingModule for a Conv2d layer with a growth scheme Conv -> Conv

    Parameters
    ----------
    in_channels : int
    out_channels : int
    kernel_size : int | tuple[int, int]
    stride : int | tuple[int, int]
        by default 1
    padding : int | tuple[int, int]
        by default 0
    dilation : int | tuple[int, int]
        by default 1
    input_size : tuple[int, int] | None
        the expected shape of the input excluding batch size and channels, by default None
    use_bias : bool
        use bias, by default True
    post_layer_function : torch.nn.Module
        activation function, by default torch.nn.Identity()
    extended_post_layer_function : torch.nn.Module | None
        extended activation function, by default None
    previous_module : GrowingModule | MergeGrowingModule | None
        the preceding growing module, by default None
    next_module : GrowingModule | MergeGrowingModule | None
        the succeeding growing module, by default None
    allow_growing : bool
        allow growth of this module, by default False
    device : torch.device | None
        default device, by default None
    name : str | None
        name of the module, by default None
    target_in_channels : int | None
        target in channels, by default None
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        dilation: int | tuple[int, int] = 1,
        input_size: tuple[int, int] | None = None,
        # groups: int = 1,
        use_bias: bool = True,
        post_layer_function: torch.nn.Module = torch.nn.Identity(),
        extended_post_layer_function: torch.nn.Module | None = None,
        previous_module: GrowingModule | MergeGrowingModule | None = None,
        next_module: GrowingModule | MergeGrowingModule | None = None,
        allow_growing: bool = False,
        device: torch.device | None = None,
        name: str | None = None,
        target_in_channels: int | None = None,
    ) -> None:
        super(FullConv2dGrowingModule, self).__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            input_size=input_size,
            use_bias=use_bias,
            post_layer_function=post_layer_function,
            extended_post_layer_function=extended_post_layer_function,
            previous_module=previous_module,
            next_module=next_module,
            allow_growing=allow_growing,
            device=device,
            name=name,
            target_in_channels=target_in_channels,
        )
        self._mask_tensor_t: torch.Tensor | None = None
        self._tensor_s_growth = TensorStatistic(
            None,
            update_function=self.compute_s_growth_update,
            device=self.device,
            name=f"S_growth({name})",
        )

    @property
    def mask_tensor_t(self) -> torch.Tensor:
        """
        Compute the tensor T for the layer.

        Returns
        -------
        torch.Tensor
            mask tensor T
        """
        self.layer: torch.nn.Conv2d  # CHECK: why do we need to specify the type here?
        if self._mask_tensor_t is None:
            self._mask_tensor_t = compute_mask_tensor_t(self.input_size, self.layer).to(  # type: ignore
                self.device
            )
        return self._mask_tensor_t

    @property
    def masked_unfolded_prev_input(self) -> torch.Tensor:
        """
        Return the previous masked unfolded activation.

        Returns
        -------
        torch.Tensor
            previous masked unfolded activation

        Raises
        ------
        ValueError
            if there is no previous module
        NotImplementedError
            if the previous module is not of type Conv2dGrowingModule
        """
        if self.previous_module is None:
            raise ValueError(
                f"No previous module for {self.name}."
                "Therefore the previous masked unfolded activation is not defined."
            )
        elif isinstance(self.previous_module, Conv2dGrowingModule):
            return torch.einsum(
                "ial, jel -> ijea",
                self.previous_module.unfolded_extended_input,
                self.mask_tensor_t,
            )
        elif isinstance(self.previous_module, Conv2dMergeGrowingModule):
            raise NotImplementedError("TODO: implement this")
        else:
            raise NotImplementedError(
                f"The computation of the previous masked unfolded activation is not "
                f"implemented yet for {type(self.previous_module)} as previous module."
            )

    def compute_m_prev_update(
        self,
        desired_activation: torch.Tensor | None = None,
        position_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, int]:
        """
        Compute the update of the tensor M_{-2} := B[-2] <x> dA.
        Precisely: M_{-2}(bca) = Bt[-2](ixab) dA(icx)
        where Bt[-2] is the masked unfolded input of the previous layer.

        Parameters
        ----------
        desired_activation: torch.Tensor | None
            desired variation direction of the output  of the layer
        position_mask: torch.Tensor | None
            mask of the valid positions; not supported by convolutional modules,
            must be None

        Returns
        -------
        torch.Tensor
            update of the tensor M_{-2}
        int
            number of samples used to compute the update

        Raises
        ------
        ValueError
            if there is no previous module
        NotImplementedError
            if the previous module is not of type Conv2dGrowingModule, or if a
            position mask is given
        """
        if position_mask is not None:
            raise NotImplementedError(
                f"The position mask is not supported by {type(self).__name__}. "
                f"(error in {self.name})"
            )
        if desired_activation is None:
            desired_activation = self.pre_activity.grad
            assert isinstance(desired_activation, torch.Tensor), (
                f"The gradient of the pre-activity must be a torch.Tensor "
                f"(error in {self.name})."
            )
        desired_activation = desired_activation.flatten(start_dim=-2)

        if self.previous_module is None:
            raise ValueError(
                f"No previous module for {self.name}. Thus M_{-2} is not defined."
            )
        elif isinstance(self.previous_module, LinearGrowingModule):
            raise NotImplementedError("TODO: implement M_prev for LinearGrowingModule")
        elif isinstance(self.previous_module, LinearMergeGrowingModule):
            raise NotImplementedError(
                "TODO: implement M_prev for LinearMergeGrowingModule"
            )
        elif isinstance(self.previous_module, Conv2dGrowingModule):
            return (
                torch.einsum(
                    "ixab, icx -> bca",
                    self.masked_unfolded_prev_input,
                    desired_activation,
                ).flatten(start_dim=-2),
                desired_activation.shape[0],
            )
        elif isinstance(self.previous_module, Conv2dMergeGrowingModule):
            raise NotImplementedError("TODO: implement this")
        else:
            raise NotImplementedError(
                f"The computation of M_{-2} is not implemented yet "
                f"for {type(self.previous_module)} as previous module."
            )

    def compute_s_growth_update(
        self, position_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, int]:
        r"""
        Compute the update of the tensor S_growth.
        With the input tensor B, the update is
        S_growth := (Bt)^T Bt \in (C dd, C dd).

        Parameters
        ----------
        position_mask: torch.Tensor | None
            mask of the valid positions; not supported by convolutional modules,
            must be None

        Returns
        -------
        torch.Tensor
            update of the tensor S_growth
        int
            number of samples used to compute the update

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
        return (
            torch.einsum(
                "ijea, ijeb -> ab",
                self.masked_unfolded_prev_input,
                self.masked_unfolded_prev_input,
            ),
            self.masked_unfolded_prev_input.shape[0],
        )

    def compute_cross_covariance_update(
        self, position_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, int]:
        """
        Compute the update of the tensor P := B[-2] <x> B[-1].
        Precisely: P(abe) = Bt[-2](ixab) Bc[-1](iex)
        where Bt[-2] is the masked unfolded input of the previous layer
        and Bc[-1] is the unfolded input of the current layer.

        Parameters
        ----------
        position_mask: torch.Tensor | None
            mask of the valid positions; not supported by convolutional modules,
            must be None

        Returns
        -------
        torch.Tensor
            update of the tensor P
        int
            number of samples used to compute the update

        Raises
        ------
        ValueError
            if there is no previous module
        NotImplementedError
            if the previous module is not of type Conv2dGrowingModule, or if a
            position mask is given
        """
        if position_mask is not None:
            raise NotImplementedError(
                f"The position mask is not supported by {type(self).__name__}. "
                f"(error in {self.name})"
            )
        if self.previous_module is None:
            raise ValueError(
                f"No previous module for {self.name}. Thus the cross covariance"
                f" is not defined."
            )
        elif isinstance(self.previous_module, LinearGrowingModule):
            raise NotImplementedError("TODO: implement cross cov for LinearGrowingModule")
        elif isinstance(self.previous_module, LinearMergeGrowingModule):
            raise NotImplementedError(
                "TODO: implement cross cov for LinearMergeGrowingModule"
            )
        elif isinstance(self.previous_module, Conv2dGrowingModule):
            return (
                torch.einsum(
                    "ixab, iex -> abe",
                    self.masked_unfolded_prev_input,
                    self.unfolded_extended_input,
                ),
                self.input.shape[0],
            )
        elif isinstance(self.previous_module, Conv2dMergeGrowingModule):
            raise NotImplementedError("TODO: implement this")
        else:
            raise NotImplementedError(
                f"The computation of P is not implemented yet "
                f"for {type(self.previous_module)} as previous module."
            )

    @property
    def tensor_s_growth(self) -> TensorStatistic:  # type: ignore
        """
        Override `tensor_s_growth` to redirect to `self._tensor_s_growth` instead
        of `self.previous_module.tensor_s`.
        """
        return self._tensor_s_growth

    @property
    def tensor_n(self) -> torch.Tensor:
        """
        Compute the tensor N for the layer with the current M_-2, C and optimal delta.

        Returns
        -------
        torch.Tensor
            N
        """
        assert self.tensor_m_prev() is not None, (
            f"The tensor M_{-2} should be computed before the tensor N for {self.name}."
        )
        assert self.cross_covariance() is not None, (
            f"The cross covariance should be computed before "
            f"the tensor N for {self.name}."
        )
        assert self.delta_raw is not None, (
            f"The optimal delta should be computed before the tensor N for {self.name}."
        )
        return -self.tensor_m_prev() + torch.einsum(
            "abe, ce -> bca", self.cross_covariance(), self.delta_raw
        ).flatten(start_dim=-2)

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
        fisher_shrinkage: ShrinkageOption = 0.0,  # noqa: ARG002
        collect_spectra: bool = False,
        worst_case_numerical_floor: bool = True,
        covariance_shrinkage: ShrinkageOption = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
        """
        Compute the optimal added parameters to extend the input layer.

        This is a private method that operates on primitive options.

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
            if True, use the empirical Fisher / gradient covariance as
            preconditioner. Not supported for FullConv2dGrowingModule because
            the SVD output dimension is `out_channels * k_h * k_w`, not
            `out_channels`.
        fisher_shrinkage: ShrinkageOption
            accepted for interface compatibility; has no effect since
            ``use_fisher`` is not supported here (see Raises).
        collect_spectra: bool
            if True, record the growth spectra in ``self.growth_spectra``
        worst_case_numerical_floor: bool
            whether the numerical floor includes its worst-case term, the default
            tolerance of `torch.linalg.pinv` (see `numerical_floor_terms`)
        covariance_shrinkage: ShrinkageOption
            shrinkage of S: 0.0 for none, an intensity in (0, 1], or
            ``"ledoit_wolf"``, which needs a K-FAC variant, which convolutions do
            not support (see `GrowingModule._auxiliary_compute_alpha_omega`). A
            shrunk S is whitened at the numerical floor without its worst-case
            term. Only has an effect when ``use_covariance`` is True.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]
            optimal added weights (alpha weights, alpha bias, omega) and
            eigenvalues lambda

        Raises
        ------
        NotImplementedError
            if the previous module is not of type Conv2dGrowingModule, or if
            ``use_fisher`` is True (not implemented for the Full variant).
        """
        if use_fisher:
            raise NotImplementedError(
                "use_fisher=True is not supported for FullConv2dGrowingModule "
                "because the output dimension of the SVD target is "
                "out_channels * k_h * k_w, which does not match the "
                "(out_channels, out_channels) shape of "
                "covariance_loss_gradient."
            )
        alpha, omega, self.eigenvalues_extension = self._auxiliary_compute_alpha_omega(
            numerical_threshold=numerical_threshold,
            statistical_threshold=statistical_threshold,
            maximum_added_neurons=maximum_added_neurons,
            dtype=dtype,
            use_covariance=use_covariance,
            alpha_zero=alpha_zero,
            omega_zero=omega_zero,
            use_projection=use_projection,
            ignore_singular_values=ignore_singular_values,
            collect_spectra=collect_spectra,
            worst_case_numerical_floor=worst_case_numerical_floor,
            covariance_shrinkage=covariance_shrinkage,
        )

        k = self.eigenvalues_extension.shape[0]
        assert alpha.shape[0] == omega.shape[1] == k, (
            f"alpha and omega should have the same number of added neurons {k}."
            f"but got {alpha.shape} and {omega.shape}."
        )
        assert (
            omega.shape[0]
            == self.out_channels * self.kernel_size[0] * self.kernel_size[1]
        ), "omega should have the same number of output features as the layer."
        assert isinstance(self.previous_module, GrowingModule)

        if self.previous_module.use_bias:
            alpha_weight = alpha[:, :-1]
            alpha_bias = alpha[:, -1]
        else:
            alpha_weight = alpha
            alpha_bias = None

        if isinstance(self.previous_module, LinearGrowingModule):
            raise NotImplementedError("TODO: should we implement Lin -> Conv")
        elif isinstance(self.previous_module, Conv2dGrowingModule):
            alpha_weight = alpha_weight.reshape(
                k,
                self.previous_module.in_channels,
                self.previous_module.kernel_size[0],
                self.previous_module.kernel_size[1],
            )
        elif isinstance(self.previous_module, Conv2dMergeGrowingModule):
            raise NotImplementedError("TODO: implement this: Conv Add -> Conv")
        elif isinstance(self.previous_module, LinearMergeGrowingModule):
            raise NotImplementedError("TODO: should we implement Lin Add -> Conv")
        else:
            raise NotImplementedError

        omega = omega.reshape(
            self.out_channels, self.kernel_size[0], self.kernel_size[1], k
        ).permute(0, 3, 1, 2)

        assert omega.shape == (
            self.out_channels,
            k,
            self.kernel_size[0],
            self.kernel_size[1],
        ), (
            f"omega should have shape ({k}, {self.out_channels}, {self.kernel_size[0]}, "
            f"{self.kernel_size[1]}) but got {omega.shape}."
        )
        assert alpha.shape[0] == k, (
            f"alpha should have shape ({k}, ...) but got {alpha.shape}."
        )

        self.extended_input_layer = self.layer_of_tensor(
            omega,
            bias=(
                torch.zeros(self.out_channels, device=self.device)
                if self.use_bias
                else None
            ),
        )

        if update_previous:
            if isinstance(
                self.previous_module, LinearGrowingModule | Conv2dGrowingModule
            ):
                self.previous_module.extended_output_layer = (
                    self.previous_module.layer_of_tensor(alpha_weight, alpha_bias)
                )
            elif isinstance(
                self.previous_module,
                LinearMergeGrowingModule | Conv2dMergeGrowingModule,
            ):
                raise NotImplementedError("TODO: implement this")
            else:
                raise NotImplementedError(
                    f"The computation of the optimal added parameters is not implemented "
                    f"yet for {type(self.previous_module)} as previous module."
                )

        return alpha_weight, alpha_bias, omega, self.eigenvalues_extension
