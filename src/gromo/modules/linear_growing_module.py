import types
from warnings import warn

import numpy as np
import torch

from gromo.modules.growing_module import GrowingModule, MergeGrowingModule
from gromo.utils.shrinkage import ShrinkageOption
from gromo.utils.tensor_statistic import TensorStatistic
from gromo.utils.tools import KnownThresholdRuleName, ThresholdRule
from gromo.utils.utils import flatten_positions


class LinearMergeGrowingModule(MergeGrowingModule):
    """
    Module to connect multiple linear modules with an merge operation.
    This module does not perform the merge operation, it is done by the user.

    Parameters
    ----------
    post_merge_function : torch.nn.Module
        activation function after the merge, by default torch.nn.Identity()
    previous_modules : list[GrowingModule | MergeGrowingModule] | None
        list of preceding modules, by default None
    next_modules : list[GrowingModule | MergeGrowingModule] | None
        list of succeeding modules, by default None
    allow_growing : bool
        allow growth of the module, by default False
    in_features : int | None
        input features, by default None
    device : torch.device | None
        default device, by default None
    name : str | None
        name of the module, by default None
    """

    def __init__(
        self,
        post_merge_function: torch.nn.Module = torch.nn.Identity(),
        previous_modules: list[GrowingModule | MergeGrowingModule] | None = None,
        next_modules: list[GrowingModule | MergeGrowingModule] | None = None,
        allow_growing: bool = False,
        in_features: int | None = None,
        device: torch.device | None = None,
        name: str | None = None,
    ) -> None:
        self.use_bias = True
        self.total_in_features: int = -1
        self.in_features = in_features
        # TODO: check if we can automatically get the input shape
        super(LinearMergeGrowingModule, self).__init__(
            post_merge_function=post_merge_function,
            previous_modules=previous_modules,
            next_modules=next_modules,
            allow_growing=allow_growing,
            tensor_s_shape=(
                in_features + self.use_bias,
                in_features + self.use_bias,
            ),  # FIXME: +1 for the bias
            device=device,
            name=name,
        )

    @property
    def out_features(self) -> int:
        """Output features. For linear merge layers reduced to input features

        Returns
        -------
        int
            output features
        """
        return self.in_features

    @property
    def input_volume(self) -> int:
        """Expected input volume.  For linear merge layers reduced to input features

        Returns
        -------
        int
            input volume
        """
        return self.in_features

    @property
    def output_volume(self) -> int:
        """Expected output volume. For linear merge layers reduced to input features

        Returns
        -------
        int
            output volume
        """
        return self.in_features

    def set_next_modules(
        self, next_modules: list["MergeGrowingModule | GrowingModule"]
    ) -> None:
        """
        Set the next modules of the current module.

        Parameters
        ----------
        next_modules: list[MergeGrowingModule | GrowingModule]
            list of next modules
        """
        if self.tensor_s is not None and self.tensor_s.samples > 0:
            warn(
                f"You are setting the next modules of {self.name} with a non-empty tensor S."
            )
        self.next_modules = next_modules if next_modules else []
        # self.use_bias = any(module.use_bias for module in self.next_modules)
        assert all(
            modules.in_features == self.out_features for modules in self.next_modules
        ), (
            f"The output features of {self.name} ({self.out_features}) must match the input features of the next modules. Found {[module.in_features for module in self.next_modules]}."
        )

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
        TypeError
            if the previous module is not of type LinearGrowingModule or MergeGrowingModule
        ValueError
            if the input features do not match the output volume of the previous modules
        """
        if self.previous_tensor_s is not None and self.previous_tensor_s.samples > 0:
            warn(
                f"You are setting the previous modules of {self.name} with a non-empty previous tensor S."
            )
        if self.previous_tensor_m is not None and self.previous_tensor_m.samples > 0:
            warn(
                f"You are setting the previous modules of {self.name} with a non-empty previous tensor M."
            )

        self.previous_modules = previous_modules if previous_modules else []
        self.total_in_features = 0
        for module in self.previous_modules:
            if not isinstance(module, (LinearGrowingModule, MergeGrowingModule)):
                raise TypeError(
                    "The previous modules must be LinearGrowingModule instances or MergeGrowingModule)."
                )
            if module.output_volume != self.in_features:
                raise ValueError(
                    "The input features must match the output volume of the previous modules."
                )
            if isinstance(module, LinearGrowingModule):
                self.total_in_features += module.in_features
                self.total_in_features += module.use_bias

        if self.total_in_features > 0:
            self.previous_tensor_s = TensorStatistic(
                (
                    self.total_in_features,
                    self.total_in_features,
                ),
                device=self.device,
                name=f"S[-1]({self.name})",
                update_function=self.compute_previous_s_update,
            )
        else:
            self.previous_tensor_s = None

        if self.total_in_features > 0:
            self.previous_tensor_m = TensorStatistic(
                (self.total_in_features, self.in_features),
                device=self.device,
                name=f"M[-1]({self.name})",
                update_function=self.compute_previous_m_update,
            )
        else:
            self.previous_tensor_m = None

    def construct_full_activity(self) -> torch.Tensor:
        """
        Construct the full activity tensor B from the input of all previous modules.
        B = (B_1, B_2, ..., B_k) in (n, C1 + C2 + ... + Ck) with Ck the number
        of features of the k-th module.
        With B_i = (X_i, 1) in (n, C_i' + 1) if the bias is used.

        Returns
        -------
        torch.Tensor
            full activity tensor
        """
        # TODO: optimize the construction of the full activity tensor
        # the merge module should directly store the full activity tensor
        # and not access it in the previous modules
        assert self.previous_modules, f"No previous modules for {self.name}."
        full_activity = torch.ones(
            (self.previous_modules[0].input.shape[0], self.total_in_features),
            device=self.device,
        )
        current_index = 0
        for (
            module
        ) in self.previous_modules:  # FIXME: what if a previous module is a merge
            if isinstance(module, MergeGrowingModule):
                continue
                # module_input = torch.flatten(module.construct_full_activity(), 1)
            module_input = torch.flatten(module.input, 1)
            module_features = module_input.shape[1]
            full_activity[:, current_index : current_index + module_features] = (
                module_input
            )
            current_index += module_features + int(module.use_bias)
        return full_activity

    def compute_previous_s_update(
        self, position_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, int]:
        """
        Compute the update of the tensor S for the input of all previous modules.
        B: full activity tensor
        S = B^T B

        Parameters
        ----------
        position_mask : torch.Tensor | None
            mask of the valid positions; not supported by merge modules, must be
            None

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
            torch.einsum("ij,ik->jk", full_activity, full_activity),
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
        position_mask : torch.Tensor | None
            mask of the valid positions; not supported by merge modules, must be
            None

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
        # assert self.input.grad is not None, f"No gradient for input for {self.name}."
        # assert self.pre_activity.grad is not None, f"No gradient for pre_activity for {self.name}."
        full_activity = self.construct_full_activity()
        return (
            torch.einsum("ij,ik->jk", full_activity, self.pre_activity.grad),
            self.input.shape[0],
        )

    def compute_s_update(
        self, position_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, int]:
        """
        Compute the update of the tensor S.
        With the input tensor X, the update is U^{j k} = X^{i j} X^{i k}.

        Parameters
        ----------
        position_mask : torch.Tensor | None
            mask of the valid positions; not supported by merge modules, must be
            None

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
        assert self.store_activity, (
            f"The input must be stored to compute the update of S. (error in {self.name})"
        )
        assert self.activity is not None, (
            f"The input must be stored to compute the update of S. (error in {self.name})"
        )
        if self.use_bias:
            # TODO: optimize this : either store directly the extended input or
            #  do manually the computation B^T B = (X^T X & mean(X)^T\\ mean(X) n)
            input_extended = torch.cat(
                (
                    self.activity,
                    torch.ones(self.activity.shape[0], 1, device=self.device),
                ),
                dim=1,
            )
            return (
                torch.einsum("ij,ik->jk", input_extended, input_extended),
                self.activity.shape[0],
            )
        else:
            return (
                torch.einsum("ij,ik->jk", self.activity, self.activity),
                self.activity.shape[0],
            )


class LinearGrowingModule(GrowingModule):
    """LinearGrowingModule is a GrowingModule for a Linear layer.

    Parameters
    ----------
    in_features : int
        input features
    out_features : int
        output features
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
    target_in_features: int | None
        target fan-in size, by default None
    """

    _layer_type = torch.nn.Linear

    def __init__(
        self,
        in_features: int,
        out_features: int,
        use_bias: bool = True,
        post_layer_function: torch.nn.Module = torch.nn.Identity(),
        extended_post_layer_function: torch.nn.Module | None = None,
        previous_module: GrowingModule | MergeGrowingModule | None = None,
        next_module: GrowingModule | MergeGrowingModule | None = None,
        allow_growing: bool = False,
        device: torch.device | None = None,
        name: str | None = None,
        target_in_features: int | None = None,
    ) -> None:
        super(LinearGrowingModule, self).__init__(
            layer=torch.nn.Linear(
                in_features, out_features, bias=use_bias, device=device
            ),
            post_layer_function=post_layer_function,
            extended_post_layer_function=extended_post_layer_function,
            previous_module=previous_module,
            next_module=next_module,
            allow_growing=allow_growing,
            tensor_s_shape=(in_features + use_bias, in_features + use_bias),
            tensor_m_shape=(in_features + use_bias, out_features),
            device=device,
            name=name,
            target_in_neurons=target_in_features,
            initial_in_neurons=in_features,
        )
        self.use_bias = use_bias

        self.layer.forward = types.MethodType(self.__make_safe_forward(), self.layer)

    @property
    def in_features(self) -> int:
        """Fan-in size

        Returns
        -------
        int
            fan-in size
        """
        return self.layer.in_features

    @property
    def in_neurons(self) -> int:
        """Fan-in size

        Returns
        -------
        int
            fan-in size
        """
        return self.layer.in_features

    @property
    def out_features(self) -> int:
        """Fan-out size

        Returns
        -------
        int
            fan-out size
        """
        return self.layer.out_features

    @property
    def input_volume(self) -> int:
        """Expected input volume. For linear layers reduced to input features

        Returns
        -------
        int
            input volume
        """
        return self.layer.in_features

    @property
    def output_volume(self) -> int:
        """Expected output volume. For linear layers reduced to output features

        Returns
        -------
        int
            output volume
        """
        return self.layer.out_features

    # Information functions
    @property
    def input_extended(self) -> torch.Tensor:
        """
        Return the input extended with a column of ones if the bias is used.

        Returns
        -------
        torch.Tensor
            input extended
        """
        if self.use_bias:
            # TODO (optimize this): we could directly store the extended input
            return torch.cat(
                (self.input, torch.ones(*self.input.shape[:-1], 1, device=self.device)),
                dim=-1,
            )
        else:
            return self.input

    def number_of_parameters(self) -> int:
        """
        Return the number of parameters of the layer.

        Returns
        -------
        int
            number of parameters
        """
        return (
            self.layer.in_features * self.layer.out_features
            + self.layer.out_features * self.use_bias
        )

    def __str__(self, verbose: int = 0) -> str:
        if verbose == 0:
            return (
                f"LinearGrowingModule({self.name if self.name else ' '})"
                f"(in_features={self.in_features}, "
                f"out_features={self.out_features}, use_bias={self.use_bias})"
            )
        else:
            return super(LinearGrowingModule, self).__str__(verbose=verbose)

    def __make_safe_forward(self):
        def _forward(lin_self, x: torch.Tensor) -> torch.Tensor:
            if self.in_features == 0:
                n = x.shape[0]
                return torch.zeros(
                    n,
                    self.out_features,
                    device=self.device,
                    requires_grad=True,
                )
            return torch.nn.Linear.forward(lin_self, x)

        return _forward

    # Statistics computation
    def compute_s_update(
        self, position_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, int]:
        """
        Compute the update of the tensor S.
        With the input tensor B, the update is U^{j k} = B^{i j} B^{i k}.

        Parameters
        ----------
        position_mask : torch.Tensor | None
            mask of the valid positions, of shape ``input.shape[:-1]``, e.g.
            (N, R) for an input of shape (N, R, d); a non-zero entry marks a valid
            position. The sum runs over the valid positions only, but the sample
            count stays the number of sequences N. Ignored for 2-D inputs. None,
            by default, uses every position.

        Returns
        -------
        torch.Tensor
            update of the tensor S
        int
            number of samples used to compute the update
        """
        assert self.store_input, (
            f"The input must be stored to compute the update of S. (error in {self.name})"
        )
        assert self.input is not None, (
            f"The input must be stored to compute the update of S. (error in {self.name})"
        )
        input_flat = flatten_positions(self.input_extended, position_mask)
        return (
            torch.einsum("ij,ik->jk", input_flat, input_flat),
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
        position_mask : torch.Tensor | None
            mask of the valid positions, of shape ``input.shape[:-1]``, e.g.
            (N, R) for an input of shape (N, R, d); a non-zero entry marks a valid
            position. The sum runs over the valid positions only, but the sample
            count stays the number of sequences N. Ignored for 2-D inputs. None,
            by default, uses every position.

        Returns
        -------
        torch.Tensor
            update of the tensor M
        int
            number of samples used to compute the update
        """
        if desired_activation is None:
            desired_activation = self.pre_activity.grad
        assert desired_activation is not None
        return (
            torch.einsum(
                "ij,ik->jk",
                flatten_positions(self.input_extended, position_mask),
                flatten_positions(desired_activation, position_mask),
            ),
            self.input.shape[0],
        )

    def compute_m_prev_update(
        self,
        desired_activation: torch.Tensor | None = None,
        position_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, int]:
        """
        Compute the update of the tensor M_{-2} := B[-2]^T dA .

        Parameters
        ----------
        desired_activation: torch.Tensor | None
            desired variation direction of the output  of the layer
        position_mask : torch.Tensor | None
            mask of the valid positions, of shape ``input.shape[:-1]``, e.g.
            (N, R) for an input of shape (N, R, d); a non-zero entry marks a valid
            position. The sum runs over the valid positions only, but the sample
            count stays the number of sequences N. Ignored for 2-D inputs. None,
            by default, uses every position. Not supported when the previous
            module is a LinearMergeGrowingModule.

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
            if the previous module is not of type LinearGrowingModule or
            LinearMergeGrowingModule, or if a position mask is given with a
            LinearMergeGrowingModule as previous module
        """
        if desired_activation is None:
            desired_activation = self.pre_activity.grad
        assert desired_activation is not None
        if self.previous_module is None:
            raise ValueError(
                f"No previous module for {self.name}. Thus M_{-2} is not defined."
            )
        elif isinstance(self.previous_module, LinearGrowingModule):
            return (
                torch.einsum(
                    "ij,ik->jk",
                    flatten_positions(self.previous_module.input_extended, position_mask),
                    flatten_positions(desired_activation, position_mask),
                ),
                desired_activation.size(0),
            )
        elif isinstance(self.previous_module, LinearMergeGrowingModule):
            if position_mask is not None:
                raise NotImplementedError(
                    f"The position mask is not supported with a "
                    f"LinearMergeGrowingModule as previous module. (error in {self.name})"
                )
            if self.previous_module.number_of_successors > 1:
                warn("The previous module has multiple successors.")
            return (
                torch.einsum(
                    "ij,ik->jk",
                    self.previous_module.construct_full_activity(),
                    desired_activation,
                ),
                desired_activation.size(0),
            )
        else:
            raise NotImplementedError(
                f"The computation of M_{-2} is not implemented yet "
                f"for {type(self.previous_module)} as previous module."
            )

    def compute_cross_covariance_update(
        self, position_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, int]:
        """
        Compute the update of the tensor P := B[-2]^T B[-1] .

        Parameters
        ----------
        position_mask : torch.Tensor | None
            mask of the valid positions, of shape ``input.shape[:-1]``, e.g.
            (N, R) for an input of shape (N, R, d); a non-zero entry marks a valid
            position. The sum runs over the valid positions only, but the sample
            count stays the number of sequences N. Ignored for 2-D inputs. None,
            by default, uses every position. Not supported when the previous
            module is a LinearMergeGrowingModule.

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
            if the previous module is not of type LinearGrowingModule or
            LinearMergeGrowingModule, or if a position mask is given with a
            LinearMergeGrowingModule as previous module
        """
        if self.previous_module is None:
            raise ValueError(
                f"No previous module for {self.name}. Thus P is not defined."
            )
        elif isinstance(self.previous_module, LinearGrowingModule):
            return (
                torch.einsum(
                    "ij,ik->jk",
                    flatten_positions(self.previous_module.input_extended, position_mask),
                    flatten_positions(self.input_extended, position_mask),
                ),
                self.input.shape[0],
            )
        elif isinstance(self.previous_module, LinearMergeGrowingModule):
            if position_mask is not None:
                raise NotImplementedError(
                    f"The position mask is not supported with a "
                    f"LinearMergeGrowingModule as previous module. (error in {self.name})"
                )
            return (
                torch.einsum(
                    "ij,ik->jk",
                    self.previous_module.construct_full_activity(),
                    self.input,
                ),
                self.input.shape[0],
            )
        else:
            raise NotImplementedError(
                f"The computation of P is not implemented yet "
                f"for {type(self.previous_module)} as previous module."
            )

    def compute_covariance_loss_gradient_update(
        self, position_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, int]:
        """
        Compute the update of the empirical Fisher / gradient covariance
        :math:`E_s := dA^T dA` on the output-channel axis.

        Parameters
        ----------
        position_mask : torch.Tensor | None
            mask of the valid positions, of shape ``input.shape[:-1]``, e.g.
            (N, R) for an input of shape (N, R, d); a non-zero entry marks a valid
            position. The sum runs over the valid positions only, but the sample
            count stays the number of sequences N. Ignored for 2-D inputs. None,
            by default, uses every position.

        Returns
        -------
        torch.Tensor
            update of the gradient covariance, shape (out_features, out_features)
        int
            number of samples used to compute the update
        """
        assert self.store_pre_activity, (
            f"The pre-activity must be stored to compute the update of the "
            f"gradient covariance. (error in {self.name})"
        )
        desired_activation = self.pre_activity.grad
        assert desired_activation is not None, (
            f"The gradient of the pre-activity must be available to compute "
            f"the update of the gradient covariance. (error in {self.name})"
        )
        flat = flatten_positions(desired_activation, position_mask)
        return (
            torch.einsum("ij,ik->jk", flat, flat),
            desired_activation.shape[0],
        )

    def compute_n_update(self) -> tuple[torch.Tensor, int]:
        """
        Compute the update of the tensor N.
        With the input tensor X and V[+1] the projected desired update at the next layer
        (V[+1] = dL/dA[+1] - dW[+1]* B), the update is U^{j k} = X^{i j} V[+1]^{i k}.

        Returns
        -------
        torch.Tensor
            update of the tensor N
        int
            number of samples used to compute the update

        Raises
        ------
        TypeError
            if the next module is not of type LinearGrowingModule
        """
        if isinstance(self.next_module, LinearGrowingModule):
            return (
                torch.einsum(
                    "ij,ik->jk",
                    torch.flatten(self.input, 0, -2),
                    torch.flatten(
                        self.next_module.projected_v_goal(self.next_module.input), 0, -2
                    ),
                ),
                int(torch.tensor(self.input.shape[:-1]).prod().int().item()),
            )
        else:
            raise TypeError("The next module must be a LinearGrowingModule.")

    @property
    def tensor_n(self) -> torch.Tensor:
        """
        Compute the tensor N for the layer with the current M_{-2}, P and optimal delta.

        Returns
        -------
        torch.Tensor
            N
        """
        assert len(self.tensor_m_prev().shape) == 2, (
            f"The shape of M_-2 should be (out_features, in_features) but "
            f"got {self.tensor_m_prev().shape}."
        )
        assert len(self.cross_covariance().shape) == 2, (
            f"The shape of C should be (in_features, in_features) but "
            f"got {self.cross_covariance().shape}."
        )
        assert self.delta_raw is not None, (
            f"The optimal delta should be computed before computing N for {self.name}."
        )
        assert len(self.delta_raw.shape) == 2, (
            f"The shape of the optimal delta should be (out_features, in_features) but "
            f"got {self.optimal_delta().shape}."
        )
        assert self.tensor_m_prev().shape[1] == self.out_features, (
            f"The number of output features of M_-2 should be equal to the number of"
            f"output features of the layer but "
            f"got {self.tensor_m_prev().shape[1]} and {self.out_features}."
        )
        assert self.cross_covariance().shape[1] == self.in_features + self.use_bias, (
            f"The number of input features of P should be equal to the number of input "
            f"features of the layer but got {self.cross_covariance().shape[1]} "
            f"and {self.in_features + self.use_bias}."
            f"{self.name=}, {self.cross_covariance().shape=}"
        )
        return -self.tensor_m_prev() + self.cross_covariance() @ self.delta_raw.T

    # Layer edition
    def layer_of_tensor(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        force_bias: bool = True,
    ) -> torch.nn.Linear:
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
        torch.nn.Linear
            layer with the same characteristics
        """
        if force_bias:
            assert self.use_bias is (bias is not None), (
                f"The new layer should have a bias ({bias is not None=}) if and only if "
                f"the main layer bias ({self.use_bias =}) is not None."
            )
        new_layer = torch.nn.Linear(
            weight.shape[1], weight.shape[0], bias=(bias is not None), device=self.device
        )
        new_layer.weight = torch.nn.Parameter(weight)
        if bias is not None:
            new_layer.bias = torch.nn.Parameter(bias)
        return new_layer

    def add_parameters(  # type: ignore
        self,
        matrix_extension: torch.Tensor | None,
        bias_extension: torch.Tensor | None,
        added_in_features: int = 0,
        added_out_features: int = 0,
    ) -> None:
        """
        Add new parameters to the layer.

        Parameters
        ----------
        matrix_extension: torch.Tensor | None
            extension of the weight matrix of the layer if None,
            the layer is extended with zeros
            should be of shape:
            - (out_features, added_in_features) if added_in_features > 0
            - (added_out_features, in_features) if added_out_features > 0
        bias_extension: torch.Tensor | None
            extension of the bias vector of the layer
            shape (added_out_features,)
            if None the layer is extended with zeros
        added_in_features: int
            number of input features added if None, the number of input
            features is not changed, by default 0
        added_out_features: int
            number of output features added if None, the number of output
            features is not changed, by default 0

        Raises
        ------
        AssertionError
            if we try to add input and output features at the same time
        """
        if (added_in_features > 0) and (added_out_features > 0):
            raise AssertionError("Cannot add input and output features at the same time")
        if added_in_features > 0:
            if matrix_extension is None:
                matrix_extension = torch.zeros(
                    self.out_features, added_in_features, device=self.device
                )
            else:
                assert matrix_extension.shape == (self.out_features, added_in_features), (
                    f"matrix_extension should have shape "
                    f"{(self.out_features, added_in_features)}, "
                    f"but got {matrix_extension.shape}"
                )
            self.layer_in_extension(
                weight=matrix_extension,
            )

        if added_out_features > 0:
            if matrix_extension is None:
                matrix_extension = torch.zeros(
                    added_out_features, self.in_features, device=self.device
                )
            else:
                assert matrix_extension.shape == (added_out_features, self.in_features), (
                    f"matrix_extension should have shape "
                    f"{(added_out_features, self.in_features)}, "
                    f"but got {matrix_extension.shape}"
                )
            if bias_extension is None:
                bias_extension = torch.zeros(added_out_features, device=self.device)
            else:
                assert bias_extension.shape == (added_out_features,), (
                    f"bias_extension should have shape {(added_out_features,)}, "
                    f"but got {bias_extension.shape}"
                )

            self.layer_out_extension(
                matrix_extension,
                bias=bias_extension,
            )

        warn(
            f"The size of {self.name} has been changed to "
            f"({self.in_features}, {self.out_features}) but it is up to the user"
            f" to change the connected layers."
        )

    def layer_in_extension(self, weight: torch.Tensor) -> None:
        """
        Extend the layer with the parameters of layer assuming
        that the input of the layer is extended but not the output.

        Parameters
        ----------
        weight: torch.Tensor
            weight of the extension of shape (out_features, K)
        """
        assert weight.shape[0] == self.out_features, (
            f"{weight.shape[0]=} should be equal to {self.out_features=}"
        )
        self.layer = self.layer_of_tensor(
            weight=torch.cat((self.weight, weight), dim=1), bias=self.bias
        )

        self._tensor_s = self._new_tensor_s()
        self.tensor_m = TensorStatistic(
            (self.in_features + self.use_bias, self.out_features),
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
            weight of the extension with shape (K, in_features)
        bias: torch.Tensor | None
            bias of the extension if needed with shape (K)
        """
        assert weight.shape[1] == self.in_features, (
            f"{weight.shape[1]=} should be equal to {self.in_features=}"
        )
        assert bias is None or bias.shape[0] == weight.shape[0], (
            f"{bias.shape[0]=} should be equal to {weight.shape[0]=}"
        )
        assert not self.use_bias or bias is not None, (
            f"The bias of the extension should be provided because the layer {self.name} has a bias"
        )

        if self.use_bias:
            assert bias is not None, (
                f"The bias of the extension should be provided because the layer {self.name} has a bias"
            )
            self.layer = self.layer_of_tensor(
                weight=torch.cat((self.weight, weight), dim=0),
                bias=torch.cat((self.layer.bias, bias), dim=0),
            )
        else:
            self.layer = self.layer_of_tensor(
                weight=torch.cat((self.weight, weight), dim=0), bias=None
            )

        self.tensor_m = TensorStatistic(
            (self.in_features + self.use_bias, self.out_features),
            update_function=self.compute_m_update,
            name=self.tensor_m.name,
        )

    # Optimal update computation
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
            threshold to consider an eigenvalue as zero in the square root of the inverse of S.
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
            ``fisher_shrinkage``. Only has an effect when ``use_covariance`` is
            True.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]
            optimal added weights alpha weights, alpha bias, omega and eigenvalues lambda

        Raises
        ------
        ValueError
            if there is no previous module
        NotImplementedError
            if the previous module is not of type LinearGrowingModule
        """
        if self.previous_module is None:
            raise ValueError(
                f"No previous module for {self.name}. Thus the optimal added parameters cannot be computed."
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
            use_fisher=use_fisher,
            fisher_shrinkage=fisher_shrinkage,
            collect_spectra=collect_spectra,
            worst_case_numerical_floor=worst_case_numerical_floor,
            covariance_shrinkage=covariance_shrinkage,
        )
        k = self.eigenvalues_extension.shape[0]
        assert alpha.shape[0] == omega.shape[1], (
            f"alpha and omega should have the same number of added neurons."
            f"but got {alpha.shape} and {omega.shape}."
        )
        assert omega.shape[0] == self.out_features, (
            f"omega should have the same number of output features ({omega.shape[0]}) as the layer ({self.out_features})."
        )
        assert omega.shape == (
            self.out_features,
            k,
        ), f"omega should have shape {(self.out_features, k)}, but got {omega.shape}"

        if self.previous_module.use_bias:
            alpha_weight = alpha[:, :-1]
            alpha_bias = alpha[:, -1]
        else:
            alpha_weight = alpha
            alpha_bias = None

        self.extended_input_layer = self.layer_of_tensor(
            omega,
            bias=(
                torch.zeros(self.out_features, device=self.device)
                if self.use_bias
                else None
            ),
        )

        if update_previous:
            if isinstance(self.previous_module, LinearGrowingModule):
                self.previous_module.extended_output_layer = (
                    self.previous_module.layer_of_tensor(alpha_weight, alpha_bias)
                )
            elif isinstance(self.previous_module, LinearMergeGrowingModule):
                raise NotImplementedError
            else:
                raise NotImplementedError(
                    f"The computation of the optimal added parameters is not implemented "
                    f"yet for {type(self.previous_module)} as previous module."
                )

        return alpha_weight, alpha_bias, omega, self.eigenvalues_extension

    def get_fan_in_from_layer(  # type: ignore
        self, layer: torch.nn.Linear | None = None, num_neurons: int | None = None
    ) -> int:
        """
        Get the fan_in (number of input features) from a given layer
            or from a given number of neurons.

        Parameters
        ----------
        layer: torch.nn.Linear | None
            layer to get the fan_in from
        num_neurons: int | None
            number of neurons in the layer

        Returns
        -------
        int
            fan_in of the layer
        """
        if layer is not None:
            assert isinstance(layer, torch.nn.Linear), (
                f"The layer should be a torch.nn.Linear but got {type(layer)}."
            )
            return layer.in_features
        else:
            assert num_neurons is not None, (
                "Either layer or num_neurons should be provided."
            )
            return num_neurons

    def create_layer_in_extension(self, extension_size: int) -> None:
        """
        Create the layer input extension of given size.

        Parameters
        ----------
        extension_size: int
            size of the extension to create
        """
        # Create a linear layer for input extension
        self.extended_input_layer = torch.nn.Linear(
            extension_size, self.out_features, bias=False, device=self.device
        )

    def create_layer_out_extension(self, extension_size: int) -> None:
        """
        Create the layer output extension of given size.

        Parameters
        ----------
        extension_size: int
            size of the extension to create
        """
        # Create a linear layer for output extension
        self.extended_output_layer = torch.nn.Linear(
            self.in_features, extension_size, bias=self.use_bias, device=self.device
        )

    @torch.no_grad()
    def prune_layer_in(self, indices_to_remove: np.ndarray | list[int]) -> None:
        """
        Shrink ``self.layer`` by dropping the given input columns of its weight.

        Bias is unchanged (bias dim = out_features).

        Parameters
        ----------
        indices_to_remove : np.ndarray | list[int]
            Column indices in ``self.layer.weight`` to drop.
            Validated by ``check_prune_indices``, which raises TypeError,
            IndexError or ValueError.
        """
        self._prune_layer(indices_to_remove, dim=1, size_name="in_features")

    @torch.no_grad()
    def prune_layer_out(self, indices_to_remove: np.ndarray | list[int]) -> None:
        """
        Shrink ``self.layer`` by dropping the given output rows of its weight
        (and the matching bias entries, if any).

        Parameters
        ----------
        indices_to_remove : np.ndarray | list[int]
            Row indices in ``self.layer.weight`` to drop.
            Validated by ``check_prune_indices``, which raises TypeError,
            IndexError or ValueError.
        """
        self._prune_layer(indices_to_remove, dim=0, size_name="out_features")
