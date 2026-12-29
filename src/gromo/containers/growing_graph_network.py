import copy
import operator
import warnings
from typing import Any, Callable, Iterator, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as func
from torch.utils.data import DataLoader

from gromo.containers.growing_container import GrowingContainer
from gromo.containers.growing_dag import (
    Expansion,
    ExpansionType,
    GrowingDAG,
    InterMergeExpansion,
)
from gromo.modules.conv2d_growing_module import (
    Conv2dGrowingModule,
)
from gromo.modules.linear_growing_module import (
    LinearGrowingModule,
    LinearMergeGrowingModule,
)
from gromo.utils.disk_dataset import MemMapDataset
from gromo.utils.tools import lecun_normal_
from gromo.utils.utils import (
    line_search,
    mini_batch_gradient_descent,
)


class GrowingGraphNetwork(GrowingContainer):
    """Growing DAG Network

    Parameters
    ----------
    in_features : int
        size of input features
    out_features : int
        size of output dimension
    loss_fn : torch.nn.Module
        loss function
    neurons : int
        default number of neurons to add at each step, by default 20
    neuron_epochs : int
        number of epochs to train the new neurons for, by default 100
    neuron_lrate : float
        learning rate used when training the new neurons, by default 1e-3
    neuron_batch_size : int
        batch size used when training the new neurons, by default 256
    use_bias : bool
        automatically use bias in the layers, by default True
    use_layer_norm : bool
        use layer normalization on the last layer, by default False
    layer_type : str
        the type of the layers used to choose between "linear" and "convolution", by default "linear"
    name : str
        name of the growing dag, by default ""
    input_shape : tuple[int, int] | None
        the expected shape of the input excluding batch size and channels, by default None
    device : str | None
        default device, by default None
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        loss_fn: torch.nn.Module,
        neurons: int = 20,
        neuron_epochs: int = 100,
        neuron_lrate: float = 1e-3,
        neuron_batch_size: int = 256,
        use_bias: bool = True,
        use_layer_norm: bool = False,
        layer_type: str = "linear",
        name: str = "",
        input_shape: tuple[int, int] | None = None,
        device: str | None = None,
    ) -> None:
        super(GrowingGraphNetwork, self).__init__(
            in_features=in_features,
            out_features=out_features,
            device=device,
        )
        self.use_bias = use_bias
        self.use_layer_norm = use_layer_norm
        self.layer_type = layer_type
        self._name = name
        self.input_shape = input_shape

        # Neuron addition
        self.neurons = neurons
        self.neuron_epochs = neuron_epochs
        self.neuron_lrate = neuron_lrate
        self.neuron_batch_size = neuron_batch_size

        self.global_step = 0
        self.global_epoch = 0
        self.loss_fn = loss_fn

        self.reset_network()
        self.set_growing_layers()

    def set_growing_layers(self):
        """
        Reference all growable layers of the model in the _growing_layers private attribute.
        """
        self._growing_layers.append(self.dag)

    def init_computation(self, accumulation_dtype: torch.dtype | None = None) -> None:
        """Initialize statistics computations for growth procedure

        Parameters
        ----------
        accumulation_dtype : torch.dtype | None
            dtype of the running sums of the statistics (see `TensorStatistic.init`);
            None sums in the dtype of the updates
        """
        self.dag.init_computation(accumulation_dtype)

    def update_computation(
        self,
        update_covariance_loss_gradient: bool = True,
        position_mask: torch.Tensor | None = None,
    ):
        """Update statistics computations for growth procedure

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
        self.dag.update_computation(
            update_covariance_loss_gradient=update_covariance_loss_gradient,
            position_mask=position_mask,
        )

    def reset_computation(self):
        """Reset statistics computations for growth procedure"""
        self.dag.reset_computation()

    def compute_optimal_delta(
        self,
        update: bool = True,
        return_deltas: bool = False,
        force_pseudo_inverse: bool = False,
        worst_case_numerical_floor: bool = True,
    ):
        """Compute optimal delta for growth procedure

        Parameters
        ----------
        update : bool
            update the optimal delta layer attribute and the first order decrease, by default True
        return_deltas: bool
            placeholder argument as this function does not return anything
        force_pseudo_inverse : bool
            use the pseudo-inverse to compute the optimal delta even if the
            matrix is invertible, by default False
        worst_case_numerical_floor : bool
            whether the numerical floor of the pseudo-inverses includes its
            worst-case term (see `optimal_delta`), by default True
        """
        self.dag.compute_optimal_delta(
            update=update,
            return_deltas=return_deltas,
            force_pseudo_inverse=force_pseudo_inverse,
            worst_case_numerical_floor=worst_case_numerical_floor,
        )

    def delete_update(self) -> None:
        """Delete tensor updates"""
        self.dag.delete_update()

    def update_size(self) -> None:
        """Update the sizes of the layers and the input and output features of the graph"""
        super().update_size()
        self.dag.update_size()
        self.in_features = self.dag.nodes[self.dag.root]["size"]
        self.out_features = self.dag.nodes[self.dag.end]["size"]

    def init_empty_graph(self) -> None:
        """Create empty DAG with start and end nodes"""
        self.dag = GrowingDAG(
            in_features=self.in_features,
            out_features=self.out_features,
            neurons=self.neurons,
            use_bias=self.use_bias,
            use_layer_norm=self.use_layer_norm,
            default_layer_type=self.layer_type,
            name=self._name,
            input_shape=self.input_shape,
            device=self.device,
        )

    def reset_network(self) -> None:
        """Reset graph to empty"""
        self.init_empty_graph()
        self.global_step = 0
        self.global_epoch = 0
        self.growth_history = {}

    def block_forward(
        self,
        layer_fn: Callable,
        alpha: torch.Tensor,
        omega: torch.Tensor,
        bias: torch.Tensor,
        x: torch.Tensor,
        sigma: nn.Module,
        **kwargs: Any,
    ) -> torch.Tensor:
        """
        Output of block connection with specific weights
        Calculates A = omega*sigma(alpha*x + b)

        Parameters
        ----------
        layer_fn : Callable
            functional operation either `torch.nn.functional.linear` or `torch.nn.functional.conv2d`
        alpha : torch.Tensor
            alpha input weights (new_neurons, in_features) or (new_channels, in_channels, *kernel_size)
        omega : torch.Tensor
            omega output weights (out_features, new_neurons) or (out_channels, new_channels, *kernel_size)
        bias : torch.Tensor
            bias of input layer (new_neurons,) or (new_channels,)
        x : torch.Tensor
            input vector (*in_features, batch_size)
        sigma : nn.Module
            activation function
        **kwargs : Any

        Returns
        -------
        torch.Tensor
            pre-activity of new connection block (*out_features, batch_size)
        """
        bias = bias.sum(dim=1).view(-1)
        hidden = sigma(layer_fn(x, alpha, bias=bias, **kwargs))
        out = layer_fn(hidden, omega, bias=None, **kwargs)
        return out

    def bottleneck_loss(
        self, activity: torch.Tensor, bottleneck: torch.Tensor
    ) -> torch.Tensor:
        """Loss of new weights with respect to the expressivity bottleneck

        Parameters
        ----------
        activity : torch.Tensor
            updated pre-activity of connection
        bottleneck : torch.Tensor
            expressivity bottleneck

        Returns
        -------
        torch.Tensor
            norm of loss
        """
        # If activity has extra trailing singleton dims like (b, c, 1, 1)
        if activity.dim() == bottleneck.dim() + 2 and activity.shape[2:] == (1, 1):
            activity = activity.squeeze(-1).squeeze(-1)
        # loss = activity + bottleneck  # + 0.001 * torch.sum(activity**2)
        # return (loss**2).sum() / loss.numel()
        eps = 1e-8
        scalar_product = torch.einsum("b...,b...->b", activity, bottleneck)
        act_norm = torch.einsum("b...,b...->b", activity, activity)
        return scalar_product.mean() / torch.sqrt((act_norm.mean() + eps))

    def bi_level_bottleneck_optimization(
        self,
        alpha: torch.Tensor,
        omega: torch.Tensor,
        bias: torch.Tensor,
        B: torch.Tensor | str,
        sigma: nn.Module,
        bottleneck: torch.Tensor | str,
        input_keys: list[str],
        target_keys: list[str],
        linear: bool = True,
        operation_args: dict = {},
        verbose: bool = True,
    ) -> list[float]:
        """Bi-level optimization of new weights block with respect to the expressivity bottleneck
        # Calculates f = ||A - bottleneck||^2

        Parameters
        ----------
        alpha : torch.Tensor
            alpha input weights (neurons, in_features)
        omega : torch.Tensor
            omega output weights (out_features, neurons)
        bias : torch.Tensor
            bias of input layer (neurons,)
        B : torch.Tensor | str
            input vector (batch_size, in_features) or input file name
        sigma : nn.Module
            activation function
        bottleneck : torch.Tensor | str
            expressivity bottleneck on the output of the block or file name
        input_keys: list[str]
            input keys for lazy loading dataset
        target_keys: list[str]
            target keys for lazy loading dataset
        linear : bool
            if the functions are linear or convolution, by default True
        operation_args : dict
            extra arguments for convolution, for example 'padding', by default {}
        verbose : bool
            print info, by default True

        Returns
        -------
        list[float]
            evolution of bottleneck loss over training of the block
        """

        def forward_fn(x):
            return self.block_forward(
                layer_fn=func.linear if linear else func.conv2d,
                alpha=alpha,
                omega=omega,
                bias=bias,
                x=x,
                sigma=sigma,
                **operation_args if not linear else {},
            )

        loss_history, _ = mini_batch_gradient_descent(
            model=forward_fn,
            parameters=[alpha, omega, bias],
            cost_fn=self.bottleneck_loss,
            X=B,
            Y=bottleneck,
            x_keys=input_keys,
            y_keys=target_keys,
            batch_size=self.neuron_batch_size,
            lrate=self.neuron_lrate,
            max_epochs=self.neuron_epochs,
            fast=True,
            verbose=verbose,
        )

        return loss_history

    def joint_bottleneck_optimization(
        self,
        activity: torch.Tensor,
        existing_activity: torch.Tensor,
        desired_update: torch.Tensor,
    ) -> float:
        """Joint optimization of new and existing weights with respect to the expressivity bottleneck
        Calculates f = ||A + dW*B - dLoss/dA||^2

        Parameters
        ----------
        activity : torch.Tensor
            input tensor
        existing_activity : torch.Tensor
            current output
        desired_update : torch.Tensor
            desired update

        Returns
        -------
        float
            bottleneck loss

        Raises
        ------
        NotImplementedError
            abstract method
        """
        # TODO
        raise NotImplementedError("Joint optimization of weights is not implemented yet!")

    def expand_node(
        self,
        expansion: Expansion,
        bottlenecks: dict[str, torch.Tensor] | str,
        activities: dict[str, torch.Tensor] | str,
        neuron_selection_threshold: float = -np.inf,
        verbose: bool = True,
    ) -> list:
        """Increase block dimension by expanding node with more neurons
        Increase output size of incoming layers and input size of outgoing layers
        Train new neurons to minimize the expressivity bottleneck

        Parameters
        ----------
        expansion : Expansion
            object with expansion information
        bottlenecks : dict[str, torch.Tensor] | str
            dictionary with node names as keys and their calculated bottleneck tensors as values
        activities : dict[str, torch.Tensor] | str
            dictionary with node names as keys and their pre-activity tensors as values
        neuron_selection_threshold : float
            select neurons based on first order improvement threshold, by default -inf
        verbose : bool
            print info, by default True

        Returns
        -------
        list
            bottleneck loss history

        Raises
        ------
        TypeError
            if bottleneck and activities do not have the same type
        ValueError
            if bottleneck and activities are of type str and there are no previous or next modules
        """
        node_module = self.dag.get_node_module(expansion.expanding_node)
        linear_alpha_layer = isinstance(node_module, LinearMergeGrowingModule)
        if isinstance(expansion, InterMergeExpansion):
            prev_node_modules = expansion.previous_nodes
            next_node_modules = expansion.next_nodes
            # Assumes only one next module
            adjacent_node_module = node_module.next_modules[
                0
            ]  # TODO: iterate to find index
            assert adjacent_node_module._name == expansion.adjacent_expanding_node
            linear_omega_layer = isinstance(
                adjacent_node_module, LinearMergeGrowingModule
            )
        elif isinstance(expansion, Expansion):
            prev_node_modules = self.dag.get_node_modules(expansion.previous_nodes)
            next_node_modules = self.dag.get_node_modules(expansion.next_nodes)
            linear_omega_layer = linear_alpha_layer

        if type(bottlenecks) is not type(activities):
            raise TypeError(
                f"Bottleneck and activities variables should have the same type. Got {type(bottlenecks)=} and {type(activities)=}"
            )

        bottleneck_keys, input_x_keys = [], []
        if isinstance(bottlenecks, str):
            assert isinstance(activities, str)
            bottleneck = bottlenecks
            input_x = activities
            for next_node_module in next_node_modules:
                bottleneck_keys.append(next_node_module._name)
            for prev_node_module in prev_node_modules:
                input_x_keys.append(prev_node_module._name)
        elif isinstance(bottlenecks, dict):
            assert isinstance(activities, dict)
            bottleneck, input_x = [], []
            for next_node_module in next_node_modules:
                assert next_node_module._name is not None
                bottleneck.append(bottlenecks[next_node_module._name])
            bottleneck = torch.cat(bottleneck, dim=1)  # (batch_size, total_out_features)
            for prev_node_module in prev_node_modules:
                assert prev_node_module._name is not None
                input_x.append(activities[prev_node_module._name])
            input_x = torch.cat(input_x, dim=1)  # (batch_size, total_in_features)
        else:
            raise TypeError(
                f"Inappropriate type for `bottlenecks` variable. Expected dict[str, torch.Tensor] or str. Got {type(bottleneck_keys)}"
            )

        total_in_features = sum(
            [
                edge.in_features
                if isinstance(edge, LinearGrowingModule)
                else edge.in_channels
                for edge in expansion.in_edges
            ]
        )  # type: ignore
        total_out_features = sum(
            [
                edge.out_features
                if isinstance(edge, LinearGrowingModule)
                else edge.out_channels
                for edge in expansion.out_edges
            ]
        )  # type: ignore
        in_edges = sum(int(edge.use_bias) for edge in expansion.in_edges)  # type:ignore

        # Initialize alpha and omega weights
        if linear_alpha_layer:
            alpha = torch.rand((self.neurons, total_in_features), device=self.device)
        else:
            alpha = torch.rand(
                (self.neurons, total_in_features, *node_module.kernel_size),
                device=self.device,
            )
        if linear_omega_layer and linear_alpha_layer:
            omega = torch.rand((total_out_features, self.neurons), device=self.device)
        elif linear_omega_layer:
            omega = torch.rand(
                (total_out_features, self.neurons, 1, 1), device=self.device
            )
        else:
            omega = torch.rand(
                (total_out_features, self.neurons, *node_module.kernel_size),
                device=self.device,
            )
        bias = torch.rand((self.neurons, in_edges), device=self.device)
        lecun_normal_(alpha)
        lecun_normal_(omega)
        nn.init.zeros_(bias)
        alpha = alpha.detach().clone().requires_grad_()
        omega = omega.detach().clone().requires_grad_()
        bias = bias.detach().clone().requires_grad_()
        sigma = copy.copy(node_module.post_merge_function)
        if isinstance(sigma, torch.nn.Sequential):
            for i, module in enumerate(sigma):
                if hasattr(module, "grow"):
                    sigma[i] = torch.nn.Identity()
        elif hasattr(sigma, "grow"):
            sigma = torch.nn.Identity()

        # Gradient descent on bottleneck
        # [bi-level]  loss = edge_weight - bottleneck
        # [joint opt] loss = edge_weight + possible updates - desired_update
        loss_history = self.bi_level_bottleneck_optimization(
            alpha=alpha,
            omega=omega,
            bias=bias,
            B=input_x,
            sigma=sigma,
            bottleneck=bottleneck,
            input_keys=input_x_keys,
            target_keys=bottleneck_keys,
            linear=linear_alpha_layer,
            operation_args={
                "padding": "same",
            },
            verbose=verbose,
        )

        # Compute activity update
        if isinstance(input_x, str):
            assert isinstance(bottleneck, str)
            if len(input_x_keys) <= 0 or len(bottleneck_keys) <= 0:
                raise ValueError(
                    "At least one key is required for activities and bottleneck"
                )
            dataset = MemMapDataset(input_x, bottleneck, input_x_keys, bottleneck_keys)
        elif isinstance(input_x, torch.Tensor):
            assert isinstance(bottleneck, torch.Tensor)
            dataset = torch.utils.data.TensorDataset(input_x, bottleneck)
        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=self.neuron_batch_size, shuffle=False
        )

        layer_fn = func.linear if linear_alpha_layer else func.conv2d
        op_args = {"padding": "same"} if not linear_alpha_layer else {}
        bias_1d = bias.detach().sum(dim=1).view(-1)

        with torch.no_grad():
            all_h = torch.empty(0)  # hidden activations after sigma(alpha), before omega
            new_block_output = torch.empty(0)
            target = torch.empty(0)
            for x, y in dataloader:
                x = x.to(self.device)
                h = node_module.post_merge_function(
                    layer_fn(x, alpha, bias=bias_1d, **op_args)
                )
                out = layer_fn(h, omega, bias=None, **op_args)
                all_h = torch.cat((all_h, h.cpu()))
                new_block_output = torch.cat((new_block_output, out.cpu()))
                target = torch.cat((target, y.cpu()))
        expansion.metrics["block_output"] = {}

        # Compute per-neuron first-order improvement (FOI).
        # FOI_k = -<target, contribution of neuron k to block output>
        # Backpropagate target through omega to get a gradient in neuron-space (grad_h),
        # then FOI_k = -(h * grad_h)[..., k].sum(spatial).mean(batch).
        with torch.no_grad():
            if linear_alpha_layer:
                # omega: (out_features, neurons), target: (batch, out_features)
                # grad_h[b, k] = sum_j target[b, j] * omega[j, k]
                grad_h = torch.mm(target, omega.detach().cpu())  # (batch, neurons)
                neuron_foi = -(all_h * grad_h).mean(dim=0)  # (neurons,)
            else:
                # omega: (out_channels, neurons, kh, kw), target: (batch, out_channels, H, W)
                # conv_transpose2d is the adjoint of conv2d, giving grad in neuron-space
                if target.dim() == 2:
                    target = target.unsqueeze(-1).unsqueeze(-1)
                pad = tuple(k // 2 for k in omega.shape[2:])
                grad_h = func.conv_transpose2d(
                    target.to(self.device), omega.detach(), padding=pad
                ).cpu()  # (batch, neurons, H, W)
                neuron_foi = -(all_h * grad_h).sum(dim=(-2, -1)).mean(dim=0)  # (neurons,)

        expansion.metrics["neuron_foi"] = neuron_foi
        mask = neuron_foi >= neuron_selection_threshold
        active_neurons = int(sum(mask.int()))
        expansion.metrics["active_neurons"] = active_neurons
        if active_neurons < 1:
            expansion.metrics["skip"] = True
            return []
        alpha = alpha[mask, ...]
        bias = bias[mask, ...]
        omega = omega[:, mask, ...]

        # Record layer extensions of new block
        i, i_bias = 0, 0
        for prev_edge_module in expansion.in_edges:
            # Output extension for alpha weights
            if isinstance(prev_edge_module, LinearGrowingModule):
                in_features = prev_edge_module.in_features
            elif isinstance(prev_edge_module, Conv2dGrowingModule):
                in_features = prev_edge_module.in_channels
            prev_edge_module.output_extension_scaling = 1  # type: ignore

            _weight = alpha[:, i : i + in_features, ...]
            _weight = _weight.view((active_neurons, *prev_edge_module.weight.shape[1:]))
            if prev_edge_module.use_bias:
                _bias = bias[:, i_bias]
                i_bias += 1
            else:
                _bias = None

            prev_edge_module.extended_output_layer = prev_edge_module.layer_of_tensor(
                weight=_weight,
                bias=_bias,
            )  # bias is mandatory
            i += in_features

        i = 0
        for next_edge_module in expansion.out_edges:
            # Input extension for omega weights
            if isinstance(next_edge_module, LinearGrowingModule):
                out_features = next_edge_module.out_features
                next_edge_module.extended_input_layer = nn.Linear(
                    active_neurons, out_features, bias=False
                )
            elif isinstance(next_edge_module, Conv2dGrowingModule):
                out_features = next_edge_module.out_channels
                next_edge_module.extended_input_layer = nn.Conv2d(
                    in_channels=active_neurons,
                    out_channels=out_features,
                    bias=False,
                    kernel_size=next_edge_module.layer.kernel_size,
                    stride=next_edge_module.layer.stride,
                    padding=next_edge_module.layer.padding,
                    dilation=next_edge_module.layer.dilation,
                )
            next_edge_module.scaling_factor = 1  # type: ignore

            expansion.metrics["block_output"][next_edge_module.next_module._name] = (
                new_block_output[:, i : i + out_features, ...]
            )

            _weight = omega[i : i + out_features, ...]
            _weight = _weight.view(
                (
                    next_edge_module.weight.shape[0],
                    active_neurons,
                    *next_edge_module.weight.shape[2:],
                )
            )
            # next_edge_module.extended_input_layer = next_edge_module.layer_of_tensor(
            #     weight=_weight,
            # ) # throws error because of bias
            next_edge_module.extended_input_layer.weight = nn.Parameter(
                _weight,
            )
            i += out_features

        return loss_history

    def update_edge_weights(
        self,
        expansion: Expansion,
        bottlenecks: dict[str, torch.Tensor] | str,
        activities: dict[str, torch.Tensor] | str,
        verbose: bool = True,
    ) -> list:
        """Update weights of a single layer edge
        Train layer to minimize the expressivity bottleneck

        Parameters
        ----------
        expansion : Expansion
            object with expansion information
        bottlenecks : dict[str, torch.Tensor] | str
            dictionary with node names as keys and their calculated bottleneck tensors as values
        activities : dict[str, torch.Tensor] | str
            dictionary with node names as keys and their pre-activity tensors as values
        verbose : bool
            print info, by default True

        Returns
        -------
        list
            bottleneck loss history

        Raises
        ------
        TypeError
            if bottleneck and activities do not have the same type
        ValueError
            if bottleneck and activities are of type str and there are no previous or next modules
        """
        new_edge_module = self.dag.get_edge_module(
            expansion.previous_node, expansion.next_node
        )
        prev_node_module = self.dag.get_node_module(expansion.previous_node)
        next_node_module = self.dag.get_node_module(expansion.next_node)
        assert prev_node_module._name is not None
        assert next_node_module._name is not None

        if type(bottlenecks) is not type(activities):
            raise TypeError(
                f"Bottleneck and activities variables should have the same type. Got {type(bottlenecks)=} and {type(activities)=}"
            )

        if isinstance(bottlenecks, str):
            assert isinstance(activities, str)
            bottleneck_keys = [next_node_module._name]
            activity_keys = [prev_node_module._name]
            bottleneck = bottlenecks
            activity = activities
        elif isinstance(bottlenecks, dict):
            assert isinstance(activities, dict)
            bottleneck = bottlenecks[next_node_module._name]
            activity = activities[prev_node_module._name]
            bottleneck_keys, activity_keys = [], []
        else:
            raise TypeError(
                f"Inappropriate type for `bottlenecks` variable. Expected dict[str, torch.Tensor] or str. Got {type(bottleneck_keys)}"
            )

        linear = isinstance(new_edge_module, LinearGrowingModule)

        if linear:
            weight = torch.rand(
                (new_edge_module.out_features, new_edge_module.in_features),
                device=self.device,
            )
            bias = torch.rand((new_edge_module.out_features), device=self.device)
        else:
            weight = torch.rand(
                (
                    new_edge_module.out_channels,
                    new_edge_module.in_channels,
                    *new_edge_module.kernel_size,
                ),
                device=self.device,
            )
            bias = torch.rand((new_edge_module.out_channels), device=self.device)
        lecun_normal_(weight)
        torch.nn.init.zeros_(bias)
        weight = weight.detach().clone().requires_grad_()
        bias = bias.detach().clone().requires_grad_()

        if linear:
            forward_fn = lambda activity: func.linear(activity, weight, bias)
        else:
            forward_fn = lambda activity: func.conv2d(
                activity, weight, bias, padding="same"
            )

        loss_history, _ = mini_batch_gradient_descent(
            model=forward_fn,
            parameters=[weight, bias],
            cost_fn=self.bottleneck_loss,
            X=activity,
            Y=bottleneck,
            x_keys=activity_keys,
            y_keys=bottleneck_keys,
            batch_size=self.neuron_batch_size,
            lrate=self.neuron_lrate,
            max_epochs=self.neuron_epochs,
            fast=True,
            verbose=verbose,
        )

        # Compute activity update
        if isinstance(activity, str):
            assert isinstance(bottleneck, str)
            if len(activity_keys) <= 0 or len(bottleneck_keys) <= 0:
                raise ValueError(
                    "At least one key is required for activities and bottleneck"
                )
            dataset = MemMapDataset(activity, bottleneck, activity_keys, bottleneck_keys)
        elif isinstance(activity, torch.Tensor):
            assert isinstance(bottleneck, torch.Tensor)
            dataset = torch.utils.data.TensorDataset(activity, bottleneck)
        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=self.neuron_batch_size, shuffle=False
        )

        with torch.no_grad():
            new_layer_output = torch.empty(0)
            for x, _ in dataloader:
                x = x.to(self.device)
                new_layer_output = torch.cat((new_layer_output, forward_fn(x).cpu()))
        expansion.metrics["block_output"] = {next_node_module._name: new_layer_output}

        # Record layer extensions
        new_edge_module.optimal_delta_layer = new_edge_module.layer_of_tensor(
            -weight, -bias
        )

        return loss_history

    def find_amplitude_factor(
        self,
        dataloader: DataLoader,
        mask: dict = {},
    ) -> float:
        """Find amplitude factor with line search

        Parameters
        ----------
        dataloader : DataLoader
            dataloader with input features and target
        mask : dict
            extension mask for specific nodes and edges, by default {}
            example: mask["edges"] for edges and mask["nodes"] for nodes

        Returns
        -------
        float
            amplitude factor that minimizes overall loss
        """

        def simulate_loss(factor):
            self.set_scaling_factor(factor)

            loss = []
            with torch.no_grad():
                for x, y in dataloader:
                    x = x.to(self.device)
                    y = y.to(self.device)
                    pred, _ = self.extended_forward(x, mask=mask)
                    loss.append(self.loss_fn(pred, y).item())

            return np.mean(loss).item()

        factor, _ = line_search(simulate_loss)
        return factor

    def execute_expansions(
        self,
        actions: Sequence[Expansion],
        bottleneck: dict[str, torch.Tensor] | str,
        input_B: dict[str, torch.Tensor] | str,
        amplitude_factor: bool,
        evaluate: bool,
        neuron_selection_threshold: float = -np.inf,
        train_dataloader: DataLoader = None,
        dev_dataloader: DataLoader = None,
        val_dataloader: DataLoader = None,
        verbose: bool = False,
    ) -> None:
        """Execute all DAG expansions and save statistics

        Parameters
        ----------
        actions : Sequence[Expansion]
            list with growth actions information
        bottleneck : dict[str, torch.Tensor] | str
            dictionary of calculated expressivity bottleneck at each pre-activity or file name
        input_B : dict[str, torch.Tensor] | str
            dictionary of post-activity input of each node or file name
        amplitude_factor : bool
            use amplitude factor on new neurons
        evaluate : bool
            evaluate expansion on the data
        neuron_selection_threshold : float
            select neurons based on first order improvement threshold, by default -inf
        train_dataloader : DataLoader
            train dataloader, used if evaluate=True
        dev_dataloader : DataLoader
            development dataloader, used if evaluate=True or amplitude_factor=True
        val_dataloader : DataLoader
            validation dataloader, used if evaluate=True
        verbose : bool
            print info, by default False
        """
        if amplitude_factor:
            assert dev_dataloader is not None, (
                "Development DataLoader should be given if amplitude_factor is True"
            )
        if evaluate:
            assert train_dataloader is not None, (
                "Train DataLoader should be given if evaluate is True"
            )
            assert dev_dataloader is not None, (
                "Development DataLoader should be given if evaluate is True"
            )
            assert val_dataloader is not None, (
                "Validation DataLoader should be given if evaluate is True"
            )
        # Execute all graph growth options, isolating structural candidate
        # additions so mutually opposing directions between parallel nodes
        # never coexist in self.dag and form a cycle.
        for expansion in actions:
            saved_ancestors = {
                node: set(ancestors) for node, ancestors in self.dag.ancestors.items()
            }
            should_stash = False
            try:
                # Create a new edge
                if expansion.type == ExpansionType.NEW_EDGE:
                    if verbose:
                        print(
                            f"Adding direct edge from {expansion.previous_node} to {expansion.next_node}"
                        )

                    expansion.growth_history = copy.copy(self.growth_history)
                    expansion.expand()
                    should_stash = True
                    expansion.update_growth_history(
                        self.global_step,
                    )

                    # Update weight of next_node's incoming edge
                    bott_loss_history = self.update_edge_weights(
                        expansion=expansion,
                        bottlenecks=bottleneck,
                        activities=input_B,
                        verbose=verbose,
                    )

                # Create/Expand node
                elif (expansion.type == ExpansionType.NEW_NODE) or (
                    expansion.type == ExpansionType.EXPANDED_NODE
                ):
                    expansion.growth_history = copy.copy(self.growth_history)
                    expansion.expand()
                    should_stash = expansion.type == ExpansionType.NEW_NODE
                    expansion.update_growth_history(
                        self.global_step,
                    )

                    # Update weights of new edges
                    bott_loss_history = self.expand_node(
                        expansion=expansion,
                        bottlenecks=bottleneck,
                        activities=input_B,
                        neuron_selection_threshold=neuron_selection_threshold,
                        verbose=verbose,
                    )
                    if expansion.metrics.get("skip", False):
                        continue

                # Find amplitude factor that minimizes the overall loss
                if amplitude_factor:
                    mask = {
                        "nodes": [expansion.expanding_node],
                        "edges": expansion.new_edges,
                    }
                    self.find_amplitude_factor(dev_dataloader, mask)
                else:
                    factor = 1.0
                self.set_scaling_factor(factor)

                # Evaluate
                expansion.metrics["scaling_factor"] = factor
                expansion.metrics["loss_bott"] = bott_loss_history[-1]
                if evaluate:
                    expansion.evaluate(
                        self.dag,
                        train_dataloader=train_dataloader,
                        dev_dataloader=dev_dataloader,
                        val_dataloader=val_dataloader,
                        loss_fn=self.loss_fn,
                    )
            finally:
                if should_stash:
                    expansion._stash(saved_ancestors=saved_ancestors)

    def restrict_action_space(
        self,
        actions: list[Expansion],
        chosen_outputs: list[str] | None = None,
        chosen_inputs: list[str] | None = None,
    ) -> list[Expansion]:
        """Reduce action space to connect only to specific node positions
        Can only restrict input or output one at a time

        Parameters
        ----------
        actions : list[Expansion]
            list with growth actions information
        chosen_outputs : list[str] | None
            output node position to restrict to
        chosen_inputs : list[str] | None
            input node position to restrict to

        Returns
        -------
        list[Expansion]
            reduced list with growth actions information

        Raises
        ------
        NotImplementedError
            if chosen_outputs and chosen_inputs are not None at the same time
        """
        if chosen_inputs is None and chosen_outputs is None:
            warnings.warn(
                "No input or output was given to restrict the actions. No restriction will happen.",
                UserWarning,
            )
            return actions
        if chosen_inputs is not None and chosen_outputs is not None:
            raise NotImplementedError(
                "You can only restrict inputs or outputs one at a time."
            )
        new_actions = []
        for expansion in actions:
            new_node = expansion.expanding_node
            next_node = expansion.next_nodes
            prev_node = expansion.previous_nodes
            if isinstance(expansion, InterMergeExpansion):
                next_node = [n._name for n in next_node]
                prev_node = [n._name for n in prev_node]
            if chosen_outputs is not None:
                if new_node in chosen_outputs:
                    # Case: expand current node
                    new_actions.append(expansion)
                    continue
                elif len(set(chosen_outputs).intersection(next_node)) != 0:
                    # Case: expand or add immediate previous node
                    new_actions.append(expansion)
                    continue
            elif chosen_inputs is not None:
                if len(set(chosen_inputs).intersection(prev_node)) != 0:
                    # Case: connect previous node
                    new_actions.append(expansion)
                    continue
        return new_actions

    def choose_growth_best_action(
        self, options: Sequence[Expansion], use_bic: bool = False, verbose: bool = False
    ) -> None:
        """Choose the growth action with the minimum validation loss greedily
        Log average metrics of the current growth step
        Reconstruct chosen graph and discard the rest

        Parameters
        ----------
        options : Sequence[Expansion]
            list with all possible graphs and their statistics
        use_bic : bool
            use BIC to select the network expansion, by default False
        verbose : bool
            print info, by default False
        """
        # Greedy choice based on validation loss
        selection = {}
        if use_bic:
            for index, option in enumerate(options):
                selection[index] = option.metrics["BIC"]
        else:
            for index, option in enumerate(options):
                selection[index] = option.metrics["loss_val"]

        best_ind = min(selection.items(), key=operator.itemgetter(1))[0]

        if verbose:
            print("Chose option", best_ind)

        # Reconstruct graph
        self.chosen_action = options[best_ind]

        self.clean_graph_with_chosen_action(options)

    def clean_graph_with_chosen_action(self, options: Sequence[Expansion]):
        """Delete all current network extensions except for the chosen one

        Parameters
        ----------
        options : Sequence[Expansion]
            list of all possible extensions
        """
        assert self.chosen_action is not None

        # Make selected nodes and edges non candidate
        if self.chosen_action.dag == self.dag:
            if self.chosen_action._is_stashed:
                self.chosen_action._restore(update_ancestors=True)
            self.dag.toggle_node_candidate(
                self.chosen_action.expanding_node, candidate=False
            )
            if self.chosen_action.type == ExpansionType.NEW_EDGE:
                assert (
                    self.chosen_action.previous_node is not None
                    and self.chosen_action.next_node is not None
                )
                self.dag.toggle_edge_candidate(
                    self.chosen_action.previous_node,
                    self.chosen_action.next_node,
                    candidate=False,
                )

            # Discard unused edges or nodes
            for option in options:
                if option != self.chosen_action:
                    if option._is_stashed:
                        option._discard_stash()
                    elif option.type == ExpansionType.NEW_EDGE:
                        self.dag.remove_edge(option.previous_node, option.next_node)
                    elif option.type == ExpansionType.NEW_NODE:
                        self.dag.remove_node(option.expanding_node)

            expanding_node = self.chosen_action.expanding_node
        elif (
            isinstance(self.chosen_action, InterMergeExpansion)
            and self.chosen_action.adjacent_expanding_node in self.dag.nodes
        ):
            expanding_node = self.chosen_action.adjacent_expanding_node
        else:
            expanding_node = None

        for stashed in list(self.dag._stashed_expansions):
            stashed._discard_stash()

        # Delete updates based on mask
        for prev_node, next_node in self.dag.edges:
            if prev_node == expanding_node:
                delete_input = False
                delete_output = True
            elif next_node == expanding_node:
                delete_input = True
                delete_output = False
            else:
                delete_input = True
                delete_output = True

            edge_module = self.dag.get_edge_module(prev_node, next_node)
            edge_module.delete_update(
                include_previous=False,
                delete_delta=False,
                delete_input=delete_input,
                delete_output=delete_output,
            )

    def apply_change(self) -> None:
        """Apply all changes to the graph"""
        # Apply changes
        for prev_node, next_node in self.dag.edges:
            factor = self.chosen_action.metrics["scaling_factor"]
            edge_module = self.dag.get_edge_module(prev_node, next_node)

            edge_module.scaling_factor = factor
            edge_module.output_extension_scaling = factor  # type: ignore
            edge_module.apply_change(scaling_factor=factor, apply_previous=False)
            if edge_module.extended_output_layer is not None:
                new_neurons = self.chosen_action.metrics["active_neurons"]
                edge_module._apply_output_changes(
                    scaling_factor=factor, extension_size=new_neurons
                )

        if self.chosen_action.type != ExpansionType.NEW_EDGE:
            if self.chosen_action.dag == self.dag:
                assert self.chosen_action.expanding_node in self.dag.nodes
                expanding_node = self.chosen_action.expanding_node
            elif (
                isinstance(self.chosen_action, InterMergeExpansion)
                and self.chosen_action.adjacent_expanding_node in self.dag.nodes
            ):
                expanding_node = self.chosen_action.adjacent_expanding_node
            else:
                expanding_node = ""
            # Update size of expanded node
            self.update_size()
            # Rename new node to standard name
            self.dag.rename_nodes({expanding_node: expanding_node.split("_")[0]})

        # Transfer metrics
        self.growth_history = copy.copy(self.chosen_action.growth_history)
        self.growth_loss_train = self.chosen_action.metrics.get("loss_train")
        self.growth_loss_dev = self.chosen_action.metrics.get("loss_dev")
        self.growth_loss_val = self.chosen_action.metrics.get("loss_val")
        self.growth_acc_train = self.chosen_action.metrics.get("acc_train")
        self.growth_acc_dev = self.chosen_action.metrics.get("acc_dev")
        self.growth_acc_val = self.chosen_action.metrics.get("acc_val")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward function of DAG network

        Parameters
        ----------
        x : torch.Tensor
            input tensor

        Returns
        -------
        torch.Tensor
            output of model
        """
        return self.dag(x)

    def extended_forward(
        self, x: torch.Tensor, x_ext: torch.Tensor = None, mask: dict = {}
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Forward function of DAG network including extensions of the modules

        Parameters
        ----------
        x : torch.Tensor
            input tensor
        x_ext: torch.Tensor
            extension tensor, by default None
        mask : dict
            extension mask for specific nodes and edges, by default {}
            example: mask["edges"] for edges and mask["nodes"] for nodes

        Returns
        -------
        torch.Tensor | tuple[torch.Tensor, torch.Tensor]
            output of the extended model
        """
        return self.dag.extended_forward(x, x_ext, mask=mask)

    def parameters(self) -> Iterator:
        """Iterator of network parameters

        Returns
        -------
        Iterator
            parameters iterator
        """
        return self.dag.parameters()
