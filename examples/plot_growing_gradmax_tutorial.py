r"""
GradMax tutorial
================

This tutorial shows how to perform a GradMax [1]_ growth step with GroMo. It
assumes that you know the :ref:`GrowingContainer tutorial
<sphx_glr_auto_examples_plot_growing_container_tutorial.py>`: we reuse its data
and replace its growth function ``grow``.

GradMax
-------

Consider a hidden layer between the weights :math:`W_\ell` and
:math:`W_{\ell+1}`:

.. math::

    h_\ell = \sigma(W_\ell h_{\ell-1}), \qquad z_{\ell+1} = W_{\ell+1} h_\ell,

where biases are included by appending a constant 1 to :math:`h_{\ell-1}`.
Adding :math:`k` neurons to this layer appends :math:`k` rows :math:`\alpha` to
:math:`W_\ell` (the fan-in weights of the new neurons) and :math:`k` columns
:math:`\omega` to :math:`W_{\ell+1}` (their fan-out weights). GradMax chooses
them in three steps:

1. :math:`\alpha = 0`. As :math:`\sigma(0) = 0`, the new neurons output zero:
   the function of the network is unchanged.
2. :math:`\omega` maximizes the norm of the gradient of the loss :math:`L` with
   respect to :math:`\alpha`, so that the next gradient steps train the new
   neurons fast. At :math:`\alpha = 0`, this gradient is
   :math:`\nabla_\alpha L = \sigma'(0)\, \omega^\top M` with
   :math:`M = \mathbb{E}\left[\nabla_{z_{\ell+1}} L \; h_{\ell-1}^\top\right]`,
   and

   .. math::

       \max_{\omega^\top \omega = I_k} \|\omega^\top M\|_F

   is reached at :math:`\omega = (u_1, \dots, u_k)`, the top :math:`k` left
   singular vectors of :math:`M`.
3. Each column of :math:`\omega` is rescaled to norm :math:`c`, the mean norm
   of the fan-out weights of the existing neurons times a scale :math:`s` (the
   paper uses :math:`s = 0.5`).

The activation function must satisfy :math:`\sigma(0) = 0` (step 1) and
:math:`\sigma'(0) \neq 0`, otherwise :math:`\nabla_\alpha L = 0` and the new
neurons never train. We use GELU (:math:`\sigma'(0) = 1/2`). ReLU does not
work, as PyTorch sets :math:`\mathrm{ReLU}'(0) = 0`.

GradMax in GroMo
----------------

GradMax corresponds to the following options of ``compute_optimal_updates``,
whose default values are close to the TINY method [2]_:

- ``alpha_zero=True``: :math:`\alpha = 0` (step 1);
- ``use_projection=False``: decompose :math:`M` itself, not the part of
  :math:`M` that the best update of the existing weights :math:`W_{\ell+1}`
  does not already provide;
- ``use_covariance=False``: decompose :math:`M`, not :math:`M S^{-1/2}` with
  :math:`S = \mathbb{E}[h_{\ell-1} h_{\ell-1}^\top]`, i.e. measure
  :math:`\nabla_\alpha L` with the Euclidean norm rather than with a norm
  weighted by :math:`S^{-1}`;
- ``compute_delta=False``: do not update the existing weights;
- ``ignore_singular_values=True``: do not multiply :math:`u_i` by
  :math:`\sqrt{\sigma_i}`. Step 3 sets the norm of :math:`\omega` anyway; this
  option only changes GroMo's estimate of the loss decrease.

Step 3 is ``normalize_optimal_updates`` with
``normalization_type="gradmax_normalization"``.

Finally, unlike in the GrowingContainer tutorial, there is no line search on the
scaling factor: as :math:`\alpha = 0`, the loss does not depend on it.

.. [1] Evci, U., van Merriënboer, B., Unterthiner, T., Vladymyrov, M., and
   Pedregosa, F. (2022). GradMax: Growing Neural Networks using Gradient
   Information. International Conference on Learning Representations.
.. [2] Verbockhaven, M., Rudkiewicz, T., Chevallier, S., and Charpiat, G.
   (2024). Growing tiny networks: Spotting expressivity bottlenecks and fixing
   them optimally. Transactions on Machine Learning Research.
"""

import matplotlib.pyplot as plt
import torch
import torch.utils.data
from helpers.synthetic_data import MultiSinDataloader

from gromo.containers.growing_mlp import GrowingMLP
from gromo.modules.growing_module import GrowingModule
from gromo.modules.linear_growing_module import LinearGrowingModule
from gromo.utils.training_utils import compute_statistics
from gromo.utils.utils import global_device


device = global_device()
_ = torch.manual_seed(0)

###############################################################################
# Data and model
# --------------
#
# The data are those of the GrowingContainer tutorial. The model has a single
# hidden layer of 2 neurons, the one we grow, with a GELU activation.

in_features = 10
out_features = 3

train_loader = MultiSinDataloader(
    nb_sample=10,
    batch_size=1_000,
    in_features=in_features,
    out_features=out_features,
    seed=0,
    device=device,
)

model = GrowingMLP(
    in_features=in_features,
    out_features=out_features,
    hidden_size=2,
    number_hidden_layers=1,
    activation=torch.nn.GELU(),
    device=device,
)
criterion = torch.nn.MSELoss()

###############################################################################
# GradMax growth step
# -------------------
#
# This function replaces ``grow`` of the GrowingContainer tutorial.


def gradmax_growth_step(
    model: GrowingMLP,
    train_loader: torch.utils.data.DataLoader,
    layer_index: int,
    neurons_to_add: int,
    scale: float = 0.5,
) -> None:
    """
    Add neurons to a hidden layer with GradMax.

    Parameters
    ----------
    model : GrowingMLP
        model to grow
    train_loader : torch.utils.data.DataLoader
        data used to estimate the gradient statistics
    layer_index : int
        index of the hidden layer to grow
    neurons_to_add : int
        maximum number of neurons :math:`k` to add, fewer are added if :math:`M`
        has fewer significant singular values
    scale : float
        scale :math:`s`: the fan-out weights of each new neuron have a norm
        :math:`s` times the mean norm of those of the existing neurons
    """
    # Gradient statistics of the layer, including M. As in the GrowingContainer
    # tutorial, the averaging is done by GroMo, hence reduction="sum".
    model.set_growing_layers(index=layer_index)
    compute_statistics(
        model,
        train_loader,
        loss_function=torch.nn.MSELoss(reduction="sum"),
        device=device,
    )

    # Steps 1 and 2: alpha = 0 and omega = top singular vectors of M.
    model.compute_optimal_updates(
        maximum_added_neurons=neurons_to_add,
        alpha_zero=True,
        use_projection=False,
        use_covariance=False,
        compute_delta=False,
        ignore_singular_values=True,
    )
    model.reset_computation()
    model.dummy_select_update()

    # Step 3: rescale omega. The normalization is a method of the grown layer.
    grown_layer = model.currently_updated_layer
    assert isinstance(grown_layer, GrowingModule)
    grown_layer.normalize_optimal_updates(
        normalization_type="gradmax_normalization",
        gradmax_scale=scale,
    )

    # Add the neurons. The scaling factor must be 1 to keep the norm set at
    # step 3: its default, 0, would give dead neurons (alpha = omega = 0).
    model.set_scaling_factor(1.0)
    model.apply_change()


###############################################################################
# Function preservation
# ---------------------
#
# We add one neuron (:math:`k = 1`) to the hidden layer and check that the
# output of the network on a batch is unchanged.

x, _ = next(iter(train_loader))
output_before = model(x)
gradmax_growth_step(model, train_loader, layer_index=0, neurons_to_add=1)
print(f"Same output after the growth: {torch.equal(model(x), output_before)}")

###############################################################################
# Gradient maximality
# -------------------
#
# For :math:`k = 1`, :math:`\omega = c\, u_1` maximizes
# :math:`\|\omega^\top M\|` over all :math:`\omega` of norm :math:`c`. We
# compare :math:`\|\nabla_\alpha L\|` for this :math:`\omega` and for random
# :math:`\omega` of norm :math:`c`: they may approach it but never exceed it.
# As :math:`\alpha = 0`, changing :math:`\omega` changes neither the function
# nor :math:`M`.

n_random_omega = 20
hidden_layer, output_layer = model.layers
assert isinstance(hidden_layer, LinearGrowingModule)
assert isinstance(output_layer, LinearGrowingModule)
omega = output_layer.weight[:, -1]  # view on the fan-out weights of the new neuron


def fan_in_gradient_norm(hidden_layer: LinearGrowingModule) -> float:
    """Norm of the gradient of the training loss w.r.t. alpha, bias included."""
    loss = sum(criterion(model(x), y) for x, y in train_loader)
    weight_gradient, bias_gradient = torch.autograd.grad(
        loss, [hidden_layer.weight, hidden_layer.bias]
    )
    return torch.cat([weight_gradient[-1], bias_gradient[-1:]]).norm().item()


gradmax_norm = fan_in_gradient_norm(hidden_layer)

c = omega.norm().item()
random_omegas = torch.randn(n_random_omega, out_features, device=device)
random_omegas *= c / random_omegas.norm(dim=1, keepdim=True)
random_norms = []
for random_omega in random_omegas:
    with torch.no_grad():
        omega.copy_(random_omega)
    random_norms.append(fan_in_gradient_norm(hidden_layer))

print(f"GradMax: {gradmax_norm:.4f}, best random: {max(random_norms):.4f}")

plt.hist(random_norms, bins=20, label=r"random $\omega$")
plt.axvline(gradmax_norm, color="tab:red", linewidth=2, label=r"GradMax $\omega$")
plt.xlabel(r"$\|\nabla_\alpha L\|$ right after the growth")
plt.ylabel("number of random draws")
plt.legend()
plt.show()

###############################################################################
# Growing during training
# -----------------------
#
# To grow the network during training, call ``gradmax_growth_step`` instead of
# ``grow`` in the training loop of the GrowingContainer tutorial. As there,
# create a new optimizer after each growth step: the growth replaces the weight
# tensors of the grown layers.
