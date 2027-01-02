.. _whats_new:

.. currentmodule:: gromo

What's new
==========

.. NOTE: there are 3 separate sections for changes, based on type:

- "Enhancements" for new features
- "Bugs" for bug fixes
- "API changes" for backward-incompatible changes

.. _current:


Develop branch
----------------

Enhancements
~~~~~~~~~~~~

- Add a tutorial showing how to perform a GradMax growth step (:gh:`300` by `Théo Rudkiewicz`_ and `Sébastien Velut`_).
- Add ``gromo.utils.shrinkage``, the shrinkage of a matrix towards the multiple of the identity with the same trace: ``weighted_ledoit_wolf`` estimates the Ledoit–Wolf intensity for a weighted mean of matrices from three scalars (the sums of the weights and of their squares, and the weighted fourth moment); ``ReduceMoments`` and ``reduce_fourth_moment`` accumulate that fourth moment in one pass when each matrix is rank one, for a centre known only at the end of the pass; ``fixed_shrinkage`` is the fixed-intensity shrinkage of ``fisher_shrinkage``, moved from a private helper of ``growing_module``, and now raises a ``ValueError`` instead of an ``AssertionError`` for an intensity outside [0, 1] (:gh:`302` by `Théo Rudkiewicz`_).
- Exclude padded positions from the growth statistics: ``update_computation``, ``update_covariance_loss_gradient`` (modules, blocks and containers), ``update_computation_true_fisher``, ``accumulate_true_fisher_covariance`` and the ``compute_*_update`` methods take ``position_mask``, of shape ``input.shape[:-1]`` (e.g. a Hugging Face ``attention_mask``), whose zero entries are removed from the sums of ``tensor_s``, ``tensor_m``, ``tensor_m_prev``, ``cross_covariance`` and ``covariance_loss_gradient``. The sample count stays the number of sequences, and 2-D inputs ignore the mask. The helper ``gromo.utils.utils.flatten_positions`` selects the rows of the valid positions. Supported by ``LinearGrowingModule``; convolutional and merge modules raise ``NotImplementedError`` when a mask is given. The default ``None`` keeps the current behaviour (:gh:`301` by `Théo Rudkiewicz`_).
- Add an optional K-FAC variant of the Kronecker factors of a layer: ``GrowingModule.set_kfac_variant`` and ``GrowingContainer.set_kfac_variant`` (which reaches every ``GrowingModule`` of the container, nested ones included) replace ``tensor_s`` and ``covariance_loss_gradient`` by the factors A and B of ``gromo.utils.kfac.KFACVariant``, accumulated by the new ``KroneckerFactorStatistic``. The implemented variant, ``KFACVariant("reduce", "count_weighted")``, is K-FAC-reduce with count-weighted lengths, for models that pool the positions of a sequence before the loss: A = sum_n u_n u_n^T / sum_n R_n^2 and B = sum_n g_n g_n^T / N, with u_n and g_n the sums of the inputs and of the pre-activation gradients over the R_n valid positions of sequence n (:gh:`303` by `Théo Rudkiewicz`_).
- Shrink the input covariance S, as well as the gradient covariance E, in the growth computations, with a fixed intensity or the Ledoit–Wolf estimate: ``compute_optimal_updates`` (modules and blocks), ``compute_optimal_delta`` and the methods computing the added parameters gain ``covariance_shrinkage``, which, like ``fisher_shrinkage``, takes a ``gromo.utils.shrinkage.ShrinkageOption``: 0.0 (the default, no shrinkage), an intensity in (0, 1], or ``"ledoit_wolf"``. A shrunk matrix is whitened at the numerical floor only, without ``numerical_threshold``. Every statistic gains ``estimate(shrinkage)``; ``"ledoit_wolf"`` needs per-sequence samples and is available for the factors of a K-FAC variant (``KroneckerFactorStatistic``), which accumulate the moments it needs. Its ``assume_centered`` now also sets the treatment of the mean: when False (A), the sums are accumulated about a shift and the centred factor is shrunk, its mean added back; when True (B), there is no shift and the factor is shrunk as it is. The gradient factor is now accumulated from the sums g_n of the sequences, with unit weights, instead of their means; the factor is unchanged. The Ledoit–Wolf estimate is not available after an update with ``count_samples=False``, e.g. the true Fisher of more than two classes (:gh:`303` by `Théo Rudkiewicz`_).

Bugs
~~~~

- Fix ``GrowingGraphNetwork.execute_expansions`` crashing with ``NetworkXUnfeasible`` on DAGs with parallel nodes: isolate structural candidate expansions (``NEW_EDGE`` and ``NEW_NODE``) by detaching and stashing their fitted modules off ``self.dag`` after each candidate is evaluated so opposing directions never coexist to form a cycle, restore stashed candidates on demand in ``GrowingDAG.extended_forward`` and ``GrowingGraphNetwork.clean_graph_with_chosen_action``, and exclude candidate edges from ``EXPANDED_NODE`` neighbour lookups (:gh:`315` by `Junhao Chen`_).
- Fix the statistics of a convolution after a growth step, which made the layer-by-layer growth of a VGG with biases and no normalization fail at its second step: ``Conv2dGrowingModule.layer_in_extension`` sized ``tensor_s`` and ``tensor_m`` with ``(in_channels + 1) * kh * kw`` rows instead of ``in_channels * kh * kw + 1`` when the layer has a bias; ``Conv2dGrowingModule.layer_out_extension`` sized ``tensor_m`` with ``in_channels + use_bias`` rows, without the ``kh * kw`` factor; and ``RestrictedConv2dGrowingModule`` did not rebuild its cached bordering weight after an input extension of the previous module. The new statistics are also created on the module's device (:gh:`323` by Sébastien Velut).
- Fix the growth of a block with no hidden neurons in a pre-activation ResNet, which was computed on unnormalized inputs: ``GrowingBlock.forward`` skipped ``pre_activation`` for such a block, so the BatchNorm in it kept its initial running statistics, which ``compute_statistics`` and ``evaluate_model`` use in eval mode. An empty block now also runs ``pre_activation`` when a module in it tracks running statistics and is in training mode, so a seeded run that grows empty blocks can choose differently from that point (:gh:`325` by `Stéphane Rivaud`_).

API changes
~~~~~~~~~~~

- A negative ``fisher_shrinkage``, silently ignored before, now raises a ``ValueError``, as does an invalid ``covariance_shrinkage``, even when the option has no effect (:gh:`304` by `Théo Rudkiewicz`_).


.. _changes_0_2_0:

Version 0.2.0 (2026-11-14)
--------------------------

Enhancements
~~~~~~~~~~~~

- Start a gradual adoption of the ty type checker on ``src``: a ``[tool.ty]`` configuration, a pre-commit hook in the manual stage, and a non-blocking CI job reporting ty diagnostics on the lines changed by a pull request (:gh:`289` by `Sylvain Chevallier`_)
- Add contribution guidelines (``CONTRIBUTING.md``), a code of conduct (Contributor Covenant 3.0), a security policy, and issue and pull request templates (:gh:`284` by `Sylvain Chevallier`_)
- Add Dependabot to open monthly grouped updates of the pre-commit hooks and GitHub Actions versions (:gh:`282` by `Sylvain Chevallier`_)
- Add prune layer support to ``GrowingModule``, ``LinearGrowingModule``, ``Conv2dGrowingModule``, and growing normalisation layers to shrink layers along features/channels (:gh:`258` by `Ying jin`_).
- Add sequentially growable transformer backbones and classifier variants, including CCT, CVT, ViT-Lite, and text/image transformer support, with sequential block scheduling and tests (:gh:`256` by `Santiago23florido`_).
- Allow the statistics to be summed in a more precise dtype than their updates: ``TensorStatistic.init`` and ``init_computation`` (modules, blocks and containers) take ``accumulation_dtype``, e.g. ``torch.float64``, which removes the rounding of long accumulations. The average is still returned in the dtype of the updates, so downstream computations are unchanged; the default ``None`` keeps the current behaviour (:gh:`295` by `Théo Rudkiewicz`_).
- Add a numerical floor under every eigenvalue threshold of ``S`` and ``E``: the maximum of the default tolerance of ``torch.linalg.pinv`` (``d * eps * lambda_1`` in the dtype of the eigendecomposition), one ulp of ``lambda_1`` in the less precise of the accumulation and inversion dtypes, and twice the most negative eigenvalue, which measures the noise of low-precision (e.g. bfloat16) statistics. The first term can be switched off with ``worst_case_numerical_floor=False``, forwarded by the growth APIs and the containers; it is off for the shrunk ``E`` of ``fisher_shrinkage``. The floor replaces the absolute fallback of :gh:`275`, records its terms in the spectra (``"numerical_floor"``, ``"numerical_floor_terms"``), and also applies to the pseudo-inverses of ``optimal_delta`` (``pseudo_inverse_matrix_semi_positive``). Add the threshold rule ``"operator_norm_noise_threshold"`` (a conservative estimate of the operator norm of the estimation error) and ``TensorStatistic.dtype`` (:gh:`275` by `Théo Rudkiewicz`_).
- Allow the eigenvalue thresholds of the growth APIs to be data-dependent: ``numerical_threshold`` and ``statistical_threshold`` now accept a threshold rule (or its name, e.g. ``"mean_over_sqrt_n"``) mapping the ``TensorStatistic`` the thresholded matrix was estimated from and its spectrum to a threshold. The default of ``numerical_threshold`` changes in :gh:`275` (see API changes) (:gh:`275` by `Théo Rudkiewicz`_).
- Expose the spectra computed during growth: ``GrowingModule.compute_optimal_updates`` gains ``collect_spectra`` and ``collect_delta_spectrum``, which record in ``GrowingModule.growth_spectra`` the whitening spectra of ``S`` and ``E``, the singular values of the SVD target before selection and those of the optimal delta, together with the thresholds applied and the resulting counts. Add ``spectrum_summary`` to derive the usual scalars from a spectrum (:gh:`275` by `Théo Rudkiewicz`_).
- Add the layer name in the ``update_information`` of ``SequentialGrowingModel`` (:gh:`296` by `Théo Rudkiewicz`_)
- Add the Zenodo DOI to ``CITATION.cff`` and the README, with PyPI, Python versions, documentation and DOI badges, and set the development status to beta (:gh:`280` by `Sylvain Chevallier`_)

Bugs
~~~~

- Fix the direction of the weights of new edges in ``GrowingGraphNetwork.update_edge_weights``: the optimal delta layer now points uphill, as the weights are fitted to minimise the bottleneck loss (:gh:`285` by `Stella Douka`_)
- Fix the backend-dependent failures of ``TestActivationVariance``: restore the global device after the ``TestUtils`` tests, and average the activation variance over 10 seeds, as the random generators of the CPU, CUDA and MPS backends differ for a same seed (:gh:`293` by `Sylvain Chevallier`_)
- Run pydoclint in CI through its pre-commit hook, so that CI and pre-commit use the same pinned version, and remove the debug step printing secrets in the documentation workflow (:gh:`281` by `Sylvain Chevallier`_)
- Fix the pseudo-inverses of ``optimal_delta``: after a cast to a more precise dtype, including in its float64 retry, they kept the rounding noise of the statistics, and ``torch.linalg.pinv`` inverted negative noise eigenvalues with their wrong sign; both are now dropped by the numerical floor. The retry now returns tensors in the dtype of the statistics. ``sqrt_inverse_matrix_semi_positive`` no longer modifies its input matrix when ``eigh`` fails (:gh:`275` by `Théo Rudkiewicz`_)

API changes
~~~~~~~~~~~

- ``numerical_threshold`` defaults to ``None``, the numerical floor, instead of ``1e-6``, and explicit values are floored like rules: a threshold can only raise the floor, and falls back to it when it would drop the whole spectrum of a non-zero matrix. ``0`` (and ``e_numerical_threshold=0.0``) now means the floor, not "keep everything". Results change in both directions: the floor is relative, so a matrix of small scale (``lambda_1 < 8.4 / d`` in float32, typical of the gradient covariance ``E``) keeps more directions than with the absolute ``1e-6``; for larger scales, directions below ``d * eps * lambda_1`` are dropped (``worst_case_numerical_floor=False`` keeps them); with bfloat16 statistics, rounding-noise directions are dropped. (:gh:`275` by `Théo Rudkiewicz`_).


.. _changes_0_1_0:

Version 0.1.0 (2026-10-16)
--------------------------

Enhancements
~~~~~~~~~~~~

- Add a GitHub Actions workflow publishing the package to PyPI with trusted publishing when a GitHub release is published, and to TestPyPI on manual runs (:gh:`277` by `Sylvain Chevallier`_)
- Prepare the packaging for PyPI: single-sourced version in ``gromo/__init__.py``, BSD-3-Clause licence metadata, project URLs and classifiers, lighter runtime dependencies and source distribution, and a ``CITATION.cff`` file (:gh:`276` by `Sylvain Chevallier`_)
- Add ``fisher_shrinkage`` to ridge-shrink the empirical-Fisher gradient-covariance matrix ``E`` toward a scaled identity, avoiding rank collapse under whitening, and add exact ("true") Fisher accumulation for classification (``GrowingContainer.accumulate_true_fisher_covariance``) as a lower-variance alternative to the empirical Fisher (:gh:`267` by `Hugo Mousset`_).
- Split ``create_layer_extensions`` into ``allocate_layer_extensions`` (create the extension layers) and ``initialize_extensions`` (set their values), so that already created extensions can be re-initialized, and promote the extension initializations to the ``GrowingModule.KNOWN_EXTENSION_INITS`` registry, that also accepts custom callables. ``copy_initialization_variance``, ``kaiming_initialization`` and the new ``zeros_initialization`` are now static methods, of signature ``(tensor, reference_tensor, fan_in)`` (:gh:`272` by `Théo Rudkiewicz`_).
- Add Kaiming-normal and copy-normal initializations for layer extensions: ``kaiming_initialization`` and ``copy_initialization_variance`` (renamed from ``copy_uniform_initialization``) gain a ``distribution`` argument, exposed through the new ``"kaiming_normal"`` and ``"copy_normal"`` keys of ``create_layer_extensions`` (:gh:`259` by `Théo Rudkiewicz`_).
- Refactored growing MLP containers to use `SequentialGrowingContainer` for a more unified model manipulation interface (:gh:`253` by `Pako Maxence TEKOU`_)
- Example for `GrowingGraphNetwork` and `GrowingDAG` usage (:gh:`252` by `Stella Douka`_)
- Add an empirical Fisher (loss-gradient covariance) as an optional preconditioner for both optimal-delta weight updates and rank-k neuron extension computations (:gh:`250` by `Théo Rudkiewicz`_).
- Add GradMax normalization details and associated tests for update scaling behavior (:gh:`242` by `Pako Maxence TEKOU`_)
- Introduce an empirical Fisher / loss-gradient covariance statistic to GrowingModule-based layers (:gh:`249` by `Théo Rudkiewicz`_).
- Introduce decoupled scaling factors for GrowingModule behavior, separating scaling for the optimal-delta update, the input extension, and the output extension (:gh:`245` by `Théo Rudkiewicz`_).
- Introduce VGG-like growing architecture support with the `VGG` class (:gh:`236` by `Hugo Mousset`_)
- Add support for selecting GroupNorm as the normalization layer in the ResNet container, alongside the existing BatchNorm option (:gh:`233` by `Théo Rudkiewicz`_).
- Add configurability to the ResNet container to allow using BatchNorm2d or disabling normalization entirely (:gh:`228` by `Théo Rudkiewicz`_)
- Add variance-transfer (VT) weight rescaling and (V,V)/(Z,-Z) neuron pairing to the growing-module extension workflow (:gh:`237` by `Théo Rudkiewicz`_)
- Add ``uv`` files, use ``uv sync --extra dev --extra test --extra doc`` to install the package with all dependencies (:gh:`226` by `Théo Rudkiewicz`_)
- Use ``ruff`` for formatting (:gh:`227` by `Théo Rudkiewicz`_)
- Change how size-dependent post_layer_function modules handle extended activities in the growing module framework (:gh:`224` by `Théo Rudkiewicz`_)
- Compute first order improvement for `GrowingDAG` (:gh:`210` by `Stella Douka`_)
- Implement `GrowingLayerNorm` and `GrowingGroupNorm` (:gh:`211` by `Stella Douka`_)
- Add a new `evaluate_model`,  `gradient_descent` and `compute_statistics` functions (:gh:`203` by `Théo Rudkiewicz`_)
- Reduce `ruff check` scope and make it blocking in CI/CD (:gh:`207` by `Théo Rudkiewicz`_)
- Allow reconstruction of the computational graph of GrowingDAG to reload state_dict (:gh:`209` by `Stella Douka`_)
- Refactor ``compute_optimal_updates`` in ``GrowingModule`` and ``GrowingBlock`` to accept primitive boolean options (``compute_delta``, ``use_covariance``, ``alpha_zero``, ``use_projection``). This enables composable configurations for neuron initialization methods. Threshold defaults are intentionally unified to ``numerical_threshold=1e-6`` and ``statistical_threshold=1e-3`` across the affected growth APIs: ``1e-6`` flags numerical-conditioning issues close to float32 precision and ``1e-3`` defines the acceptable statistical noise level for singular-value filtering. For GradMax behavior, use ``compute_delta=False, use_covariance=False, alpha_zero=True, use_projection=False`` (:gh:`193` by `Stéphane Rivaud`_)
- Introduces a new GrowingModel class to have a fixed output size model. (:gh:`206` by `Théo Rudkiewicz`_)
- Improve flexibility in `growing_block` and `resnet` to allow creating more complex structures and to support more use cases (:gh:`194` by `Théo Rudkiewicz`_)
- Change the behavior for negative scaling factor. Now use a positive scaling factor for the parameter update independently of the sign of the scaling factor. (:gh:`195` by `Théo Rudkiewicz`_)
- Fix a convergence problem in `sqrt_inverse_matrix_semi_positive` (:gh:`192` by `Théo Rudkiewicz`_)
- Added documentation linting in CI/CD and reduced warnings in tests (:gh:`158` by `Stella Douka`_)
- New tutorial for `GrowingContainer` (:gh:`188` by `Théo Rudkiewicz`_)
- Update `GrowingBlock` to include recently added features in `GrowingModule` such as `in_neurons` property, `target_in_neurons` parameter, and methods for multi-step growth processes (:gh:`186` by `Théo Rudkiewicz`_)
- Add `in_neurons` property and `target_in_neurons` parameter to `GrowingModule`, `LinearGrowingModule`, and `Conv2dGrowingModule` for tracking neuron counts during growth. Add `missing_neurons`, `number_of_neurons_to_add`, and `complete_growth` methods to simplify multi-step growth processes (:gh:`187` by `Théo Rudkiewicz`_)
- Add new normalization methods (:gh:`185` by `Théo Rudkiewicz`_)
- Update `output_volume` in `Conv2dMergeGrowingModule` based on post_merge_function and reshaping (:gh:`177` by `Stella Douka`_)
- Implement lazy loading datasets that read directly from the disk (:gh:`169` by `Stella Douka`_)
- Modify `in_channels` and `out_channels` as properties in `Conv2dGrowingModule` (:gh:`174` by `Stella Douka`_)
- Introduce a `SequentialGrowingContainer` structure specialized for container with sequential layers.  Introduce a `ResNetBasicBlock` class to create resnet 18/34 like structure with growable blocks and the possibility of adding blocks. (:gh:`168` by `Théo Rudkiewicz`_)
- Allow to create layer extension with different simple initialization (different random and zero). (:gh:`165` by `Théo Rudkiewicz`_)
- Add `TensorStatisticWithEstimationError` and corresponding class `TestTensorStatisticWithEstimationError`. It computes an estimation of the quadratic error done when estimating the given tensor statistic. Modify `TensorStatistic` so that there is no need to call init (:gh:`149` by `Félix Houdouin`_).
- Add a method `normalize_optimal_updates` in `GrowingModule` to normalize the optimal weight updates before applying them (:gh:`164` by `Théo Rudkiewicz`_)
- Add setter for scaling factor in `GrowingModule` (:gh:`157` by `Stella Douka`_)
- Minor improvements of `GrowingContainer` (:gh:`161` by `Théo Rudkiewicz`_)
- Add `in_features` and `out_features` properties to `GrowingModule` and `LinearGrowingModule` (:gh:`160` by `Théo Rudkiewicz`_)
- Add support for convolutional DAGs in `GrowingDAG` and `GrowingGraphNetwork` (:gh:`148` by `Stella Douka`_)
- Handle previous and next layers when deleting `GrowingModule` and `MergeGrowingModule` objects (:gh:`148` by `Stella Douka`_)
- Add `weights_statistics` method to `GrowingModule` and `GrowingContainer` to retrieve statistics of weights in all growing layers. (:gh:`152` by `Théo Rudkiewicz`_)
- Add `ruff` linter to pre-commit hooks and to the CI (:gh:`151` by `Théo Rudkiewicz`_)
- Add `GrowingBlock` to mimic a ResNet 18/34 block. (:gh:`106` by `Théo Rudkiewicz`_)
- fix(RestrictedConv2dGrowingModule.bordered_unfolded_extended_prev_input): Use the correct input size to compute the border effect of the convolution. (:gh:`147` by `Théo Rudkiewicz`_)
- Create a `input_size` property in GrowingModule. (:gh:`143` by `Théo Rudkiewicz`_)
- Improve `GrowingContainer` to allow `GrowingContainer` as submodules (:gh:`133` by `Théo Rudkiewicz`_ and `Stella Douka`_).
- Fix sign errors in `compute_optimal_added_parameters` when using `tensor_m_prev` and in `tensor_n` computation. Add unit tests to cover these cases (:gh:`118` and :gh:`115` by `Théo Rudkiewicz`_).
- Estimate dependencies between activities for faster expansion (:gh:`100` by `Stella Douka`_)
- Makes flattening of input optional in GrowingMLP. Default value is True for backward compatibility (:gh:`108` by `Stéphane Rivaud`_).
- Add the option to handle post layer function that need to grow like BatchNorm (:gh:`105` by `Théo Rudkiewicz`_).
- Add robust `compute_optimal_delta` function to `gromo.utils.tools` with comprehensive dtype handling, automatic LinAlgError fallback to pseudo-inverse, float64 retry mechanism for negative decrease scenarios, and extensive test suite achieving 95% coverage. Function computes optimal weight updates for layer expansion using mathematical formula dW* = M S⁻¹ with full backward compatibility (:gh:`114` by `Stéphane Rivaud`_)
- Refactor `GrowingModule` to centralize `tensor_s_growth` handling (:gh:`109` by `Stéphane Rivaud`_)
- Add `use_projected_gradient` parameter to growing modules to control whether to use projected gradient (`tensor_n`) or raw tensor (`tensor_m_prev`) for computing new neurons. This provides more flexibility in the optimization strategy and improves test coverage for critical code paths (:gh:`104` by `Théo Rudkiewicz`_).
- Fix statistics normalization in `LinearGrowingModule` (:gh:`110` by `Stéphane Rivaud`_)
- Implement systematic test coverage improvement initiative achieving 92% → 95% overall coverage through 4-phase strategic enhancement targeting critical modules: utils.py (80% → 96%), tools.py (78% → 98%), and growing_module.py (92% → 94%). Added 27 comprehensive test methods covering multi-device compatibility, error handling paths, mathematical algorithm edge cases, and abstract class testing via concrete implementations (:gh:`113` by `Stéphane Rivaud`_).
- Fix the `tensor_n` computation in `RestrictedConv2dGrowingModule` (:gh:`103` by `Théo Rudkiewicz`_).
- Add `GrowingBatchNorm1d` and `GrowingBatchNorm2d` modules to support batch normalization in growing networks (:gh:`101` by `Théo Rudkiewicz`_).
- Implemented Conv2dMergeGrowingModule and added support for computing number of parameters in Conv2dGrowingModule (:gh:`94` by `Stella Douka`_)
- Optimize RestrictedConv2dGrowingModule to fasten the simulation of the side effect of a convolution (:gh:`99` by `Théo Rudkiewicz`_).
- Split Conv2dGrowingModule into two subclass `FullConv2dGrowingModule`(that does the same as the previous class) and  `RestrictedConv2dGrowingModule` (that compute only the best 1x1 convolution as the second layer at growth time) (:gh:`92` by `Théo Rudkiewicz`_).
- Code factorization of methods `compute_optimal_added_parameters` and `compute_optimal_delta` that are now abstracted in the `GrowingModule` class. (:gh:`87` by `Théo Rudkiewicz`_).
- Stops automatically computing parameter update in `Conv2dGrowingModule.compute_optimal_added_parameters`to be consistent with `LinearGrowingModule.compute_optimal_added_parameters` (:gh:`87` by `Théo Rudkiewicz`_) .
- Adds a generic GrowingContainer to simplify model management along with unit testing. Propagates modifications to models. (:gh:`77` by `Stéphane Rivaud`_)
- Refactor and simplify repo structure (:gh:`72` and :gh:`73` by `Stella Douka`_)
- Simplify global device handling (:gh:`72` by `Stella Douka`_)
- Integrate an MLP Mixer (:gh:`70` by `Stéphane Rivaud`_)
- Integrate a Residual MLP (:gh:`69` by `Stéphane Rivaud`_)
- Option to restrict action space (:gh:`60` by `Stella Douka`_)
- Add support for Conv2d layers in the sequential case (:gh:`34` by `Théo Rudkiewicz`_)
- Replaced the `assert` statements with `self.assert*` methods in the unit tests (:gh:`50` by `Théo Rudkiewicz`_)
- Reduce unit tests computational load, add parametrized unit tests (:gh:`46` by `Sylvain Chevallier`_)
- Add the possibly to separate S for natural gradient and S for new weights (:gh:`33` by `Théo Rudkiewicz`_)
- Added GPU tracking (:gh:`16` by `Stella Douka`_)
- Added Bayesian Information Criterion for selecting network expansion (:gh:`16` by `Stella Douka`_)
- Unified documentation style (:gh:`14` by `Stella Douka`_)
- Updated Unit Tests (:gh:`14` by `Stella Douka`_)
- Option to disable logging (:gh:`14` by `Stella Douka`_)
- Add CI (:gh:`2` by `Sylvain Chevallier`_)
- Modify LinearGrowingModule to operate on the last dimension of an input tensor with arbitrary shape (:gh:`54` by `Stéphane Rivaud`_)
- Add WideResNet-style dropout support to ResNet with `GrowingDropout2d` modules that preserve network growth (:gh:`243` by `ferdinandlouapre`_)

Bugs
~~~~

- Fix the author credits on the PyPI page, which linked the authors without email to the email of the first author: list the authors by name only and add a maintainer contact (:gh:`278` by `Sylvain Chevallier`_)
- Rename the unused ``**_`` argument of ``GrowingContainer.dummy_select_update`` to ``**kwargs``, as pydoclint >= 0.10 ignores ``_`` and rejected its docstring (:gh:`276` by `Sylvain Chevallier`_)
- Fix ``first_order_improvement`` when ``ignore_singular_values=True``: the new-neuron term now sums the singular values instead of squaring them, consistent with the unit-scaled extension weights, and ``scale_layer_extension`` is adjusted accordingly (:gh:`261` by `Théo Rudkiewicz`_)
- Fix orientation of non-square images in `__make_safe_forward` (:gh:`230` by `Stella Douka`_)
- Address training instability in `GrowingDAG` (:gh:`210` by `Stella Douka`_)
- Fix lingering modules that were not properly deleted (:gh:`210` by `Stella Douka`_)
- Fix sub-modules that are not registered in pytorch (:gh:`179` by `Stella Douka`_)
- Fix persistent value of input volume (:gh:`174` by `Stella Douka`_)
- Fix memory leak in tensor updates (:gh:`138` by `Stella Douka`_)
- Device handling in GrowingMLP, GrowingMLPMixer, and GrowingResidualMLP (:gh:`129` by `Stella Douka`_)
- Delete leftover activity tensors (:gh:`78` & `100` by `Stella Douka`_)
- Fix inconsistency with torch.empty not creating empty tensors (:gh:`78` by `Stella Douka`_)
- Expansion of existing nodes not executed in GrowingDAG (:gh:`78` by `Stella Douka`_)
- Fix the computation of optimal added neurons without natural gradient step (:gh:`74` by `Stéphane Rivaud`_)
- Fix the data type management for growth related computations. (:gh:`79` by `Stéphane Rivaud`_)
- Revert global state changes, solve test issues (:gh:`70` by `Stella Douka`_)
- Fix the data augmentation bug in get_dataset (:gh:`58` by `Stéphane Rivaud`_)
- Use a different scaling factor for input and output extensions. In addition, ``apply_change`` and ``extended_forward`` have now compatible behavior in terms of scaling factor. (:gh:`48` by `Théo Rudkiewicz`_)
- Fix the change application when updating the previous layer (:gh:`48` by `Théo Rudkiewicz`_)
- Fix the sub-selection of added neurons in the sequential case (:gh:`41` by `Théo Rudkiewicz`_)
- Correct codecov upload (:gh:`49` by `Sylvain Chevallier`_)
- Fix dataset input_shape: remove the flattening in data augmentation (:gh:`56` by `Stéphane Rivaud`_)
- Fix memory leak from issue :gh:`96` (:gh:`97` by `Théo Rudkiewicz`_)

API changes
~~~~~~~~~~~

- Drop support for Python 3.10, which reached its end of life, and test on Python 3.11 to 3.14 (:gh:`276` by `Sylvain Chevallier`_)
- ``compute_optimal_updates()`` now exposes primitive boolean controls (``compute_delta``, ``use_covariance``, ``alpha_zero``, ``use_projection``) and growth-related defaults are intentionally unified to ``numerical_threshold=1e-6`` and ``statistical_threshold=1e-3`` for consistency across modules. Migration for direct internal calls: ``compute_optimal_added_parameters()`` is now ``_compute_optimal_added_parameters()``; external users should prefer ``compute_optimal_updates()`` (:gh:`193` by `Stéphane Rivaud`_)
- Allow growth between two `GrowingDAG` modules (:gh:`148` & :gh:`179` by `Stella Douka`_)
- Apply all candidate expansions on the same `GrowingDAG` without deepcopy (:gh:`148` by `Stella Douka`_)
- Moved `compute_optimal_delta` function from LinearMergeGrowingModuke to MergeGrowingModule (:gh:`94` by `Stella Douka`_)
- Renamed AdditionGrowingModule to MergeGrowingModule for clarity (:gh:`84` by `Stella Douka`_)
- Added support for configuration files that override default class arguments (:gh:`38` by `Stella Douka`_)


.. _Sylvain Chevallier: https://github.com/sylvchev
.. _Stella Douka: https://github.com/stelladk
.. _Théo Rudkiewicz: https://github.com/TheoRudkiewicz
.. _Stéphane Rivaud: https://github.com/streethagore
.. _Félix Houdouin: https://github.com/Edarfix
.. _Hugo Mousset: https://github.com/hmousset
.. _ferdinandlouapre: https://github.com/ferdinandlouapre
.. _Pako Maxence TEKOU: https://github.com/maxencelebaron
.. _Ying jin: https://github.com/PineappleBlowsnow
.. _Santiago23florido: https://github.com/Santiago23florido
.. _Junhao Chen: https://github.com/yisuanwang
