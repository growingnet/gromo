======
GrowRA
======

.. automodule:: gromo.growra.module
   :no-index:

.. currentmodule:: gromo.growra.module

--------------
Adapter blocks
--------------

.. autosummary::
    :toctree: generated/
    :template: class.rst

    GrowRALinear
    GrowRAConv2d
    GrowRABlock

------------------------------
Normalization of the new ranks
------------------------------

.. autosummary::
    :toctree: generated/
    :template: class.rst

    GrowRANormalization
    FactorScaling

------
Models
------

.. automodule:: gromo.growra.container
   :no-index:

.. currentmodule:: gromo.growra.container

.. autosummary::
    :toctree: generated/
    :template: class.rst

    GrowRAModel

.. autosummary::
    :toctree: generated/
    :template: function.rst

    get_growra_model
    get_growra_modules
    get_growra_parameters
    get_growra_state_dict
    load_growra_state_dict
    merge_all_growra
