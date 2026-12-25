Cosmology
=========

The cosmology sets the distances to galaxies. **PyAutoLens** uses its own cosmology objects, which support JAX and whose parameters can be free parameters of a model.

``Planck18`` is the default everywhere. A ``Tracer`` and every analysis take a ``cosmology``, and mass profiles such as ``NFWM200`` and ``dPIEMass`` follow it, so a cosmology is not input to a mass profile.

.. code-block:: python

    import autofit as af
    import autolens as al

    cosmology = al.cosmo.Planck18(H0=70.0)

    cosmology = af.Model(al.cosmo.FlatLambdaCDM)
    cosmology.Om0 = af.UniformPrior(lower_limit=0.1, upper_limit=0.6)

To fit cosmological parameters, include the ``cosmology`` model beside the ``galaxies``: ``af.Collection(galaxies=galaxies, cosmology=cosmology)``.

.. currentmodule:: autogalaxy.cosmology

.. autosummary::
   :toctree: _autosummary
   :template: custom-class-template.rst
   :recursive:

   Planck18
   Planck15
   FlatLambdaCDM
   FlatwCDM
   LensingCosmology

.. autosummary::
   :toctree: _autosummary

   default_cosmology
