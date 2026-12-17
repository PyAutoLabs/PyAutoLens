=============
Mass Profiles
=============

Total [ag.mp]
-------------

The ``Isothermal`` / ``PowerLaw`` family are the standard **untruncated** profiles for
galaxy-scale and multi-galaxy lenses (no host halo, so no tidal truncation). The ``dPIE``
family are **tidally truncated** profiles for the member galaxies of group- and
cluster-scale lenses, whose ``r_cut`` encodes stripping by the host halo's potential
(``dPIEMass`` is parameterized by Lenstool's native ``sigma`` — the fiducial dispersion
sigma_LT; ``dPIEMassB0`` by the deflection normalization ``b0``).

.. currentmodule:: autogalaxy.profiles.mass

.. autosummary::
   :toctree: _autosummary
   :template: custom-class-template.rst
   :recursive:

   PowerLawCore
   PowerLawCoreSph
   PowerLawBroken
   PowerLawBrokenSph
   IsothermalCore
   IsothermalCoreSph
   PowerLaw
   PowerLawSph
   Isothermal
   IsothermalSph
   dPIEMass
   dPIEMassSph
   dPIEMassB0
   dPIEMassB0Sph
   PIEMass
   dPIEPotential
   dPIEPotentialSph

Mass Sheets [ag.mp]
-------------------

.. currentmodule:: autogalaxy.profiles.mass

.. autosummary::
   :toctree: _autosummary
   :template: custom-class-template.rst
   :recursive:

   ExternalShear
   ExternalPotential
   MassSheet
   MassSheetFrame

Multipoles [ag.mp]
------------------

.. currentmodule:: autogalaxy.profiles.mass

.. autosummary::
   :toctree: _autosummary
   :template: custom-class-template.rst
   :recursive:

   PowerLawMultipole
   PowerLawMultipoleElliptical

Point Mass [ag.mp]
------------------

.. currentmodule:: autogalaxy.profiles.mass

.. autosummary::
   :toctree: _autosummary
   :template: custom-class-template.rst
   :recursive:

   PointMass
   SMBH
   SMBHBinary

Stellar [ag.mp]
---------------

.. currentmodule:: autogalaxy.profiles.mass

.. autosummary::
   :toctree: _autosummary
   :template: custom-class-template.rst
   :recursive:

   Gaussian
   GaussianGradient
   Sersic
   SersicSph
   SersicApertureMass
   SersicStellarMass
   SersicCore
   SersicCoreSph
   Exponential
   ExponentialSph
   DevVaucouleurs
   DevVaucouleursSph
   SersicGradient
   SersicGradientSph
   Chameleon
   ChameleonSph

Dark [ag.mp]
------------

.. currentmodule:: autogalaxy.profiles.mass

.. autosummary::
   :toctree: _autosummary
   :template: custom-class-template.rst
   :recursive:

   gNFW
   gNFWSph
   gNFWApertureMass
   gNFWApertureMassSph
   gNFWM200
   gNFWM200Sph
   gNFWMCRLudlow
   gNFWVirialMassConcSph
   gNFWVirialMassgNFWConcSph
   NFW
   NFWSph
   NFWApertureMass
   NFWApertureMassSph
   NFWM200
   NFWM200Sph
   Ludlow16
   Duffy08
   NFWMCRDuffySph
   NFWMCRLudlow
   NFWMCRLudlowSph
   NFWMCRScatterLudlow
   NFWMCRScatterLudlowSph
   NFWVirialMassConcSph
   NFWTruncatedSph
   NFWTruncatedMCRDuffySph
   NFWTruncatedMCRLudlowSph
   NFWTruncatedMCRScatterLudlowSph
   cNFW
   cNFWSph
   cNFWMCRLudlow
   cNFWMCRLudlowSph
   cNFWMCRScatterLudlow
   cNFWMCRScatterLudlowSph

Stellar Light+Mass [ag.lmp]
---------------------------

Combined light-and-mass profiles whose ``image_2d_from`` and ``convergence_2d_from`` share
a single parametric shape via a ``mass_to_light_ratio`` parameter.

.. currentmodule:: autogalaxy.profiles.light_and_mass_profiles

.. autosummary::
   :toctree: _autosummary
   :template: custom-class-template.rst
   :recursive:

   Gaussian
   GaussianGradient
   Sersic
   SersicSph
   SersicCore
   SersicCoreSph
   SersicGradient
   SersicGradientSph
   Exponential
   ExponentialSph
   ExponentialGradient
   ExponentialGradientSph
   DevVaucouleurs
   DevVaucouleursSph
   Chameleon
   ChameleonSph

Linear Light+Mass [ag.lmp_linear]
---------------------------------

The inversion-aware variants of ``ag.lmp.*`` — same parametric shapes and
``mass_to_light_ratio`` semantics, with ``intensity`` solved analytically via the linear
inversion during each likelihood evaluation rather than as a free non-linear parameter.

.. currentmodule:: autogalaxy.profiles.light_linear_and_mass_profiles

.. autosummary::
   :toctree: _autosummary
   :template: custom-class-template.rst
   :recursive:

   Gaussian
   GaussianGradient
   Sersic
   SersicSph
   SersicCore
   SersicCoreSph
   SersicGradient
   SersicGradientSph
   Exponential
   ExponentialSph
   ExponentialGradient
   ExponentialGradientSph
   DevVaucouleurs
   DevVaucouleursSph
