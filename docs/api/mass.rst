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
sigma_LT; ``dPIEMassSigma0`` by the central velocity dispersion ``sigma_0``, which is sqrt(3/2) times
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
   dPIEMassSigma0
   dPIEMassSigma0Sph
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

   NFW
   NFWSph
   NFWM200
   NFWM200Sph
   NFWApertureMass
   NFWApertureMassSph
   gNFW
   gNFWSph
   gNFWM200
   gNFWM200Sph
   gNFWApertureMass
   gNFWApertureMassSph
   cNFW
   cNFWSph
   cNFWM200
   cNFWM200Sph
   NFWTruncatedSph
   NFWTruncatedM200Sph
   KaplinghatCoredNFWSph
   KaplinghatCoredNFWM200Sph
   YangSIDMSph
   YangSIDMM200Sph
   Ludlow16
   Duffy08
   ConcentrationRelation

Dark, for existing models [ag.mp]
---------------------------------

Each of these classes combines a halo shape with one mass-concentration relation or definition of the
virial mass. They keep working. New models should use the ``M200`` class of the same shape, which takes
the concentration as a separate input: the page of each class names it.

.. currentmodule:: autogalaxy.profiles.mass

.. autosummary::
   :toctree: _autosummary
   :template: custom-class-template.rst
   :recursive:

   NFWMCRLudlow
   NFWMCRLudlowSph
   NFWMCRScatterLudlow
   NFWMCRScatterLudlowSph
   NFWMCRDuffySph
   NFWVirialMassConcSph
   gNFWMCRLudlow
   gNFWVirialMassConcSph
   gNFWVirialMassgNFWConcSph
   cNFWMCRLudlow
   cNFWMCRLudlowSph
   cNFWMCRScatterLudlow
   cNFWMCRScatterLudlowSph
   NFWTruncatedMCRLudlowSph
   NFWTruncatedMCRScatterLudlowSph
   NFWTruncatedMCRDuffySph
   KaplinghatCoredNFWMCRLudlowSph
   YangSIDMMCRLudlowSph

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
