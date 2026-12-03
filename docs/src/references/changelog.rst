.. _userdoc-changelog:

Changelog
=========

All notable changes to ``torch-pme`` are documented here, following the `keep a
changelog <https://keepachangelog.com/en/1.1.0/>`_ format. This project follows
`Semantic Versioning <https://semver.org/spec/v2.0.0.html>`_.

.. Possible sections for each release:

.. Added
.. #####

.. Fixed
.. #####

.. Changed
.. #######

.. Removed
.. #######

`Unreleased <https://github.com/lab-cosmo/torch-pme/>`_
-------------------------------------------------------

Added
#####

* Support for Python 3.15.
* ``torchpme.lib.get_ns_ewald`` returns the k-grid size for an ``lr_wavelength``.

Changed
#######

* ``CalculatorDipole`` raises ``ValueError`` instead of ``AssertionError`` if only
  one of ``smearing`` and ``lr_wavelength`` is set.
* ``KSpaceFilter.forward`` no longer checks its result for NaNs. The check required a
  CPU synchronization on every call, and the NaNs it caught in P3M came from the
  influence function bug fixed in this release.

Fixed
#####

* ``InversePowerLawPotential`` can be compiled with TorchScript again with torch
  2.14 and later. ``exp1`` no longer uses a custom ``torch.autograd.Function``.
* Calculators using an ``InversePowerLawPotential`` (also inside a
  ``CombinedPotential``) can be compiled with TorchScript again;
  ``InversePowerLawPotential.pbc_correction`` no longer calls ``super()``.
* ``CalculatorDipole`` can be compiled with TorchScript.
* Ewald calculators keep all k-vectors with a wavelength >= ``lr_wavelength``, as
  documented, instead of about half of them. The same ``lr_wavelength`` now uses
  about 8x more k-vectors which will reduce the performance.
* The k-space error of ``EwaldErrorBounds`` is linear in
  ``prefactor * sum(charges**2)``, not square-root (#215).
* The tuners include ``prefactor`` in their error bounds, so ``accuracy`` is an
  absolute RMS force error in the units set by ``prefactor``.
* Slab electrostatic corrections now use the periodic plane's normal and
  perpendicular cell height, preserving energies and forces under rigid rotations
  and nonorthogonal cell choices.
* ``P3MCalculator`` is now accurate for non-orthogonal cells and invariant under
  rotations of the system. The P3M influence function used the Cartesian components
  of the k-vectors instead of their projections on the cell vectors.
* Batched Ewald evaluation with padded ``kvectors`` gives the same result as
  evaluating each system separately for potentials with a non-zero k = 0 term
  (``InversePowerLawPotential`` with exponent > 3, ``SplinePotential``). The zero
  k-vectors used for padding added this term once per padding row.
* Padded pairs (``pair_mask``) no longer produce NaNs in float32 for
  ``InversePowerLawPotential`` with exponent >= 3.

`Version 0.5.0 <https://github.com/lab-cosmo/torch-pme/releases/tag/v0.5.0>`_ - 2026-06-30
------------------------------------------------------------------------------------------

Fixed
#####

*  Correct limit for k -> 0 limit for p larger than 3
*  Fix get_ns_mesh under torch.compile on CUDA
*  Fixed issue with latest ``metatensor`` and ``metatomic`` versions

Removed
#######

* Removed support for Python 3.9

`Version 0.4.0 <https://github.com/lab-cosmo/torch-pme/releases/tag/v0.4.0>`_ - 2026-01-20
------------------------------------------------------------------------------------------

Added
#####

* Add support for batched calculations

Changed
#######

* ``prefactor`` is now a parameter of the ``Potential`` classes instead of the
  ``Calculator`` classes.


`Version 0.3.2 <https://github.com/lab-cosmo/torch-pme/releases/tag/v0.3.2>`_ - 2025-10-07
------------------------------------------------------------------------------------------

Added
#####

* Add support for slab geometries in Ewald and PME calculators

Fixed
#####

* Fix the error formula of Ewald used in tuning
* Fix wrong parameter checking

`Version 0.3.1 <https://github.com/lab-cosmo/torch-pme/releases/tag/v0.3.1>`_ - 2025-06-01
------------------------------------------------------------------------------------------

Added
#####

* Add a nan check for ``KSpaceFilter``
* Allow passing ``full_neighbor_list`` and ``prefactor`` to tuning functions
* Added backlink to the Cookbook
* Fix the lr_wavelength in the combined potential example to make the results coincide with the theoretical ones
* Update paper reference to JCP
* Introduce a new cutoff function for more aggressive exclusion.

Fixed
#####

* Fix gradient recording in Quickstart
* Update metatensor bindings to metatomic


Fixed
#####

* Fix exclusion_radius to work in a direct calculator

`Version 0.3.0 <https://github.com/lab-cosmo/torch-pme/releases/tag/v0.3.0>`_ - 2025-02-21
------------------------------------------------------------------------------------------

Added
#####

* Added support for Python 3.13
* Updated to ``metatensor-torch`` version 0.7
* Add a method to select a subset of a neighbor list based on a new ``cutoff``
  (:meth:`torchpme.tuning.tuner.TunerBase.filter_neighbors`)
* Added an *Ewald* calculator  for computing dipole-dipole interactions
  (:class:`torchpme.CalculatorDipole`) using a dipolar potential
  (:class:`torchpme.PotentialDipole`)
* Better documentation for for ``cell``, ``charges`` and ``positions`` parameters

Removed
#######

* Remove ``device`` and ``dtype`` from the init from all ``Calculator``, ``Potential``
  and ``Tuning`` classes

`Version 0.2.0 <https://github.com/lab-cosmo/torch-pme/releases/tag/v0.2.0>`_ - 2025-01-23
------------------------------------------------------------------------------------------

Added
#####

* Added a PyTorch implementation of the exponential integral function
* Added ``dtype`` and ``device`` for ``Calculator`` classes
* Added an example on the tuning scheme and usage, and how to optimize the ``cutoff``

Changed
#######

* Removed ``utils`` module. ``utils.tuning`` and ``utils.prefactor`` are now in the root
  of the package; ``utils.splines`` is now in the ``lib`` module
* Tuning now uses a grid-search based scheme, instead of a gradient based scheme
* Tuning functions no longer takes the ``cutoff`` parameter, and thus does not
  support a built-in NL calculation.
* Refactor the :class:`torchpme.InversePowerLawPotential` class to restrict the
  exponent to integer values

Fixed
#####

* Ensured consistency of ``dtype`` and ``device`` in the ``Potential`` and
  ``Calculator`` classses
* Fixed consistency of ``dtype`` and ``device`` in the :class:`torchpme.SplinePotential`
  class
* Fix inconsistent ``cutoff`` in neighbor list example
* All calculators now check if the cell is zero if the potential is range-separated

`Version 0.1.0 <https://github.com/lab-cosmo/torch-pme/releases/tag/v0.1.0>`_ - 2024-12-05
------------------------------------------------------------------------------------------

Added
#####

* First release outside of the lab
