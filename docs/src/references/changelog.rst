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

Fixed
#####

* Eliminated module state mutations and internal ``torch.compile`` graph breaks
  in ``PMECalculator`` / ``P3MCalculator`` forward passes (and k-vector
  generation) by computing mesh interpolation weights and k-space filters
  statelessly

`Version 0.6.0 <https://github.com/lab-cosmo/torch-pme/releases/tag/v0.6.0>`_ - 2026-12-03
------------------------------------------------------------------------------------------

Added
#####

* Support for Python 3.15
* ``torchpme.lib.get_ns_ewald`` returns the k-grid size for an ``lr_wavelength``

Changed
#######

* Ewald and dipole calculators keep all k-vectors with a wavelength >=
  ``lr_wavelength``, as documented; the same ``lr_wavelength`` now uses about 8x
  more k-vectors
* Tuners and error bounds take ``prefactor`` into account: ``accuracy`` is an
  absolute RMS force error in the units set by ``prefactor``
* ``CalculatorDipole`` raises ``ValueError`` instead of ``AssertionError`` if only one
  of ``smearing`` and ``lr_wavelength`` is set
* ``KSpaceFilter`` no longer checks its output for NaNs, avoiding a CPU synchronization
  on every call

Fixed
#####

* P3M accuracy for non-orthogonal cells and invariance under rotations
* Slab corrections are now rotation invariant and applied in ``CombinedPotential``
* ``EwaldErrorBounds`` k-space error is linear, not square-root, in
  ``prefactor * sum(charges**2)``
* ``SplinePotential.from_dist`` applied ``prefactor`` twice
* Padded batched Ewald added the k = 0 term once per padding row for potentials
  where it is non-zero
* Padded pairs gave NaNs in float32 for ``InversePowerLawPotential`` (exponent >= 3)
* TorchScript compilation of ``CalculatorDipole`` and of calculators using
  ``InversePowerLawPotential``
* ``torch.compile`` of PME and P3M on CPU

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
