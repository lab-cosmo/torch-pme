import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from ase.io import read

import torchpme
from torchpme import (
    CoulombPotential,
    EwaldCalculator,
    InversePowerLawPotential,
    P3MCalculator,
    PMECalculator,
)

sys.path.append(str(Path(__file__).parents[1]))
from helpers import (
    COULOMB_TEST_FRAMES,
    compute_distances,
    define_crystal,
    neighbor_list,
)

DTYPE = torch.float64


def generate_orthogonal_transformations():
    # Generate rotation matrix along x-axis
    def rot_x(phi):
        rot = torch.zeros((3, 3), dtype=DTYPE)
        rot[0, 0] = rot[1, 1] = math.cos(phi)
        rot[0, 1] = -math.sin(phi)
        rot[1, 0] = math.sin(phi)
        rot[2, 2] = 1.0

        return rot

    # Generate rotation matrix along z-axis
    def rot_z(theta):
        rot = torch.zeros((3, 3), dtype=DTYPE)
        rot[0, 0] = rot[2, 2] = math.cos(theta)
        rot[0, 2] = math.sin(theta)
        rot[2, 0] = -math.sin(theta)
        rot[1, 1] = 1.0

        return rot

    # Generate a few rotation matrices
    rot_1 = rot_z(0.987654)
    rot_2 = rot_z(1.23456) @ rot_x(0.82321)
    transformations = [rot_1, rot_2]

    # make sure that the generated transformations are indeed orthogonal
    for q in transformations:
        id = torch.eye(3, dtype=DTYPE)
        id_2 = q.T @ q
        torch.testing.assert_close(id, id_2, atol=1e-15, rtol=1e-15)

    return transformations


@pytest.mark.parametrize("calc_name", ["ewald", "pme", "p3m"])
@pytest.mark.parametrize(
    "crystal_name",
    [
        "CsCl",
        "NaCl_primitive",
        "NaCl_cubic",
        "zincblende",
        "wurtzite",
        "cu2o",
        "fluorite",
    ],
)
@pytest.mark.parametrize("scaling_factor", [1 / 2.0353610, 1.0, 3.4951291])
@pytest.mark.parametrize("full_neighbor_list", [True, False])
def test_madelung(crystal_name, scaling_factor, calc_name, full_neighbor_list):
    """
    Check that the Madelung constants obtained from the Ewald sum calculator matches
    the reference values.
    In this test, only the charge-neutral crystal systems are chosen for which the
    potential converges relatively quickly, while the systems with a net charge are
    treated separately below.
    The structures cover a broad range of simple crystals, with cells ranging from cubic
    to triclinic, as well as cation-anion ratios of 1:1, 1:2 and 2:1.
    """
    # Get input parameters and adjust to account for scaling
    pos, charges, cell, madelung_ref, num_units = define_crystal(
        crystal_name, dtype=DTYPE
    )
    pos *= scaling_factor
    cell *= scaling_factor
    madelung_ref /= scaling_factor
    charges = charges.reshape((-1, 1))

    # Define calculator and tolerances
    if calc_name == "ewald":
        sr_cutoff = scaling_factor
        smearing = sr_cutoff / 5.0
        lr_wavelength = smearing
        calc = EwaldCalculator(
            InversePowerLawPotential(exponent=1, smearing=smearing),
            lr_wavelength=lr_wavelength,
            full_neighbor_list=full_neighbor_list,
        )
        rtol = 4e-6
    elif calc_name == "pme":
        sr_cutoff = 2 * scaling_factor
        smearing = sr_cutoff / 5.0
        calc = PMECalculator(
            InversePowerLawPotential(
                exponent=1,
                smearing=smearing,
            ),
            mesh_spacing=smearing / 8,
            full_neighbor_list=full_neighbor_list,
        )
        rtol = 9e-4
    elif calc_name == "p3m":
        sr_cutoff = 2 * scaling_factor
        smearing = sr_cutoff / 5.0
        calc = P3MCalculator(
            CoulombPotential(smearing=smearing),
            mesh_spacing=smearing / 8,
            full_neighbor_list=full_neighbor_list,
        )
        rtol = 9e-4

    # Compute neighbor list
    neighbor_indices, neighbor_distances = neighbor_list(
        positions=pos,
        periodic=True,
        box=cell,
        cutoff=sr_cutoff,
        full_neighbor_list=full_neighbor_list,
    )
    calc.to(DTYPE)
    # Compute potential and compare against target value using default hypers
    potentials = calc.forward(
        positions=pos,
        charges=charges,
        cell=cell,
        neighbor_indices=neighbor_indices,
        neighbor_distances=neighbor_distances,
    )
    energies = potentials * charges
    madelung = -torch.sum(energies) / num_units

    torch.testing.assert_close(madelung, madelung_ref, atol=0.0, rtol=rtol)


# Since structures without charge neutrality show slower convergence, these
# structures are tested separately.
@pytest.mark.parametrize(
    "crystal_name",
    [
        "wigner_sc",
        "wigner_fcc",
        "wigner_fcc_cubiccell",
        "wigner_bcc",
        "wigner_bcc_cubiccell",
    ],
)
@pytest.mark.parametrize("scaling_factor", [0.4325, 1.0, 2.0353610])
def test_wigner(crystal_name, scaling_factor):
    """
    Check that the energy of a Wigner solid obtained from the Ewald sum calculator
    matches the reference values.
    In this test, the Wigner solids are defined by placing arranging positively charged
    point particles on a bcc lattice, leading to a net charge of the unit cell if we
    only look at the ions. This charge is compensated by a homogeneous neutral back-
    ground charge of opposite sign (physically: completely delocalized electrons).

    The presence of a net charge (due to the particles but without background) leads
    to numerically slower convergence of the relevant sums.
    """
    # Get parameters defining atomic positions, cell and charges
    positions, charges, cell, madelung_ref, _ = define_crystal(
        crystal_name, dtype=DTYPE
    )
    positions *= scaling_factor
    cell *= scaling_factor
    madelung_ref /= scaling_factor

    # Compute neighbor list
    neighbor_indices, neighbor_distances = neighbor_list(
        positions=positions, periodic=True, box=cell
    )

    # The first value of 0.1 corresponds to what would be
    # chosen by default for the "wigner_sc" or "wigner_bcc_cubiccell" structure.
    for smearing in [0.1, 0.06, 0.019]:
        # Readjust smearing parameter to match nearest neighbor distance
        if crystal_name in ["wigner_fcc", "wigner_fcc_cubiccell"]:
            smeareff = smearing / np.sqrt(2)
        elif crystal_name in ["wigner_bcc_cubiccell", "wigner_bcc"]:
            smeareff = smearing * np.sqrt(3) / 2
        elif crystal_name == "wigner_sc":
            smeareff = smearing
        smeareff *= scaling_factor

        # Compute potential and compare against reference
        calc = EwaldCalculator(
            InversePowerLawPotential(exponent=1, smearing=smeareff),
            lr_wavelength=smeareff,
        )
        calc.to(DTYPE)
        potentials = calc.forward(
            positions=positions,
            charges=charges,
            cell=cell,
            neighbor_indices=neighbor_indices,
            neighbor_distances=neighbor_distances,
        )
        energies = potentials * charges
        energies_ref = -torch.ones_like(energies) * madelung_ref / 2
        torch.testing.assert_close(energies, energies_ref, atol=0.0, rtol=4.2e-6)


@pytest.mark.parametrize("cutoff", [5.54])
@pytest.mark.parametrize("frame_index", [0, 1])
@pytest.mark.parametrize("scaling_factor", [0.43, 1.33])
@pytest.mark.parametrize("ortho", generate_orthogonal_transformations())
@pytest.mark.parametrize("calc_name", ["ewald", "pme", "p3m"])
@pytest.mark.parametrize("full_neighbor_list", [True, False])
def test_random_structure(
    cutoff, frame_index, scaling_factor, ortho, calc_name, full_neighbor_list
):
    """
    Verify that energy, forces and stress agree with GROMACS.

    Structures consisting of 4 Na and 4 Cl atoms placed randomly in cubic cells of
    varying sizes.

    GROMACS values are computed with SPME and parameters as defined in the manual:
    https://manual.gromacs.org/documentation/current/user-guide/mdp-options.html#ewald

    .. code-block:: none

        coulombtype = PME fourierspacing = 0.01 ; 1/nm
        pme_order = 8
        rcoulomb = 0.3  ; nm
    """
    frame = read(COULOMB_TEST_FRAMES, frame_index)

    positions = scaling_factor * torch.tensor(frame.positions, dtype=DTYPE) @ ortho
    cell = scaling_factor * torch.tensor(frame.cell.array, dtype=DTYPE) @ ortho
    charges = torch.tensor(frame.get_initial_charges(), dtype=DTYPE).reshape((-1, 1))

    cutoff *= scaling_factor
    smearing = cutoff / 6.0

    if calc_name == "ewald":
        calc = EwaldCalculator(
            CoulombPotential(smearing=smearing, prefactor=torchpme.prefactors.eV_A),
            lr_wavelength=smearing,
            full_neighbor_list=full_neighbor_list,
        )

    elif calc_name == "pme":
        calc = PMECalculator(
            CoulombPotential(smearing=smearing, prefactor=torchpme.prefactors.eV_A),
            mesh_spacing=smearing / 8.0,
            full_neighbor_list=full_neighbor_list,
        )
    elif calc_name == "p3m":
        calc = P3MCalculator(
            CoulombPotential(smearing=smearing, prefactor=torchpme.prefactors.eV_A),
            mesh_spacing=smearing / 8.0,
            full_neighbor_list=full_neighbor_list,
        )

    neighbor_indices, neighbor_shifts = neighbor_list(
        positions=positions,
        periodic=True,
        box=cell,
        cutoff=cutoff,
        full_neighbor_list=full_neighbor_list,
        neighbor_shifts=True,
    )

    # Use manual distance calculation to avoiding issues with the torchscript version of
    # vesin on Windows. See https://github.com/Luthaf/vesin/issues/21 for more details.
    positions.requires_grad = True

    neighbor_distances = compute_distances(
        positions=positions,
        neighbor_indices=neighbor_indices,
        cell=cell,
        neighbor_shifts=neighbor_shifts,
    )

    calc.to(DTYPE)
    potentials = calc.forward(
        positions=positions,
        charges=charges,
        cell=cell,
        neighbor_indices=neighbor_indices,
        neighbor_distances=neighbor_distances,
    )

    # Compute energy
    energy = torch.sum(potentials * charges)
    energy_target = (
        torch.tensor(frame.get_potential_energy(), dtype=DTYPE) / scaling_factor
    )
    torch.testing.assert_close(energy, energy_target, atol=0.0, rtol=1e-4)

    # Compute forces
    forces = torch.autograd.grad(-energy, positions)[0]
    forces_target = torch.tensor(frame.get_forces(), dtype=DTYPE) / scaling_factor**2
    torch.testing.assert_close(forces, forces_target @ ortho, atol=0.0, rtol=5e-3)

    # Compute stress
    def energy_wrt_strain(strain):
        strained_R = positions + torch.einsum("ab,ib->ia", strain, positions)
        strained_cell = cell + torch.einsum("ab,Ab->Aa", strain, cell)

        neighbor_distances = compute_distances(
            strained_R,
            neighbor_indices,
            cell=strained_cell,
            neighbor_shifts=neighbor_shifts,
        )
        return (
            charges
            * calc(
                charges=charges,
                cell=strained_cell,
                positions=strained_R,
                neighbor_indices=neighbor_indices,
                neighbor_distances=neighbor_distances,
            )
        ).sum()

    strain = torch.zeros(3, 3, dtype=DTYPE)
    strain.requires_grad = True
    energy = energy_wrt_strain(strain)

    stress = torch.autograd.grad(energy, strain)[0]
    stress_target = (
        torch.tensor(
            frame.get_stress(voigt=False, include_ideal_gas=False), dtype=DTYPE
        )
        / scaling_factor
    )
    stress_target *= 2.0  # convert from GROMACS "virial"

    # stress is a tensor -- we rotate across *both* indices
    # note that we apply the reverse rotation, and therefore transpose
    stress_target = torch.einsum("ab,aA,bB->AB", stress_target, ortho, ortho)

    torch.testing.assert_close(stress, stress_target, atol=0.0, rtol=5e-3)


TRICLINIC_CELL = torch.tensor(
    [[6.0, 0.0, 0.0], [2.0, 5.5, 0.0], [1.0, 1.5, 5.0]], dtype=DTYPE
)


def random_triclinic_system(seed):
    generator = torch.Generator().manual_seed(seed)
    charges = torch.randn((16, 1), dtype=DTYPE, generator=generator)
    charges -= charges.mean()
    positions = torch.rand((16, 3), dtype=DTYPE, generator=generator) @ TRICLINIC_CELL
    return charges, positions


def long_range_energy_and_forces(calc, charges, cell, positions):
    # no neighbors: only the k-space part and its corrections contribute
    positions = positions.clone().requires_grad_(True)
    potentials = calc.forward(
        charges=charges,
        cell=cell,
        positions=positions,
        neighbor_indices=torch.zeros((0, 2), dtype=torch.int64),
        neighbor_distances=torch.zeros((0,), dtype=DTYPE),
    )
    energy = torch.sum(charges * potentials)
    forces = -torch.autograd.grad(energy, positions)[0]
    return energy.detach(), forces


@pytest.mark.parametrize("ortho", generate_orthogonal_transformations())
@pytest.mark.parametrize(
    ("CalculatorClass", "params"),
    [
        (EwaldCalculator, {"lr_wavelength": 0.75}),
        (PMECalculator, {"mesh_spacing": 0.75}),
        (P3MCalculator, {"mesh_spacing": 0.75}),
    ],
)
def test_rotation_invariance(CalculatorClass, params, ortho):
    """Rigidly rotating a triclinic system rotates the forces and keeps the energy."""
    charges, positions = random_triclinic_system(seed=0)
    calc = CalculatorClass(CoulombPotential(smearing=1.0), **params)
    calc.to(dtype=DTYPE)

    energy, forces = long_range_energy_and_forces(
        calc, charges, TRICLINIC_CELL, positions
    )
    energy_rot, forces_rot = long_range_energy_and_forces(
        calc, charges, TRICLINIC_CELL @ ortho, positions @ ortho
    )

    torch.testing.assert_close(energy_rot, energy, atol=0.0, rtol=1e-10)
    torch.testing.assert_close(forces_rot, forces @ ortho, atol=1e-10, rtol=1e-8)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_p3m_triclinic(seed):
    """P3M agrees with a converged Ewald sum in a triclinic cell."""
    charges, positions = random_triclinic_system(seed)
    ewald = EwaldCalculator(CoulombPotential(smearing=1.0), lr_wavelength=0.5)
    p3m = P3MCalculator(CoulombPotential(smearing=1.0), mesh_spacing=0.375)
    ewald.to(dtype=DTYPE)
    p3m.to(dtype=DTYPE)

    energy_ref, forces_ref = long_range_energy_and_forces(
        ewald, charges, TRICLINIC_CELL, positions
    )
    energy, forces = long_range_energy_and_forces(
        p3m, charges, TRICLINIC_CELL, positions
    )

    torch.testing.assert_close(energy, energy_ref, atol=0.0, rtol=1e-5)
    forces_error = torch.linalg.norm(forces - forces_ref)
    assert forces_error / torch.linalg.norm(forces_ref) < 3e-4
