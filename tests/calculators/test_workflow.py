"""
Basic tests if the calculator works and is torch scriptable. Actual tests are done
for the metatensor calculator.
"""

import io
import sys
from pathlib import Path

import pytest
import torch

from torchpme import (
    Calculator,
    CoulombPotential,
    EwaldCalculator,
    InversePowerLawPotential,
    P3MCalculator,
    PMECalculator,
)
from torchpme.prefactors import kcalmol_A

sys.path.append(str(Path(__file__).parents[1]))
from helpers import DEVICES, DTYPES

SMEARING = 1
LR_WAVELENGTH = SMEARING / 4
MESH_SPACING = SMEARING / 4


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    ("CalculatorClass", "params"),
    [
        (
            Calculator,
            {
                "potential": CoulombPotential(smearing=None),
            },
        ),
        (
            EwaldCalculator,
            {
                "potential": CoulombPotential(smearing=SMEARING),
                "lr_wavelength": LR_WAVELENGTH,
            },
        ),
        (
            PMECalculator,
            {
                "potential": CoulombPotential(smearing=SMEARING),
                "mesh_spacing": MESH_SPACING,
            },
        ),
        (
            P3MCalculator,
            {
                "potential": CoulombPotential(smearing=SMEARING),
                "mesh_spacing": MESH_SPACING,
            },
        ),
    ],
)
class TestWorkflow:
    def cscl_system(self, device=None, dtype=None):
        """CsCl crystal. Same as in the madelung test"""
        positions = torch.tensor(
            [[0, 0, 0], [0.5, 0.5, 0.5]], dtype=dtype, device=device
        )
        charges = torch.tensor([1.0, -1.0], dtype=dtype, device=device).reshape((-1, 1))
        cell = torch.eye(3, dtype=dtype, device=device)
        neighbor_indices = torch.tensor([[0, 1]], dtype=torch.int64, device=device)
        neighbor_distances = torch.tensor([0.8660], dtype=dtype, device=device)

        return charges, cell, positions, neighbor_indices, neighbor_distances

    def test_smearing_non_positive(self, CalculatorClass, params, device, dtype):
        if CalculatorClass in [EwaldCalculator, PMECalculator, P3MCalculator]:
            params_mod = params.copy()
            params_mod["potential"] = CoulombPotential(smearing=0.0)
            match = r"`smearing` is 0.0 but must be positive"
            with pytest.raises(ValueError, match=match):
                CalculatorClass(**params_mod)

            match = r"`smearing` is -0.1 but must be positive"
            params_mod["potential"] = CoulombPotential(smearing=-0.1)
            with pytest.raises(ValueError, match=match):
                CalculatorClass(**params_mod)

    def test_interpolation_order_error(self, CalculatorClass, params, device, dtype):
        if CalculatorClass in [PMECalculator, P3MCalculator]:
            match = "`interpolation_nodes` is 10"
            params_mod = params.copy()
            params_mod["interpolation_nodes"] = 10
            with pytest.raises(ValueError, match=match):
                CalculatorClass(**params_mod)

    def test_lr_wavelength_non_positive(self, CalculatorClass, params, device, dtype):
        if CalculatorClass in [EwaldCalculator]:
            params_mod = params.copy()
            params_mod["lr_wavelength"] = 0.0

            match = "`lr_wavelength` is 0.0 but must be positive"
            with pytest.raises(ValueError, match=match):
                CalculatorClass(**params_mod)

            params_mod["lr_wavelength"] = -0.1
            match = "`lr_wavelength` is -0.1 but must be positive"
            with pytest.raises(ValueError, match=match):
                CalculatorClass(**params_mod)

    def test_dtype_device(self, CalculatorClass, params, device, dtype):
        """Test that the output dtype and device are the same as the input."""
        calculator = CalculatorClass(**params)
        calculator.to(device=device, dtype=dtype)
        potential = calculator(*self.cscl_system(device=device, dtype=dtype))

        assert potential.dtype == dtype

        if isinstance(device, torch.device):
            assert potential.device == device
        else:
            assert potential.device.type == device

    def check_operation(self, calculator, device, dtype):
        """Make sure computation runs and returns a torch.Tensor."""
        descriptor = calculator.forward(*self.cscl_system(device=device, dtype=dtype))
        assert type(descriptor) is torch.Tensor

    def test_operation_as_python(self, CalculatorClass, params, device, dtype):
        """Run `check_operation` as a normal python script"""
        calculator = CalculatorClass(**params)
        calculator.to(device=device, dtype=dtype)
        self.check_operation(calculator=calculator, device=device, dtype=dtype)

    def test_operation_as_torch_script(self, CalculatorClass, params, device, dtype):
        """Run `check_operation` as a compiled torch script module."""
        calculator = CalculatorClass(**params)
        calculator.to(device=device, dtype=dtype)
        scripted = torch.jit.script(calculator)
        self.check_operation(calculator=scripted, device=device, dtype=dtype)

    # Inductor falls back to eager for the complex FFT ops
    @pytest.mark.filterwarnings(
        "ignore:Torchinductor does not support code generation for complex operators"
    )
    def test_operation_as_torch_compile(self, CalculatorClass, params, device, dtype):
        """Run `check_operation` as a `torch.compile`d module."""
        calculator = CalculatorClass(**params)
        calculator.to(device=device, dtype=dtype)
        compiled = torch.compile(calculator)
        self.check_operation(calculator=compiled, device=device, dtype=dtype)

    def test_save_load(self, CalculatorClass, params, device, dtype):
        """Test if the calculator can be saved and loaded."""
        calculator = CalculatorClass(**params)
        calculator.to(device=device, dtype=dtype)
        scripted = torch.jit.script(calculator)
        with io.BytesIO() as buffer:
            torch.jit.save(scripted, buffer)
            buffer.seek(0)
            torch.jit.load(buffer)

    def test_not_nan(self, CalculatorClass, params, device, dtype):
        """Make sure derivatives are not NaN."""
        calculator = CalculatorClass(**params)
        calculator.to(device=device, dtype=dtype)
        system = self.cscl_system(device=device, dtype=dtype)
        system[0].requires_grad = True
        system[1].requires_grad = True
        system[2].requires_grad = True
        system[-1].requires_grad = True
        energy = calculator.forward(*system).sum()

        # charges
        assert not torch.isnan(
            torch.autograd.grad(energy, system[0], retain_graph=True)[0]
        ).any()

        # neighbor distances
        assert not torch.isnan(
            torch.autograd.grad(energy, system[-1], retain_graph=True)[0]
        ).any()

        # positions, cell
        if CalculatorClass in [PMECalculator, P3MCalculator]:
            assert not torch.isnan(
                torch.autograd.grad(energy, system[1], retain_graph=True)[0]
            ).any()
            assert not torch.isnan(
                torch.autograd.grad(energy, system[2], retain_graph=True)[0]
            ).any()

    def test_smearing_incompatability(self, CalculatorClass, params, device, dtype):
        """Test that the calculator raises an error if the potential and calculator are incompatible."""
        if type(CalculatorClass) in [EwaldCalculator, PMECalculator, P3MCalculator]:
            params["potential"] = CoulombPotential(smearing=None)
            with pytest.raises(
                TypeError, match="Must specify smearing to use a potential with .*"
            ):
                CalculatorClass(**params)

    def test_periodicity_true_value(
        self,
        CalculatorClass,
        params,
        device,
        dtype,
    ):
        """Test that values coincide with values from LAMMPS"""
        true_value = -383.44635
        if CalculatorClass in [EwaldCalculator]:
            charges, cell, positions, neighbor_indices, neighbor_distances = (
                self.cscl_system(device=device, dtype=dtype)
            )
            cell = torch.tensor([10, 10, 30], dtype=dtype, device=device).diag()
            res = (
                CalculatorClass(**params)
                .to(device)
                .forward(
                    charges=charges,
                    cell=cell,
                    positions=positions,
                    neighbor_indices=neighbor_indices,
                    neighbor_distances=neighbor_distances,
                    periodic=torch.tensor([True, True, False], device=device),
                )
                .T
                @ charges
            )
            assert torch.allclose(
                res * kcalmol_A,
                torch.tensor(true_value, dtype=dtype, device=device),
                rtol=1e-3,
            )

    def test_potential_and_calculator_incompatability(
        self,
        CalculatorClass,
        params,
        device,
        dtype,
    ):
        """Test that the calculator raises an error if the potential and calculator are incompatible."""
        params["potential"] = torch.jit.script(params["potential"])
        with pytest.raises(
            TypeError, match="Potential must be an instance of Potential, got.*"
        ):
            CalculatorClass(**params)


def test_p3m_skewed_cell():
    """
    P3M used to return NaNs for this strongly skewed cell in float32 (see #182). The
    result has to be finite and agree with Ewald.
    """
    p3m = P3MCalculator(
        potential=CoulombPotential(smearing=1, exclusion_radius=4.5),
        interpolation_nodes=5,
        full_neighbor_list=True,
        mesh_spacing=0.5,
    )
    ewald = EwaldCalculator(
        potential=CoulombPotential(smearing=1, exclusion_radius=4.5),
        full_neighbor_list=True,
        lr_wavelength=0.25,
    )

    charges = torch.ones([4, 1])
    positions = torch.arange(4 * 3).reshape(4, 3).to(torch.float32)
    cell = torch.tensor(
        [
            [-2.2958, -0.5882, -0.0797],
            [1.3575, -0.2575, -1.9272],
            [1.9694, -5.7254, 2.1524],
        ],
    )

    neighbor_indices = torch.zeros((0, 2), dtype=torch.int64)
    neighbor_distances = torch.zeros((0,))

    inputs = (charges, cell, positions, neighbor_indices, neighbor_distances)
    potential = p3m.forward(*inputs)
    reference = ewald.forward(*inputs)

    assert torch.isfinite(potential).all()
    error = (potential - reference).abs().max() / reference.abs().max()
    assert error < 1e-5


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    ("CalculatorClass", "params"),
    [
        (
            EwaldCalculator,
            {
                "potential": InversePowerLawPotential(exponent=1, smearing=SMEARING),
                "lr_wavelength": LR_WAVELENGTH,
            },
        ),
        (
            EwaldCalculator,
            {
                "potential": InversePowerLawPotential(exponent=2, smearing=SMEARING),
                "lr_wavelength": LR_WAVELENGTH,
            },
        ),
        (
            PMECalculator,
            {
                "potential": InversePowerLawPotential(exponent=1, smearing=SMEARING),
                "mesh_spacing": MESH_SPACING,
            },
        ),
        (
            PMECalculator,
            {
                "potential": InversePowerLawPotential(exponent=2, smearing=SMEARING),
                "mesh_spacing": MESH_SPACING,
            },
        ),
        (
            P3MCalculator,
            {
                "potential": InversePowerLawPotential(exponent=1, smearing=SMEARING),
                "mesh_spacing": MESH_SPACING,
            },
        ),
        (
            P3MCalculator,
            {
                "potential": InversePowerLawPotential(exponent=2, smearing=SMEARING),
                "mesh_spacing": MESH_SPACING,
            },
        ),
    ],
)
class TestInversePowerLawWorkflow:
    """TorchScript workflow for calculators using an `InversePowerLawPotential`."""

    def system(self, device=None, dtype=None):
        positions = torch.tensor(
            [[0.1, 0.2, 0.3], [0.6, 0.4, 0.8]], dtype=dtype, device=device
        )
        charges = torch.tensor([[1.0], [-1.0]], dtype=dtype, device=device)
        cell = torch.eye(3, dtype=dtype, device=device)
        neighbor_indices = torch.tensor([[0, 1]], device=device)
        neighbor_distances = torch.linalg.norm(positions[1] - positions[0]).reshape(1)

        return charges, cell, positions, neighbor_indices, neighbor_distances

    def check_operation(self, calculator, reference, device, dtype):
        """Compare against the eager `reference`, with 3D and 2D periodicity."""
        system = self.system(device=device, dtype=dtype)
        for periodic in [None, torch.tensor([True, True, False], device=device)]:
            torch.testing.assert_close(
                calculator.forward(*system, periodic=periodic),
                reference.forward(*system, periodic=periodic),
            )

    def test_operation_as_torch_script(self, CalculatorClass, params, device, dtype):
        """Run `check_operation` as a compiled torch script module."""
        calculator = CalculatorClass(**params)
        calculator.to(device=device, dtype=dtype)
        scripted = torch.jit.script(calculator)
        self.check_operation(scripted, calculator, device=device, dtype=dtype)

    def test_save_load(self, CalculatorClass, params, device, dtype):
        """Run `check_operation` on a saved and loaded torch script module."""
        calculator = CalculatorClass(**params)
        calculator.to(device=device, dtype=dtype)
        scripted = torch.jit.script(calculator)
        with io.BytesIO() as buffer:
            torch.jit.save(scripted, buffer)
            buffer.seek(0)
            loaded = torch.jit.load(buffer)
        self.check_operation(loaded, calculator, device=device, dtype=dtype)


@pytest.mark.parametrize("CalculatorClass", [PMECalculator, P3MCalculator])
def test_mesh_calculators_no_state_mutation(CalculatorClass):
    """PME/P3M forward passes must not mutate interpolator or filter state (#220)."""
    calculator = CalculatorClass(
        potential=CoulombPotential(smearing=SMEARING),
        mesh_spacing=MESH_SPACING,
    ).double()

    cell_before = calculator.mesh_interpolator.cell.clone()
    ns_before = calculator.mesh_interpolator.ns_mesh.clone()
    weights_before = calculator.mesh_interpolator.interpolation_weights.clone()
    kfilter_before = calculator.kspace_filter._kfilter.clone()

    positions = torch.tensor([[0.1, 0.2, 0.3], [0.6, 0.4, 0.8]], dtype=torch.float64)
    charges = torch.tensor([[1.0], [-1.0]], dtype=torch.float64)
    cell = torch.eye(3, dtype=torch.float64) * 2.0
    neighbor_indices = torch.tensor([[0, 1]], dtype=torch.int64)
    neighbor_distances = torch.linalg.norm(positions[1] - positions[0]).reshape(1)

    _ = calculator.forward(
        charges, cell, positions, neighbor_indices, neighbor_distances
    )

    assert torch.equal(calculator.mesh_interpolator.cell, cell_before)
    assert torch.equal(calculator.mesh_interpolator.ns_mesh, ns_before)
    assert torch.equal(
        calculator.mesh_interpolator.interpolation_weights, weights_before
    )
    assert torch.equal(calculator.kspace_filter._kfilter, kfilter_before)


@pytest.mark.filterwarnings(
    "ignore:Torchinductor does not support code generation for complex operators"
)
@pytest.mark.parametrize(
    ("CalculatorClass", "params"),
    [
        (
            EwaldCalculator,
            {
                "potential": CoulombPotential(smearing=SMEARING),
                "lr_wavelength": LR_WAVELENGTH,
            },
        ),
        (
            PMECalculator,
            {
                "potential": CoulombPotential(smearing=SMEARING),
                "mesh_spacing": MESH_SPACING,
            },
        ),
        (
            P3MCalculator,
            {
                "potential": CoulombPotential(smearing=SMEARING),
                "mesh_spacing": MESH_SPACING,
            },
        ),
    ],
)
def test_torch_compile_no_kspace_graph_breaks(CalculatorClass, params):
    """K-space calculators should trace without internal graph breaks (#220)."""
    calculator = CalculatorClass(**params).double()
    positions = torch.tensor(
        [[0.1, 0.2, 0.3], [0.6, 0.4, 0.8], [0.3, 0.7, 0.2]], dtype=torch.float64
    )
    charges = torch.tensor([[1.0], [-0.5], [-0.5]], dtype=torch.float64)
    cell = torch.eye(3, dtype=torch.float64) * 2.0
    neighbor_indices = torch.tensor([[0, 1]], dtype=torch.int64)
    neighbor_distances = torch.linalg.norm(positions[1] - positions[0]).reshape(1)
    inputs = (charges, cell, positions, neighbor_indices, neighbor_distances)

    if CalculatorClass in (PMECalculator, P3MCalculator):
        torch._dynamo.reset()
        with torch._dynamo.config.patch(capture_scalar_outputs=False):
            explained = torch._dynamo.explain(calculator)(*inputs)
        assert explained.graph_break_count <= 3

    torch._dynamo.reset()
    with torch._dynamo.config.patch(capture_scalar_outputs=True):
        explained_full = torch._dynamo.explain(calculator)(*inputs)
        assert explained_full.graph_count == 1
        assert explained_full.graph_break_count == 0

        compiled = torch.compile(calculator, fullgraph=True)
        torch.testing.assert_close(compiled(*inputs), calculator(*inputs))


@pytest.mark.filterwarnings(
    "ignore:Torchinductor does not support code generation for complex operators",
    "ignore:`torch._prims_common.check` is deprecated:FutureWarning",
    "ignore:The .grad attribute of a Tensor that is not a leaf Tensor is being accessed:UserWarning",
)
@pytest.mark.parametrize(
    ("CalculatorClass", "interpolation_nodes"),
    [
        (PMECalculator, 4),
        (P3MCalculator, 1),
    ],
)
def test_torch_compile_autograd_and_odd_atoms(CalculatorClass, interpolation_nodes):
    """Compiled PME/P3M match eager forward & gradients on odd N, multi-channel, 2D PBC."""
    calculator = CalculatorClass(
        potential=CoulombPotential(smearing=SMEARING),
        mesh_spacing=0.5,
        interpolation_nodes=interpolation_nodes,
    ).double()

    cell = torch.tensor(
        [[2.1, 0.2, 0.0], [0.1, 2.3, 0.15], [0.0, 0.1, 2.5]], dtype=torch.float64
    )
    positions = torch.tensor(
        [[0.2, 0.4, 0.6], [1.1, 0.8, 1.3], [1.7, 1.9, 0.5]], dtype=torch.float64
    )
    charges = torch.tensor(
        [[1.0, -0.3], [-0.5, 0.8], [-0.5, -0.5]], dtype=torch.float64
    )
    neighbor_indices = torch.tensor([[0, 1], [1, 2]], dtype=torch.int64)
    neighbor_distances = torch.linalg.norm(
        positions[neighbor_indices[:, 1]] - positions[neighbor_indices[:, 0]], dim=1
    )
    periodic = torch.tensor([True, True, False])

    q_ref, c_ref, p_ref, d_ref = (
        t.clone().detach().requires_grad_(True)
        for t in (charges, cell, positions, neighbor_distances)
    )
    out_ref = calculator(
        q_ref, c_ref, p_ref, neighbor_indices, d_ref, periodic=periodic
    )
    grads_ref = torch.autograd.grad(out_ref.sum(), (q_ref, c_ref, p_ref, d_ref))

    torch._dynamo.reset()
    compiled = torch.compile(calculator)
    q_cmp, c_cmp, p_cmp, d_cmp = (
        t.clone().detach().requires_grad_(True)
        for t in (charges, cell, positions, neighbor_distances)
    )
    out_cmp = compiled(q_cmp, c_cmp, p_cmp, neighbor_indices, d_cmp, periodic=periodic)
    grads_cmp = torch.autograd.grad(out_cmp.sum(), (q_cmp, c_cmp, p_cmp, d_cmp))

    torch.testing.assert_close(out_cmp, out_ref)
    for g_cmp, g_ref in zip(grads_cmp, grads_ref, strict=True):
        assert not torch.isnan(g_cmp).any()
        torch.testing.assert_close(g_cmp, g_ref)
