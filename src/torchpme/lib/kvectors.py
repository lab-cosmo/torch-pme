import torch
from torch.nn.utils.rnn import pad_sequence


def get_ns_mesh(cell: torch.Tensor, mesh_spacing: float):
    """
    Computes the mesh size given a target mesh spacing and cell
    getting the closest powers of 2 to help with FFT.

    :param cell: torch.tensor of shape ``(3, 3)``, where ``cell[i]`` is the i-th basis
        vector of the unit cell
    :param mesh_spacing: float
    :param differentiable: boll

    :return: torch.tensor of length 3 containing the mesh size
    """
    basis_norms = torch.linalg.norm(cell, dim=1)
    ns_approx = basis_norms / mesh_spacing
    ns_actual_approx = 2 * ns_approx + 1  # actual number of mesh points
    # ns = [nx, ny, nz], closest power of 2 (helps for FT efficiency).
    return torch.pow(2, torch.ceil(torch.log2(ns_actual_approx)).long())


def get_ns_ewald(cell: torch.Tensor, lr_wavelength: float) -> torch.Tensor:
    r"""
    Compute the number of k-points per reciprocal direction for the Ewald sum.

    The grid keeps all reciprocal space vectors with a wavelength :math:`\geq`
    ``lr_wavelength``, i.e. :math:`|\mathbf{k}| \leq 2\pi / \lambda`.

    For :math:`\mathbf{k} = \sum_j n_j \mathbf{b}_j` the integer coefficients obey
    :math:`|n_j| = |\mathbf{k} \cdot \mathbf{a}_j| / 2\pi \leq |\mathbf{a}_j| /
    \lambda`, so keeping :math:`|n_j| \leq m_j = \lceil |\mathbf{a}_j| / \lambda
    \rceil` covers the sphere for any cell shape. An odd ``ns = 2 m + 1`` makes
    :func:`torch.fft.fftfreq` return the symmetric range :math:`-m, \dots, m`.

    :param cell: torch.tensor of shape ``(3, 3)``, where ``cell[i]`` is the i-th basis
        vector of the unit cell
    :param lr_wavelength: smallest wavelength that is kept in the Fourier sum

    :return: torch.tensor of length 3 containing the number of k-points
    """
    basis_norms = torch.linalg.norm(cell, dim=1)
    return 2 * torch.ceil(basis_norms / lr_wavelength).long() + 1


def _fft_integer_freqs(
    n: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    idx = torch.arange(n, device=device, dtype=dtype)
    return torch.where(idx < (n + 1) // 2, idx, idx - n)


def _generate_kvectors_from_ints(
    cell: torch.Tensor,
    nx: int,
    ny: int,
    nz: int,
    for_ewald: bool,
    inverse_cell: torch.Tensor | None = None,
) -> torch.Tensor:
    if inverse_cell is None:
        if cell.is_cuda:
            # use function that does not synchronize with the CPU
            inverse_cell = torch.linalg.inv_ex(cell)[0]
        else:
            inverse_cell = torch.linalg.inv(cell)

    reciprocal_cell = 2 * torch.pi * inverse_cell.T
    bx = reciprocal_cell[0]
    by = reciprocal_cell[1]
    bz = reciprocal_cell[2]

    # Generate reciprocal space integer frequency indices matching
    # n * torch.fft.fftfreq(n) (and n * torch.fft.rfftfreq(n) for the z axis of mesh
    # calculators) without calling torch.fft.{r}fftfreq on data-dependent sizes.
    kxs = bx * _fft_integer_freqs(nx, cell.device, cell.dtype).unsqueeze(-1)
    kys = by * _fft_integer_freqs(ny, cell.device, cell.dtype).unsqueeze(-1)

    if for_ewald:
        kzs = bz * _fft_integer_freqs(nz, cell.device, cell.dtype).unsqueeze(-1)
    else:
        kzs = bz * torch.arange(
            nz // 2 + 1, device=cell.device, dtype=cell.dtype
        ).unsqueeze(-1)

    # then take the cartesian product (all possible combinations, same as meshgrid)
    # via broadcasting (to avoid instantiating intermediates), and sum up
    return kxs[:, None, None] + kys[None, :, None] + kzs[None, None, :]


def _generate_kvectors(
    cell: torch.Tensor, ns: torch.Tensor, for_ewald: bool
) -> torch.Tensor:
    # Check that all provided parameters have the correct shapes and are consistent
    # with each other
    if cell.shape != (3, 3):
        raise ValueError(f"cell of shape {list(cell.shape)} should be of shape (3, 3)")

    if ns.shape != (3,):
        raise ValueError(f"ns of shape {list(ns.shape)} should be of shape (3, )")

    if ns.device != cell.device:
        raise ValueError(
            f"`ns` and `cell` are not on the same device, got {ns.device} and "
            f"{cell.device}."
        )

    ns_cpu = ns.cpu()
    if not torch.jit.is_scripting():
        ns_list = ns_cpu.tolist()
        nx = int(ns_list[0])
        ny = int(ns_list[1])
        nz = int(ns_list[2])
        if torch.compiler.is_compiling():
            torch._check(nx > 0)
            torch._check(ny > 0)
            torch._check(nz > 0)
    else:
        nx = int(ns_cpu[0])
        ny = int(ns_cpu[1])
        nz = int(ns_cpu[2])

    return _generate_kvectors_from_ints(
        cell=cell, nx=nx, ny=ny, nz=nz, for_ewald=for_ewald
    )


def generate_kvectors_for_mesh(cell: torch.Tensor, ns: torch.Tensor) -> torch.Tensor:
    """
    Compute all reciprocal space vectors for Fourier space sums.

    This variant is used in combination with **mesh based calculators** using the fast
    fourier transform (FFT) algorithm.

    :param cell: torch.tensor of shape ``(3, 3)``, where ``cell[i]`` is the i-th basis
        vector of the unit cell
    :param ns: torch.tensor of shape ``(3,)`` and dtype int
        ``ns = [nx, ny, nz]`` contains the number of mesh points in the x-, y- and
        z-direction, respectively. For faster performance during the Fast Fourier
        Transform (FFT) it is recommended to use values of nx, ny and nz that are
        powers of 2.


    :return: torch.tensor of shape ``(nx, ny, nz, 3)`` containing all reciprocal
        space vectors that will be used in the (FFT-based) mesh calculators.
        Note that ``k_vectors[0,0,0] = [0,0,0]`` always is the zero vector.

    .. seealso::

        :func:`generate_kvectors_for_ewald` for a function to be used for Ewald
        calculators.
    """
    return _generate_kvectors(cell=cell, ns=ns, for_ewald=False)


def generate_kvectors_for_ewald(
    cell: torch.Tensor,
    ns: torch.Tensor,
) -> torch.Tensor:
    """
    Compute all reciprocal space vectors for Fourier space sums.

    This variant is used with the **Ewald calculator**, in which the sum over the
    reciprocal space vectors is performed explicitly rather than using the fast Fourier
    transform (FFT) algorithm.

    The main difference with :func:`generate_kvectors_for_mesh` is the shape of the
    output tensor (see documentation on return) and the fact that the full set of
    reciprocal space vectors is returned, rather than the FFT-optimized set that roughly
    contains only half of the vectors.

    :param cell: torch.tensor of shape ``(3, 3)``, where ``cell[i]`` is the i-th basis
        vector of the unit cell
    :param ns: torch.tensor of shape ``(3,)`` and dtype int
        ``ns = [nx, ny, nz]`` contains the number of mesh points in the x-, y- and
        z-direction, respectively.

    :return: torch.tensor of shape ``(n, 3)`` containing all reciprocal
        space vectors that will be used in the Ewald calculator.
        Note that ``k_vectors[0] = [0,0,0]`` always is the zero vector.

    .. seealso::

        :func:`generate_kvectors_for_mesh` for a function to be used with mesh based
        calculators like PME.
    """
    return _generate_kvectors(cell=cell, ns=ns, for_ewald=True).reshape(-1, 3)


def compute_batched_kvectors(
    lr_wavelength: float,
    cells: torch.Tensor,
) -> torch.Tensor:
    r"""
    Generate k-vectors for multiple systems in batches.

    :param lr_wavelength: Spatial resolution used for the long-range (reciprocal space)
        part of the Ewald sum. More concretely, all Fourier space vectors with a
        wavelength >= this value will be kept.
    :param cells: torch.tensor of shape ``(B, 3, 3)``, where ``cell[i]`` is the i-th
        basis vector of the unit cell for system i in the batch of size B.

    """
    all_kvectors = []
    for cell in cells:
        ns = get_ns_ewald(cell, lr_wavelength)
        kvectors = generate_kvectors_for_ewald(ns=ns, cell=cell)
        all_kvectors.append(kvectors)
    # We do not return masks here; instead, we rely on the fact that for the Coulomb
    # potential, the k = 0 vector is ignored in the calculations and can therefore be
    # safely padded with zeros.
    return pad_sequence(all_kvectors, batch_first=True)
