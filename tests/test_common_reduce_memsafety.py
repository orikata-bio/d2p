"""Regression for block-wide shared-memory reduction primitives across CUDA backends
(``src/common/reduce.cuh`` and operator-local ``block_reduce_sum*`` helpers).

``block_reduce_sum`` combines per-warp partial sums through a reused
``__shared__ float shared[32]`` scratch buffer. When a kernel calls it more than
once in the same block, the next call's write to ``shared[]`` can race the previous
call's read (write-after-read) unless a ``__syncthreads()`` separates them. The fix
places a trailing barrier inside every ``block_reduce_*`` primitive so the scratch
buffer is free-on-return.

This regression exercises every operator whose CUDA backward / boundary-grad kernels
issue back-to-back ``block_reduce_sum*`` calls:

  * nw_affine — ``nw_affine_backward_diag_kernel`` and
    ``nw_affine_boundary_gap_grad_kernel`` (``common/reduce.cuh``)
  * sw_affine — ``sw_affine_backward_diag_kernel`` (``common/reduce.cuh``)
  * lev       — ``lev_backward_diag_kernel`` and ``lev_boundary_grad_kernel``
    (``src/lev/kernels.cu``)
  * osa       — ``osa_backward_diag_kernel`` and ``osa_boundary_grad_kernel``
    (``src/osa/kernels.cu``)
  * damerau   — ``damerau_backward_diag_kernel`` and ``damerau_boundary_grad_kernel``
    (``src/damerau/kernels.cu``)

All launch multi-warp blocks on ragged batches and compare (a) CUDA parameter
gradients vs. the race-free CPU backend, and (b) run-to-run CUDA repeatability.

Note: a green run does not by itself prove the race is gone — races are timing
dependent. The authoritative proof is ``compute-sanitizer --tool racecheck`` (run
on CUDA hardware); these tests are behavioral regression guards.
"""

import pytest
import torch

try:
    import d2p
    D2P_AVAILABLE = True
except ImportError:
    D2P_AVAILABLE = False

CUDA_AVAILABLE = torch.cuda.is_available()

pytestmark = pytest.mark.skipif(
    not (D2P_AVAILABLE and CUDA_AVAILABLE),
    reason="block_reduce_sum WAR regression needs the CUDA d2p backend",
)

# Affine operators whose CUDA backward path issues back-to-back block_reduce_sum
# calls. Each ``*_with_grads`` returns (score/partition, posteriors, grad_open,
# grad_ext, grad_T); grad_open/grad_ext (indices 2/3) flow through the reduction.
AFFINE_WITH_GRADS = {
    "nw_affine": "soft_nw_affine_with_grads",
    "sw_affine": "soft_sw_affine_with_grads",
}

GAP_OPEN, GAP_EXT, TEMPERATURE = -1.7, -0.4, 1.0


def _max_diff(a, b):
    return (a.cpu() - b.cpu()).abs().max().item()


def _make_masked_batch():
    """Large ragged batch: 8 warps active, lengths spanning short->full, and
    boundary-adjacent scores pushed low so the boundary gap-grad kernel (the second
    back-to-back reduction site) accumulates real masked partial sums."""
    B, max_L1, max_L2 = 8, 40, 44
    torch.manual_seed(20260707)
    scores = torch.randn(B, max_L1, max_L2)
    # Force posterior/beta mass toward the leading-gap boundary states.
    scores[:, 0, :] -= 2.5
    scores[:, :, 0] -= 2.5
    lengths = torch.tensor(
        [
            [max_L1, max_L2],
            [max_L1 - 7, max_L2 - 9],
            [max_L1 - 20, max_L2 - 4],
            [max_L1 - 3, max_L2 - 30],
            [12, 9],
            [max_L1, max_L2 - 1],
            [max_L1 - 15, max_L2 - 15],
            [5, 7],
        ],
        dtype=torch.int32,
    )
    return scores, lengths


@pytest.mark.parametrize("op_name", list(AFFINE_WITH_GRADS))
def test_gap_grads_match_cpu_backend(op_name):
    """CUDA gap grads (via back-to-back block_reduce_sum) must match the race-free
    CPU backend. A WAR corruption of the reduction yields a gross grad mismatch."""
    with_grads = getattr(d2p, AFFINE_WITH_GRADS[op_name])
    scores, lengths = _make_masked_batch()

    _, post_cpu, grad_open_cpu, grad_ext_cpu, grad_T_cpu = with_grads(
        scores, GAP_OPEN, GAP_EXT, TEMPERATURE, lengths
    )
    _, post_cuda, grad_open_cuda, grad_ext_cuda, grad_T_cuda = with_grads(
        scores.cuda(), GAP_OPEN, GAP_EXT, TEMPERATURE, lengths.cuda()
    )

    # Tolerances match the established nw_affine CPU/CUDA parity invariant
    # (tests/test_soft_nw_affine.py::TestCPUCUDA::test_cuda_with_grads_cpu_parity).
    assert torch.allclose(post_cpu, post_cuda.cpu(), rtol=1e-3, atol=1e-4), \
        f"{op_name} posteriors CPU/CUDA mismatch: max diff = {_max_diff(post_cpu, post_cuda)}"
    assert torch.allclose(grad_open_cpu, grad_open_cuda.cpu(), rtol=1e-2, atol=2e-3), \
        f"{op_name} grad_open CPU/CUDA mismatch: max diff = {_max_diff(grad_open_cpu, grad_open_cuda)}"
    assert torch.allclose(grad_ext_cpu, grad_ext_cuda.cpu(), rtol=1e-2, atol=2e-3), \
        f"{op_name} grad_ext CPU/CUDA mismatch: max diff = {_max_diff(grad_ext_cpu, grad_ext_cuda)}"
    assert torch.allclose(grad_T_cpu, grad_T_cuda.cpu(), rtol=1e-2, atol=2e-3), \
        f"{op_name} grad_T CPU/CUDA mismatch: max diff = {_max_diff(grad_T_cpu, grad_T_cuda)}"


# Edit-distance operators whose CUDA backward & boundary kernels issue
# back-to-back block_reduce_sum* calls across 3 or 4 parameter gradients.
EDIT_WITH_GRADS = ("lev", "osa", "damerau")


def _make_edit_batch():
    """Ragged batch tailored for Levenshtein / OSA / Damerau back-to-back reductions."""
    B, max_L1, max_L2 = 8, 36, 40
    torch.manual_seed(20260708)
    sub_costs = torch.rand(B, max_L1, max_L2) + 0.1
    trans_mask = (torch.rand(B, max_L1, max_L2) < 0.35).float()
    trans_mask[:, 0, :] = 0
    trans_mask[:, :, 0] = 0
    trans_src = torch.full((B, max_L1, max_L2, 2), -1, dtype=torch.int32)
    for i in range(1, max_L1):
        for j in range(1, max_L2):
            if trans_mask[0, i, j] > 0:
                trans_src[:, i, j, 0] = i - 1
                trans_src[:, i, j, 1] = j - 1
    lengths = torch.tensor(
        [
            [max_L1, max_L2],
            [max_L1 - 6, max_L2 - 8],
            [max_L1 - 18, max_L2 - 4],
            [max_L1 - 3, max_L2 - 24],
            [12, 9],
            [max_L1, max_L2 - 1],
            [max_L1 - 14, max_L2 - 14],
            [5, 7],
        ],
        dtype=torch.int32,
    )
    return sub_costs, trans_mask, trans_src, lengths


def _run_edit_with_grads(op_name, sub_costs, trans_mask, trans_src, lengths):
    if op_name == "lev":
        _, post, grad_ins, grad_del, grad_T = d2p.soft_levenshtein_with_grads(
            sub_costs, 1.1, 0.9, TEMPERATURE, lengths
        )
        return {"post": post, "grad_ins": grad_ins, "grad_del": grad_del, "grad_T": grad_T}
    if op_name == "osa":
        _, post, grad_T, grad_ins, grad_del, grad_trans = d2p.soft_osa_with_grads(
            sub_costs, trans_mask, 1.1, 0.9, 1.3, TEMPERATURE, lengths
        )
        return {
            "post": post,
            "grad_T": grad_T,
            "grad_ins": grad_ins,
            "grad_del": grad_del,
            "grad_trans": grad_trans,
        }
    _, post, grad_T, grad_ins, grad_del, grad_trans = d2p.soft_damerau_with_grads(
        sub_costs, trans_src, 1.1, 0.9, 1.3, TEMPERATURE, lengths
    )
    return {
        "post": post,
        "grad_T": grad_T,
        "grad_ins": grad_ins,
        "grad_del": grad_del,
        "grad_trans": grad_trans,
    }


@pytest.mark.parametrize("op_name", EDIT_WITH_GRADS)
def test_edit_grads_match_cpu_backend(op_name):
    """CUDA edit-distance parameter grads must match the race-free CPU backend."""
    sub_costs, trans_mask, trans_src, lengths = _make_edit_batch()
    cpu_out = _run_edit_with_grads(op_name, sub_costs, trans_mask, trans_src, lengths)
    cuda_out = _run_edit_with_grads(
        op_name, sub_costs.cuda(), trans_mask.cuda(), trans_src.cuda(), lengths.cuda()
    )

    for key, expected in cpu_out.items():
        actual = cuda_out[key].cpu()
        rtol, atol = (1e-3, 1e-4) if key == "post" else (1e-2, 2e-3)
        assert torch.allclose(expected, actual, rtol=rtol, atol=atol), \
            f"{op_name} {key} CPU/CUDA mismatch: max diff = {_max_diff(expected, actual)}"


@pytest.mark.parametrize("op_name", EDIT_WITH_GRADS)
def test_edit_grads_repeatable_cuda(op_name):
    """Repeated CUDA evaluations of edit-distance grads must remain deterministic."""
    sub_costs, trans_mask, trans_src, lengths = _make_edit_batch()
    sub_c, mask_c, src_c, len_c = (
        sub_costs.cuda(),
        trans_mask.cuda(),
        trans_src.cuda(),
        lengths.cuda(),
    )
    baseline = _run_edit_with_grads(op_name, sub_c, mask_c, src_c, len_c)
    for run in range(1, 12):
        current = _run_edit_with_grads(op_name, sub_c, mask_c, src_c, len_c)
        for key, expected in baseline.items():
            if key == "post":
                continue
            assert torch.allclose(expected, current[key]), \
                f"{op_name} {key} run {run} drift: max diff = {_max_diff(expected, current[key])}"


@pytest.mark.parametrize("op_name", list(AFFINE_WITH_GRADS))
def test_gap_grads_repeatable_cuda(op_name):
    """Repeated CUDA evaluations of the same inputs must agree. A timing-dependent
    WAR race in the shared reduction buffer surfaces as run-to-run drift in the gap
    gradients (which a single CPU/CUDA comparison could miss if the race is flaky)."""
    with_grads = getattr(d2p, AFFINE_WITH_GRADS[op_name])
    scores, lengths = _make_masked_batch()
    scores_c, lengths_c = scores.cuda(), lengths.cuda()

    _, _, grad_open0, grad_ext0, grad_T0 = with_grads(
        scores_c, GAP_OPEN, GAP_EXT, TEMPERATURE, lengths_c
    )
    for run in range(1, 12):
        _, _, grad_open_i, grad_ext_i, grad_T_i = with_grads(
            scores_c, GAP_OPEN, GAP_EXT, TEMPERATURE, lengths_c
        )
        assert torch.allclose(grad_open0, grad_open_i), \
            f"{op_name} grad_open run {run} drift: max diff = {_max_diff(grad_open0, grad_open_i)}"
        assert torch.allclose(grad_ext0, grad_ext_i), \
            f"{op_name} grad_ext run {run} drift: max diff = {_max_diff(grad_ext0, grad_ext_i)}"
        assert torch.allclose(grad_T0, grad_T_i), \
            f"{op_name} grad_T run {run} drift: max diff = {_max_diff(grad_T0, grad_T_i)}"
