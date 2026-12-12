"""
Collection of helper functions involving QuTip
Contact: Josias Langbehn JLangbehn@zedat.fu-berlin.de
"""
import logging

logger = logging.getLogger(__name__)

import os

import numpy as np
import qutip as qt
import scipy
from scipy.linalg import orth
import scipy.integrate as scintegrate

from sympy.physics.quantum.cg import CG as clebsch_gordan
import warnings
import multiprocessing as mp
import h5py
import time
import datetime as dt

import matplotlib.pyplot as plt

from functools import reduce
import itertools

import json

from typing import Sequence, List, Tuple

sx, sy, sz = qt.sigmax(), qt.sigmay(), qt.sigmaz()
sp = 1 / 2 * (sx + 1j * sy)
sm = 1 / 2 * (sx - 1j * sy)
s0 = qt.qeye(2)

def qt_to_np(qt_obj):
    if isinstance(qt_obj, qt.Qobj):
        return qt_obj.full()
    if isinstance(qt_obj, (np.ndarray, list)):
        return np.array([x.full() for x in qt_obj])
    
def _householder_to_e0(x):
    """
    Complex Householder: returns unitary U s.t. U @ x = alpha * e0.
    """
    x = np.asarray(x, dtype=np.complex128).reshape(-1)
    n = x.size
    normx = np.linalg.norm(x)
    if normx == 0:
        raise ValueError("State has zero norm.")

    e0 = np.zeros(n, dtype=np.complex128)
    e0[0] = 1.0

    # Choose alpha to avoid cancellation: alpha = -exp(i*arg(x0)) * ||x||
    x0 = x[0]
    phase = 1.0 if x0 == 0 else x0 / abs(x0)
    alpha = -phase * normx

    v = x - alpha * e0
    vnorm = np.linalg.norm(v)
    if vnorm == 0:
        # x already proportional to e0: U = I
        return np.eye(n, dtype=np.complex128)

    v = v / vnorm
    # Householder: U = I - 2 v v^† (unitary, Hermitian)
    U = np.eye(n, dtype=np.complex128) - 2.0 * np.outer(v, v.conj())
    return U
    
def apply_two_site_qutrit(ψ, il, op, N):
    """
    Apply a two-site operator op (shape 9x9) acting on sites (il, il+1)
    of an N-site qutrit chain to the statevector ψ (length 3**N).

    Conventions:
      - Sites are 0-indexed: il = 0..N-2
      - ψ is flattened in C-order corresponding to tensor indices (s0, s1, ..., s_{N-1}),
        each s_k in {0,1,2}.
      - op acts on the combined basis |s_il, s_{il+1}> with ordering
        index = 3*s_il + s_{il+1}  (lexicographic).

    Returns:
      ψ_out: flattened statevector of length 3**N (complex128)
    """
    ψ = np.asarray(ψ)
    if ψ.ndim != 1:
        raise ValueError("ψ must be a 1D statevector.")

    if not (0 <= il <= N - 1):
        raise ValueError(f"il must be between 0 and N-1 (got il={il}, N={N}).")

    op = np.asarray(op)
    if op.shape != (9, 9):
        raise ValueError(f"op must have shape (9,9); got {op.shape}.")

    d = 3**N
    if ψ.shape[0] != d:
        raise ValueError(f"ψ length {ψ.shape[0]} does not match 3**N={d}.")

    # Reshape ψ into an N-index tensor with qutrit legs
    ψ_t = ψ.reshape((3,) * N)

    # Bring the two target sites (il, il+1) to the front
    axes = (il, il + 1) + tuple(k for k in range(N) if k not in (il, il + 1))
    ψ_perm = np.transpose(ψ_t, axes=axes)  # shape (3,3,3,...,3)

    # Merge first two legs into dimension 9, and the rest into dimension 3**(N-2)
    rest = 3 ** (N - 2)
    ψ_mat = ψ_perm.reshape(9, rest)

    # Apply the 9x9 operator on the left index
    out_mat = op @ ψ_mat

    # Un-reshape back to tensor form and invert the permutation
    out_perm = out_mat.reshape((3, 3) + (3,) * (N - 2))

    inv_axes = np.empty(N, dtype=int)
    inv_axes[list(axes)] = np.arange(N)  # inverse permutation of `axes`
    out_t = np.transpose(out_perm, axes=inv_axes)

    return out_t.reshape(d)


def apply_op_on_sites(psi, op, sites, N, q):
    """
    Apply an operator `op` acting on an arbitrary list of sites `sites`
    (not necessarily adjacent) of an N-site chain with local dimension q.

    This never builds the full q**N x q**N operator. It works by permuting
    tensor axes so the acted-on sites come first, applying op, then permuting back.

    Parameters
    ----------
    psi : np.ndarray
        State vector of shape (q**N,) or tensor of shape (q,)*N.
    op : np.ndarray
        Operator acting on the Hilbert space of the selected sites.
        Accepted shapes:
          - matrix: (q**k, q**k)
          - tensor: (q,)*k + (q,)*k  (will be reshaped)
        where k = len(sites).
    sites : sequence of int
        List/tuple of distinct site indices in [0, N-1] where op acts non-trivially.
        The ORDER matters: it defines which tensor factor corresponds to which site.
        Example: sites=[3,1] means op acts on (site 3) ⊗ (site 1) in that order.
    N : int
        Number of sites.
    q : int
        Local dimension.

    Returns
    -------
    np.ndarray
        State after applying the operator, with the same shape as `psi`.

    Notes
    -----
    - No periodic boundary conditions are handled implicitly here; just pass the
      actual site indices you want (mod N yourself if you like).
    - This routine assumes `sites` are valid and distinct.
    """
    sites = tuple(int(s) for s in sites)
    k = len(sites)

    if not (1 <= k <= N):
        raise ValueError(f"len(sites)=k must satisfy 1<=k<=N, got k={k}, N={N}.")
    if len(set(sites)) != k:
        raise ValueError(f"`sites` must be distinct, got {sites}.")
    if any(s < 0 or s >= N for s in sites):
        raise ValueError(f"All site indices must be in [0, N-1]. Got {sites}.")

    # Prepare operator as (q**k, q**k)
    op = np.asarray(op)
    qk = q ** k
    if op.shape != (qk, qk):
        if op.size != qk * qk:
            raise ValueError(
                f"`op` must be reshapeable to ({qk},{qk}). Got shape {op.shape}, size {op.size}."
            )
        op = op.reshape(qk, qk)

    # Prepare state as tensor (q,)*N
    psi_arr = np.asarray(psi)
    original_shape = psi_arr.shape
    if psi_arr.ndim == 1:
        if psi_arr.size != q ** N:
            raise ValueError(f"`psi` has size {psi_arr.size}, expected {q**N} (=q**N).")
        psi_tensor = psi_arr.reshape((q,) * N)
        vector_in = True
    elif psi_arr.ndim == N:
        if psi_arr.shape != (q,) * N:
            raise ValueError(f"`psi` tensor shape must be {(q,)*N}, got {psi_arr.shape}.")
        psi_tensor = psi_arr
        vector_in = False
    else:
        raise ValueError("`psi` must be a vector of length q**N or a tensor of shape (q,)*N.")

    # Permute axes: acted-on sites first, remaining sites after (keeping their relative order)
    remaining = [i for i in range(N) if i not in sites]
    perm = list(sites) + remaining
    inv_perm = np.empty(N, dtype=int)
    inv_perm[perm] = np.arange(N)

    psi_perm = np.transpose(psi_tensor, axes=perm)

    # Reshape to (q**k, q**(N-k)), apply op on the left, reshape back
    psi_mat = psi_perm.reshape(qk, q ** (N - k))
    out_mat = op @ psi_mat
    out_perm = out_mat.reshape((q,) * N)

    # Undo permutation
    out_tensor = np.transpose(out_perm, axes=inv_perm)

    # Return in the same shape as input
    return out_tensor.reshape(q ** N) if vector_in else out_tensor.reshape(original_shape)


def apply_k_local_op(psi, op, N, q, k, start, pbc=True):
    """
    Apply a k-site operator (given as a q^k x q^k matrix) to an N-site state psi,
    where the operator acts on k adjacent sites starting at `start`.

    Supports periodic boundary conditions (PBC) by wrapping indices modulo N.

    Parameters
    ----------
    psi : np.ndarray
        State vector of shape (q**N,) or tensor of shape (q,)*N.
    op : np.ndarray
        Local operator as a matrix of shape (q**k, q**k), or as a rank-2k tensor
        of shape (q,)*k + (q,)*k (input legs first, output legs last is fine;
        we reshape anyway).
    N : int
        Number of sites.
    q : int
        Local dimension.
    k : int
        Number of adjacent sites the operator acts on.
    start : int
        Index (0-based) of the first site the operator acts on.
    pbc : bool
        If True, wrap around the chain (periodic). If False, require start+k <= N.

    Returns
    -------
    np.ndarray
        New state with the same shape as `psi`.
    """
    if not (1 <= k <= N):
        raise ValueError(f"k must satisfy 1 <= k <= N, got k={k}, N={N}.")

    start = int(start)
    if pbc:
        start %= N
    else:
        if start < 0 or start + k > N:
            raise ValueError(
                f"Without PBC, need 0 <= start and start+k <= N. Got start={start}, k={k}, N={N}."
            )

    # Prepare operator as (q^k, q^k)
    op = np.asarray(op)
    qk = q**k
    if op.shape != (qk, qk):
        if op.size != qk * qk:
            raise ValueError(
                f"`op` must be reshapeable to ({qk},{qk}). Got shape {op.shape}, size {op.size}."
            )
        op = op.reshape(qk, qk)

    # Prepare state as tensor (q,)*N
    psi_arr = np.asarray(psi)
    original_shape = psi_arr.shape
    if psi_arr.ndim == 1:
        if psi_arr.size != q**N:
            raise ValueError(f"`psi` has size {psi_arr.size}, expected {q**N} (=q**N).")
        psi_tensor = psi_arr.reshape((q,) * N)
        vector_in = True
    elif psi_arr.ndim == N:
        if psi_arr.shape != (q,) * N:
            raise ValueError(f"`psi` tensor shape must be {(q,)*N}, got {psi_arr.shape}.")
        psi_tensor = psi_arr
        vector_in = False
    else:
        raise ValueError("`psi` must be a vector of length q**N or a tensor of shape (q,)*N.")

    # Sites the operator acts on (adjacent, possibly wrapping)
    acted = [(start + i) % N for i in range(k)] if pbc else list(range(start, start + k))

    # Move acted sites to the front via a permutation of tensor axes
    remaining = [i for i in range(N) if i not in acted]
    perm = acted + remaining
    inv_perm = np.empty(N, dtype=int)
    inv_perm[perm] = np.arange(N)

    psi_perm = np.transpose(psi_tensor, axes=perm)

    # View as a matrix: (q^k, q^(N-k)), apply op on the left, reshape back
    psi_mat = psi_perm.reshape(qk, q**(N - k))
    out_mat = op @ psi_mat
    out_perm = out_mat.reshape((q,) * N)

    # Undo the permutation
    out_tensor = np.transpose(out_perm, axes=inv_perm)

    # Return in the same shape as input
    if vector_in:
        return out_tensor.reshape(q**N)
    else:
        return out_tensor.reshape(original_shape)

def kop_from_vec(vec, B, N, q, k, verbose=False, obc=False):
    """
    :param k: number of adjacent sites that B acts on
    :type k: int
    :param q: local Hilbertspace dimension
    :type q: int
    """
    out = 0
    nB = len(B)
    
    il_range = range(N-1) if obc else range(N)
    vec_mat = vec.reshape(len(il_range), nB)
    if verbose:
        logger.debug("Embedding %d basis operators on a chain of length %d", nB, N)
    for a in range(nB):
        op_qt = globalize_operator(qt.Qobj(B[a], dims=[k*[q],k*[q]]), N)
        for il in il_range:
            c = vec_mat[il, a]
            out += c * rotate_operator(op_qt, i=il)
    return out

def kron_list(matrices):
    """
    Compute the tensor (Kronecker) product of a list of matrices.

    Parameters
    ----------
    matrices : sequence of np.ndarray
        List (or iterable) of 2D arrays.

    Returns
    -------
    np.ndarray
        Kronecker product matrices[0] ⊗ matrices[1] ⊗ ... ⊗ matrices[-1].

    Notes
    -----
    - The order is left-to-right: kron(A, B) = A ⊗ B.
    - If `matrices` is empty, a ValueError is raised.
    """
    from functools import reduce
    matrices = list(matrices)
    if len(matrices) == 0:
        raise ValueError("kron_list requires at least one matrix.")

    return reduce(np.kron, matrices)

def calc_kernelizer(B, ψ_target, N, k, obc=False, sanity_check=False):
    """
    :param k: number of adjacent sites that B acts on
    :type k: int
    """
    d = ψ_target.dims[0][0]**N
    q = ψ_target.dims[0][0]

    ψ_np = ψ_target.full()[:,0]
    nB = len(B)

    # Build an index list of all basis operators on all links
    ops = []  # length m

    il_range = range(N-1) if obc else range(N)
    for il in il_range:
        for a in range(nB):
            ops.append( (il, a) )     # means: apply B[a] on link (il, il+1)
    m = len(ops)

    b = 7
    G = np.zeros(shape=(m, m), dtype=complex)

    for I0 in range(0, m, b):
        I1 = min(I0 + b, m)
        nbI = I1 - I0

        # ---- build block V_I with columns v_i = A_i psi ----
        V_I = np.zeros(shape=(d, nbI), dtype=complex)
        for ii in range(nbI):
            (il, a) = ops[I0 + ii]
            #V_I[:, ii] = apply_two_site_qutrit(ψ_np, il=il, op=B[a], N=N)
            #V_I[:, ii] = apply_k_local_op(psi=ψ_np, op=B[a], N=N, q=q, k=k, start=il, pbc=not obc)
            V_I[:, ii] = apply_op_on_sites(psi=ψ_np, op=B[a], N=N, q=q, sites=np.mod(np.arange(il,il+k), N))

        # ---- self Gram block: G[I,I] = V_I^† V_I ----
        G[I0:I1, I0:I1] = V_I.conj().T @ V_I

        # ---- cross blocks with previous blocks J < I ----
        for J0 in range(0, I0, b):
            J1 = min(J0 + b, m)
            nbJ = J1 - J0

            # build V_J (or reuse if you cache it; simplest is recompute)
            V_J = np.zeros(shape=(d, nbJ), dtype=complex)
            for jj in range(0,nbJ):
                (il, a) = ops[J0 + jj]
                #V_J[:, jj] = apply_two_site_qutrit(ψ_np, il=il, op=B[a], N=N)
                #V_J[:, jj] = apply_k_local_op(psi=ψ_np, op=B[a], N=N, q=q, k=k, start=il, pbc=not obc)
                V_J[:, jj] = apply_op_on_sites(psi=ψ_np, op=B[a], N=N, q=q, sites=np.mod(np.arange(il,il+k), N))

            # cross Gram block: G[I,J] = V_I^† V_J
            block = V_I.conj().T @ V_J
            G[I0:I1, J0:J1] = block
            G[J0:J1, I0:I1] = block.conj().T  # Hermitian fill

            del V_J  # free memory (conceptually)
        del V_I

    G_RI = np.concatenate([G.real, G.imag])
    kernelizer_vecs = scipy.linalg.null_space(G_RI)

    # print(f"Kernelizer shape (vecs):\t {kernelizer_vecs.shape}")
    if sanity_check: # Sanity check
        kernelizer_qt = [kop_from_vec(x, B, N, k=k, q=q, obc=obc) for x in kernelizer_vecs.T]
        kernelizer_ops = np.array([x.full() for x in kernelizer_qt])
        kernelizer_dim = np.linalg.matrix_rank(kernelizer_ops.reshape(kernelizer_ops.shape[0], 3**(2*N)))
        logger.debug('Kernelizer dimension:\t%s', kernelizer_dim)
        logger.debug('Hermiticity check:\t%s', all([x.isherm for x in kernelizer_qt]))
        logger.debug('Norm check:\t%s', np.array([(x * ψ_target).norm() for x in kernelizer_qt]))
    
    return G, kernelizer_vecs

def generate_paulis(n):
    """
    Generate global list of paulis living on n sites
    :param n: number of sites
    :type n: int
    :return: list of paulis
    :rtype: list
    """
    global sx_list, sy_list, sz_list, sp_list, sm_list, s0_total
    sx_list = []
    sy_list = []
    sz_list = []
    sp_list = []
    sm_list = []
    s0_total = qt.tensor([s0 for _ in range(n)])

    for i in range(n):
        identity_list = [s0 for _ in range(n)]
        identity_list[i] = sx
        sx_list.append(qt.tensor(*identity_list))
        identity_list[i] = sy
        sy_list.append(qt.tensor(*identity_list))
        identity_list[i] = sz
        sz_list.append(qt.tensor(*identity_list))
        identity_list[i] = sp
        sp_list.append(qt.tensor(*identity_list))
        identity_list[i] = sm
        sm_list.append(qt.tensor(*identity_list))


def spin_to_index(ms, S=1):
    """
    Return the index of the z-projection ms of total Spin S in ascending order [-S, -S+1, ..., S-1, S]
    :param ms: z projection
    :type ms: float
    :param S: total Spin
    :type S: float
    :return: index
    :rtype: int
    """
    return int(S - ms)


def index_to_spin(i, S=1):
    """
    Return spin z-projection corresponding to index i of total spin S ind ascending order [-S, -S+1, ..., S-1, S]
    :param i: index
    :type i: int
    :param S: total Spin
    :type S: float
    :return: z-projection
    :rtype: float
    """
    return S - i


def permute_operator(op, perm, n_subs=None, qutip=True):
    """
    Permute an operator living on a product Hilbert space.
    :param op: The operator to be permuted
    :type op: qt.Qobj
    :param perm: The permutation to be used. Note: Each element of perm is the old position of the new object
    i.e. if perm = [3, 0, 2, 4, 1], the permutation has the effect that [a,b,c,d,e] -> [d,a,c,e,b]
    :type perm: list, np.ndarray
    :param n_subs: number of sites
    :type n_subs: int
    :param qutip: convert to qt.Qobj?
    :type qutip: bool
    :return: permuted operator
    :rtype: np.array, qt.Qobj
    """
    if qutip:
        n_subs = len(op.dims[0])
    elif n_subs is None:
        raise ValueError

    if n_subs != len(perm):
        raise ValueError
    if qutip:
        return op.permute(list(perm))

    perm = np.array(perm)
    op_np = op.full()
    op_shape = op_np.shape
    op_np = op_np.reshape(*(op.dims[0] + op.dims[1]))
    perm = np.concatenate((perm, perm + n_subs))

    return op_np.transpose(perm).reshape(*op_shape)

def permute_operator_on_indices(op, ind, verbose=False):
    """
    Assuming the operator is acting non-trivially on the first len(ind) sites,
    permute the operator such that it now acts non-trivially sites specified
    by ind
    """
    n_subs = len(op.dims[0])
    mask = np.zeros(n_subs, dtype=bool)
    mask[ind] = True

    perm = np.arange(n_subs)
    perm[mask] = np.arange(len(ind))
    perm[~mask] = np.arange(len(ind), n_subs)

    if verbose:
        logger.debug('perm = %s', perm)
        logger.debug('mask = %s', mask)
    out = permute_operator(op, perm)
    return out

import numpy as np
from typing import Sequence, List, Tuple


def _prod(xs: Sequence[int]) -> int:
    out = 1
    for x in xs:
        out *= int(x)
    return out


def _strides_rowmajor(dims: Sequence[int]) -> np.ndarray:
    """
    Row-major (C-order) mixed-radix strides for tensor-product basis ordering.
    For dims [d0,d1,...,d_{n-1}], index = sum_i digit[i] * stride[i]
    with stride[i] = prod(dims[i+1:]).
    """
    dims = np.asarray(dims, dtype=np.int64)
    n = len(dims)
    strides = np.empty(n, dtype=np.int64)
    acc = 1
    for i in range(n - 1, -1, -1):
        strides[i] = acc
        acc *= dims[i]
    return strides


def _permute_indices_mixed_radix(
    idx: np.ndarray,
    dims_old: Sequence[int],
    perm_to_new: Sequence[int],
) -> np.ndarray:
    """
    Map basis indices under a permutation of tensor factors, without building a full permutation vector.

    dims_old: dims in the current factor order (old order), length n
    perm_to_new: length n, meaning:
        new_factors[j] = old_factors[perm_to_new[j]]

    Returns idx_new such that |idx_old> (old factor order) corresponds to |idx_new> (new factor order).
    """
    idx = np.asarray(idx, dtype=np.int64)
    dims_old = np.asarray(dims_old, dtype=np.int64)
    perm_to_new = np.asarray(perm_to_new, dtype=np.int64)

    n = len(dims_old)
    if perm_to_new.shape != (n,):
        raise ValueError("perm_to_new must have length equal to len(dims_old).")

    # Extract old digits for only the requested indices
    strides_old = _strides_rowmajor(dims_old)  # shape (n,)
    # digits_old[j, :] = digit of subsystem j for each idx
    # Using broadcasting: (idx[:,None] // strides_old[None,:]) % dims_old[None,:]
    digits_old = (idx[:, None] // strides_old[None, :]) % dims_old[None, :]

    # Build new digits by reordering tensor factors
    dims_new = dims_old[perm_to_new]
    strides_new = _strides_rowmajor(dims_new)
    digits_new = digits_old[:, perm_to_new]

    # Re-ravel
    idx_new = (digits_new * strides_new[None, :]).sum(axis=1)
    return idx_new


def permute_sparse_operator_factors(
    op: scipy.sparse.spmatrix,
    dims_old: Sequence[int],
    perm_to_new: Sequence[int],
    format: str = "csr",
) -> scipy.sparse.spmatrix:
    """
    Reorder tensor factors of a sparse operator via row/col index relabeling.

    If op is represented in the basis ordered by dims_old, this returns op' represented
    in the basis ordered by dims_new = dims_old[perm_to_new], where new_factors[j] = old_factors[perm_to_new[j]].

    This is a pure permutation similarity transform in the computational basis ordering implied by dims_*.
    """
    op = op.tocoo(copy=False)

    D_old = _prod(dims_old)
    if op.shape != (D_old, D_old):
        raise ValueError(f"op has shape {op.shape}, but dims_old imply {(D_old, D_old)}")

    rows_new = _permute_indices_mixed_radix(op.row, dims_old, perm_to_new)
    cols_new = _permute_indices_mixed_radix(op.col, dims_old, perm_to_new)

    dims_new = np.asarray(dims_old, dtype=np.int64)[np.asarray(perm_to_new, dtype=np.int64)]
    D_new = _prod(dims_new)

    out = scipy.sparse.coo_matrix((op.data, (rows_new, cols_new)), shape=(D_new, D_new))
    out.sum_duplicates()
    return out.asformat(format)


def embed_k_site_operator_sparse(
    op_k: scipy.sparse.spmatrix,
    sites: Sequence[int],
    dims: Sequence[int],
    format: str = "csr",
) -> scipy.sparse.spmatrix:
    """
    Embed a k-site sparse operator into an N-site chain, fully sparse, supporting non-adjacent and out-of-order sites.

    Semantics:
    - `op_k` acts on the tensor product of subsystems listed in `sites`, in that *given order*.
    - The returned operator acts on the full chain in the physical order [0,1,...,N-1].

    Example with N sites:
      sites = [0, N-1], op_k = X⊗Y  ->  X ⊗ I ⊗ ... ⊗ I ⊗ Y
      sites = [N-1, 0], op_k = X⊗Y  ->  Y ⊗ I ⊗ ... ⊗ I ⊗ X
    (because op_k's first factor corresponds to the first entry in `sites`.)
    """
    dims = list(map(int, dims))
    N = len(dims)

    sites_in = list(map(int, sites))
    k = len(sites_in)

    if k == 0:
        raise ValueError("sites must be non-empty.")
    if len(set(sites_in)) != k:
        raise ValueError("sites must not contain duplicates.")
    if any(s < 0 or s >= N for s in sites_in):
        raise ValueError("sites contains an out-of-range site index.")

    dims_in = [dims[s] for s in sites_in]
    D_in = _prod(dims_in)
    if op_k.shape != (D_in, D_in):
        raise ValueError(f"op_k has shape {op_k.shape}, but sites/dims imply {(D_in, D_in)}")

    # 1) Canonicalize acted sites to sorted order by permuting tensor legs within op_k
    sites_sorted = sorted(sites_in)
    dims_sorted = [dims[s] for s in sites_sorted]

    # perm_k_to_sorted: new_factors[j] = old_factors[perm_k_to_sorted[j]]
    # old_factors correspond to sites_in order; new_factors correspond to sites_sorted order.
    pos_in = {s: i for i, s in enumerate(sites_in)}
    perm_k_to_sorted = [pos_in[s] for s in sites_sorted]  # length k
    op_sorted = permute_sparse_operator_factors(op_k, dims_in, perm_k_to_sorted, format=format)

    # 2) Pad with identity on the remaining sites (still in factor order: [sites_sorted, rest_sites])
    rest_sites = [i for i in range(N) if i not in set(sites_sorted)]
    dims_rest = [dims[i] for i in rest_sites]

    I_rest = scipy.sparse.eye(_prod(dims_rest), format=format) if dims_rest else scipy.sparse.eye(1, format=format)
    op_contig = scipy.sparse.kron(op_sorted, I_rest, format=format)

    # 3) Permute tensor factors from [sites_sorted + rest_sites] into physical [0..N-1]
    factor_order_old = sites_sorted + rest_sites  # old factor index -> physical site label
    oldpos_of_site = {site: oldpos for oldpos, site in enumerate(factor_order_old)}

    # perm_N_to_physical: new_factors[j] = old_factors[perm_N_to_physical[j]]
    # new order is physical site order, so new_factors[j] corresponds to site j.
    perm_N_to_physical = [oldpos_of_site[j] for j in range(N)]
    dims_oldN = [dims[s] for s in factor_order_old]

    op_full = permute_sparse_operator_factors(op_contig, dims_oldN, perm_N_to_physical, format=format)
    return op_full


def to_qutip_qobj(op_full: scipy.sparse.spmatrix, dims: Sequence[int]):
    """
    Optional: cast a SciPy sparse operator to a QuTiP Qobj with tensor dims.
    """
    import qutip as qt
    dims = list(map(int, dims))
    return qt.Qobj(op_full, dims=[dims, dims])



def rotate_operator(op, i, n_subs=None, qutip=True):
    """
    Rotate operator by i sites
    :param op: Operator to be rotated
    :type op: qt.Qobj
    :param i: number of rotation steps
    :type i: int
    :param n_subs: number of sites
    :type n_subs: int
    :param qutip: if true, return qutip object
    :type qutip: bool
    :return: rotated Operator
    :rtype: qt.Qobj, np.ndarray
    """
    if qutip:
        n_subs = len(op.dims[0])
    elif n_subs is None:
        raise ValueError
    perm = np.roll(range(n_subs), i)
    #print(perm)
    return permute_operator(op, perm, n_subs=n_subs, qutip=qutip)

def swap_ends_operator(op, qutip=True):
    """
    Swaps the sites at the end of the chain.
    """
    n_subs = len(op.dims[0])
    perm = list(range(n_subs))
    logger.debug('%s', perm)
    perm[0], perm[-1] = perm[-1], perm[0]
    logger.debug('%s', perm)
    return permute_operator(op, perm, qutip=qutip)

def ptrace(op, sel):
    out = qt.ptrace(op, sel)
    out = permute_operator(out, np.argsort(np.argsort(sel)))
    return out

def eigenstates(op):
    """
    Helper function for calculating the eigenvalues and eigenstates of a hermitian qt.Qobj
    :param op: Hamiltonian input
    :type op: qt.Qobj
    :return: eigenvalues and eigenstates as qt.Qobj
    :rtype:
    """
    e_vals, e_vecs = np.linalg.eigh(op.full())
    e_vecs = [qt.Qobj(x, dims=[op.dims[0], len(op.dims[1]) * [1]]) for x in e_vecs.T]
    return e_vals, e_vecs


def trans_mps(n, a_list, b_cond=None, normalize=True):
    """
    Calculate the explicit state given by an MPS tensor
    :param n: number of sites
    :type n: int
    :param a_list: MPS tensor of dimensions (d, D, D) with d the physical dimension and D the virtual (bond) dimension
    :type a_list: np.ndarray
    :param b_cond: boundary condition, if none use periodic boundary conditions, otherwise expect (D,D) array
    :type b_cond: np.ndarray
    :param normalize: if True, normalize state
    :type normalize: bool
    :return: MPS
    :rtype: qt.Qobj
    """
    out = 0

    if b_cond is None:
        b_cond = np.identity(a_list.shape[-1])
    for s_vec in itertools.product(np.arange(len(a_list)), repeat=n):
        coeff = np.trace(np.linalg.multi_dot(a_list[np.array(s_vec)]) @ b_cond)
        out += coeff * qt.ket(s_vec, dim=len(a_list))
    if normalize:
        out /= out.norm()
    return out


def block_tensor(a_list, n_blocks=2):
    """
    Block a tensor over `n_block` sites.
    :param a_list: Tensor
    :type a_list: np.ndarray
    :param n_blocks: number of sites to be blocked together
    :type n_blocks: int
    :return: blocked tensor
    :rtype: np.ndarray
    """
    if n_blocks == 1:
        return a_list
    out_list = []
    for ops in itertools.product(a_list, repeat=n_blocks):
        out_list.append(np.linalg.multi_dot(ops))
    return np.array(out_list)


def calc_injectivity_length(a_list, n_max):
    """
    Calculate the injectivity length L0 of the tensor `a_list`
    :param a_list: tensor
    :type a_list: np.ndarray
    :param n_max: maximum number of sites to be blocked before aborting
    :type n_max: int
    :return: injectivity length and dimension of the matrix space spanned
    :rtype:
    """
    n = 1
    a_dim = -1
    d_virt = a_list.shape[-1]
    while n <= n_max:
        a_blocked = block_tensor(a_list, n_blocks=n)
        a_dim = np.linalg.matrix_rank(a_blocked.reshape(a_blocked.shape[0], d_virt ** 2))
        if a_dim == d_virt ** 2:
            return n
        n += 1
    return -1, a_dim


def parent_h(ψ, n_blocks):
    """
    Calculate the parent Hamiltonian of the given state ψ over `n_blocks`, as well as the hot and cold subspace and
    a specific choice for resulting jump operators
    :param ψ: state
    :type ψ: qt.Qobj
    :param n_blocks: locality of the parent Hamiltonian
    :type n_blocks: int
    :return: local hot/cold subspace, jump operator list, local parent Hamiltonian
    :rtype:
    """
    d = ψ.dims[0][0]

    ρ_local = ptrace(ψ, sel=np.arange(n_blocks))
    v_hot = scipy.linalg.null_space(ρ_local.full()).T
    if len(v_hot) == 0:
        #print("Error: Blocking insufficient - No parent Hamiltonian possible")
        raise ValueError
    v_cold = orthogonal_complement(v_hot)

    hot_rank, cold_rank = len(v_hot), len(v_cold)
    jump_list = np.array([np.einsum("i,j->ij", v_cold[np.mod(i, cold_rank)], vec)
                          for i, vec in enumerate(v_hot.conj())])
    jump_list = [qt.Qobj(x, dims=ρ_local.dims) for x in jump_list]

    # Parent Hamiltonian #
    h_hot = v_hot.T @ v_hot.conj()
    h_hot = qt.Qobj(h_hot, dims=[n_blocks * [d], n_blocks * [d]])

    h_cold = v_cold.T @ v_cold.conj()
    h_cold = qt.Qobj(h_cold, dims=[n_blocks * [d], n_blocks * [d]])

    return h_hot, h_cold, jump_list, ρ_local

def globalize_operator(op, n, d=None, n_op=None, qutip=True):
    """
    Globalize op by taking tensor product with n identities of dimension d
    :param op: operator
    :type op: qt.Qobj
    :param n: chain length
    :type n: int
    :param d: local dimension
    :type d: int
    :param n_op: number of sites in op
    :type n_op: int
    :param qutip: returns a qt.Qobj, otherwise returns np.ndarray. If false
    `d` has to be specified.
    :type qutip: bool
    :return: globalized op
    :rtype: qt.Qobj
    """
    if d is None:
        if qutip:
            d = op.dims[0][0]
        else:
            raise ValueError

    if not qutip and n_op is None:
        raise ValueError

    if qutip:
        op_global = qt.tensor(op, *[qt.identity(d) for _ in range(n - len(op.dims[0]))])
    else:
        op_global = reduce(np.kron, [np.array(op)] + [np.eye(d) for _ in range(n - n_op)])
    return op_global


def globalize_and_rotate_op(op, n, d=None, qutip=True, qt5=False):
    """
    Embed an operator and return an array with each of the n cyclic rotations.
    :param op: operator
    :type op: qt.Qobj or np.ndarray
    :param n: chain length
    :type n: int
    :param d: local dimension, required for NumPy input
    :type d: int
    :param qutip: return an object array of Qobj instances if true
    :type qutip: bool
    :param qt5: explicitly convert QuTiP results to CSR
    :return: rotated operators as an object array or a stack of dense matrices
    :rtype: np.ndarray
    """
    if not qutip and not isinstance(op, qt.Qobj):
        op = np.asarray(op)
        if d is None or d < 2:
            raise ValueError("NumPy input requires a local dimension of at least two")
        n_op = next((sites for sites in range(1, n + 1) if op.shape == (d**sites, d**sites)), None)
        if n_op is None:
            raise ValueError("Operator shape does not match the local dimension and chain length")

        op_global = globalize_operator(op, n, d=d, n_op=n_op, qutip=False)
        tensor = op_global.reshape((d,) * (2 * n))
        rotations = []
        for i in range(n):
            perm = np.roll(np.arange(n), i)
            axes = np.concatenate((perm, perm + n))
            rotations.append(tensor.transpose(axes).reshape(op_global.shape))
        return np.stack(rotations)

    op_global = globalize_operator(op, n, d=d)
    rotations = (rotate_operator(op_global, i) for i in range(n))
    if not qutip:
        return np.stack([rotation.full() for rotation in rotations])
    if qt5:
        rotations = (rotation.to("csr") for rotation in rotations)
    return np.fromiter(rotations, dtype=object, count=n)


def s2_state(j, ms, s1=1, s2=1):
    """
    Couple two spins s1 and s2 into total spin state |j,mj>
    :param j: total spin j
    :type j: float
    :param ms: z-projection spin
    :type ms: float
    :param s1: spin 1
    :type s1: float
    :param s2: spin 2
    :type s2: float
    :return: coupled spin state
    :rtype: qt.Qobj
    """
    dim_1 = int(2 * s1 + 1)
    dim_2 = int(2 * s2 + 1)
    out = qt.zero_ket(dim_1 * dim_2)
    out.dims = [[dim_1, dim_2], [1, 1]]

    for ms1 in np.arange(0, 2 * s1 + 1) - s1:
        for ms2 in np.arange(0, 2 * s2 + 1) - s2:
            i1 = spin_to_index(ms1, S=s1)
            i2 = spin_to_index(ms2, S=s2)
            cg = float(clebsch_gordan(s1, ms1, s2, ms2, j, ms).doit())
            out += cg * qt.tensor(qt.basis(dim_1, i1), qt.basis(dim_2, i2))

    return out


def my_ptrace(x, y, h_dim=9):
    x_data, y_data = x, y
    if isinstance(x, qt.Qobj):
        x_data, y_data = np.array(x)[:, 0], np.array(y)[:, 0]
    r_dim = x_data.shape[0] / h_dim
    if r_dim != int(r_dim):
        raise ValueError
    r_dim = int(r_dim)
    out = np.zeros(shape=(h_dim, h_dim), dtype=complex)
    for i in range(h_dim):
        for j in range(h_dim):
            out[i, j] = (
                x_data[i * r_dim : (i + 1) * r_dim].T
                @ y_data[j * r_dim : (j + 1) * r_dim].conj()
            )
    return out


def sun_check(gm_list, tol=1e-10):
    """
    Check if a list of op is a basis for SU(N)
    :param gm_list: list of op
    :type gm_list: list
    :param tol: tolerance
    :type tol: float
    :return: true if SU(N)
    :rtype: bool
    """
    # traceless
    for x in gm_list:
        if abs(np.trace(x.toarray())) > tol:
            return False

    # hermiticity
    for x in gm_list:
        if np.max(np.abs(x - x.conj().T)) > tol:
            return False

    # orthogonality
    overlap_list = np.array(
        [[np.trace((x @ y).toarray()) for x in gm_list] for y in gm_list]
    )
    if np.max(np.abs(overlap_list - 2.0 * np.identity(len(gm_list)))) > tol:
        return False
    return True


def generate_gell_mann(
    n, sanity_check=False, tol=1e-10, qutip=False, identity=False, dense=True
):
    """
    Generate the generalized pauli matrices (Gell-Mann matrices) for local dimension n
    :param n: dimension
    :type n: int
    :param sanity_check: Perform sanity checks
    :type sanity_check: bool
    :param tol: tolerance for sanity checks
    :type tol: float
    :param qutip: if true, return operators as qt.Qobj
    :type qutip: bool
    :param identity: add identity?
    :type identity: bool
    :param dense: return dense np.ndarrays?
    :type dense: bool
    :return: list of operators
    :rtype: list
    """
    symmetric_list = []
    anti_symmetric_list = []
    diagonal_list = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k in range(1, n):
            # print(k)
            for j in range(k):
                x_sym = scipy.sparse.csr_matrix((n, n), dtype=complex)
                x_sym[j, k] = 1
                x_sym[k, j] = 1

                x_asym = scipy.sparse.csr_matrix((n, n), dtype=complex)
                x_asym[j, k] = -1j
                x_asym[k, j] = 1j
                symmetric_list.append(x_sym)
                anti_symmetric_list.append(x_asym)

        for l in range(1, n):
            diag = np.zeros(n, dtype=complex)
            diag[:l] = 1
            diag[l] = -l
            coeff = np.sqrt(2 / (l) / (l + 1))
            x = coeff * scipy.sparse.diags(diag, dtype=complex, format="csr")
            diagonal_list.append(x)

    if identity:
        gm_list = [scipy.sparse.diags(np.ones(n) / np.sqrt(n), dtype=complex, format="csr")] + symmetric_list + anti_symmetric_list + diagonal_list
    else:
        gm_list = symmetric_list + anti_symmetric_list + diagonal_list
    if sanity_check:
        if not sun_check(gm_list, tol=tol):
            raise NotImplementedError
    if qutip:
        gm_list = [qt.Qobj(x) for x in gm_list]
    if dense and not qutip:
        gm_list = np.array([x.todense() for x in gm_list])
    return gm_list


def lc_basis(basis, vec):
    if len(basis) != len(vec):
        raise ValueError
    return sum([x * y for x, y in zip(basis, vec)])


def resample_trajectories(traj_arr, no_resamplings, verbose=True):
    if verbose:
        logger.debug("Resampling %d trajectories %d times", traj_arr.shape[0], no_resamplings)
    resampling_indices = np.random.choice(
        traj_arr.shape[0], (traj_arr.shape[0], no_resamplings), replace=True
    )
    traj_resampled = np.zeros(shape=(no_resamplings, traj_arr.shape[1]))
    for i, sample_ind in enumerate(resampling_indices.T):
        traj_resampled[i] = np.mean(traj_arr[sample_ind, :], axis=0)
    mean_out = np.mean(traj_resampled, axis=0)
    std_out = traj_resampled.std(axis=0)
    return mean_out, std_out


def lindblad_dissipator(a, b=None, data_only=False, chi=None):
    """
    Lindblad dissipator (generalized) for a single pair of collapse operators
    (a, b), or for a single collapse operator (a) when b is not specified:
    => a * b.dag() - 1/2 {b.dag() * a, .}
    """
    if b is None:
        b = a
    bd_a = b.dag() * a
    D = qt.spre(a) * qt.spost(b.dag()) - 0.5 * qt.spre(bd_a) - 0.5 * qt.spost(bd_a)

    if isinstance(a, qt.QobjEvo) or isinstance(b, qt.QobjEvo):
        return D
    else:
        return D.data if data_only else D


def lindblad_dissipator_adj(a, b=None, data_only=False, chi=None):
    """
    Lindblad dissipator (generalized) for a single pair of collapse operators
    (a, b), or for a single collapse operator (a) when b is not specified:

    Note: copied from NAME project
    """
    if b is None:
        b = a
    bd_a = b.dag() * a
    D = qt.spre(b.dag()) * qt.spost(a) - 0.5 * qt.spre(bd_a) - 0.5 * qt.spost(bd_a)

    if isinstance(a, qt.QobjEvo) or isinstance(b, qt.QobjEvo):
        return D
    else:
        return D.data if data_only else D


def dm_to_bloch(dm, basis, real=True):
    """
    Convert density matrix `dm` to block vector. Bloch basis given by `basis`.
    Note: copied from NAME project
    :param dm: density matrix
    :type dm: qt.Qobj
    :param basis: list of basis operators. Has to be complete but not contain the identity.
    :type basis: list
    :param real: whether to cast output to real. For physical `dm` and hermitian basis, out should always be real.
    :type real: bool
    :return: bloch vector
    :rtype: np.ndarray
    """
    out = np.zeros(len(basis), dtype=complex)
    dims = dm.dims[0]
    if len(basis) != sum(dims) ** 2 - 1:
        raise ValueError
    for ip, p in enumerate(basis):
        out[ip] = (p * dm).tr()
    if real:
        return out.real
    return out


def bloch_to_dm(vec, basis):
    """
    The basis should contain N^2 - 1 generators of SU(N) with the following
    properties for each element x:
    tr(x) = 0
    adj(x) = x
    tr (x_i * x_j) = 2 delta_ij
    Note: copied from NAME project
    :param vec:
    :param basis:
    :return:
    """
    out = 0
    dims = basis[0].dims[0]
    if len(vec) != len(basis):
        raise ValueError
    for c, p in zip(vec, basis):
        out += c * p / 2
    out += qt.identity(dims) / sum(dims)
    return out


def adjoint_super(op):
    """
    Note: copied from NAME project
    :param op:
    :type op:
    :return:
    :rtype:
    """
    raise DeprecationWarning
    n = np.prod(op.dims[0][0])
    op_np = np.array(op).reshape(n, n, n, n)
    op_np = op_np.transpose([3, 2, 1, 0]).reshape(n ** 2, n ** 2)
    op_qt = qt.Qobj(op_np, dims=op.dims).dag()
    return op_qt


def random_su2():
    """
    Generate a random su(2) basis in the order: sp, sm, sz, s0
    Note: copied from NAME project
    :return: random su(2) basis
    :rtype: tuple
    """
    u = qt.rand_unitary(2)
    v1 = u * qt.basis(2, 0)
    v2 = u * qt.basis(2, 1)

    F12 = v1 * v2.dag()
    F21 = v2 * v1.dag()
    Fz = (v2 * v2.dag() - v1 * v1.dag()) / np.sqrt(2)
    F0 = (v2 * v2.dag() + v1 * v1.dag()) / np.sqrt(2)
    return F12, F21, Fz, F0


def vec_to_op(vec, basis):
    """
    Get the operator from a coefficient vector `vec` to corresponding `basis`
    Note: copied from NAME project
    :param vec: coefficients
    :type vec: np.ndarray, list
    :param basis: list of basis operators
    :type basis: np.ndarray, list
    :return: Operator
    :rtype: np.ndarray, qt.Qobj
    """
    if len(vec) != len(basis):
        raise ValueError
    return sum([x * y for (x, y) in zip(vec, basis)])


def op_to_vec(op, basis):
    """
    Get coefficient vector from operator `op` in basis `basis`
    Note: copied from NAME project
    :param op: Operator
    :type op: qt.Qobj
    :param basis: list of qt.Qobj basis operators
    :type basis: list
    :return: coefficient vector
    :rtype: np.ndarray
    """
    if op.shape[0] ** 2 != len(basis):
        raise ValueError
    return np.array([(op * x.dag()).tr() for x in basis])


def my_parallel_map(task, values, task_args=tuple(), task_kwargs={}, **kwargs):
    """
    Parallel execution of a mapping of `values` to the function `task`. This
    is functionally equivalent to::

        result = [task(value, *task_args, **task_kwargs) for value in values]

    Parameters
    ----------
    task : a Python function
        The function that is to be called for each value in ``task_vec``.
    values : array / list
        The list or array of values for which the ``task`` function is to be
        evaluated.
    task_args : list / dictionary
        The optional additional argument to the ``task`` function.
    task_kwargs : list / dictionary
        The optional additional keyword argument to the ``task`` function.
    progress_bar : ProgressBar
        Progress bar class instance for showing progress.

    Returns
    --------
    result : list
        The result list contains the value of
        ``task(value, *task_args, **task_kwargs)`` for
        each value in ``values``.

    """

    os.environ["QUTIP_IN_PARALLEL"] = "TRUE"
    kw = qt.parallel._default_kwargs()
    if "num_cpus" in kwargs:
        kw["num_cpus"] = kwargs["num_cpus"]

    try:
        progress_bar = kwargs["progress_bar"]
        if progress_bar is True:
            progress_bar = qt.ui.progressbar.TextProgressBar()
    except:
        progress_bar = qt.ui.progressbar.BaseProgressBar()

    batch_size = kwargs.get("batch_size", 100)
    async_timeout = kwargs.get("async_timeout", 0.1)
    hdf5_path = kwargs.get("hdf5_path", "/local_scratch/jlangbehn/my_parallel.hdf5")
    hdf5_append = kwargs.get("hdf5_append", True)

    logger.debug('Batch size %s', batch_size)
    logger.debug('Pickle filepath: %s', hdf5_path)
    logger.debug('HDF5 append: %s', hdf5_append)

    progress_bar.start(len(values))
    nfinished = [0]

    def _update_progress_bar(x):
        nfinished[0] += 1
        progress_bar.update(nfinished[0])

    def extract_data(async_res):
        data = async_res.get()
        return data[0], data[1], data[2].raw_out  # , data[3]

    try:
        pool = mp.Pool(processes=kw["num_cpus"])

        async_res = [
            pool.apply_async(
                task, (value,) + task_args, task_kwargs, _update_progress_bar
            )
            for value in values
        ]

        no_ready = 0
        batch_list = []
        batch_no = 0
        while no_ready < len(async_res):
            ready_list = np.array([ar.ready() for ar in async_res])
            no_ready = sum(ready_list)

            while no_ready >= len(batch_list) + batch_size:
                ready_ind = np.arange(len(values))[ready_list]
                new_batch_ind = list(set(ready_ind).difference(batch_list))[:batch_size]
                batch_list += new_batch_ind
                batch_no += 1
                logger.debug('writing out BATCH #%s!', batch_no)
                now = time.time()
                if hdf5_append:
                    f = h5py.File(hdf5_path, "a")
                else:
                    f = h5py.File(
                        hdf5_path.rsplit(".", maxsplit=1)[0] + f"_#{batch_no}.hdf5", "w"
                    )
                try:
                    mc_runs = f["mc_runs"]
                except KeyError:
                    mc_runs = f.create_group("mc_runs")
                for i in new_batch_ind:
                    grp = mc_runs.create_group(str(i))
                    states_out, ss_out, e_ops, collapses = async_res[i].get()
                    grp.create_dataset("states_out", data=states_out)
                    grp.create_dataset("expect", data=e_ops.raw_out)
                    grp.create_dataset("ss_out", data=ss_out)
                    grp.create_dataset("collapses", data=collapses)
                f.close()
                logger.debug('BATCH #%s done. Writing time %.2f s', batch_no, time.time() - now)
            for ar in async_res:
                ar.wait(timeout=async_timeout)

        pool.terminate()
        pool.join()

    except KeyboardInterrupt as e:
        os.environ["QUTIP_IN_PARALLEL"] = "FALSE"
        pool.terminate()
        pool.join()
        raise e

    progress_bar.finished()
    os.environ["QUTIP_IN_PARALLEL"] = "FALSE"
    return [ar.get() for ar in async_res]



class MyTextProgressBar(qt.ui.progressbar.TextProgressBar):
    """
    A simple text-based progress bar.
    """

    def __init__(self, iterations=0, chunk_size=10, replace=True):
        self.chunk_size = chunk_size
        if replace:
            self.end = "\r"
        else:
            self.end = "\n"
        super(MyTextProgressBar, self).start(iterations, chunk_size)

    def start(self, iterations, chunk_size=None):
        super(MyTextProgressBar, self).start(iterations, self.chunk_size)

    def update(self, n):
        p = (n / self.N) * 100.0
        if p >= self.p_chunk and p <= 100:
            logger.debug(
                "%.1f%% complete, elapsed %s, estimated time left %s",
                p, self.time_elapsed(), self.time_remaining_est(p),
            )
            self.p_chunk += self.p_chunk_size


def subspace_intersection(vec_a, vec_b, tol=1e-10, verbose=False):
    if len(vec_a) == 0 or len(vec_b) == 0:
        return []
    if vec_a.shape[1] != vec_b.shape[1]:
        logger.debug('Shapes mismatch: %s \t %s', vec_a.shape, vec_b.shape)
        raise ValueError
    if len(vec_a) == 0 or len(vec_b) == 0:
        return []
    vec_ab = np.concatenate((vec_a, vec_b)).T
    ns_ab = scipy.linalg.null_space(vec_ab, rcond=tol).T
    if len(ns_ab) == 0:
        return []

    ns_ab = ns_ab[:, : len(vec_a)]  # @ vec_a
    ns_ab = ns_ab @ vec_a
    ns_ab = np.array(
        [x / np.linalg.norm(x) for x in ns_ab if np.linalg.norm(x) > 1e-12]
    )

    # dim (A+B) = dim (A) + dim (B) - dim (A cap B)
    dim_a, dim_b = np.linalg.matrix_rank(vec_a, tol=tol), np.linalg.matrix_rank(vec_b, tol=tol)
    dim_ab = np.linalg.matrix_rank(vec_ab, tol=tol)
    dim_acab = np.linalg.matrix_rank(ns_ab, tol=tol)
    if verbose:
        logger.debug('dim(A) = %s \t dim(B) = %s \t dim(A+B) = %s', dim_a, dim_b, dim_ab)
        logger.debug('=> dim(A∩B) = %s', dim_acab)
    if dim_ab != dim_a + dim_b - dim_acab:
        logger.debug('Sanity check: failed!')

    return ns_ab


def orthogonal_complement(vecs, parent_space=None, verbose=False):
    if len(vecs.shape) == 1:
        vecs = np.array([vecs])
    if parent_space is None:
        return scipy.linalg.null_space(vecs).T.conj()
    p_vecs = (np.linalg.pinv(parent_space.T) @ vecs.T).T
    if verbose:
        logger.debug('Min norm after pseudo inverse: %s', min([np.linalg.norm(x) for x in p_vecs]))
    ortho_vecs = orthogonal_complement(p_vecs)
    return (ortho_vecs @ parent_space).conj()


def gram_schmidt_keep_first(V, *, normalize=True, eps=1e-12, sanity_check=False):
    """
    Complex Gram–Schmidt orthogonalization of vectors in V, keeping the first vector fixed.

    Parameters
    ----------
    V : array_like, shape (m, n) or (n, m)
        Collection of m vectors of length n. Assumed row-vectors by default (m, n).
    normalize : bool
        If True, return an orthonormal set. If False, return orthogonal (not normalized).
    eps : float
        Threshold for detecting linear dependence (small norm).

    Returns
    -------
    Q : ndarray, shape (m, n)
        Orthogonal (or orthonormal) vectors. V[0] direction is preserved.
    keep : ndarray of bool, shape (m,)
        keep[i] indicates whether vector i was kept (not numerically dependent).
    """
    V = np.asarray(V)
    if V.ndim != 2:
        raise ValueError("V must be 2D (a stack of vectors).")
    # Treat rows as vectors: shape (m, n)
    m, n = V.shape

    Q = np.zeros((m, n), dtype=np.result_type(V, np.complex128))
    keep = np.ones(m, dtype=bool)

    # 1) keep the first vector fixed (optionally normalize)
    q0 = V[0].astype(Q.dtype, copy=True)
    n0 = np.linalg.norm(q0)
    if n0 < eps:
        raise ValueError("First vector has (near) zero norm; cannot keep it fixed.")
    if normalize:
        q0 = q0 / n0
    Q[0] = q0

    # 2) orthogonalize the rest against previous q's
    for i in range(1, m):
        vi = V[i].astype(Q.dtype, copy=True)
        # subtract projections onto all previous kept vectors
        for j in range(i):
            if not keep[j]:
                continue
            qj = Q[j]
            # For complex vectors: projection coefficient is <qj, vi> = vdot(qj, vi)
            vi = vi - np.vdot(qj, vi) * qj

        ni = np.linalg.norm(vi)
        if ni < eps:
            keep[i] = False
            Q[i] = 0
            continue

        if normalize:
            vi = vi / ni
        Q[i] = vi
        
    if sanity_check:
        rank_before = np.linalg.matrix_rank(V)
        rank_after = np.linalg.matrix_rank(Q[keep])
        rank_total = np.linalg.matrix_rank(np.concatenate([V,Q[keep]]))
        
        logger.debug('Rank before %s \t Rank after %s \t Rank total %s', rank_before, rank_after, rank_total)
        logger.debug('Orthogonality:')
        display(qt.Qobj(Q[keep] @ Q[keep].conj().T))

    return Q, keep

def get_rs_indices(N, r, s, pbc=False):
    if s>r:
        raise ValueError
    
    rs_indices = []
    for i in range(N):
        if pbc:
            tmp = i + np.arange(N)
        else:
            tmp = np.arange(i,N)
        tmp = np.mod(tmp, N)
        tmp_s = tmp[:r]

        c_comb = itertools.combinations(tmp_s, s)
        c_comb = [sorted(x) for x in c_comb]
        rs_indices += list(c_comb)
    rs_indices = np.unique(np.array(rs_indices), axis=0)
    return rs_indices

def get_r_indices(N, q, r, pbc=False):
    out = []
    r_count = 0
    for s in range(1,r+1):
        rs_indices = get_rs_indices(N=N, r=r, s=s, pbc=pbc)
        out += list(rs_indices)
        r_count += len(rs_indices) * (q**2-1)**s
    return out, r_count

def build_full_operators_for_indices(r_indices, ql_operators, N, q, return_ops_ids=False):
    ops = []
    for sites in r_indices:
        s = len(sites)
        for a in range(ql_operators[s].shape[0]):
            ops.append((sites, a))
    ql_basis = np.zeros(shape=(len(ops), q**N, q**N), dtype=complex)

    logger.debug("Embedding %d operators on a chain of length %d", len(ops), N)
    for i, (sites, a) in enumerate(ops):
        k = len(sites)
        op_k = scipy.sparse.csr_matrix(ql_operators[k][a])
        op_full = embed_k_site_operator_sparse(op_k=op_k, sites=sites, dims=N*[q])
        ql_basis[i] = op_full.toarray()/ np.sqrt(q**(N-k))
    if return_ops_ids:
        return ql_basis, ops
    return ql_basis

def cache_ql_operators(B, q, r, normalize=True):
    out = {}
    for s in range(1,r+1):
        #c_dim = int(scipy.special.binom(len(B), s))
        c_dim = len(B)**s
        out[s] = np.zeros(shape=(c_dim, q**s, q**s), dtype=complex)
        for i, x in enumerate(itertools.product(B, repeat=s)):
            if normalize:
                out[s][i] = kron_list(x)
            else:
                out[s][i] = kron_list(x)
    return out



def subspace_minus(vec_a, vec_b):
    vec_b_comp = orthogonal_complement(vec_b)
    return subspace_intersection(vec_a, vec_b_comp)


def chop(arr, tol=1e-14, real_imag=True):
    if real_imag:
        if isinstance(arr, list):
            arr_re = [x.real for x in arr]
            arr_im = [x.imag for x in arr]
        else:
            arr_re = arr.real.copy()
            arr_im = arr.imag.copy()

        arr_re = chop(arr_re, tol=tol, real_imag=False)
        arr_im = chop(arr_im, tol=tol, real_imag=False)

        if isinstance(arr, list):
            out = [x + 1j * y for x, y in zip(arr_re, arr_im)]
        else:
            out = arr_re + 1j * arr_im
        return out

    ############################################################################

    if isinstance(arr, np.ndarray):
        out = arr.copy()
        out[np.abs(out) < tol] = 0
        return out
    elif isinstance(arr, list):
        out = [x if abs(x) > tol else 0 for x in arr]
        return out
    elif isinstance(arr, (int, float, complex)):
        if abs(arr) > tol:
            return arr
        else:
            return 0
    raise ValueError


def join_vspace(v1, v2):
    return np.concatenate((v1, v2))


def append_vspace(vspace, vec):
    return np.concatenate((vspace, np.array([vec])))


def orthogonalize_overcomplete(vecs, tol=1e-10, sanity_check=False):
    """
    Given a set of M vectors of dimension N in vecs as an (M,N) matrix, return
    a orthonormalized basis set of the subspace spanned by vecs
    """
    pre_rank = np.linalg.matrix_rank(vecs)
    if pre_rank == vecs.shape[1]:
        # check if complete basis
        ns2 = np.identity(pre_rank, dtype=vecs.dtype)
    else:
        # vecs do not form complete basis
        ns1 = scipy.linalg.null_space(vecs).T
        ns2 = scipy.linalg.null_space(ns1).T

    if sanity_check:
        import matplotlib.pyplot as plt

        plt.imshow(np.abs(ns2 @ ns2.conj().T))
        plt.show()

        post_rank = np.linalg.matrix_rank(ns2)
        logger.debug('norms: %s', [np.linalg.norm(x) for x in ns2])
        logger.debug('Rank before: %s', pre_rank)
        logger.debug('Rank after: %s', post_rank)
        logger.debug('Rank before + after: %s', np.linalg.matrix_rank(np.concatenate((vecs, ns2))))

    return ns2


def generate_nn_paulis(n=3, d=2, identity=False):
    """
    Return the set of all generalized Pauli matrices acting on NN sites.
    Includes the global identity.
    Per default, does not include the local identities.
    """
    out = []

    pauli_list = [x for x in generate_gell_mann(n=d, qutip=True, identity=identity)]
    # pauli_list = [qt.sigmax(), qt.sigmay(), qt.sigmaz()]
    for ix in range(n):
        i0_list = [qt.qeye(d) for _ in range(n)]
        for jx, j_pauli in enumerate(pauli_list):
            i0_list[ix] = j_pauli
            out.append(qt.tensor(*i0_list))

    nn_range = range(n)
    if n == 2:
        nn_range = [0]
    for ix in nn_range:
        i0_list = [qt.qeye(d) for _ in range(n)]
        for jx, j_pauli in enumerate(pauli_list):
            for kx, k_pauli in enumerate(pauli_list):
                i0_list[ix] = j_pauli
                i0_list[(ix + 1) % n] = k_pauli
                out.append(qt.tensor(*i0_list))

    out.append(qt.qeye(n * [d]))
    return out


def search_ratio(l, a, sanity_check=False):
    from fractions import Fraction

    l = np.array(l)
    t = l.astype(float).reshape(-1, 1) / l.reshape(1, -1)
    i = np.unravel_index(np.argsort(np.where(t > a, t / a, a / t).flat), t.shape)

    nom = l[i[0]][0]
    denom = l[i[1]][0]
    if sanity_check:
        logger.debug('|a - n/m| = \t%.4f', abs(a - nom / denom))

    return Fraction(nom, denom)

def print_state(vec, q_numbers, tol=0, approx_ratio=False, approx_squares=False, sanity_check=False):
    """
    Print out a vector vec where each position corresponds to a set of quantum
    number specified in q_numbers.
    """
    if len(vec) != len(q_numbers):
        raise ValueError

    tex_string = ""
    sanity_sum = 0
    for c, qs in zip(vec, q_numbers):
        if abs(c) > tol:
            sanity_sum += abs(c)**2
            if approx_ratio:
                if approx_squares:
                    sqr_prefix = "√"
                    c_frac = search_ratio(range(1,100), c**2)
                    qs_sanity = float(abs(c**2 - c_frac))
                    #tex_string += f"\sqrt{{{c_frac}}} {qs} "
                    tex_string += f"\\sqrt{{\\frac{{{c_frac.numerator}}}{{{c_frac.denominator}}}}} {qs}"
                else:
                    sqr_prefix = ""
                    c_frac = search_ratio(range(1,100), c)
                    qs_sanity = float(abs(c - c_frac))
                    tex_string += f"{c_frac} {qs} "
                print(f"{sqr_prefix}{c_frac}\tΔ={qs_sanity:.4f} \t\t {qs}")
            else:
                print(f"{c:.5f} \t\t {qs}")

    if sanity_check:
        print(f"rel. Norm (mind the tolerance): {np.sqrt(sanity_sum) / np.linalg.norm(vec)}")
    return tex_string


def vec_in_subspaceQ(vec, basis, verbose=False):
    pre_rank = np.linalg.matrix_rank(basis)
    post_rank = np.linalg.matrix_rank(np.vstack([basis, vec]))
    if verbose:
        logger.debug('pre rank: %s \t post rank: %s', pre_rank, post_rank)
    if pre_rank == post_rank:
        return True
    elif pre_rank < post_rank:
        return False
    else:
        raise ValueError


def prop_list_adiabatic(h_func, t_list, kwargs, ref_state=None, ret_diag=False):
    """
    Calculate the propagator of the Schroedinger equation assuming:
    1. adiabaticity
    2. no geometric phases
    If given, the global phases of the eigenstates are fixed with respect to `ref_state`.
    Returns eigenvalues and eigenvectors if `ret_diag` is True
    :param h_func: Function returning the Hamiltonian with Signature h_func(t, kwargs). Or np.ndarray containing Hamiltonians
    :type h_func: callable, np.ndarray
    :param t_list: time list
    :type t_list: np.ndarray
    :param kwargs: keyword arguments
    :type kwargs: dict
    :param ref_state: reference state for fixing global phases
    :type ref_state: np.ndarray
    :param ret_diag: returns eigenvalues and eigenstates if True
    :type ret_diag: bool
    :return: propagator list (eigenvalues, eigenstates)
    :rtype: np.ndarray, (np.ndarray, np.ndarray)
    """
    if callable(h_func):
        h_list = np.array([h_func(t, kwargs) for t in t_list])
    else:
        h_list = h_func.copy()
    tmp = [np.linalg.eigh(x) for x in h_list]
    h_evals = np.array([x[0] for x in tmp]).T
    h_evecs = np.array([x[1].T for x in tmp]).swapaxes(0, 1)

    # adiabatic parameter
    dt = t_list[1] - t_list[0]
    dh_list = np.gradient(h_list, dt, axis=0)
    h_evals_mesh = np.einsum("it,jt->tij", np.ones_like(h_evals), h_evals)

    μ_tmp = (h_evals_mesh - h_evals_mesh.swapaxes(1, 2)) ** 2
    μ_tmp[μ_tmp == 0] = 1
    μ_matrix = (
        np.einsum("itj,tjk,ktl->til", h_evecs.conj(), h_list, h_evecs.swapaxes(0, 2))
        / μ_tmp
    )
    μ_matrix = np.array([x - np.diag(np.diag(x)) for x in μ_matrix])

    # Fix eigenstate phases
    if ref_state is not None:
        ref_overlaps = np.einsum("ntj,j->nt", h_evecs, ref_state.conj())
        ref_phases = ref_overlaps / np.abs(ref_overlaps)
        h_evecs = np.einsum("ntj,nt->ntj", h_evecs, ref_phases.conj())

    dyn_freqs = -h_evals
    dyn_phases = scintegrate.cumulative_trapezoid(
        dyn_freqs, x=t_list, axis=1, initial=0
    )

    h_evecs_dyn = np.einsum("itj,it->itj", h_evecs, np.exp(1j * dyn_phases))
    prop_list_adiabatic = np.einsum("itj,ik->tjk", h_evecs_dyn, h_evecs[:, 0].conj())

    if ret_diag:
        return prop_list_adiabatic, h_evals, h_evecs, dyn_freqs, dyn_phases, μ_matrix
    else:
        return prop_list_adiabatic


def write_kwargs(kwargs, filepath):
    out_kwargs = kwargs.copy()
    for key, item in out_kwargs.items():
        if callable(item):
            out_kwargs[key] = item.__name__
    with open(filepath, "w") as file:
        json.dump(out_kwargs, file)


def read_kwargs(kwargs, filepath):
    with open(filepath, "r") as file:
        json.load(filepath)

def qt_max(op):
    return np.abs(op.full()).max()

def qt_min(op):
    return np.abs(op.full()).min()


def plot_matrix(mat, gridlines=None, cut_off=None, hist=False, savefig=None):
    try:
        plt_arr = mat.full().copy()
    except AttributeError:
        plt_arr = mat.copy()

    if hist:
        logbins = np.logspace(-20, 1, 100)
        plt.hist(plt_arr.reshape(plt_arr.shape[0] * plt_arr.shape[1]),
                 bins=logbins)
        plt.xscale('log')
        plt.yscale("log")
        plt.gca().axvline(cut_off, color="red")
        plt.show()

    plt_arr = np.abs(plt_arr)
    if cut_off is not None:
        plt_arr[plt_arr < cut_off] = 0
        plt_arr[plt_arr >= cut_off] = 1

    plt.imshow(plt_arr)
    ax = plt.gca()
    if gridlines is not None:
        for x in gridlines:
            ax.axvline(x - 0.5, color="red")
            ax.axhline(x - 0.5, color="red")

    if savefig is not None:
        plt.savefig(savefig, bbox_inches="tight")
    plt.show()


def dicke_state_nk(n, k):
    """
    Create an n particle Dicke state with k spins up. This corresponds to an eigenstate of Jz of eigenvalue N/2-k
    :param n: number of spin-1/2 particles
    :type n: int
    :param k: Dicke state number
    :type k: int
    :return: Dicke state
    :rtype: qt.Qobj
    """
    if k < 0 or k > n:
        raise ValueError
    perm_list = np.zeros(n)
    perm_list[:k] = 1
    out = 0
    for perm in itertools.permutations(perm_list):
        out += qt.ket(perm)

    out /= out.norm()
    return out

def dicke_state_jm(j, m):
    """
    Dicke state with spin numbers
    :param j:
    :type j:
    :param m:
    :type m:
    :return:
    :rtype:
    """
    return dicke_state_nk(int(2*j), int(j-m))

def op_product(op_list):
    out = 1
    for op in op_list:
        out *= op
    return out


def ξs_param_general(ρ, N, op_basis, return_vecs=False):
    Σ_vec = np.array([qt.expect(op, ρ) for op in op_basis])

    Σ_orthogonal = orthogonal_complement(Σ_vec)
    op1, op2 = lc_basis(op_basis, Σ_orthogonal[0]), lc_basis(op_basis, Σ_orthogonal[1])

    cov_ss = qt.covariance_matrix([op1, op2], ρ, symmetrized=True)
    σ_min = np.linalg.eigvalsh(cov_ss).min()
    # print(f"σ_min\t{σ_min}")
    if not return_vecs:
        return 4 * σ_min / N
    return 4 * σ_min /N , Σ_orthogonal, cov_ss


def ξr_param_general(ρ, N, op_basis, return_vecs=False):
    Σ_vec = np.array([qt.expect(op, ρ) for op in op_basis])

    Σ_orthogonal = orthogonal_complement(Σ_vec)
    op1, op2 = lc_basis(op_basis, Σ_orthogonal[0]), lc_basis(op_basis, Σ_orthogonal[1])

    cov_ss = qt.covariance_matrix([op1, op2], ρ, symmetrized=True)
    σ_min = np.linalg.eigvalsh(cov_ss).min()
    out = N * σ_min / np.linalg.norm(Σ_vec) ** 2
    if not return_vecs:
        return out
    return out, np.vstack((Σ_vec/np.linalg.norm(Σ_vec), Σ_orthogonal)), cov_ss


def ξs_from_expect(expect_vec, N, return_vecs=False):
    e1 = expect_vec[:3]
    e2 = expect_vec[3:].reshape(3, 3)
    Σ_orthogonal = orthogonal_complement(e1)

    cov_ss = np.einsum("mk,nl,kl->mn", Σ_orthogonal, Σ_orthogonal, e2) / 2
    cov_ss += cov_ss.conj()
    cov_ss += np.einsum("mk,nl,k,l->mn", Σ_orthogonal, Σ_orthogonal, e1, e1)

    σ_min = np.linalg.eigvalsh(cov_ss).min()

    # print(f"σ_min\t{σ_min}")
    if not return_vecs:
        return 4 * σ_min / N
    return 4 * σ_min / N, Σ_orthogonal, cov_ss


def ξr_from_expect(expect_vec, N):
    e1 = expect_vec[:3]
    e2 = expect_vec[3:].reshape(3, 3)
    Σ_orthogonal = orthogonal_complement(e1)

    cov_ss = np.einsum("mk,nl,kl->mn", Σ_orthogonal, Σ_orthogonal, e2) / 2
    cov_ss += cov_ss.conj()
    cov_ss += np.einsum("mk,nl,k,l->mn", Σ_orthogonal, Σ_orthogonal, e1, e1)

    σ_min = np.linalg.eigvalsh(cov_ss).min()
    return N * σ_min / np.linalg.norm(e1) ** 2

def ξr2_prime(ρ, N, vec_basis, op_basis):
    """
    Implement the entanglement/squeezing measure eq. (73) in http://arxiv.org/abs/1011.2978
    """
    op1, op2, op3 = (lc_basis(op_basis, x) for x in vec_basis)
    var1 = qt.variance(op1, ρ)
    expect2 = qt.expect(op2, ρ)
    expect3 = qt.expect(op3, ρ)
    out = N * var1 / (expect2**2 + expect3**2)

    return out

def sizeof_fmt(num, suffix="B"):
    for unit in ("", "Ki", "Mi", "Gi", "Ti", "Pi", "Ei", "Zi"):
        if abs(num) < 1024.0:
            return f"{num:3.1f}{unit}{suffix}"
        num /= 1024.0
    return f"{num:.1f}Yi{suffix}"
