import logging

logger = logging.getLogger(__name__)

import numpy as np
import matplotlib.pyplot as plt

def degenarcy_partition(evals_list, decimals=10, plotting=False, bins=None):
    """Return rounded eigenvalues and the index groups within their tolerance."""
    evals_unique = np.unique(evals_list.round(decimals=decimals))
    index_partition = [np.where(np.abs(evals_list - x) < 1 / (10 ** decimals))[0]
                       for x in evals_unique]

    if plotting:
        if bins is None:
            bins = np.logspace(-19, 2, 50, base=10)
        plt.hist(evals_list[1:] - evals_list[:-1], bins=bins, log=True)
        ax = plt.gca()
        ax.set_xscale("log", base=10)
        ax.set_title("Adjacent energies difference  $E_{n+1} - E_{n}$")
        ax.axvline(10 ** (-decimals), color="red", label="Degeneracy cut-off")
        ax.set_xlabel(r"$\Delta E$")
        ax.set_ylabel("Count")
        ax.legend()
        plt.show()
    return evals_unique, index_partition


def projector_eigenvalues(proj, subspace=None):
    """Return projector eigenvalues, optionally in a row-wise orthonormal basis."""
    if subspace is None:
        return np.linalg.eigvalsh(np.array(proj))

    sub_proj = subspace @ np.array(proj) @ subspace.T.conj()
    return np.linalg.eigvalsh(sub_proj)

def simultaneous_diagonalization(op1, op2, verbose=False, **kwargs):
    """Diagonalize the second Hermitian operator within eigenspaces of the first."""
    op1_evals, op1_evecs = np.linalg.eigh(op1)
    op1_evals_unique, op1_partition = degenarcy_partition(op1_evals, **kwargs)

    eval_combinations = []
    out = np.empty(shape=(len(op1_evals), 0), dtype=complex)

    for c1_eval, part1 in zip(op1_evals_unique, op1_partition):
        c1_evecs = op1_evecs[:, part1]

        op2_mat = c1_evecs.conj().T @ op2 @ c1_evecs
        op2_evals, op2_evecs = np.linalg.eigh(op2_mat)
        op2_evals_unique, op2_partition = degenarcy_partition(op2_evals, **kwargs)

        for c2_eval, part2 in zip(op2_evals_unique, op2_partition):
            if verbose:
                logger.debug('%s', (c1_eval, c2_eval))
            eval_combinations.append((c1_eval, c2_eval))
            c2_evecs = op2_evecs[:, part2]
            out = np.hstack((out, c1_evecs @ c2_evecs))

    return eval_combinations, out
