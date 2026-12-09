import numpy as np


def mse_loss_at_residue(V_hat, Y, residue_index):
    # loss contribution of residue given current assignment
    # assumes Y is symmetric
    d = residue_index
    # avoid double-counting the diagonal
    return 2*((V_hat[d]@V_hat.T - Y[d])**2).sum() - (V_hat[d]@V_hat[d] - Y[d,d])**2


def null_mse_loss_at_residue(Y, residue_index):
    # loss contribution of residue when unassigned
    d = residue_index
    return 2*(Y[d]**2).sum() - Y[d,d]**2


def mse_loss(V_hat, Y):
    # only use to compute initial loss
    return ((V_hat@V_hat.T - Y)**2).sum()


def nll_loss(V_hat, Y):
    """We now interpret ys as probabilities.

    We want to minimise the negative log probability.
    
    NB Y must be symmetric and [0-1]
    """
    # only use to compute initial loss
    log_pij = (V_hat@V_hat.T) * np.log(Y) + (1-(V_hat@V_hat.T))*np.log(1-Y)
    # simple sum double counts off diagonals but single counts on diagonals, so need
    # to add diagonal again before dividing by 2
    return -0.5*(log_pij.sum() + np.diag(log_pij).sum())


def nll_loss_at_residue(V_hat, Y, residue_index):
    # d is residue_index
    d = residue_index  # V_hat[d]@V_hat.T is just Adj without instantiating A
    # n.b. whereas in case of mse we double-count off-diagonals, here we don't, hence the difference
    log_pdj = (V_hat[d]@V_hat.T) * np.log(Y[d]) + (1-(V_hat[d]@V_hat.T))*np.log(1-Y[d])
    return -log_pdj.sum()


def null_nll_loss_at_residue(Y, residue_index):
    return - np.log(1-Y[residue_index]).sum()


def greedy_V(Y, N_iters=3, K_init=4, cost_type="mse"):
    """Learn a binary cluster-assignment matrix V (at most one 1 per row) minimizing ||VV' - Y||_2.

    Each row of V_hat has at most one nonzero entry, so V_hat[d] @ V_hat.T for residue d placed in
    cluster k is just the indicator of cluster k's members plus d itself. Maintaining that indicator
    as a (K, D) uint8 matrix `members` scores all K candidates in one vectorised step while
    preserving the exact floating-point operations and summation order (contiguous row sums and
    NumPy-version-dependent scalar promotion) of the original per-candidate loop.
    """
    Y = (Y + Y.T) / 2  # required for consistency with model_v1
    D = Y.shape[0]
    # The original assignment matrix used native integers, which promote float32 residuals to float64.
    work_dtype = np.result_type(np.int_, Y.dtype)
    Y_sq = np.square(Y, dtype=work_dtype, order="C")
    if cost_type == "mse":
        loss = Y_sq.sum()  # initial loss for V_hat = 0
    elif cost_type == "nll":
        loss = nll_loss(np.zeros((D, K_init), dtype=int), Y)
    else:
        raise ValueError(cost_type)

    # The original NULL comparison used Y's dtype, but updating the loss used the integer assignment row.
    null_cost = [null_mse_loss_at_residue(Y, d) for d in range(D)]
    empty_row_sums = Y_sq.sum(axis=1)
    del Y_sq
    diagonal = np.diagonal(Y)
    empty_cost = [2 * empty_row_sums[d] - (np.int_(0) - diagonal[d]) ** 2 for d in range(D)]
    assigned_diagonal = [(np.int_(1) - value) ** 2 for value in diagonal]

    K_max = K_init
    labels = np.full(D, -1, dtype=np.int64)  # cluster of each residue, -1 = unassigned
    members = np.zeros((K_max, D), dtype=np.uint8)  # members[k, j] = 1 iff residue j is in cluster k
    buf = np.empty((K_max, D), dtype=work_dtype)

    for _ in range(N_iters):
        for d in range(D):
            current = labels[d]
            # Row d of V_hat @ V_hat.T if d were placed in cluster k: current members of k, plus d.
            members[:, d] = 1
            np.subtract(members, Y[d], dtype=work_dtype, out=buf)
            np.multiply(buf, buf, out=buf)
            cost = 2 * buf.sum(axis=1) - assigned_diagonal[d]
            members[:, d] = 0  # restore candidate column and clear d from its previous cluster before reassigning

            loss_minus_d = loss - (cost[current] if current >= 0 else empty_cost[d])
            L0 = loss_minus_d + null_cost[d]
            candidate_losses = loss_minus_d + cost
            L_opt = candidate_losses.astype(np.float64, copy=False)
            z = np.argmin(L_opt)
            if L_opt[z] < L0:
                labels[d] = z
                members[z, d] = 1
                loss = candidate_losses[z]
            else:
                labels[d] = -1
                loss = loss_minus_d + empty_cost[d]

            if z == K_max - 1:
                # Expand room for extra potential clusters (note: a cluster emptied in a later sweep is not reclaimed).
                members = np.concatenate((members, np.zeros_like(members)), 0)
                K_max = members.shape[0]
                buf = np.empty((K_max, D), dtype=work_dtype)

    # Drop unused (all-zero) cluster columns before returning.
    nonempty = members.any(axis=1)
    return np.ascontiguousarray(members[nonempty].T), loss
