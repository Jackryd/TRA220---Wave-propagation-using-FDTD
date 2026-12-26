"""2D vectorized updates and Numba CUDA kernels."""

from numba import cuda


def divergence_vectorized(xp, ux, uy, dx):
    duxdx = xp.vstack([-ux[:1, :], ux[:-1, :] - ux[1:, :], ux[-1:, :]]) / dx
    duydy = xp.hstack([-uy[:, :1], uy[:, :-1] - uy[:, 1:], uy[:, -1:]]) / dx
    return duxdx, duydy


def update_step_numpy_or_cupy(xp, n, old, older, div,
                             alpha_x, alpha_y, dt, dx, K, b, width, blocked_area):

    pOld, uxOld, uyOld, psi_xOld, psi_yOld, psi_xyOld = old
    pOldOld, uxOldOld, uyOldOld, psi_xOldOld, psi_yOldOld, psi_xyOldOld = older
    duxdx, duydy = div
    step = dt / dx

    # Pressure
    p = (
        pOldOld - dt * K * (duxdx + duydy)
        + dt * (psi_xOld + psi_yOld - psi_xyOld)
    ) / (1 + dt * (alpha_x + alpha_y))

    # Velocity
    ux = (
        uxOldOld - step * b * (pOld[:-1, :] - pOld[1:, :])
    ) / (1 + dt * 0.5 * (alpha_x[:-1, :] + alpha_x[1:, :]))

    uy = (
        uyOldOld - step * b * (pOld[:, :-1] - pOld[:, 1:])
    ) / (1 + dt * 0.5 * (alpha_y[:, :-1] + alpha_y[:, 1:]))

    blocked_x = blocked_area[:-1, :] | blocked_area[1:, :]
    blocked_y = blocked_area[:, :-1] | blocked_area[:, 1:]

    ux[blocked_x] = 0
    uy[blocked_y] = 0

    duxdx, duydy = divergence_vectorized(xp, ux, uy, dx)

    # PML
    psi_x = psi_xOldOld - dt * alpha_y * K * duxdx
    psi_y = psi_yOldOld - dt * alpha_x * K * duydy
    psi_xy = psi_xyOldOld + dt * alpha_x * alpha_y * pOld

    return (p, ux, uy, psi_x, psi_y, psi_xy), (duxdx, duydy)


@cuda.jit
def update_velocity(uxOldOld, uyOldOld, pOld, ux, uy,
                    alpha_x, alpha_y, dt, dx, b, blocked_area):
    i, j = cuda.grid(2)

    if i < ux.shape[0] and j < ux.shape[1]:
        if blocked_area[i, j] or blocked_area[i + 1, j]:
            ux[i, j] = 0
        else:
            ux[i, j] = (
                uxOldOld[i, j] - (dt / dx) * b *
                (pOld[i, j] - pOld[i + 1, j])
            ) / (1 + dt * 0.5 * (alpha_x[i, j] + alpha_x[i + 1, j]))

    if i < uy.shape[0] and j < uy.shape[1]:
        if blocked_area[i, j] or blocked_area[i, j + 1]:
            uy[i, j] = 0
        else:
            uy[i, j] = (
                uyOldOld[i, j] - (dt / dx) * b *
                (pOld[i, j] - pOld[i, j + 1])
            ) / (1 + dt * 0.5 * (alpha_y[i, j] + alpha_y[i, j + 1]))

@cuda.jit
def update_pressure(uxOld, uyOld, pOldOld, p,
                    psi_xOld, psi_yOld, psi_xyOld,
                    alpha_x, alpha_y, dt, dx, K):
    i, j = cuda.grid(2)

    if i < p.shape[0] and j < p.shape[1]:
        duxdx, duydy = divergence(uxOld, uyOld, i, j, dx)

        p[i, j] = (
            pOldOld[i, j] - dt * K * (duxdx + duydy)
            + dt * (psi_xOld[i, j] + psi_yOld[i, j] - psi_xyOld[i, j])
        ) / (1 + dt * (alpha_x[i, j] + alpha_y[i, j]))

@cuda.jit(device=True)
def divergence(ux, uy, i, j, dx):
    left  = ux[i - 1, j] if i > 0 else 0
    right = ux[i, j] if i < ux.shape[0] else 0

    bottom = uy[i, j - 1] if j > 0 else 0
    top    = uy[i, j] if j < uy.shape[1] else 0

    return (left - right) / dx, (bottom - top) / dx

@cuda.jit
def update_pml(ux, uy, pOld,
               psi_xOldOld, psi_yOldOld, psi_xyOldOld,
               psi_x, psi_y, psi_xy,
               alpha_x, alpha_y, dt, dx, K):
    i, j = cuda.grid(2)

    if i < pOld.shape[0] and j < pOld.shape[1]:
        duxdx, duydy = divergence(ux, uy, i, j, dx)

        psi_x[i, j] = psi_xOldOld[i, j] - dt * alpha_y[i, j] * K * duxdx
        psi_y[i, j] = psi_yOldOld[i, j] - dt * alpha_x[i, j] * K * duydy
        psi_xy[i, j] = psi_xyOldOld[i, j] + dt * alpha_x[i, j] * alpha_y[i, j] * pOld[i, j]

def update_step_numba(n, old, older, new,
                      alpha_x, alpha_y, dt, dx, K, b, width,
                      blocks, threads, blocked_area):

    pOld, uxOld, uyOld, psi_xOld, psi_yOld, psi_xyOld = old
    pOldOld, uxOldOld, uyOldOld, psi_xOldOld, psi_yOldOld, psi_xyOldOld = older
    p, ux, uy, psi_x, psi_y, psi_xy = new

    update_pressure[blocks, threads](
        uxOld, uyOld, pOldOld, p,
        psi_xOld, psi_yOld, psi_xyOld,
        alpha_x, alpha_y, dt, dx, K
    )

    update_velocity[blocks, threads](
        uxOldOld, uyOldOld, pOld, ux, uy,
        alpha_x, alpha_y, dt, dx, b, blocked_area
    )

    update_pml[blocks, threads](
        ux, uy, pOld,
        psi_xOldOld, psi_yOldOld, psi_xyOldOld,
        psi_x, psi_y, psi_xy,
        alpha_x, alpha_y, dt, dx, K
    )
