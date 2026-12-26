"""3D vectorized updates and Numba CUDA kernels."""

from numba import cuda


def divergence_vectorized_3d(xp, ux, uy, uz, dx):
    duxdx = xp.concatenate(
        [ux[:1], ux[1:] - ux[:-1], -ux[-1:]],
        axis=0
    ) / dx
    duydy = xp.concatenate(
        [uy[:, :1], uy[:, 1:] - uy[:, :-1], -uy[:, -1:]],
        axis=1
    ) / dx
    duzdz = xp.concatenate(
        [uz[:, :, :1], uz[:, :, 1:] - uz[:, :, :-1],
         -uz[:, :, -1:]],
        axis=2
    ) / dx

    return duxdx, duydy, duzdz


def update_step_numpy_or_cupy_3d(
    xp, old, Q, dt, dx, K,
    b_x, b_y, b_z,
    c_px, c_py, c_pz,
    c_vx, c_vy, c_vz,
    blocked_area
):
    (
        pOld, uxOld, uyOld, uzOld,
        psi_pxOld, psi_pyOld, psi_pzOld,
        psi_vxOld, psi_vyOld, psi_vzOld
    ) = old

    # Velocity
    ux = uxOld + dt * b_x * xp.diff(psi_pxOld, axis=0) / dx
    uy = uyOld + dt * b_y * xp.diff(psi_pyOld, axis=1) / dx
    uz = uzOld + dt * b_z * xp.diff(psi_pzOld, axis=2) / dx

    # Obstacles
    blocked_x = blocked_area[:-1] | blocked_area[1:]
    blocked_y = blocked_area[:, :-1] | blocked_area[:, 1:]
    blocked_z = blocked_area[:, :, :-1] | blocked_area[:, :, 1:]

    ux[blocked_x] = 0
    uy[blocked_y] = 0
    uz[blocked_z] = 0

    # Velocity PML
    psi_vx = c_vx * (psi_vxOld + (ux - uxOld))
    psi_vy = c_vy * (psi_vyOld + (uy - uyOld))
    psi_vz = c_vz * (psi_vzOld + (uz - uzOld))

    psi_vx[blocked_x] = 0
    psi_vy[blocked_y] = 0
    psi_vz[blocked_z] = 0

    # Divergence
    dpsi_vxdx, dpsi_vydy, dpsi_vzdz = divergence_vectorized_3d(
        xp, psi_vx, psi_vy, psi_vz, dx
    )

    # Pressure
    p = pOld + dt * K * (
        dpsi_vxdx + dpsi_vydy + dpsi_vzdz + Q
    )

    dpdt = (p - pOld) / dt

    # Pressure PML
    psi_px = c_px * (psi_pxOld + dt * dpdt)
    psi_py = c_py * (psi_pyOld + dt * dpdt)
    psi_pz = c_pz * (psi_pzOld + dt * dpdt)

    return (
        p, ux, uy, uz,
        psi_px, psi_py, psi_pz,
        psi_vx, psi_vy, psi_vz
    )


@cuda.jit
def update_velocity_3d(
    uxOld, uyOld, uzOld,
    psi_pxOld, psi_pyOld, psi_pzOld,
    ux, uy, uz,
    dt, dx, b, blocked_area
):
    i, j, k = cuda.grid(3)

    if i < ux.shape[0] and j < ux.shape[1] and k < ux.shape[2]:
        if blocked_area[i, j, k] or blocked_area[i+1, j, k]:
            ux[i, j, k] = 0
        else:
            ux[i, j, k] = uxOld[i, j, k] + dt * b * (
                psi_pxOld[i+1, j, k] - psi_pxOld[i, j, k]
            ) / dx

    if i < uy.shape[0] and j < uy.shape[1] and k < uy.shape[2]:
        if blocked_area[i, j, k] or blocked_area[i, j+1, k]:
            uy[i, j, k] = 0
        else:
            uy[i, j, k] = uyOld[i, j, k] + dt * b * (
                psi_pyOld[i, j+1, k] - psi_pyOld[i, j, k]
            ) / dx

    if i < uz.shape[0] and j < uz.shape[1] and k < uz.shape[2]:
        if blocked_area[i, j, k] or blocked_area[i, j, k+1]:
            uz[i, j, k] = 0
        else:
            uz[i, j, k] = uzOld[i, j, k] + dt * b * (
                psi_pzOld[i, j, k+1] - psi_pzOld[i, j, k]
            ) / dx

@cuda.jit(device=True)
def divergence_3d(ux, uy, uz, i, j, k, dx):

    ux0 = ux[i-1, j, k] if i > 0 else 0
    ux1 = ux[i, j, k] if i < ux.shape[0] else 0

    uy0 = uy[i, j-1, k] if j > 0 else 0
    uy1 = uy[i, j, k] if j < uy.shape[1] else 0

    uz0 = uz[i, j, k-1] if k > 0 else 0
    uz1 = uz[i, j, k] if k < uz.shape[2] else 0

    return (
        (ux1 - ux0) / dx,
        (uy1 - uy0) / dx,
        (uz1 - uz0) / dx
    )


@cuda.jit
def update_pressure_3d(
    pOld, p, psi_vx, psi_vy, psi_vz,
    Q, dt, dx, K
):
    i, j, k = cuda.grid(3)

    if i < p.shape[0] and j < p.shape[1] and k < p.shape[2]:

        dpsi_vxdx, dpsi_vydy, dpsi_vzdz = divergence_3d(
            psi_vx, psi_vy, psi_vz, i, j, k, dx
        )

        p[i, j, k] = pOld[i, j, k] + dt * K * (
            dpsi_vxdx + dpsi_vydy + dpsi_vzdz + Q[i, j, k]
        )


@cuda.jit
def update_velocity_pml_3d(
    uxOld, uyOld, uzOld,
    ux, uy, uz,
    psi_vxOld, psi_vyOld, psi_vzOld,
    psi_vx, psi_vy, psi_vz,
    c_vx, c_vy, c_vz,
    blocked_area
):
    i, j, k = cuda.grid(3)

    if i < ux.shape[0] and j < ux.shape[1] and k < ux.shape[2]:
        if blocked_area[i, j, k] or blocked_area[i+1, j, k]:
            psi_vx[i, j, k] = 0
        else:
            psi_vx[i, j, k] = c_vx[i, j, k] * (
                psi_vxOld[i, j, k] + ux[i, j, k] - uxOld[i, j, k]
            )

    if i < uy.shape[0] and j < uy.shape[1] and k < uy.shape[2]:
        if blocked_area[i, j, k] or blocked_area[i, j+1, k]:
            psi_vy[i, j, k] = 0
        else:
            psi_vy[i, j, k] = c_vy[i, j, k] * (
                psi_vyOld[i, j, k] + uy[i, j, k] - uyOld[i, j, k]
            )

    if i < uz.shape[0] and j < uz.shape[1] and k < uz.shape[2]:
        if blocked_area[i, j, k] or blocked_area[i, j, k+1]:
            psi_vz[i, j, k] = 0
        else:
            psi_vz[i, j, k] = c_vz[i, j, k] * (
                psi_vzOld[i, j, k] + uz[i, j, k] - uzOld[i, j, k]
            )

@cuda.jit
def update_pressure_pml_3d(
    pOld, p,
    psi_pxOld, psi_pyOld, psi_pzOld,
    psi_px, psi_py, psi_pz,
    c_px, c_py, c_pz, dt
):
    i, j, k = cuda.grid(3)

    if i < p.shape[0] and j < p.shape[1] and k < p.shape[2]:

        dpdt = (p[i, j, k] - pOld[i, j, k]) / dt

        psi_px[i, j, k] = c_px[i, j, k] * (
            psi_pxOld[i, j, k] + dt * dpdt
        )

        psi_py[i, j, k] = c_py[i, j, k] * (
            psi_pyOld[i, j, k] + dt * dpdt
        )

        psi_pz[i, j, k] = c_pz[i, j, k] * (
            psi_pzOld[i, j, k] + dt * dpdt
        )

def update_step_numba_3d(
    old, new, Q, dt, dx, K, b,
    c_px, c_py, c_pz,
    c_vx, c_vy, c_vz,
    blocks, threads, blocked_area
):
    (
        pOld, uxOld, uyOld, uzOld,
        psi_pxOld, psi_pyOld, psi_pzOld,
        psi_vxOld, psi_vyOld, psi_vzOld
    ) = old

    (
        p, ux, uy, uz,
        psi_px, psi_py, psi_pz,
        psi_vx, psi_vy, psi_vz
    ) = new

    update_velocity_3d[blocks, threads](
        uxOld, uyOld, uzOld,
        psi_pxOld, psi_pyOld, psi_pzOld,
        ux, uy, uz,
        dt, dx, b, blocked_area
    )

    update_velocity_pml_3d[blocks, threads](
        uxOld, uyOld, uzOld,
        ux, uy, uz,
        psi_vxOld, psi_vyOld, psi_vzOld,
        psi_vx, psi_vy, psi_vz,
        c_vx, c_vy, c_vz,
        blocked_area
    )

    update_pressure_3d[blocks, threads](
        pOld, p,
        psi_vx, psi_vy, psi_vz,
        Q, dt, dx, K
    )

    update_pressure_pml_3d[blocks, threads](
        pOld, p,
        psi_pxOld, psi_pyOld, psi_pzOld,
        psi_px, psi_py, psi_pz,
        c_px, c_py, c_pz, dt
    )
