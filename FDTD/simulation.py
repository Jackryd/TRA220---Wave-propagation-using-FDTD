"""Forward simulations on NumPy, CuPy and Numba CUDA arrays."""

from contextlib import nullcontext
from itertools import product

from numba import cuda
import numpy as np
import cupy as cp

from .kernels_2d import divergence_vectorized, update_step_numpy_or_cupy, update_step_numba
from .kernels_3d import update_step_numpy_or_cupy_3d, update_step_numba_3d


def partition(shape, split):
    """Return global owned and padded slices, local interiors and neighbor pairs."""
    if len(shape) != len(split) or any(not 1 <= k <= n for k, n in zip(split, shape)):
        raise ValueError("Provide one positive partition count per axis, up to its size")
    coords = list(product(*(range(s) for s in split)))
    ids = {c: d for d, c in enumerate(coords)}
    owned, padded, interior, neighbors = [], [], [], []
    for d, c in enumerate(coords):
        g = tuple(slice(n*i//s, n*(i+1)//s)
                  for n, i, s in zip(shape, c, split))
        p = tuple(slice(max(0, x.start-1), min(n, x.stop+1))
                  for n, x in zip(shape, g))
        owned.append(g)
        padded.append(p)
        interior.append(tuple(slice(x.start-y.start, x.stop-y.start)
                              for x, y in zip(g, p)))
        for a in range(len(split)):
            other = c[:a] + (c[a]+1,) + c[a+1:]
            if other in ids:
                neighbors.append((d, ids[other], a))
    return owned, padded, interior, neighbors


def exchange_halos(xp, lo, hi, axis):
    def plane(i):
        sl = [slice(None)] * lo.ndim
        sl[axis] = i
        return tuple(sl)

    if xp is np:
        lo[plane(-1)] = hi[plane(1)]
        hi[plane(0)] = lo[plane(-2)]
        return

    lo.device.synchronize()
    hi.device.synchronize()
    with lo.device:
        lo[plane(-1)] = cp.asarray(hi[plane(1)], order="C")
    with hi.device:
        hi[plane(0)] = cp.asarray(lo[plane(-2)], order="C")
    lo.device.synchronize()
    hi.device.synchronize()


def _devices(xp, count, use_numba):
    if xp is np:
        if use_numba:
            raise ValueError("Numba CUDA requires CuPy arrays")
        return [nullcontext() for _ in range(count)]
    if cp is None or xp is not cp:
        raise ValueError("Expected NumPy or CuPy")
    if count > cp.cuda.runtime.getDeviceCount():
        raise ValueError("The split requires more GPUs than are available")
    if count == 1:
        return [cp.cuda.Device()]
    return [cp.cuda.Device(d) for d in range(count)]


def simulate_2d(
    xp, N_steps, state, alpha_x, alpha_y, dt, dx, K, b, width, blocked_area,
    source, *, split=(1, 1), use_numba=False, save_frames=False,
):
    """Apply source(pressure, n, offset) to owned cells after each step, starting at 1."""
    shape = state[0].shape
    owned, padded, interior, neighbors = partition(shape, split)
    devices = _devices(xp, len(owned), use_numba)
    offsets = [tuple(s.start for s in region) for region in owned]
    old, older, new, div = [], [], [], []
    coeff, masks, blocks = [], [], []
    old_nb, older_nb, new_nb, aux_nb = [], [], [], []
    threads = (16, 16)

    for d, (x, y) in enumerate(padded):
        cell = (x, y)
        xf = (slice(x.start, x.stop - 1), y)
        yf = (x, slice(y.start, y.stop - 1))
        slices = (cell, xf, yf, cell, cell, cell)
        with devices[d]:
            local = tuple(xp.asarray(a[s]).copy() for a, s in zip(state, slices))
            old.append(local)
            older.append(tuple(a.copy() for a in local))
            coeff.append((xp.asarray(alpha_x[cell]), xp.asarray(alpha_y[cell])))
            masks.append(xp.asarray(blocked_area[cell], dtype=bool))
            if use_numba:
                new.append(tuple(xp.empty_like(a) for a in local))
                with cuda.gpus[devices[d].id]:
                    view = cuda.as_cuda_array
                    old_nb.append(tuple(map(view, local)))
                    older_nb.append(tuple(map(view, older[d])))
                    new_nb.append(tuple(map(view, new[d])))
                    aux_nb.append(tuple(map(view, (*coeff[d], masks[d]))))
                blocks.append(tuple((n+t-1)//t for n, t in zip(local[0].shape, threads)))
            else:
                div.append(divergence_vectorized(xp, local[1], local[2], dx))

    with devices[0]:
        frames = xp.empty((N_steps, *shape), dtype=state[0].dtype) if save_frames else None

    for n in range(1, N_steps + 1):
        if not use_numba:
            new = []
        for d, device in enumerate(devices):
            with device:
                if use_numba:
                    ax, ay, mask = aux_nb[d]
                    with cuda.gpus[device.id]:
                        update_step_numba(
                            n, old_nb[d], older_nb[d], new_nb[d], ax, ay,
                            dt, dx, K, b, width, blocks[d], threads, mask,
                        )
                else:
                    local, div[d] = update_step_numpy_or_cupy(
                        xp, n, old[d], older[d], div[d], *coeff[d],
                        dt, dx, K, b, width, masks[d],
                    )
                    new.append(local)
                source(new[d][0][interior[d]], n, offsets[d])

        for lo, hi, axis in neighbors:
            exchange_halos(xp, new[lo][0], new[hi][0], axis)

        if use_numba:
            older, old, new = old, new, older
            older_nb, old_nb, new_nb = old_nb, new_nb, older_nb
        else:
            older, old = old, new

        if save_frames:
            with devices[0]:
                for d, region in enumerate(owned):
                    frames[n-1][region] = xp.asarray(old[d][0][interior[d]], order="C")

    return frames


def simulate_3d(
    xp, N_steps, state, alpha_x, alpha_y, alpha_z, dt, dx, K, b,
    blocked_area, source, *, split=(1, 1, 1), use_numba=False, save_frames=False,
):
    """Fill owned source cells via source(Q, n, offset) from step 0. Record the XY midplane."""
    if use_numba and (np.ndim(K) or np.ndim(b)):
        raise ValueError("Numba CUDA requires scalar K and b")
    materials = []
    shape = state[0].shape
    owned, padded, interior, neighbors = partition(shape, split)
    devices = _devices(xp, len(owned), use_numba)
    old, new, coeff, masks, sources = [], [], [], [], []
    old_nb, new_nb, aux_nb, blocks = [], [], [], []
    threads = (4, 4, 16)

    for d, (x, y, z) in enumerate(padded):
        cell = (x, y, z)
        xf = (slice(x.start, x.stop-1), y, z)
        yf = (x, slice(y.start, y.stop-1), z)
        zf = (x, y, slice(z.start, z.stop-1))
        slices = (cell, xf, yf, zf, cell, cell, cell, xf, yf, zf)

        with devices[d]:
            old.append(tuple(xp.asarray(a[s]).copy() for a, s in zip(state, slices)))
            ax, ay, az = (xp.asarray(a[cell]) for a in (alpha_x, alpha_y, alpha_z))
            coeff.append((
                1/(1+dt*ax), 1/(1+dt*ay), 1/(1+dt*az),
                1/(1+dt*0.5*(ax[:-1] + ax[1:])),
                1/(1+dt*0.5*(ay[:, :-1] + ay[:, 1:])),
                1/(1+dt*0.5*(az[:, :, :-1] + az[:, :, 1:])),
            ))
            masks.append(xp.asarray(blocked_area[cell], dtype=bool))
            sources.append(xp.zeros_like(old[d][0]))

            if not use_numba:
                bulk = xp.asarray(K[cell] if np.ndim(K) else K)
                density_inv = xp.asarray(b[cell] if np.ndim(b) else b)
                if density_inv.ndim:
                    bx = 0.5 * (density_inv[:-1] + density_inv[1:])
                    by = 0.5 * (density_inv[:, :-1] + density_inv[:, 1:])
                    bz = 0.5 * (density_inv[:, :, :-1] + density_inv[:, :, 1:])
                else:
                    bx = by = bz = density_inv
                materials.append((bulk, bx, by, bz))
            else:
                new.append(tuple(xp.empty_like(a) for a in old[d]))
                with cuda.gpus[devices[d].id]:
                    view = cuda.as_cuda_array
                    old_nb.append(tuple(map(view, old[d])))
                    new_nb.append(tuple(map(view, new[d])))
                    aux_nb.append(tuple(map(view, (sources[d], *coeff[d], masks[d]))))
                blocks.append(tuple((n+t-1)//t for n, t in zip(old[d][0].shape, threads)))

    with devices[0]:
        frames = xp.empty((N_steps, *shape[:2]), dtype=state[0].dtype) if save_frames else None

    offsets = [tuple(s.start for s in g) for g in owned]
    for n in range(N_steps):
        if not use_numba:
            new = []
        for d in range(len(owned)):
            with devices[d]:
                Q = sources[d]
                Q.fill(0)
                source(Q[interior[d]], n, offsets[d])
                if use_numba:
                    Q_nb, *c_nb, mask_nb = aux_nb[d]
                    devices[d].synchronize()
                    with cuda.gpus[devices[d].id]:
                        update_step_numba_3d(old_nb[d], new_nb[d], Q_nb,
                                             dt, dx, K, b, *c_nb,
                                             blocks[d], threads, mask_nb)
                else:
                    new.append(update_step_numpy_or_cupy_3d(
                        xp, old[d], Q, dt, dx, *materials[d], *coeff[d], masks[d]
                    ))

        if use_numba:
            for d in range(len(owned)):
                with cuda.gpus[devices[d].id]:
                    cuda.synchronize()
        for lo, hi, axis in neighbors:
            f = 4 + axis
            exchange_halos(xp, new[lo][f], new[hi][f], axis)

        old, new = new, old
        if use_numba:
            old_nb, new_nb = new_nb, old_nb

        if save_frames:
            z = shape[2] // 2
            with devices[0]:
                for d, (gx, gy, gz) in enumerate(owned):
                    if gz.start <= z < gz.stop:
                        ix, iy, iz = interior[d]
                        frames[n, gx, gy] = xp.asarray(
                            old[d][0][ix, iy, iz.start + z - gz.start], order="C"
                        )

    return frames
