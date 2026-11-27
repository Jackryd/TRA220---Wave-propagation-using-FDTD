# source .venv/bin/activate
# NUMBA_ENABLE_CUDASIM=1 python3 wave_learning_2d_numba.py

import os
os.environ["NUMBA_ENABLE_CUDASIM"] = "1"

import numpy as np
from numba import cuda

from visualise import save_gif, save_gif_3d

@cuda.jit
def update_velocity(ux, uy, p,
                ux_new, uy_new, p_new,
                delta_t, rho_0, delta_x, delta_y, c
):
    i, j = cuda.grid(2)

    if i < ux.shape[0] and j < ux.shape[1]:
        # update ux
        new_x_index = 0 if (i == ux.shape[0] - 1) else i + 1
        ux_new[i, j] = ux[i, j] - (delta_t / (delta_x * rho_0)) * (p[new_x_index, j] - p[i, j])

        # update uy
        new_y_index = 0 if (j == ux.shape[1] - 1) else j + 1
        uy_new[i, j] = uy[i, j] - (delta_t / (delta_y * rho_0)) * (p[i, new_y_index] - p[i, j])


@cuda.jit
def update_pressure(ux_new, uy_new, p, p_new,
                    delta_t, rho_0, delta_x, delta_y, c):
    i, j = cuda.grid(2)

    if i < p.shape[0] and j < p.shape[1]:
        prev_x_index = p.shape[0] - 1 if i == 0 else i - 1
        prev_y_index = p.shape[1] - 1 if j == 0 else j - 1
        # update p
        p_new[i, j] = (p[i, j] - rho_0 * c**2 * delta_t * 
            ((ux_new[i, j] - ux_new[prev_x_index, j])/delta_x +
            (uy_new[i, j] - uy_new[i, prev_y_index])/delta_y))


@cuda.jit
def save_frame(p, p_history, frame_idx):
    i, j = cuda.grid(2)

    if i < p.shape[0] and j < p.shape[1]:
        p_history[frame_idx, i, j] = p[i, j]


if __name__ == "__main__":
    sigma = 0.1
    n = 16 
    rho_0 = 1
    c = 1
    n_steps = 100
    steps_per_frame = 1
    n_frames = n_steps // steps_per_frame

    threads_per_block = (16, 16)
    blocks_per_grid = (
        (n + 15) // 16,
        (n + 15) // 16
    )

    delta_x = 1 / n
    delta_y = 1 / n
    delta_t = 0.9 * delta_x / (c * np.sqrt(2))

    ux = np.zeros((n, n), dtype = np.float32)
    uy = np.zeros((n, n), dtype = np.float32)

    x = np.linspace(0, 1, n, endpoint=False, dtype = np.float32)
    y = np.linspace(0, 1, n, endpoint=False, dtype = np.float32)
    X, Y = np.meshgrid(x, y, indexing='ij')
    p = np.exp(- ((X - 0.5)**2 + (Y - 0.5)**2) / sigma**2)
    p_new = np.empty_like(p)

    ux = cuda.to_device(ux)
    uy = cuda.to_device(uy)
    p = cuda.to_device(p)

    ux_new = cuda.device_array_like(ux)
    uy_new = cuda.device_array_like(uy)
    p_new = cuda.device_array_like(p)

    p_history = cuda.device_array(
        (n_frames, n, n),
        dtype=np.float32
    )

    for step in range(n_steps):
        update_velocity[blocks_per_grid, threads_per_block](
            ux, uy, p, ux_new, uy_new, p_new,
            delta_t, rho_0, delta_x, delta_y, c
        )

        update_pressure[blocks_per_grid, threads_per_block](
            ux_new, uy_new, p, p_new,
            delta_t, rho_0, delta_x, delta_y, c
        )

        ux, ux_new = ux_new, ux
        uy, uy_new = uy_new, uy
        p, p_new = p_new, p

        if (step + 1) % steps_per_frame == 0:
            frame_idx = (step + 1) // steps_per_frame - 1
            save_frame[blocks_per_grid, threads_per_block](
                p, p_history, frame_idx
            )

    frames = p_history.copy_to_host()
    save_gif(frames, file_path="wave_2d_numba.gif")
    save_gif_3d(frames, file_path='wave_3d_numba.gif')