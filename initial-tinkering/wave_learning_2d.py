import numpy as np 
import matplotlib.pyplot as plt
import matplotlib.animation as animation


def update_step(ux: np.ndarray, uy: np.ndarray, p: np.ndarray, 
                delta_t: float, rho_0: float, delta_x: float, delta_y: float, c: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ux_new = ux - (delta_t / (delta_x * rho_0)) * (np.roll(p, -1, axis=0) - p)
    uy_new = uy - (delta_t / (delta_y * rho_0)) * (np.roll(p, -1, axis=1) - p)

    p_new = p - rho_0 * c**2 * delta_t * (
        (ux_new - np.roll(ux_new, 1, axis=0))/delta_x +
        (uy_new - np.roll(uy_new, 1, axis=1))/delta_y
    )

    return ux_new, uy_new, p_new

def animate(frame):
    global ux, uy, p
    ux, uy, p = update_step(
        ux, uy, p, delta_t, rho_0, delta_x, delta_y, c
    )
    im.set_data(p)
    return im,


if __name__ == "__main__":
    n = 100
    rho_0 = 1
    c = 1

    ux = np.zeros((n, n))
    uy = np.zeros((n, n))

    x = np.linspace(0, 1, n, endpoint=False)
    y = np.linspace(0, 1, n, endpoint=False)

    X, Y = np.meshgrid(x, y, indexing='ij')

    delta_x = 1 / n
    delta_y = 1 / n
    delta_t = 0.9 * delta_x / (c * np.sqrt(2))

    sigma = 0.1
    p = np.exp(- ((X - 0.5)**2 + (Y - 0.5)**2) / sigma**2)

    plt.imshow(p, interpolation='none')
    plt.show()

    fig, ax = plt.subplots()
    im = ax.imshow(p, origin="lower", extent=[0, 1, 0, 1],
        cmap="RdBu_r", vmin=-0.5, vmax=0.5)

    ani = animation.FuncAnimation(fig, animate, frames=300, interval=20)
    ani.save("wave2d.gif", writer="pillow", fps=30)

    plt.close()