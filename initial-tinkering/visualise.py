import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np

def save_gif(frames, file_path='wave2d.gif'):
    fig, ax = plt.subplots()

    im = ax.imshow(
        frames[0],
        origin="lower",
        extent=[0, 1, 0, 1],
        cmap="RdBu_r",
        vmin=-0.5,
        vmax=0.5
    )

    def animate(i):
        im.set_data(frames[i])
        return im,

    ani = animation.FuncAnimation(
        fig, animate, frames=len(frames)
    )

    ani.save(file_path, writer="pillow", fps=10)
    plt.close(fig)


def save_gif_3d(frames, file_path='wave3d.gif'):
    n = frames.shape[1]
    x = np.linspace(0, 1, n, endpoint=False)
    X, Y = np.meshgrid(x, x, indexing="ij")

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")

    def animate(i):
        ax.clear()
        ax.plot_surface(
            X, Y, frames[i],
            cmap="RdBu_r",
            vmin=-0.5, vmax=0.5,
            rstride=2, cstride=2
        )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_zlim(-0.6, 0.6)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("Pressure")
        ax.set_title(f"Wave propagation — frame {i}")

    ani = animation.FuncAnimation(
        fig, animate, frames=len(frames)
    )

    ani.save(file_path, writer="pillow", fps=10)
    plt.close(fig)
