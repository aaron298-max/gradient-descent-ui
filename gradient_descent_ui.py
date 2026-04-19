import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import streamlit as st


def predict(X, w, b):
    return w * X + b


def mse_loss(y_pred, y):
    return np.mean((y_pred - y) ** 2) / 2


def gradient(X, y, w, b):
    y_pred = predict(X, w, b)
    error = y_pred - y
    grad_w = np.mean(error * X)
    grad_b = np.mean(error)
    return grad_w, grad_b


def gradient_descent(X, y, lr=0.1, epochs=100):
    w, b = 0.0, 0.0
    history = {"loss": [], "w": [], "b": []}
    for _ in range(epochs):
        gw, gb = gradient(X, y, w, b)
        w -= lr * gw
        b -= lr * gb
        loss = mse_loss(predict(X, w, b), y)
        history["loss"].append(loss)
        history["w"].append(w)
        history["b"].append(b)
    return w, b, history


def build_dataset(seed, n, area_min, area_max, true_w, true_b, noise_std):
    np.random.seed(seed)
    area = np.random.uniform(area_min, area_max, n)
    noise = np.random.normal(0, noise_std, n)
    price = true_w * area + true_b + noise
    X = (area - area.mean()) / area.std()
    return X, price


def run_experiments(X, y, lrs, epochs):
    results = {}
    for lr in lrs:
        w, b, hist = gradient_descent(X, y, lr=lr, epochs=epochs)
        results[lr] = {"w": w, "b": b, "history": hist}
    return results


def calculate_metrics(X, y, w, b):
    y_pred = predict(X, w, b)
    mse_final = mse_loss(y_pred, y) * 2
    rmse = np.sqrt(mse_final)
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot
    return mse_final, rmse, r2


def build_figure(X, y, results, lrs, best_lr):
    best_w = results[best_lr]["w"]
    best_b = results[best_lr]["b"]

    w_range = np.linspace(-5, 5, 60)
    b_range = np.linspace(-5, 5, 60)
    W, B = np.meshgrid(w_range, b_range)
    L = np.array([[mse_loss(predict(X, wi, bi), y) for wi in w_range] for bi in b_range])

    step = 5
    dL_dw = np.gradient(L, axis=1)[::step, ::step]
    dL_db = np.gradient(L, axis=0)[::step, ::step]

    fig = plt.figure(figsize=(18, 14))
    fig.patch.set_facecolor("#0d1117")
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

    ACCENT = "#00d4ff"
    GOLD = "#ffd700"
    GREEN = "#39ff14"
    RED = "#ff4c4c"
    PANEL = "#161b22"
    TEXT = "#e6edf3"

    def style_ax(ax, title):
        ax.set_facecolor(PANEL)
        ax.tick_params(colors=TEXT, labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#30363d")
        ax.xaxis.label.set_color(TEXT)
        ax.yaxis.label.set_color(TEXT)
        ax.set_title(title, color=ACCENT, fontsize=10, fontweight="bold", pad=8)

    ax1 = fig.add_subplot(gs[0, :2])
    style_ax(ax1, "Loss vs Iterations - Different Learning Rates")
    colors = [RED, GOLD, GREEN, ACCENT]
    for lr, col in zip(lrs, colors):
        ax1.plot(results[lr]["history"]["loss"], color=col, lw=2, label=f"alpha = {lr}")
    ax1.set_xlabel("Iteration", color=TEXT)
    ax1.set_ylabel("MSE Loss", color=TEXT)
    ax1.legend(facecolor=PANEL, edgecolor="#30363d", labelcolor=TEXT, fontsize=9)
    ax1.grid(alpha=0.15, color="#30363d")

    ax2 = fig.add_subplot(gs[0, 2])
    style_ax(ax2, "House Price Prediction")
    ax2.scatter(X, y, color=ACCENT, alpha=0.6, s=25, zorder=3)
    x_line = np.linspace(X.min(), X.max(), 200)
    ax2.plot(x_line, best_w * x_line + best_b, color=GREEN, lw=2.5, label="Fitted Line")
    ax2.set_xlabel("Normalized Area", color=TEXT)
    ax2.set_ylabel("Price (thousands)", color=TEXT)
    ax2.legend(facecolor=PANEL, edgecolor="#30363d", labelcolor=TEXT, fontsize=9)
    ax2.grid(alpha=0.15, color="#30363d")

    ax3 = fig.add_subplot(gs[1, :2], projection="3d")
    ax3.set_facecolor(PANEL)
    surf = ax3.plot_surface(W, B, L, cmap="plasma", alpha=0.85, linewidth=0)
    fig.colorbar(surf, ax=ax3, shrink=0.5, pad=0.08, label="Loss")
    wh = results[best_lr]["history"]["w"]
    bh = results[best_lr]["history"]["b"]
    lh = results[best_lr]["history"]["loss"]
    ax3.plot(wh, bh, lh, color=GREEN, lw=2, zorder=10, label=f"GD Path (alpha={best_lr})")
    ax3.set_xlabel("w", color=TEXT, fontsize=8)
    ax3.set_ylabel("b", color=TEXT, fontsize=8)
    ax3.set_zlabel("Loss", color=TEXT, fontsize=8)
    ax3.set_title("3D Loss Surface + Gradient Descent Path", color=ACCENT, fontsize=10, fontweight="bold")
    ax3.tick_params(colors=TEXT, labelsize=7)
    ax3.xaxis.pane.fill = False
    ax3.yaxis.pane.fill = False
    ax3.zaxis.pane.fill = False

    ax4 = fig.add_subplot(gs[1, 2])
    style_ax(ax4, "Gradient Vector Field")
    cf = ax4.contourf(W, B, L, levels=20, cmap="plasma", alpha=0.7)
    fig.colorbar(cf, ax=ax4, label="Loss")
    ax4.quiver(
        W[::step, ::step],
        B[::step, ::step],
        -dL_dw,
        -dL_db,
        color="white",
        alpha=0.6,
        scale=40,
        width=0.004,
    )
    ax4.plot(wh, bh, color=GREEN, lw=2, label="GD Path")
    ax4.scatter([wh[-1]], [bh[-1]], color=GREEN, s=60, zorder=5)
    ax4.set_xlabel("w", color=TEXT)
    ax4.set_ylabel("b", color=TEXT)
    ax4.legend(facecolor=PANEL, edgecolor="#30363d", labelcolor=TEXT, fontsize=9)

    ax5 = fig.add_subplot(gs[2, 0])
    style_ax(ax5, "Weight (w) Convergence")
    ax5.plot(wh, color=GOLD, lw=2)
    ax5.axhline(y=best_w, color=GREEN, lw=1.2, ls="--", label=f"Final w={best_w:.3f}")
    ax5.set_xlabel("Iteration", color=TEXT)
    ax5.set_ylabel("w value", color=TEXT)
    ax5.legend(facecolor=PANEL, edgecolor="#30363d", labelcolor=TEXT, fontsize=9)
    ax5.grid(alpha=0.15, color="#30363d")

    ax6 = fig.add_subplot(gs[2, 1])
    style_ax(ax6, "Bias (b) Convergence")
    ax6.plot(bh, color=RED, lw=2)
    ax6.axhline(y=best_b, color=GREEN, lw=1.2, ls="--", label=f"Final b={best_b:.3f}")
    ax6.set_xlabel("Iteration", color=TEXT)
    ax6.set_ylabel("b value", color=TEXT)
    ax6.legend(facecolor=PANEL, edgecolor="#30363d", labelcolor=TEXT, fontsize=9)
    ax6.grid(alpha=0.15, color="#30363d")

    ax7 = fig.add_subplot(gs[2, 2])
    style_ax(ax7, "Residuals")
    y_pred_final = predict(X, best_w, best_b)
    residuals = y - y_pred_final
    ax7.scatter(y_pred_final, residuals, color=ACCENT, alpha=0.6, s=25)
    ax7.axhline(0, color=GREEN, lw=1.5, ls="--")
    ax7.set_xlabel("Predicted Price", color=TEXT)
    ax7.set_ylabel("Residual", color=TEXT)
    ax7.grid(alpha=0.15, color="#30363d")

    fig.suptitle(
        "Gradient Descent for Minimum Error - Interactive UI",
        color=TEXT,
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    return fig


st.set_page_config(page_title="Gradient Descent UI", layout="wide")
st.title("Gradient Descent Visualizer")
st.caption("Interactive UI for your Vector Calculus project")

with st.sidebar:
    st.header("Controls")
    seed = st.number_input("Random seed", min_value=0, max_value=9999, value=42, step=1)
    n = st.slider("Samples", min_value=20, max_value=300, value=50, step=5)
    area_min = st.slider("Area min", min_value=100, max_value=2000, value=500, step=100)
    area_max = st.slider("Area max", min_value=2000, max_value=6000, value=3000, step=100)
    true_w = st.slider("True weight", min_value=0.01, max_value=1.0, value=0.15, step=0.01)
    true_b = st.slider("True bias", min_value=0.0, max_value=500.0, value=50.0, step=5.0)
    noise_std = st.slider("Noise std dev", min_value=0.0, max_value=100.0, value=20.0, step=1.0)
    epochs = st.slider("Epochs", min_value=20, max_value=400, value=150, step=10)
    best_lr = st.selectbox("Highlight learning rate", [0.01, 0.05, 0.1, 0.3], index=2)

if area_min >= area_max:
    st.error("Area min must be smaller than Area max.")
    st.stop()

X, y = build_dataset(seed, n, area_min, area_max, true_w, true_b, noise_std)
lrs = [0.01, 0.05, 0.1, 0.3]
results = run_experiments(X, y, lrs, epochs)

best_w = results[best_lr]["w"]
best_b = results[best_lr]["b"]
mse, rmse, r2 = calculate_metrics(X, y, best_w, best_b)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Final w", f"{best_w:.4f}")
col2.metric("Final b", f"{best_b:.4f}")
col3.metric("MSE", f"{mse:.4f}")
col4.metric("R²", f"{r2:.4f}")
st.caption(f"RMSE: {rmse:.4f}")

fig = build_figure(X, y, results, lrs, best_lr)
st.pyplot(fig, clear_figure=True)
