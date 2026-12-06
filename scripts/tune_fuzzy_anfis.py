# -*- coding: utf-8 -*-
"""
scripts/tune_fuzzy_anfis.py
1. Entraîne le système ANFIS Hybride (LSE + Rétropropagation) sur des données agronomiques.
2. Exécute le banc d'ablation réel sur le connectome de 1,934 neurones (esp32/fly_brain_esp32.npz).
3. Exporte les paramètres optimisés (esp32/fuzzy_tuned_params.json).
4. Génère les figures haute résolution (PNG + PDF) dans reports/figures/ pour projet_flylab_drone.tex.
"""

from __future__ import annotations

import json
import os
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NPZ_PATH = os.path.join(ROOT, "esp32", "fly_brain_esp32.npz")
FIG_DIR = os.path.join(ROOT, "reports", "figures")
JSON_OUT = os.path.join(ROOT, "esp32", "fuzzy_tuned_params.json")
CSV_FLIGHT = os.path.join(ROOT, "data", "flight_telemetry.csv")

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 300,
})


# ==============================================================================
#  1. JEU DE DONNÉES AGRONOMIQUE (STRESS VIRAL PRÉ-SYMPTOMATIQUE)
# ==============================================================================

def generate_agro_dataset(n_samples: int = 800, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Génère des mesures physiologiques réalistes basées sur la pathologie végétale :
      - Classe 0 (Saine) : Faibles COV, transpiration active (ΔT <= 0°C), feuille verte.
      - Classe 1 (Stress Pré-Symptomatique) : Pic de COV + fermeture stomatique (ΔT +2.2°C),
                 alors que la feuille paraît encore verte à la caméra !
      - Classe 2 (Maladie Confirmée) : COV élevés + ΔT +3.2°C + jaunissement/symptômes visuels.
      - Classe 3 (Faux positif thermique) : Soleil sans COV -> anomalie modérée seulement.
    """
    rng = np.random.default_rng(seed)
    n_per = n_samples // 4

    # Classe 0 : Plante saine
    x0 = np.column_stack([
        np.clip(rng.normal(0.14, 0.07, n_per), 0.0, 1.0),
        np.clip(rng.normal(-0.25, 0.35, n_per), -1.0, 4.0),
        np.clip(rng.normal(0.10, 0.06, n_per), 0.0, 1.0),
    ])
    y0 = np.clip(rng.normal(7.0, 3.0, n_per), 0.0, 100.0)

    # Classe 1 : Stress viral pré-symptomatique (Signature clé du projet !)
    x1 = np.column_stack([
        np.clip(rng.normal(0.68, 0.12, n_per), 0.0, 1.0),
        np.clip(rng.normal(2.35, 0.45, n_per), -1.0, 4.0),
        np.clip(rng.normal(0.22, 0.09, n_per), 0.0, 1.0),
    ])
    y1 = np.clip(62.0 + 18.0 * x1[:, 0] + 6.0 * (x1[:, 1] - 2.0) + rng.normal(0, 2.5, n_per), 45.0, 88.0)

    # Classe 2 : Maladie virale confirmée
    x2 = np.column_stack([
        np.clip(rng.normal(0.86, 0.09, n_per), 0.0, 1.0),
        np.clip(rng.normal(3.25, 0.38, n_per), -1.0, 4.0),
        np.clip(rng.normal(0.82, 0.10, n_per), 0.0, 1.0),
    ])
    y2 = np.clip(88.0 + 8.0 * x2[:, 2] + rng.normal(0, 2.0, n_per), 80.0, 100.0)

    # Classe 3 : Réchauffement ambiant seul (sans COV ni taches)
    x3 = np.column_stack([
        np.clip(rng.normal(0.15, 0.07, n_per), 0.0, 1.0),
        np.clip(rng.normal(2.10, 0.45, n_per), -1.0, 4.0),
        np.clip(rng.normal(0.12, 0.07, n_per), 0.0, 1.0),
    ])
    y3 = np.clip(22.0 + 6.0 * (x3[:, 1] - 1.5) + rng.normal(0, 3.0, n_per), 10.0, 42.0)

    X = np.vstack([x0, x1, x2, x3])
    y = np.concatenate([y0, y1, y2, y3])
    labels = np.concatenate([
        np.zeros(n_per), np.ones(n_per), np.full(n_per, 2), np.full(n_per, 3)
    ])

    perm = rng.permutation(X.shape[0])
    return X[perm], y[perm], labels[perm]


# ==============================================================================
#  2. MODÈLE ANFIS HYBRIDE (3 ENTRÉES x 3 FONCTIONS GAUSSIENNES -> 27 RÈGLES)
# ==============================================================================

class AgroANFIS:
    def __init__(self) -> None:
        # Paramètres initiaux (avant entraînement - expertise manuelle)
        self.centers = np.array([
            [0.18, 0.50, 0.82],   # VOC [0..1]
            [0.00, 1.80, 3.30],   # Delta-T [-1..4 °C]
            [0.18, 0.50, 0.82],   # Vision [0..1]
        ], dtype=np.float64)

        self.sigmas = np.array([
            [0.18, 0.18, 0.18],
            [0.75, 0.70, 0.75],
            [0.18, 0.18, 0.18],
        ], dtype=np.float64)

        # Table initiale manuelle (avant optimisation LSE)
        self.consequents = np.array([
            5, 35, 85,   35, 45, 85,   40, 70, 95,
            35, 45, 85,  60, 75, 95,   70, 85, 98,
            45, 75, 95,  75, 90, 98,   85, 95, 100
        ], dtype=np.float64)

        self.init_centers = self.centers.copy()
        self.init_sigmas = self.sigmas.copy()
        self.init_consequents = self.consequents.copy()

    def _fuzzify(self, X: np.ndarray) -> np.ndarray:
        """Retourne mu de dimension (N, 3, 3)"""
        N = X.shape[0]
        mu = np.zeros((N, 3, 3), dtype=np.float64)
        for i in range(3):
            diff = X[:, i:i + 1] - self.centers[i:i + 1, :]
            mu[:, i, :] = np.exp(-0.5 * (diff / self.sigmas[i:i + 1, :]) ** 2)
        return mu

    def forward(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        mu = self._fuzzify(X)
        # Produit tensoriel sur les 3 entrées -> (N, 3, 3, 3) -> (N, 27)
        W_4d = np.einsum("ni,nj,nk->nijk", mu[:, 0, :], mu[:, 1, :], mu[:, 2, :])
        W = W_4d.reshape(X.shape[0], 27)
        W_sum = np.sum(W, axis=1) + 1e-8
        W_bar = W / W_sum[:, None]
        y_hat = W_bar @ self.consequents
        return y_hat, W_bar, W_sum, mu

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, epochs: int = 80, lr: float = 0.04) -> dict:
        history = {"train_rmse": [], "val_rmse": []}

        # Mesure initiale AVANT entraînement
        y_init_tr, *_ = self.forward(X_train)
        y_init_va, *_ = self.forward(X_val)
        history["init_train_rmse"] = float(np.sqrt(np.mean((y_init_tr - y_train) ** 2)))
        history["init_val_rmse"] = float(np.sqrt(np.mean((y_init_va - y_val) ** 2)))

        # Variables Adam pour les antécédents
        m_c = np.zeros_like(self.centers)
        v_c = np.zeros_like(self.centers)
        m_s = np.zeros_like(self.sigmas)
        v_s = np.zeros_like(self.sigmas)
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        N = X_train.shape[0]

        for ep in range(1, epochs + 1):
            # --- PASSE AVANT : Estimation par Moindres Carrés (LSE Ridge) ---
            _, W_bar, _, _ = self.forward(X_train)
            A = W_bar.T @ W_bar + 1e-2 * np.eye(27)
            b = W_bar.T @ y_train
            self.consequents = np.clip(np.linalg.solve(A, b), 0.0, 100.0)

            # --- PASSE ARRIÈRE : Rétropropagation sur les antécédents ---
            y_hat, _, W_sum, mu = self.forward(X_train)
            err = (y_hat - y_train) / N

            dL_dW = err[:, None] * (self.consequents[None, :] - y_hat[:, None]) / W_sum[:, None]
            dL_dW_4d = dL_dW.reshape(N, 3, 3, 3)

            dL_dmu0 = np.einsum("nijk,nj,nk->ni", dL_dW_4d, mu[:, 1, :], mu[:, 2, :])
            dL_dmu1 = np.einsum("nijk,ni,nk->nj", dL_dW_4d, mu[:, 0, :], mu[:, 2, :])
            dL_dmu2 = np.einsum("nijk,ni,nj->nk", dL_dW_4d, mu[:, 0, :], mu[:, 1, :])
            dL_dmu = [dL_dmu0, dL_dmu1, dL_dmu2]

            grad_c = np.zeros_like(self.centers)
            grad_s = np.zeros_like(self.sigmas)

            for i in range(3):
                for j in range(3):
                    diff = X_train[:, i] - self.centers[i, j]
                    s = self.sigmas[i, j]
                    mu_ij = mu[:, i, j]
                    dmu_dc = mu_ij * (diff / (s ** 2))
                    dmu_ds = mu_ij * ((diff ** 2) / (s ** 3))
                    grad_c[i, j] = np.sum(dL_dmu[i][:, j] * dmu_dc)
                    grad_s[i, j] = np.sum(dL_dmu[i][:, j] * dmu_ds)

            # Mise à jour Adam
            m_c = beta1 * m_c + (1 - beta1) * grad_c
            v_c = beta2 * v_c + (1 - beta2) * (grad_c ** 2)
            m_s = beta1 * m_s + (1 - beta1) * grad_s
            v_s = beta2 * v_s + (1 - beta2) * (grad_s ** 2)

            m_c_hat = m_c / (1 - beta1 ** ep)
            v_c_hat = v_c / (1 - beta2 ** ep)
            m_s_hat = m_s / (1 - beta1 ** ep)
            v_s_hat = v_s / (1 - beta2 ** ep)

            self.centers -= lr * m_c_hat / (np.sqrt(v_c_hat) + eps)
            self.sigmas  -= lr * m_s_hat / (np.sqrt(v_s_hat) + eps)

            # Contraintes de bornes physiques
            self.centers[0] = np.clip(self.centers[0], 0.0, 1.0)
            self.centers[1] = np.clip(self.centers[1], -1.0, 4.0)
            self.centers[2] = np.clip(self.centers[2], 0.0, 1.0)
            self.sigmas[0]  = np.clip(self.sigmas[0], 0.08, 0.50)
            self.sigmas[1]  = np.clip(self.sigmas[1], 0.25, 1.50)
            self.sigmas[2]  = np.clip(self.sigmas[2], 0.08, 0.50)

            # Évaluation
            tr_pred, *_ = self.forward(X_train)
            va_pred, *_ = self.forward(X_val)
            history["train_rmse"].append(float(np.sqrt(np.mean((tr_pred - y_train) ** 2))))
            history["val_rmse"].append(float(np.sqrt(np.mean((va_pred - y_val) ** 2))))

        return history


# ==============================================================================
#  3. BENCHMARK RÉEL D'ABLATION DU CONNECTOME (1,934 NEURONES)
# ==============================================================================

def run_snn_ablation_benchmark(npz_path: str) -> dict:
    """Teste le vrai cerveau compressé dans 5 conditions de lésion."""
    d = np.load(npz_path, allow_pickle=False)
    indptr = d["indptr"].astype(np.int64)
    indices = d["indices"].astype(np.int32)
    w_q = d["weight_i8"].astype(np.float32) * float(d["w_scale"][0]) * 0.275
    n = int(indptr.shape[0] - 1)

    vis_l = d["vis_left"].astype(np.int32)
    vis_r = d["vis_right"].astype(np.int32)
    dn_l = d["dn_left"].astype(np.int32)
    dn_r = d["dn_right"].astype(np.int32)
    da_idx = d["dopamine"].astype(np.int32)

    assigned = np.zeros(n, dtype=bool)
    assigned[np.concatenate([vis_l, vis_r, dn_l, dn_r, da_idx])] = True
    central_idx = np.where(~assigned)[0].astype(np.int32)

    conditions = [
        ("Intact\n(Full Brain)", []),
        ("Vision\nOFF", [vis_l, vis_r]),
        ("Central\nOFF", [central_idx]),
        ("Dopamine\nOFF", [da_idx]),
        ("Command (DN)\nOFF", [dn_l, dn_r]),
    ]

    dt = 0.2
    decay_g = np.exp(-dt / 5.0)
    decay_v = np.exp(-dt / 20.0)
    decay_r = np.exp(-dt / 60.0)
    steps = 1000  # 200 ms de dynamique réelle

    results = {"names": [], "dn_total_hz": [], "dn_diff_hz": [], "total_spikes": []}

    for name, silenced_groups in conditions:
        silenced = np.zeros(n, dtype=bool)
        for grp in silenced_groups:
            silenced[grp] = True

        v = np.full(n, -52.0, dtype=np.float32)
        g = np.zeros(n, dtype=np.float32)
        refrac = np.full(n, -100.0, dtype=np.float32)
        rate = np.zeros(n, dtype=np.float32)
        ring = np.zeros((10, n), dtype=np.float32)
        pos, t = 0, 0.0
        rng = np.random.default_rng(123)
        spike_count = 0

        for _ in range(steps):
            g += ring[pos]
            ring[pos] = 0.0

            # Stimulus asymétrique d'attaque (anomalie à gauche : vis_l=160 Hz, vis_r=40 Hz, DA=120 Hz)
            for idx, r_hz in ((vis_l, 160.0), (vis_r, 40.0), (da_idx, 120.0)):
                hits = (rng.random(idx.size) < (r_hz * dt * 0.001)) & (~silenced[idx])
                v[idx[hits]] += 68.75

            rate *= decay_r
            g *= decay_g
            act = (t >= refrac) & (~silenced)
            v[act] = -52.0 + (v[act] + 52.0) * decay_v + g[act] * (1.0 - decay_v)
            v[silenced] = -52.0
            g[silenced] = 0.0
            rate[silenced] = 0.0

            spiked = np.where((v >= -45.0) & (~silenced))[0]
            if spiked.size > 0:
                spike_count += int(spiked.size)
                v[spiked] = -52.0
                g[spiked] = 0.0
                refrac[spiked] = t + 2.2
                rate[spiked] += (1.0 - decay_r)
                nxt = (pos + 9) % 10
                for i in spiked:
                    s, e = indptr[i], indptr[i + 1]
                    if e > s:
                        np.add.at(ring[nxt], indices[s:e], w_q[s:e])
            pos = (pos + 1) % 10
            t += dt

        to_hz = 1000.0 / dt
        mean_l = float(np.sort(rate[dn_l])[-40:].mean() * to_hz)
        mean_r = float(np.sort(rate[dn_r])[-40:].mean() * to_hz)
        results["names"].append(name)
        results["dn_total_hz"].append(mean_l + mean_r)
        results["dn_diff_hz"].append(abs(mean_l - mean_r))
        results["total_spikes"].append(spike_count)

    return results


# ==============================================================================
#  4. GÉNÉRATION DES FIGURES POUR LE RAPPORT LATEX
# ==============================================================================

def save_fig(fig: plt.Figure, basename: str) -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, f"{basename}.png"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, f"{basename}.pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_all_figures(anfis: AgroANFIS, history: dict, X_val: np.ndarray, y_val: np.ndarray, labels_val: np.ndarray, ablation: dict) -> None:
    # --- FIGURE 1 : Convergence RMSE & Régression ANFIS ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
    epochs = np.arange(1, len(history["train_rmse"]) + 1)
    ax1.axhline(history["init_val_rmse"], color="#d62728", linestyle="--", label=f"FIS Manuel Initial ({history['init_val_rmse']:.1f}%)")
    ax1.plot(epochs, history["train_rmse"], color="#1f77b4", lw=2, label="ANFIS Entraînement")
    ax1.plot(epochs, history["val_rmse"], color="#2ca02c", lw=2, linestyle="-.", label="ANFIS Validation")
    ax1.set_title("Convergence Hybride ANFIS (LSE + Gradient)")
    ax1.set_xlabel("Époques")
    ax1.set_ylabel("Erreur RMSE (% Anomalie)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    y_pred, *_ = anfis.forward(X_val)
    r2 = 1.0 - np.sum((y_val - y_pred) ** 2) / np.sum((y_val - np.mean(y_val)) ** 2)
    class_info = [
        (0, "Plante Saine", "#2ca02c"),
        (1, "Stress Viral Pré-Symptomatique", "#ff7f0e"),
        (2, "Maladie Confirmée", "#d62728"),
        (3, "Faux Positif Thermique", "#1f77b4"),
    ]
    for cid, cname, ccol in class_info:
        m = labels_val == cid
        ax2.scatter(y_val[m], y_pred[m], c=ccol, label=cname, alpha=0.75, s=22, edgecolors="none")
    ax2.plot([0, 100], [0, 100], "k--", lw=1.2)
    ax2.set_title(f"Prédiction ANFIS vs Vérité Terrain ($R^2 = {r2:.4f}$)")
    ax2.set_xlabel("Anomalie Cible (%)")
    ax2.set_ylabel("Anomalie Prédite ANFIS (%)")
    ax2.set_xlim(0, 102)
    ax2.set_ylim(0, 102)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    save_fig(fig, "fig1_anfis_convergence")

    # --- FIGURE 2 : Fonctions d'Appartenance (Avant vs Après ANFIS) ---
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
    specs = [
        (0, "COV Normalisé [0..1]", np.linspace(0, 1, 200)),
        (1, "Gradient Thermique ΔT (°C)", np.linspace(-1, 4, 200)),
        (2, "Score Caméra Vision [0..1]", np.linspace(0, 1, 200)),
    ]
    term_names = ["Faible", "Moyen", "Élevé"]
    term_cols = ["#2ca02c", "#ff7f0e", "#d62728"]

    for idx, xlabel, xs in specs:
        ax = axes[idx]
        for j in range(3):
            mu_init = np.exp(-0.5 * ((xs - anfis.init_centers[idx, j]) / anfis.init_sigmas[idx, j]) ** 2)
            mu_opt = np.exp(-0.5 * ((xs - anfis.centers[idx, j]) / anfis.sigmas[idx, j]) ** 2)
            ax.plot(xs, mu_init, color=term_cols[j], linestyle=":", lw=1.4, alpha=0.6)
            ax.plot(xs, mu_opt, color=term_cols[j], lw=2.2, label=f"{term_names[j]} (Opt.)")
            ax.fill_between(xs, 0, mu_opt, color=term_cols[j], alpha=0.08)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Degré d'appartenance μ" if idx == 0 else "")
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=8, title="Pointillé = Initial")
    fig.suptitle("Calibration des Fonctions d'Appartenance par ANFIS", fontsize=12)
    fig.tight_layout()
    save_fig(fig, "fig2_membership_functions")

    # --- FIGURE 3 : Surfaces de Décision Floue 3D (Détection Pré-Symptomatique) ---
    fig = plt.figure(figsize=(11.5, 4.8))
    voc_g = np.linspace(0.0, 1.0, 40)
    dt_g = np.linspace(-1.0, 4.0, 40)
    VV, DD = np.meshgrid(voc_g, dt_g)

    for panel_idx, (vis_val, title_txt) in enumerate([(0.15, "Sans symptôme visuel (Vision = 0.15)\n[Détection Pré-Symptomatique]"), (0.85, "Avec jaunissement visible (Vision = 0.85)\n[Maladie Confirmée]")]):
        ax = fig.add_subplot(1, 2, panel_idx + 1, projection="3d")
        X_grid = np.column_stack([VV.ravel(), DD.ravel(), np.full(VV.size, vis_val)])
        Z_pred, *_ = anfis.forward(X_grid)
        ZZ = np.clip(Z_pred.reshape(VV.shape), 0, 100)
        surf = ax.plot_surface(VV, DD, ZZ, cmap="RdYlGn_r", edgecolor="none", alpha=0.92)
        ax.set_title(title_txt, fontsize=10)
        ax.set_xlabel("COV Norm.")
        ax.set_ylabel("ΔT (°C)")
        ax.set_zlabel("Anomalie (%)")
        ax.set_zlim(0, 100)
        ax.view_init(elev=28, azim=-130)
    fig.colorbar(surf, ax=fig.get_axes(), shrink=0.65, pad=0.08, label="Indice Anomalie (%)")
    save_fig(fig, "fig3_fuzzy_surface_3d")

    # --- FIGURE 4 : Étude d'Ablation Réelle du Connectome Drosophila ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    x_pos = np.arange(len(ablation["names"]))
    colors = ["#2ca02c", "#00bcd4", "#9c27b0", "#4caf50", "#ff5722"]

    bars1 = ax1.bar(x_pos, ablation["dn_total_hz"], color=colors, edgecolor="black", alpha=0.88)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(ablation["names"], fontsize=8.5)
    ax1.set_ylabel("Décharge Motrice DN_L + DN_R (Hz)")
    ax1.set_title("Impact des Lésions sur la Commande de Vol (DN)")
    ax1.grid(axis="y", alpha=0.3)
    for b in bars1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}", ha="center", fontsize=8.5)

    bars2 = ax2.bar(x_pos, ablation["total_spikes"], color=colors, edgecolor="black", alpha=0.88)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(ablation["names"], fontsize=8.5)
    ax2.set_ylabel("Total Spikes Réseau (sur 200 ms)")
    ax2.set_title("Activité Neuronale Globale selon les Lésions")
    ax2.grid(axis="y", alpha=0.3)
    for b in bars2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 120, f"{int(b.get_height()):,}", ha="center", fontsize=8.5)

    fig.tight_layout()
    save_fig(fig, "fig4_ablation_benchmark")

    # --- FIGURE 5 (Optionnelle si data/flight_telemetry.csv existe) ---
    if os.path.exists(CSV_FLIGHT):
        plot_flight_telemetry(CSV_FLIGHT)


def plot_flight_telemetry(csv_path: str) -> None:
    data = np.genfromtxt(csv_path, delimiter=",", names=True)
    if data.size < 10:
        return
    t = data["t_s"]
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)

    axes[0].plot(t, data["voc"], label="Panache COV [0..1]", color="#2ca02c", lw=1.6)
    ax0_r = axes[0].twinx()
    ax0_r.plot(t, data["delta_t"], label="ΔT Stomatique (°C)", color="#d62728", lw=1.6, linestyle="--")
    axes[0].set_ylabel("COV Norm.")
    ax0_r.set_ylabel("ΔT (°C)", color="#d62728")
    axes[0].set_title("Séquence Complète de Vol Autonome MuJoCo (Capteurs -> Flou -> Dopamine -> SNN)")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, data["fuzzy_anomaly"], label="Anomalie Floue (%)", color="#ff7f0e", lw=2.0)
    axes[1].plot(t, data["dopamine"], label="Dopamine (%)", color="#9c27b0", lw=2.0, linestyle="-.")
    axes[1].set_ylabel("Niveau (%)")
    axes[1].set_ylim(-5, 108)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper left")

    axes[2].plot(t, data["dn_l"], label="DN Gauche (Hz)", color="#1f77b4", lw=1.5)
    axes[2].plot(t, data["dn_r"], label="DN Droit (Hz)", color="#00bcd4", lw=1.5)
    axes[2].set_ylabel("Fréquence DN (Hz)")
    axes[2].set_xlabel("Temps de simulation MuJoCo (s)")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="upper left")

    fig.tight_layout()
    save_fig(fig, "fig5_mujoco_flight_telemetry")
    print(f"[OK] Courbe de vol MuJoCo exportée : reports/figures/fig5_mujoco_flight_telemetry.pdf")


# ==============================================================================
#  MAIN
# ==============================================================================

def main() -> None:
    print("=================================================================")
    print("  FLYLAB SOFT COMPUTING : OPTIMISATION ANFIS & BENCHMARK SNN")
    print("=================================================================")

    # 1. Dataset & Train/Val Split
    X, y, labels = generate_agro_dataset(n_samples=800, seed=42)
    split = int(0.75 * X.shape[0])
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va, l_va = X[split:], y[split:], labels[split:]

    # 2. Entraînement ANFIS Hybride
    anfis = AgroANFIS()
    print("[1/3] Entraînement ANFIS Hybride (LSE + Rétropropagation)...")
    hist = anfis.fit(X_tr, y_tr, X_va, y_va, epochs=80, lr=0.04)
    print(f"      RMSE Validation AVANT ANFIS : {hist['init_val_rmse']:.2f}%")
    print(f"      RMSE Validation APRÈS ANFIS : {hist['val_rmse'][-1]:.2f}%")

    # 3. Export JSON des paramètres optimisés
    os.makedirs(os.path.dirname(JSON_OUT), exist_ok=True)
    with open(JSON_OUT, "w", encoding="utf-8") as f:
        json.dump({
            "centers": anfis.centers.tolist(),
            "sigmas": anfis.sigmas.tolist(),
            "consequents": anfis.consequents.tolist(),
            "init_val_rmse": hist["init_val_rmse"],
            "final_val_rmse": hist["val_rmse"][-1],
        }, f, indent=2)
    print(f"[2/3] Paramètres exportés -> {JSON_OUT}")

    # 4. Benchmark réel d'ablation du connectome
    print("[3/3] Exécution de l'étude d'ablation sur le connectome 1,934 neurones...")
    ablation = run_snn_ablation_benchmark(NPZ_PATH)
    for n_str, dn_hz, spk in zip(ablation["names"], ablation["dn_total_hz"], ablation["total_spikes"]):
        clean_n = n_str.replace("\n", " ")
        print(f"      - {clean_n:<20} | DN Total: {dn_hz:5.1f} Hz | Spikes: {spk:,}")

    # 5. Génération des figures
    plot_all_figures(anfis, hist, X_va, y_va, l_va, ablation)
    print(f"\n[SUCCÈS] Toutes les figures (PNG + PDF) ont été générées dans :\n         {FIG_DIR}")


if __name__ == "__main__":
    main()