"""
============================================================
Семінарське заняття 1 — Імовірнісні методи класифікації
============================================================

ЗМІСТ
─────
Задача 1  : Класи з μ₁=(0,1), μ₂=(2,0), R₁=diag(1,2), R₂=diag(2,1)
  Пункт 1 : Візуалізація точок класів
  Пункт 2 : Дискримінантна функція (QDA) + класифікація нових точок
  Пункт 3 : Байєсівське вирішальне правило (ROC-крива, AUC)
Задача 4  : Класи з μ₁=(1,1), μ₂=(-1,-1), R₁=R₂=I (LDA)
Задача 5  : Тривимірний випадок μ₁=(0,0,0), μ₂=(1,1,1)
Задача 6  : Одиничні коваріаційні матриці
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
from scipy.stats import norm
from scipy import integrate

np.random.seed(42)

# ════════════════════════════════════════════════════════════
# УТИЛІТИ
# ════════════════════════════════════════════════════════════

def box_muller(n: int):
    """
    Генерація N(0,1) за методом Бокса-Мюллера
    """
    a1 = np.clip(np.random.uniform(0, 1, n), 1e-12, 1)
    a2 = np.random.uniform(0, 1, n)
    xi1 = np.sqrt(-2 * np.log(a1)) * np.cos(2 * np.pi * a2)
    xi2 = np.sqrt(-2 * np.log(a1)) * np.sin(2 * np.pi * a2)
    return xi1, xi2


def generate_2d(mu, sigma_diag, n=150):
    """Генерує n точок ~ N(μ, R) для діагональної R."""
    xi1, xi2 = box_muller(n)
    x1 = mu[0] + np.sqrt(sigma_diag[0]) * xi1
    x2 = mu[1] + np.sqrt(sigma_diag[1]) * xi2
    return np.column_stack([x1, x2])


def generate_3d(mu, sigma_diag, n=150):
    """Генерує n точок 3D ~ N(μ, R) для діагональної R."""
    xi1_a, xi2_a = box_muller(n)
    xi1_b, xi2_b = box_muller(n)
    x1 = mu[0] + np.sqrt(sigma_diag[0]) * xi1_a
    x2 = mu[1] + np.sqrt(sigma_diag[1]) * xi2_a
    x3 = mu[2] + np.sqrt(sigma_diag[2]) * xi1_b
    return np.column_stack([x1, x2, x3])


def log_posterior(X, mu, sigma_diag, p):
    """
    Логарифм апостеріорної густини (QDA, діагональна матриця):
        g(x) = ln(p) − ½·ln|R| − ½·(x−μ)ᵀR⁻¹(x−μ)
    """
    det_R = np.prod(sigma_diag)
    diff = X - np.array(mu)
    mahal = np.sum(diff**2 / np.array(sigma_diag), axis=1)
    return np.log(p) - 0.5 * np.log(det_R) - 0.5 * mahal


def classify_qda(X, mu1, s1, mu2, s2, p1):
    """Байєсівський QDA-класифікатор. Повертає 1 або 2."""
    g1 = log_posterior(X, mu1, s1, p1)
    g2 = log_posterior(X, mu2, s2, 1 - p1)
    return np.where(g1 >= g2, 1, 2)


def decision_grid(mu1, s1, mu2, s2, p1,
                  xlim=(-5, 8), ylim=(-6, 7), res=400):
    """Сітка для відображення областей рішення."""
    xx, yy = np.meshgrid(np.linspace(*xlim, res),
                         np.linspace(*ylim, res))
    grid = np.column_stack([xx.ravel(), yy.ravel()])
    zz = classify_qda(grid, mu1, s1, mu2, s2, p1).reshape(xx.shape)
    return xx, yy, zz


def plot_2d_classifier(X1, X2, mu1, s1, mu2, s2,
                       p1=0.5, title="QDA-класифікатор",
                       xlim=(-5, 8), ylim=(-6, 7)):
    """Загальна функція побудови 2D-класифікатора."""
    fig, ax = plt.subplots(figsize=(9, 7))
    cmap_bg = ListedColormap(["#d0e4f7", "#fddccc"])

    xx, yy, zz = decision_grid(mu1, s1, mu2, s2, p1, xlim, ylim)
    ax.contourf(xx, yy, zz, alpha=0.3, cmap=cmap_bg, levels=[.5, 1.5, 2.5])

    # межа рішення
    p2 = 1 - p1
    g1g = log_posterior(np.column_stack([xx.ravel(), yy.ravel()]),
                        mu1, s1, p1).reshape(xx.shape)
    g2g = log_posterior(np.column_stack([xx.ravel(), yy.ravel()]),
                        mu2, s2, p2).reshape(xx.shape)
    ax.contour(xx, yy, g1g - g2g, levels=[0],
               colors='#2C2C2A', linewidths=2, linestyles='--')

    ax.scatter(X1[:, 0], X1[:, 1], c='#185FA5', alpha=0.6,
               s=28, edgecolors='white', lw=0.4, label='Клас 1')
    ax.scatter(X2[:, 0], X2[:, 1], c='#D85A30', alpha=0.6,
               s=28, edgecolors='white', lw=0.4, label='Клас 2')
    ax.scatter(*mu1, c='#0C447C', s=160, marker='*', zorder=5,
               edgecolors='white', lw=0.8, label='μ₁')
    ax.scatter(*mu2, c='#993C1D', s=160, marker='*', zorder=5,
               edgecolors='white', lw=0.8, label='μ₂')

    ax.set_title(f"{title}   (p₁={p1:.2f}, p₂={1-p1:.2f})", fontsize=13)
    ax.set_xlabel('x₁', fontsize=12)
    ax.set_ylabel('x₂', fontsize=12)
    ax.legend(fontsize=10, loc='upper right')
    ax.grid(True, ls=':', lw=0.5, alpha=0.6)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    plt.tight_layout()
    plt.show()


def print_classify_table(points, mu1, s1, mu2, s2, p1=0.5, label=""):
    """Виводить таблицю класифікації нових точок."""
    X_new = np.array(points)
    labels = classify_qda(X_new, mu1, s1, mu2, s2, p1)
    p2 = 1 - p1
    print(f"\n{'='*70}")
    print(f" Класифікація нових точок {label}  (p₁={p1:.2f}, p₂={p2:.2f})")
    print(f"{'='*70}")
    print(f"{'Точка':>20}  {'Клас':>5}  {'g₁':>10}  {'g₂':>10}  {'g₁−g₂':>10}")
    print("-" * 70)
    for pt, lbl in zip(points, labels):
        x = np.array([pt])
        g1 = log_posterior(x, mu1, s1, p1)[0]
        g2 = log_posterior(x, mu2, s2, p2)[0]
        coords = ", ".join(f"{v:.2f}" for v in pt)
        print(f"({coords:>17})  {lbl:>5}  {g1:>10.4f}  {g2:>10.4f}  {g1-g2:>10.4f}")


def plot_roc(mu1, s1, mu2, s2, title="ROC-крива", n_pts=500):
    """
    ROC-крива для QDA-класифікатора.
    Варіюємо p1 від 0.01 до 0.99 → отримуємо різні пороги.
    TPR = частка правильно класифікованих точок Класу 1
    FPR = частка хибно класифікованих точок Класу 2 як Клас 1
    """
    # генеруємо великий тестовий набір
    X1_test = generate_2d(mu1, s1, n=2000)
    X2_test = generate_2d(mu2, s2, n=2000)

    tpr_list, fpr_list = [], []
    for p1 in np.linspace(0.01, 0.99, n_pts):
        pred1 = classify_qda(X1_test, mu1, s1, mu2, s2, p1)
        pred2 = classify_qda(X2_test, mu1, s1, mu2, s2, p1)
        tpr = np.mean(pred1 == 1)   # правильно → Клас 1
        fpr = np.mean(pred2 == 1)   # помилково → Клас 1
        tpr_list.append(tpr)
        fpr_list.append(fpr)

    fpr_arr = np.array(fpr_list)
    tpr_arr = np.array(tpr_list)
    idx = np.argsort(fpr_arr)
    fpr_s, tpr_s = fpr_arr[idx], tpr_arr[idx]
    auc = np.sum((tpr_s[1:] + tpr_s[:-1]) * (fpr_s[1:] - fpr_s[:-1]) / 2)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr_s, tpr_s, '#D85A30', lw=2, label=f'ROC (AUC={auc:.4f})')
    ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5, label='Випадковий класифікатор')
    ax.fill_between(fpr_s, tpr_s, alpha=0.12, color='#D85A30')
    ax.set_title(title, fontsize=13)
    ax.set_xlabel('FPR  (False Positive Rate = ε₂)', fontsize=12)
    ax.set_ylabel('TPR  (True Positive Rate = 1−ε₁)', fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(True, ls=':', lw=0.5, alpha=0.6)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.show()
    print(f"   AUC = {auc:.4f}")
    return auc


# ════════════════════════════════════════════════════════════
# ЗАДАЧА 1
# ════════════════════════════════════════════════════════════
print("\n" + "═"*70)
print(" ЗАДАЧА 1:  μ₁=(0,1)  μ₂=(2,0)  R₁=diag(1,2)  R₂=diag(2,1)")
print("═"*70)

MU1, S1 = [0, 1], [1, 2]
MU2, S2 = [2, 0], [2, 1]

X1 = generate_2d(MU1, S1, n=150)
X2 = generate_2d(MU2, S2, n=150)
print(f"Згенеровано: Клас 1 — {len(X1)} точок | Клас 2 — {len(X2)} точок")

# ── Пункт 1: Візуалізація ──────────────────────────────────
print("\n── Пункт 1: Візуалізація точок класів ──")
fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(X1[:, 0], X1[:, 1], c='#185FA5', alpha=0.65,
           s=30, edgecolors='white', lw=0.4, label='Клас 1  N(μ₁,R₁)')
ax.scatter(X2[:, 0], X2[:, 1], c='#D85A30', alpha=0.65,
           s=30, edgecolors='white', lw=0.4, label='Клас 2  N(μ₂,R₂)')
ax.scatter(*MU1, c='#0C447C', s=180, marker='*', zorder=5,
           edgecolors='white', lw=0.8, label='μ₁=(0,1)')
ax.scatter(*MU2, c='#993C1D', s=180, marker='*', zorder=5,
           edgecolors='white', lw=0.8, label='μ₂=(2,0)')
ax.set_title("Задача 1 — Візуалізація двох гауссівських класів", fontsize=13)
ax.set_xlabel('x₁'); ax.set_ylabel('x₂')
ax.legend(fontsize=10); ax.grid(True, ls=':', lw=0.5, alpha=0.6)
plt.tight_layout(); plt.show()

# ── Пункт 2: Дискримінантна функція + нові точки ──────────
print("\n── Пункт 2: Дискримінантна функція (QDA) + класифікація нових точок ──")
print("""
Дискримінантна функція (QDA):
    gₖ(x) = ln(pₖ) − ½·ln|Rₖ| − ½·(x−μₖ)ᵀ Rₖ⁻¹(x−μₖ)
Класифікуємо: якщо g₁(x) > g₂(x) → Клас 1, інакше → Клас 2
""")

for p1_val in [0.5, 0.3, 0.7]:
    plot_2d_classifier(X1, X2, MU1, S1, MU2, S2,
                       p1=p1_val,
                       title="Задача 1 — QDA-межа рішення")

new_pts = [(1, 0.5), (-1, 2), (3, -1), (0, 0), (4, 2), (-2, -2), (1, 1)]
print_classify_table(new_pts, MU1, S1, MU2, S2, p1=0.5, label="(Задача 1)")
print_classify_table(new_pts, MU1, S1, MU2, S2, p1=0.3, label="(Задача 1, p₁=0.3)")
print_classify_table(new_pts, MU1, S1, MU2, S2, p1=0.7, label="(Задача 1, p₁=0.7)")

# ── Пункт 3: Байєсівське правило + ROC ────────────────────
print("\n── Пункт 3: Байєсівське вирішальне правило + ROC-крива ──")
print("""
Байєсівський критерій (мінімізація помилки):
    l(x) = f(x|ω₁)/f(x|ω₂) > p₂/p₁  → x ∈ ω₁
    Еквівалентно: g₁(x) > g₂(x)      → x ∈ ω₁
""")
plot_roc(MU1, S1, MU2, S2, title="Задача 1 — ROC-крива QDA")


# ════════════════════════════════════════════════════════════
# ЗАДАЧА 4
# ════════════════════════════════════════════════════════════
print("\n" + "═"*70)
print(" ЗАДАЧА 4:  μ₁=(1,1)  μ₂=(-1,-1)  R₁=R₂=I  (LDA)")
print("═"*70)
print("""
Оскільки R₁=R₂=I (рівні ізотропні матриці), це — лінійний дискримінант (LDA).
Межа рішення — пряма лінія (гіперплощина), перпендикулярна до μ₁−μ₂.
""")

MU1_4, S1_4 = [1, 1],   [1, 1]
MU2_4, S2_4 = [-1, -1], [1, 1]

X1_4 = generate_2d(MU1_4, S1_4, n=150)
X2_4 = generate_2d(MU2_4, S2_4, n=150)

for p1_val in [0.5, 0.3, 0.7]:
    plot_2d_classifier(X1_4, X2_4, MU1_4, S1_4, MU2_4, S2_4,
                       p1=p1_val,
                       title="Задача 4 — LDA (R₁=R₂=I)",
                       xlim=(-5, 5), ylim=(-5, 5))

new_pts_4 = [(0, 0), (1, 0), (-1, 1), (2, 2), (-2, -2), (0.5, -0.5)]
print_classify_table(new_pts_4, MU1_4, S1_4, MU2_4, S2_4, p1=0.5, label="(Задача 4)")
plot_roc(MU1_4, S1_4, MU2_4, S2_4, title="Задача 4 — ROC-крива LDA")


# ════════════════════════════════════════════════════════════
# ЗАДАЧА 5
# ════════════════════════════════════════════════════════════
print("\n" + "═"*70)
print(" ЗАДАЧА 5:  μ₁=(0,0,0)  μ₂=(1,1,1)  R₁=diag(1,2,1) R₂=diag(2,1,2)")
print("═"*70)

MU1_5, S1_5 = [0, 0, 0], [1, 2, 1]
MU2_5, S2_5 = [1, 1, 1], [2, 1, 2]

X1_5 = generate_3d(MU1_5, S1_5, n=150)
X2_5 = generate_3d(MU2_5, S2_5, n=150)
print(f"Згенеровано: Клас 1 — {len(X1_5)} 3D-точок | Клас 2 — {len(X2_5)} 3D-точок")

# ── Візуалізація 3D ────────────────────────────────────────
fig = plt.figure(figsize=(10, 7))
ax3 = fig.add_subplot(111, projection='3d')
ax3.scatter(X1_5[:, 0], X1_5[:, 1], X1_5[:, 2],
            c='#185FA5', alpha=0.55, s=20, label='Клас 1')
ax3.scatter(X2_5[:, 0], X2_5[:, 1], X2_5[:, 2],
            c='#D85A30', alpha=0.55, s=20, label='Клас 2')
ax3.scatter(*MU1_5, c='#0C447C', s=200, marker='*', zorder=5, label='μ₁')
ax3.scatter(*MU2_5, c='#993C1D', s=200, marker='*', zorder=5, label='μ₂')
ax3.set_title("Задача 5 — Тривимірні гауссівські класи", fontsize=13)
ax3.set_xlabel('x₁'); ax3.set_ylabel('x₂'); ax3.set_zlabel('x₃')
ax3.legend(fontsize=10)
plt.tight_layout(); plt.show()

# ── QDA для 3D ────────────────────────────────────────────
def log_posterior_nd(X, mu, sigma_diag, p):
    """QDA для довільної розмірності (діагональна матриця)."""
    det_R = np.prod(sigma_diag)
    diff = X - np.array(mu)
    mahal = np.sum(diff**2 / np.array(sigma_diag), axis=1)
    return np.log(p) - 0.5 * np.log(det_R) - 0.5 * mahal

def classify_nd(X, mu1, s1, mu2, s2, p1):
    g1 = log_posterior_nd(X, mu1, s1, p1)
    g2 = log_posterior_nd(X, mu2, s2, 1 - p1)
    return np.where(g1 >= g2, 1, 2)

# Тест на нових точках
new_pts_5 = [(0.5, 0.5, 0.5), (-1, 0, 1), (2, 2, 2), (0, 0, 0), (1, 0, 1)]
X_new5 = np.array(new_pts_5)
labels5 = classify_nd(X_new5, MU1_5, S1_5, MU2_5, S2_5, p1=0.5)

print(f"\n{'='*60}")
print(" Класифікація нових 3D-точок (p₁=0.5)")
print(f"{'='*60}")
print(f"{'Точка':>22}  {'Клас':>5}  {'g₁−g₂':>10}")
print("-" * 60)
for pt, lbl in zip(new_pts_5, labels5):
    x = np.array([pt])
    g1 = log_posterior_nd(x, MU1_5, S1_5, 0.5)[0]
    g2 = log_posterior_nd(x, MU2_5, S2_5, 0.5)[0]
    coords = ", ".join(f"{v:.1f}" for v in pt)
    print(f"({coords:>19})  {lbl:>5}  {g1-g2:>10.4f}")

# ── ROC для 3D (проекція на статистику g₁−g₂) ────────────
X1_t5 = generate_3d(MU1_5, S1_5, n=2000)
X2_t5 = generate_3d(MU2_5, S2_5, n=2000)
tpr5, fpr5 = [], []
for p1 in np.linspace(0.01, 0.99, 500):
    tpr5.append(np.mean(classify_nd(X1_t5, MU1_5, S1_5, MU2_5, S2_5, p1) == 1))
    fpr5.append(np.mean(classify_nd(X2_t5, MU1_5, S1_5, MU2_5, S2_5, p1) == 1))

fpr5 = np.array(fpr5); tpr5 = np.array(tpr5)
idx5 = np.argsort(fpr5)
fpr5 = fpr5[idx5]
tpr5 = tpr5[idx5]
auc5 = 0.0
for i in range(1, len(fpr5)):
    auc5 += (tpr5[i] + tpr5[i - 1]) * (fpr5[i] - fpr5[i - 1]) / 2
fig, ax = plt.subplots(figsize=(7, 6))
ax.plot(fpr5[idx5], tpr5[idx5], '#D85A30', lw=2, label=f'ROC (AUC={auc5:.4f})')
ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
ax.set_title("Задача 5 — ROC-крива (3D QDA)", fontsize=13)
ax.set_xlabel('FPR'); ax.set_ylabel('TPR')
ax.legend(fontsize=11); ax.grid(True, ls=':', lw=0.5, alpha=0.6)
plt.tight_layout(); plt.show()
print(f"   AUC (3D) = {auc5:.4f}")


# ════════════════════════════════════════════════════════════
# ЗАДАЧА 6
# ════════════════════════════════════════════════════════════
print("\n" + "═"*70)
print(" ЗАДАЧА 6:  μ₁=(0,0,0)  μ₂=(1,1,1)  R₁=R₂=I  (LDA в 3D)")
print("═"*70)
print("""
При R₁=R₂=I  QDA вироджується в LDA.
Межа рішення — площина, перпендикулярна до вектора (μ₂−μ₁).
AUC має бути вищий, ніж у Задачі 5, бо класи більш компактні.
""")

MU1_6, S1_6 = [0, 0, 0], [1, 1, 1]
MU2_6, S2_6 = [1, 1, 1], [1, 1, 1]

X1_6 = generate_3d(MU1_6, S1_6, n=150)
X2_6 = generate_3d(MU2_6, S2_6, n=150)

# 3D-графік
fig = plt.figure(figsize=(10, 7))
ax6 = fig.add_subplot(111, projection='3d')
ax6.scatter(X1_6[:, 0], X1_6[:, 1], X1_6[:, 2],
            c='#185FA5', alpha=0.55, s=20, label='Клас 1')
ax6.scatter(X2_6[:, 0], X2_6[:, 1], X2_6[:, 2],
            c='#D85A30', alpha=0.55, s=20, label='Клас 2')
ax6.scatter(*MU1_6, c='#0C447C', s=200, marker='*', zorder=5, label='μ₁')
ax6.scatter(*MU2_6, c='#993C1D', s=200, marker='*', zorder=5, label='μ₂')
ax6.set_title("Задача 6 — 3D LDA (R₁=R₂=I)", fontsize=13)
ax6.set_xlabel('x₁'); ax6.set_ylabel('x₂'); ax6.set_zlabel('x₃')
ax6.legend(fontsize=10)
plt.tight_layout(); plt.show()

# ROC для Задачі 6
X1_t6 = generate_3d(MU1_6, S1_6, n=2000)
X2_t6 = generate_3d(MU2_6, S2_6, n=2000)
tpr6, fpr6 = [], []
for p1 in np.linspace(0.01, 0.99, 500):
    tpr6.append(np.mean(classify_nd(X1_t6, MU1_6, S1_6, MU2_6, S2_6, p1) == 1))
    fpr6.append(np.mean(classify_nd(X2_t6, MU1_6, S1_6, MU2_6, S2_6, p1) == 1))

fpr6 = np.array(fpr6); tpr6 = np.array(tpr6)
idx6 = np.argsort(fpr6)
fpr6 = fpr6[idx6]
tpr6 = tpr6[idx6]
auc6 = 0.0
for i in range(1, len(fpr6)):
    dx = fpr6[i] - fpr6[i - 1]
    auc6 += dx * (tpr6[i] + tpr6[i - 1]) / 2

# ── Порівняння ROC: Задача 5 vs 6 ─────────────────────────
fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(fpr5[idx5], tpr5[idx5], '#185FA5', lw=2,
        label=f'Задача 5 QDA (AUC={auc5:.4f})')
ax.plot(fpr6[idx6], tpr6[idx6], '#D85A30', lw=2, ls='--',
        label=f'Задача 6 LDA I (AUC={auc6:.4f})')
ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.4, label='Випадковий')
ax.set_title("Порівняння ROC: Задача 5 (R різні) vs Задача 6 (R=I)", fontsize=13)
ax.set_xlabel('FPR'); ax.set_ylabel('TPR')
ax.legend(fontsize=11); ax.grid(True, ls=':', lw=0.5, alpha=0.6)
plt.tight_layout(); plt.show()

print(f"\n   AUC Задача 5 (R₁≠R₂): {auc5:.4f}")
print(f"   AUC Задача 6 (R₁=R₂=I): {auc6:.4f}")
print("""
Висновок щодо Задачі 6:
  • При R₁=R₂=I межа рішення завжди лінійна (площина),
    незалежно від p₁.
  • При R₁≠R₂ межа квадратична (еліпс/гіпербола).
  • Якість (AUC) залежить від відстані Махаланобіса між класами.
""")