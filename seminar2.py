import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)
N = 200  # кількість реалізацій

# ─── Допоміжні функції ────────────────────────────────────────────────────────

def generate_gaussian(mu, R, n):
    """Генерація n реалізацій гауссівського вектора методом Холецького."""
    d = len(mu)
    L = np.linalg.cholesky(R)
    Z = np.random.randn(n, d)
    return (L @ Z.T).T + mu

def plot_confidence_ellipse(ax, mu, cov, n_std=2, **kwargs):
    """Малює еліпс довіри для 2D гауссіана."""
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    angle = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    w, h = 2 * n_std * np.sqrt(vals)
    ell = Ellipse(xy=mu, width=w, height=h, angle=angle, **kwargs)
    ax.add_patch(ell)

def bayes_linear_classifier(X, mu1, mu2, R):
    """Байєсівський лінійний класифікатор (LDA, рівні апріорні)."""
    R_inv = np.linalg.inv(R)
    w = R_inv @ (mu1 - mu2)
    b = -0.5 * (mu1 @ R_inv @ mu1 - mu2 @ R_inv @ mu2)
    scores = X @ w + b
    return (scores >= 0).astype(int) + 1

def bayes_optimal_classifier(X, mu1, mu2, R1, R2):
    """Байєсівський оптимальний (квадратичний QDA) класифікатор."""
    def log_dens(X, mu, R):
        R_inv = np.linalg.inv(R)
        sign, logdet = np.linalg.slogdet(R)
        diff = X - mu
        maha = np.einsum('ni,ij,nj->n', diff, R_inv, diff)
        return -0.5 * (logdet + maha)
    g1 = log_dens(X, mu1, R1)
    g2 = log_dens(X, mu2, R2)
    return (g1 >= g2).astype(int) + 1

def classification_error(pred, true_label):
    return np.mean(pred != true_label)

def test_normality(X, name):
    """Тест Шапіро–Вілка для кожної координати."""
    results = []
    for i in range(X.shape[1]):
        stat, p = stats.shapiro(X[:, i])
        results.append((f"{name} x{i+1}", stat, p, "Нормальний" if p > 0.05 else "НЕ нормальний"))
    return results

# ═══════════════════════════════════════════════════════════════════════════════
# ЗАВДАННЯ 1
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("ЗАВДАННЯ 1")
print("=" * 60)

mu1_t1 = np.array([1.0, 1.0])
R_t1 = np.array([[1.0, 0.0], [0.0, 1.0]])

X1 = generate_gaussian(mu1_t1, R_t1, N)
X2 = generate_gaussian(mu1_t1, R_t1, N)  # два класи з однаковими параметрами

# Оскільки обидва класи однакові, Байєс дасть ~50% помилку
labels = np.array([1]*N + [2]*N)
X_all = np.vstack([X1, X2])

pred_lin = bayes_linear_classifier(X_all, mu1_t1, mu1_t1, R_t1)
pred_opt = bayes_optimal_classifier(X_all, mu1_t1, mu1_t1, R_t1, R_t1)

err_lin = classification_error(pred_lin, labels)
err_opt = classification_error(pred_opt, labels)
print(f"Похибка лінійного класифікатора: {err_lin:.4f}")
print(f"Похибка оптимального класифікатора: {err_opt:.4f}")

# Але завдання 1 можна трактувати як один клас — просто моделюємо і візуалізуємо
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Завдання 1: Гауссівський вектор μ=(1,1), R=I", fontsize=13)

ax = axes[0]
ax.scatter(X1[:, 0], X1[:, 1], alpha=0.5, s=15, label='Клас 1', color='steelblue')
ax.scatter(X2[:, 0], X2[:, 1], alpha=0.5, s=15, label='Клас 2', color='tomato')
plot_confidence_ellipse(ax, mu1_t1, R_t1, n_std=2,
                        edgecolor='steelblue', facecolor='none', lw=2)
ax.set_xlabel("x₁"); ax.set_ylabel("x₂")
ax.set_title("Хмари точок обох класів")
ax.legend(); ax.grid(True, alpha=0.3)

# Границя рішення
x_grid = np.linspace(-3, 5, 200)
y_grid = np.linspace(-3, 5, 200)
XX, YY = np.meshgrid(x_grid, y_grid)
grid_pts = np.c_[XX.ravel(), YY.ravel()]
preds = bayes_optimal_classifier(grid_pts, mu1_t1, mu1_t1, R_t1, R_t1)
ZZ = preds.reshape(XX.shape)

ax2 = axes[1]
ax2.contourf(XX, YY, ZZ, alpha=0.2, cmap='coolwarm')
ax2.scatter(X1[:, 0], X1[:, 1], alpha=0.5, s=15, color='steelblue', label='Клас 1')
ax2.scatter(X2[:, 0], X2[:, 1], alpha=0.5, s=15, color='tomato', label='Клас 2')
ax2.set_xlabel("x₁"); ax2.set_ylabel("x₂")
ax2.set_title(f"Байєсівська границя рішення\nПохибка: {err_opt:.3f}")
ax2.legend(); ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
plt.close()

# Тест нормальності
norm_results_t1 = test_normality(X1, "Клас 1")
for r in norm_results_t1:
    print(f"  {r[0]}: W={r[1]:.4f}, p={r[2]:.4f} → {r[3]}")

# ═══════════════════════════════════════════════════════════════════════════════
# ЗАВДАННЯ 2
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("ЗАВДАННЯ 2")
print("=" * 60)

mu_t2 = np.array([0.0, 1.0])
corr_matrices_t2 = [
    ("R = [[1, 0.8],[0.8, 1]]", np.array([[1.0, 0.8], [0.8, 1.0]])),
    ("R = [[1,-0.5],[-0.5,1]]", np.array([[1.0, -0.5], [-0.5, 1.0]])),
    ("R = [[1, 0.6],[0.6, 1]]", np.array([[1.0, 0.6], [0.6, 1.0]])),
    ("R = [[1,-0.7],[-0.7,1]]", np.array([[1.0, -0.7], [-0.7, 1.0]])),
]

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle("Завдання 2: μ=(0,1), різні кореляційні матриці", fontsize=13)
axes = axes.ravel()

for idx, (label, R) in enumerate(corr_matrices_t2):
    X = generate_gaussian(mu_t2, R, N)
    ax = axes[idx]
    ax.scatter(X[:, 0], X[:, 1], alpha=0.5, s=15, color='steelblue')
    plot_confidence_ellipse(ax, mu_t2, R, n_std=2,
                            edgecolor='red', facecolor='none', lw=2)
    ax.set_xlabel("x₁"); ax.set_ylabel("x₂")
    ax.set_title(f"{label}\nρ={R[0,1]:.2f}")
    ax.grid(True, alpha=0.3)
    
    # Тест нормальності
    norm_res = test_normality(X, label)
    for r in norm_res:
        print(f"  {r[0]}: W={r[1]:.4f}, p={r[2]:.4f} → {r[3]}")

plt.tight_layout()
plt.show()
plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
# ЗАВДАННЯ 3
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("ЗАВДАННЯ 3")
print("=" * 60)

mu_list_t3 = [
    np.array([0.0, 0.0, 0.0]),
    np.array([1.0, 0.0, 0.0]),
    np.array([0.0, 1.0, 0.0]),
    np.array([0.0, 0.0, 1.0]),
]
R_t3 = np.eye(3)
colors_t3 = ['steelblue', 'tomato', 'green', 'purple']
class_labels_t3 = ['μ=(0,0,0)', 'μ=(1,0,0)', 'μ=(0,1,0)', 'μ=(0,0,1)']

samples_t3 = [generate_gaussian(mu, R_t3, N) for mu in mu_list_t3]

fig = plt.figure(figsize=(14, 5))
fig.suptitle("Завдання 3: 4 класи в 3D просторі, R=I", fontsize=13)

ax3d = fig.add_subplot(121, projection='3d')
for i, (X, c, lbl) in enumerate(zip(samples_t3, colors_t3, class_labels_t3)):
    ax3d.scatter(X[:, 0], X[:, 1], X[:, 2], alpha=0.4, s=10, c=c, label=lbl)
ax3d.set_xlabel("x₁"); ax3d.set_ylabel("x₂"); ax3d.set_zlabel("x₃")
ax3d.set_title("3D хмари точок")
ax3d.legend(fontsize=8)

# Проекції на 2D
ax2d = fig.add_subplot(122)
for i, (X, c, lbl) in enumerate(zip(samples_t3, colors_t3, class_labels_t3)):
    ax2d.scatter(X[:, 0], X[:, 1], alpha=0.4, s=10, c=c, label=lbl)
ax2d.set_xlabel("x₁"); ax2d.set_ylabel("x₂")
ax2d.set_title("Проекція на площину x₁–x₂")
ax2d.legend(fontsize=8); ax2d.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
plt.close()

# Тест нормальності для кожного класу
for i, (X, lbl) in enumerate(zip(samples_t3, class_labels_t3)):
    norm_res = test_normality(X, lbl)
    for r in norm_res:
        print(f"  {r[0]}: W={r[1]:.4f}, p={r[2]:.4f} → {r[3]}")

# Класифікація (4 класи, рівні апріорні)
all_X_t3 = np.vstack(samples_t3)
all_y_t3 = np.concatenate([np.full(N, i+1) for i in range(4)])

def bayes_multiclass(X, mus, Rs):
    log_dens_all = []
    for mu, R in zip(mus, Rs):
        R_inv = np.linalg.inv(R)
        sign, logdet = np.linalg.slogdet(R)
        diff = X - mu
        maha = np.einsum('ni,ij,nj->n', diff, R_inv, diff)
        log_dens_all.append(-0.5 * (logdet + maha))
    return np.argmax(np.column_stack(log_dens_all), axis=1) + 1

pred_t3 = bayes_multiclass(all_X_t3, mu_list_t3, [R_t3]*4)
err_t3 = classification_error(pred_t3, all_y_t3)
print(f"Похибка класифікації (4 класи): {err_t3:.4f}")

# ═══════════════════════════════════════════════════════════════════════════════
# ЗАВДАННЯ 4–6 (кореляційні матриці 3D)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("ЗАВДАННЯ 4–6 (3D, μ=(1,1,1), різні R)")
print("=" * 60)

mu_t4 = np.array([1.0, 1.0, 1.0])

R_list_t4 = [
    ("R1 (всі додатні)", np.array([[1.0, 0.8, 0.6],
                                    [0.8, 1.0, 0.7],
                                    [0.6, 0.7, 1.0]])),
    ("R2 (мішані знаки)", np.array([[1.0, -0.8, -0.6],
                                     [-0.8, 1.0, 0.6],
                                     [-0.6, 0.6, 1.0]])),
    ("R3 (частково від'ємні)", np.array([[1.0, 0.8, -0.6],
                                          [0.8, 1.0, -0.4],
                                          [-0.6, -0.4, 1.0]])),
    ("R4 (сильна від'ємна)", np.array([[1.0, -0.8, -0.7],
                                        [-0.8, 1.0, 0.8],
                                        [-0.7, 0.8, 1.0]])),
]

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
fig.suptitle("Завдання 4–6: μ=(1,1,1), різні кореляційні матриці 3D", fontsize=12)

for idx, (label, R) in enumerate(R_list_t4):
    try:
        np.linalg.cholesky(R)  # перевірка позитивної визначеності
    except np.linalg.LinAlgError:
        print(f"  УВАГА: {label} не є позитивно визначеною! Пропускаємо.")
        continue
    
    X = generate_gaussian(mu_t4, R, N)
    
    # 3D scatter
    ax3 = fig.add_subplot(2, 4, idx+1, projection='3d')
    ax3.scatter(X[:, 0], X[:, 1], X[:, 2], alpha=0.4, s=8, c='steelblue')
    ax3.set_xlabel("x₁", fontsize=7); ax3.set_ylabel("x₂", fontsize=7); ax3.set_zlabel("x₃", fontsize=7)
    ax3.set_title(label, fontsize=8)
    ax3.tick_params(labelsize=6)
    
    # 2D проекція x1-x2
    ax2 = fig.add_subplot(2, 4, idx+5)
    ax2.scatter(X[:, 0], X[:, 1], alpha=0.4, s=8, c='tomato')
    ax2.set_xlabel("x₁", fontsize=8); ax2.set_ylabel("x₂", fontsize=8)
    ax2.set_title(f"Проекція x₁–x₂\nρ₁₂={R[0,1]:.2f}", fontsize=8)
    ax2.grid(True, alpha=0.3)
    
    # Тест нормальності
    norm_res = test_normality(X, label)
    for r in norm_res:
        print(f"  {r[0]}: W={r[1]:.4f}, p={r[2]:.4f} → {r[3]}")

plt.tight_layout()
plt.show()
plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
# ЗАВДАННЯ 9: 5 ознак з різними кореляціями
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("ЗАВДАННЯ 9: 5 ознак")
print("=" * 60)

mu_t9 = np.array([0.0, 0.0, 0.0, 0.0, 0.0])

# Кореляційна матриця:
# x1, x2 — сильно корельовані (ρ=0.9)
# x3 — незалежна
# x4, x5 — слабо корельовані (ρ=0.3)
R_t9 = np.array([
    [1.0, 0.9, 0.0, 0.0, 0.0],
    [0.9, 1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0, 0.3],
    [0.0, 0.0, 0.0, 0.3, 1.0],
])

X_t9 = generate_gaussian(mu_t9, R_t9, N)

print("\nПерші 10 векторів даних:")
print("  x1      x2      x3      x4      x5")
for i in range(10):
    row = X_t9[i]
    print(f"  {row[0]:7.4f} {row[1]:7.4f} {row[2]:7.4f} {row[3]:7.4f} {row[4]:7.4f}")

print("\nВибіркова кореляційна матриця:")
corr_sample = np.corrcoef(X_t9.T)
for row in corr_sample:
    print("  " + "  ".join(f"{v:6.3f}" for v in row))

# Теоретична кореляційна матриця
print("\nТеоретична кореляційна матриця:")
for row in R_t9:
    print("  " + "  ".join(f"{v:6.3f}" for v in row))

# Тест нормальності
print("\nТести нормальності (Шапіро–Вілк):")
norm_res_t9 = test_normality(X_t9, "5-ознакові дані")
for r in norm_res_t9:
    print(f"  {r[0]}: W={r[1]:.4f}, p={r[2]:.4f} → {r[3]}")

# Візуалізація
fig, axes = plt.subplots(2, 3, figsize=(14, 9))
fig.suptitle("Завдання 9: Набір даних із 5 ознак", fontsize=13)

axes_flat = axes.ravel()

# Попарні розсіювання ключових пар
pairs = [(0, 1, "x1 vs x2 (сильно корел., ρ=0.9)"),
         (0, 2, "x1 vs x3 (незалежні, ρ=0.0)"),
         (3, 4, "x4 vs x5 (слабо корел., ρ=0.3)"),
         (1, 2, "x2 vs x3 (незалежні, ρ=0.0)"),
         (0, 3, "x1 vs x4 (незалежні, ρ=0.0)")]

for k, (i, j, title) in enumerate(pairs):
    ax = axes_flat[k]
    ax.scatter(X_t9[:, i], X_t9[:, j], alpha=0.4, s=15, color='steelblue')
    r_sample = np.corrcoef(X_t9[:, i], X_t9[:, j])[0, 1]
    ax.set_xlabel(f"x{i+1}"); ax.set_ylabel(f"x{j+1}")
    ax.set_title(f"{title}\nВибірк. ρ={r_sample:.3f}", fontsize=9)
    ax.grid(True, alpha=0.3)

# Теплова карта кореляційної матриці
ax = axes_flat[5]
im = ax.imshow(corr_sample, cmap='RdBu_r', vmin=-1, vmax=1)
ax.set_xticks(range(5)); ax.set_yticks(range(5))
ax.set_xticklabels([f"x{i+1}" for i in range(5)])
ax.set_yticklabels([f"x{i+1}" for i in range(5)])
ax.set_title("Вибіркова кореляційна матриця")
plt.colorbar(im, ax=ax)
for ii in range(5):
    for jj in range(5):
        ax.text(jj, ii, f"{corr_sample[ii,jj]:.2f}", ha='center', va='center',
                fontsize=9, color='white' if abs(corr_sample[ii,jj]) > 0.5 else 'black')

plt.tight_layout()
plt.show()
plt.close()
