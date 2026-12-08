# Імпорт необхідних бібліотек
from pathlib import Path
import sys
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from ucimlrepo import fetch_ucirepo

# Коректне кодування виводу в консоль Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Коренева директорія репозиторію для збереження графіків
ROOT_DIR = Path(__file__).resolve().parent.parent

# Налаштування загального стилю графіків
sns.set_theme(style="whitegrid", font_scale=1.05)
WINE_PALETTE = {"red": "#8B1E3F", "white": "#E0A800"}

# --- Етап 1: Завантаження даних ---
# Обраний набір даних: Wine Quality (ID 186) з UCI Machine Learning Repository
# Посилання: https://archive.ics.uci.edu/dataset/186/wine+quality
dataset = fetch_ucirepo(id=186)

# Отримання ознак, цільової змінної та додаткового стовпця типу вина (color)
X = dataset.data.features
y = dataset.data.targets
extra = dataset.data.original[["color"]] if "color" in dataset.data.original.columns else None

parts = [X]
if y is not None:
    parts.append(y)
if extra is not None:
    parts.append(extra)

df = pd.concat(parts, axis=1)

print("Назви стовпців:")
print(df.columns.tolist())

# --- Етап 2: Ознайомлення з даними ---

# Виведення метаданих
print("\nМетадані:")
print(dataset.metadata)

# Виведення інформації про змінні
print("\nІнформація про змінні:")
print(dataset.variables)

# Виведення перших 5 рядків датасету
print("\nПерші 5 рядків:")
print(df.head())

# Виведення основних статистичних характеристик
print("\nОписова статистика:")
print(df.describe())

print("\nРозподіл за типом вина (color):")
print(df["color"].value_counts())

print("\nРозподіл за оцінкою якості (quality):")
print(df["quality"].value_counts().sort_index())


# --- Етап 3: Побудова графіків ---

# 1. Гістограма (Histogram)
# Показує розподіл вмісту алкоголю для червоних та білих вин.
plt.figure(figsize=(10, 6))
ax = sns.histplot(
    data=df,
    x="alcohol",
    hue="color",
    hue_order=["red", "white"],
    bins=25,
    kde=True,
    palette=WINE_PALETTE,
    alpha=0.55,
)
plt.title("Розподіл вмісту алкоголю в червоних і білих винах")
plt.xlabel("Вміст алкоголю (% об.)")
plt.ylabel("Кількість зразків")
sns.move_legend(ax, "upper right", title="Тип вина")
plt.tight_layout()
plt.savefig(ROOT_DIR / "histogram.png", dpi=150)
plt.close()

# 2. Діаграма розсіювання (Scatter plot)
# Показує залежність між вмістом алкоголю та густиною вина залежно від його типу.
plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=df,
    x="alcohol",
    y="density",
    hue="color",
    palette=WINE_PALETTE,
    alpha=0.45,
    s=28,
)
plt.title("Залежність між вмістом алкоголю та густиною вина")
plt.xlabel("Вміст алкоголю (% об.)")
plt.ylabel("Густина (г/см³)")
plt.legend(title="Тип вина")
plt.tight_layout()
plt.savefig(ROOT_DIR / "scatterplot.png", dpi=150)
plt.close()

# 3. Стовпчикова діаграма (Bar plot)
# Порівнює середній вміст алкоголю залежно від оцінки якості та типу вина.
plt.figure(figsize=(10, 6))
sns.barplot(
    data=df,
    x="quality",
    y="alcohol",
    hue="color",
    palette=WINE_PALETTE,
    errorbar="ci",
)
plt.title("Середній вміст алкоголю залежно від оцінки якості та типу вина")
plt.xlabel("Оцінка якості (бали)")
plt.ylabel("Середній вміст алкоголю (% об.)")
plt.ylim(8, 13.5)
plt.legend(title="Тип вина")
plt.tight_layout()
plt.savefig(ROOT_DIR / "barplot.png", dpi=150)
plt.close()

# 4. Ящик з вусами (Box plot)
# Показує розподіл леткої кислотності, медіани, квартилі та викиди за оцінками якості.
plt.figure(figsize=(11, 6))
sns.boxplot(
    data=df,
    x="quality",
    y="volatile_acidity",
    hue="color",
    palette=WINE_PALETTE,
)
plt.title("Розподіл леткої кислотності залежно від оцінки якості та типу вина")
plt.xlabel("Оцінка якості (бали)")
plt.ylabel("Летка кислотність (г оцтової кислоти / дм³)")
plt.legend(title="Тип вина")
plt.tight_layout()
plt.savefig(ROOT_DIR / "boxplot.png", dpi=150)
plt.close()

# 5. Теплова карта кореляцій (Heatmap)
# Візуалізує матрицю кореляцій між усіма числовими характеристиками вина.
plt.figure(figsize=(12, 9))
numeric_df = df.select_dtypes(include=["number"])
correlation_matrix = numeric_df.corr()
sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    center=0,
    linewidths=0.5,
)
plt.title("Теплова карта кореляцій фізико-хімічних характеристик вина")
plt.xticks(rotation=35, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(ROOT_DIR / "heatmap.png", dpi=150)
plt.close()

print("\nУсі 5 графіків успішно збережено у кореневу папку репозиторію (.png).")

# --- Етап 4: Заповнення звіту ---
# Збережені графіки та висновки додано у файл REPORT.md.
