import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
from math import comb

# =========================================================
# СЕМІНАРСЬКЕ ЗАНЯТТЯ 4
# Ринок з дискретним часом. Ціна акцій
# =========================================================

# ---------------------------------------------------------
# Допоміжні функції
# ---------------------------------------------------------
def simulate_stock_price(S0, n_steps, p, down_return, up_return, n_realizations=1000, seed=42):
    """
    Моделює n_realizations реалізацій ціни акції:
        S_n = S_0 * Π(1 + rho_i),
    де rho_i = down_return з ймовірністю p
             = up_return   з ймовірністю q = 1-p
    """
    rng = np.random.default_rng(seed)
    prices = np.full(n_realizations, S0, dtype=float)

    for _ in range(n_steps):
        rho = rng.choice([down_return, up_return], size=n_realizations, p=[p, 1 - p])
        prices *= (1 + rho)

    return prices


def exact_distribution(S0, n_steps, p, down_return, up_return):
    """
    Точний розподіл ціни після n_steps кроків.
    Якщо на n_steps було k "падінь", то:
        S = S0 * (1+down_return)^k * (1+up_return)^(n_steps-k)
    Ймовірність:
        C(n, k) * p^k * (1-p)^(n-k)
    """
    distribution = []

    for k in range(n_steps + 1):
        price = S0 * ((1 + down_return) ** k) * ((1 + up_return) ** (n_steps - k))
        prob = comb(n_steps, k) * (p ** k) * ((1 - p) ** (n_steps - k))
        distribution.append((round(price, 10), prob))

    distribution.sort(key=lambda x: x[0])
    return distribution


def empirical_distribution(prices):
    """
    Емпіричний розподіл за результатами моделювання.
    """
    cnt = Counter(np.round(prices, 10))
    total = len(prices)
    dist = sorted((price, count, count / total) for price, count in cnt.items())
    return dist


def print_exact_distribution_table(S0, p_values, down_return=-0.1, up_return=0.15):
    """
    Завдання 1: точний розподіл ціни акцій через t=1,2,3 для різних p.
    """
    print("=" * 80)
    print("ЗАВДАННЯ 1. ТОЧНИЙ РОЗПОДІЛ ЦІНИ АКЦІЙ ЧЕРЕЗ t=1,2,3")
    print("=" * 80)

    for p in p_values:
        print(f"\n--- p = {p} ---")
        for t in [1, 2, 3]:
            print(f"\nКрок t = {t}")
            dist = exact_distribution(S0, t, p, down_return, up_return)
            for i, (price, prob) in enumerate(dist, start=1):
                print(f"  Стан {i}: ціна = {price:.4f}, ймовірність = {prob:.6f}")


def run_simulation_example(S0=100, p=0.1, down_return=-0.1, up_return=0.15, n_realizations=1000):
    """
    Відтворює приклад моделювання для t=1,2,3.
    """
    print("=" * 80)
    print("ПРИКЛАД МОДЕЛЮВАННЯ (N = 1000 реалізацій)")
    print("=" * 80)

    for t in [1, 2, 3]:
        prices = simulate_stock_price(
            S0=S0,
            n_steps=t,
            p=p,
            down_return=down_return,
            up_return=up_return,
            n_realizations=n_realizations,
            seed=42 + t
        )

        dist = empirical_distribution(prices)
        mean_val = np.mean(prices)
        var_val = np.var(prices, ddof=1)

        print(f"\nКрок {t}:")
        for price, count, _ in dist:
            print(f"  Ціна {price:.2f}: {count} разів")
        print(f"  Середнє значення: {mean_val:.4f}")
        print(f"  Дисперсія: {var_val:.4f}")


def expected_price(S0, n_steps, p, down_return, up_return):
    """
    Теоретичне середнє:
        E[S_n] = S0 * (1 + E[rho])^n
    де E[rho] = p*down_return + (1-p)*up_return
    """
    mean_rho = p * down_return + (1 - p) * up_return
    return S0 * ((1 + mean_rho) ** n_steps)


def task_2_expected_values():
    """
    Завдання 2:
    S0 = 1000
    1) rho = -0.1 з ймовірністю p,  0.1 з імовірністю 1-p
    2) rho = -0.2 з ймовірністю p,  0.1 з імовірністю 1-p
    Для p = 0.1, 0.25, 0.5
    """
    print("=" * 80)
    print("ЗАВДАННЯ 2. СЕРЕДНЯ ВАРТІСТЬ АКЦІЇ ЧЕРЕЗ t=1,2,3")
    print("=" * 80)

    S0 = 1000
    p_values = [0.1, 0.25, 0.5]

    cases = [
        {"down": -0.1, "up": 0.1, "title": "Випадок 1: rho = -0.1 / 0.1"},
        {"down": -0.2, "up": 0.1, "title": "Випадок 2: rho = -0.2 / 0.1"},
    ]

    for case in cases:
        print(f"\n{case['title']}")
        print("-" * 60)

        for p in p_values:
            print(f"\np = {p}")
            for t in [1, 2, 3]:
                mean_price = expected_price(
                    S0=S0,
                    n_steps=t,
                    p=p,
                    down_return=case["down"],
                    up_return=case["up"]
                )
                print(f"  t = {t}: E[S_{t}] = {mean_price:.4f}")


def task_3_plot():
    """
    Завдання 3:
    Побудувати графік залежності середньої ціни акцій від ймовірності p
    на кожному кроці.
    """
    S0 = 1000
    p_grid = np.linspace(0.01, 0.99, 100)

    cases = [
        {"down": -0.1, "up": 0.1, "title": "Графік E[S_t] від p, rho = {-0.1, 0.1}"},
        {"down": -0.2, "up": 0.1, "title": "Графік E[S_t] від p, rho = {-0.2, 0.1}"},
    ]

    for case in cases:
        plt.figure(figsize=(10, 6))

        for t in [1, 2, 3]:
            means = [
                expected_price(
                    S0=S0,
                    n_steps=t,
                    p=p,
                    down_return=case["down"],
                    up_return=case["up"]
                )
                for p in p_grid
            ]
            plt.plot(p_grid, means, label=f"t = {t}")

        plt.title(case["title"])
        plt.xlabel("Ймовірність p")
        plt.ylabel("Середня ціна акції E[S_t]")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.show()


def task_1_tables_for_report():
    """
    Формує дані для таблиць завдання 1.
    """
    S0 = 100
    p_values = [0.1, 0.25, 0.5]
    down_return = -0.1
    up_return = 0.15

    print("=" * 80)
    print("ТАБЛИЦІ ДЛЯ ЗАВДАННЯ 1")
    print("=" * 80)

    for t in [1, 2, 3]:
        print(f"\n--- t = {t} ---")
        for p in p_values:
            dist = exact_distribution(S0, t, p, down_return, up_return)
            prices = [x[0] for x in dist]
            probs = [x[1] for x in dist]

            print(f"p = {p}")
            print("  Ціни:       ", [round(x, 4) for x in prices])
            print("  Ймовірності:", [round(x, 6) for x in probs])


# ---------------------------------------------------------
# Головна частина
# ---------------------------------------------------------
if __name__ == "__main__":
    # Завдання 1
    task_1_tables_for_report()
    print_exact_distribution_table(S0=100, p_values=[0.1, 0.25, 0.5], down_return=-0.1, up_return=0.15)

    # Приклад моделювання, аналогічний до PDF
    run_simulation_example(S0=100, p=0.1, down_return=-0.1, up_return=0.15, n_realizations=1000)

    # Завдання 2
    task_2_expected_values()

    # Завдання 3
    task_3_plot()