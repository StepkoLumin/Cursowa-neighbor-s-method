import numpy as np
import time
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict



# 1. ГЕНЕРАЦІЯ ВХІДНИХ ДАНИХ

def generate_distance_matrix(N: int) -> np.ndarray:
    """
    Генерує випадкову симетричну матрицю відстаней (граф TSP).
    """
    matrix = np.random.randint(1, 100, size=(N, N))
    matrix = np.triu(matrix, 1)  # верхня трикутна без діагоналі
    matrix += matrix.T           # симетризація
    return matrix



# 2. МЕТОД НАЙБЛИЖЧОГО СУСІДА (NNA)

def nearest_neighbor_tsp(distance_matrix: np.ndarray, start_node: int = 0, return_to_start: bool = True) -> Tuple[List[int], float]:
    """
    Метод найближчого сусіда (Nearest Neighbor Algorithm).
    Часова складність: O(N^2)
    """
    N = distance_matrix.shape[0]
    visited = np.zeros(N, dtype=bool)
    tour = [start_node]
    visited[start_node] = True
    current_node = start_node
    total_length = 0.0

    for _ in range(N - 1):
        distances = np.where(visited, np.inf, distance_matrix[current_node])
        next_node = np.argmin(distances)
        total_length += distance_matrix[current_node, next_node]
        visited[next_node] = True
        tour.append(next_node)
        current_node = next_node

    if return_to_start:
        total_length += distance_matrix[current_node, start_node]
        tour.append(start_node)

    return [int(i) for i in tour], float(total_length)



# 2.3 RANDOM TOUR (BASELINE)

def random_tour(distance_matrix: np.ndarray) -> Tuple[List[int], float]:
    """
    Генерує випадковий маршрут (повністю випадкова перестановка міст).
    Використовується як baseline для порівняння з NNA.
    """
    N = distance_matrix.shape[0]
    tour = list(np.random.permutation(N))
    tour.append(tour[0])

    total_length = 0
    for i in range(N):
        total_length += distance_matrix[tour[i], tour[i + 1]]

    return tour, float(total_length)


# 3. АНАЛІЗ ЧАСОВОЇ СКЛАДНОСТІ

def complexity_analysis(max_N: int, step: int, num_runs: int = 5):
    from scipy.interpolate import make_interp_spline

    N_values = []
    avg_times = []
    std_times = []

    print(f"\nАналіз часової складності NNA (до N={max_N})\n")

    for N in range(2, max_N + 1, step):
        times = []
        for _ in range(num_runs):
            matrix = generate_distance_matrix(N)
            start = time.perf_counter()
            nearest_neighbor_tsp(matrix)
            times.append(time.perf_counter() - start)

        avg = np.mean(times)
        std = np.std(times)
        N_values.append(N)
        avg_times.append(avg)
        std_times.append(std)

        print(f"N={N:4d} | Середній час: {avg:.6f} c | σ={std:.6f}")

    # Масиви
    N_values = np.array(N_values)
    avg_times = np.array(avg_times)
    std_times = np.array(std_times)

    # Інтерполяція
    x_new = np.linspace(min(N_values), max(N_values), 300)
    y_smooth = make_interp_spline(N_values, avg_times)(x_new)

    # Лог-регресія
    logN = np.log(N_values)
    logT = np.log(avg_times)
    alpha, logC = np.polyfit(logN, logT, 1)
    C = np.exp(logC)

    print(f"\nАппроксимаційна складність: O(N^{alpha:.2f}), C = {C:.2e}\n")

    # Графік
    plt.figure(figsize=(10, 6))
    plt.errorbar(N_values, avg_times, yerr=std_times, fmt='o', capsize=5, label='Емпіричний час')
    plt.plot(x_new, y_smooth, label='Інтерпольований час (сплайн)')
    plt.plot(N_values, C * N_values ** alpha, 'r--', label=f"Аппроксимація O(N^{alpha:.2f})")

    plt.title('Аналіз часової складності методу найближчого сусіда')
    plt.xlabel('Кількість міст (N)')
    plt.ylabel('Середній час виконання (сек)')
    plt.xscale('log')
    # Додаємо явне обмеження осі X:
    plt.xlim(left=1, right=max_N * 1.05) # Встановлюємо праву межу трохи більше за max_N
    plt.yscale('log')
    plt.legend()
    plt.grid(True, which="both", ls="--")
    plt.show()



# 4. БАГАТОСТАРТОВІСТЬ + АНАЛІЗ ЯКОСТІ

def multistart_nna(distance_matrix: np.ndarray, num_starts: int = None) -> Dict[str, any]:
    """
    Багатостартовий підхід до алгоритму найближчого сусіда.
    Запускаємо NNA з різних початкових міст і вибираємо найкраще рішення.
    """
    N = distance_matrix.shape[0]
    if num_starts is None or num_starts > N:
        num_starts = N

    results = []
    for start in range(num_starts):
        tour, length = nearest_neighbor_tsp(distance_matrix, start_node=start)
        results.append((tour, length))

    best_tour, best_length = min(results, key=lambda x: x[1])
    avg_length = np.mean([l for _, l in results])
    worst_length = max(l for _, l in results)
    quality_ratio = best_length / avg_length

    return {
        "best_tour": best_tour,
        "best_length": best_length,
        "avg_length": avg_length,
        "worst_length": worst_length,
        "quality_ratio": quality_ratio,
        "num_starts": num_starts
    }


def quality_experiment(max_N: int = 100, step: int = 10, num_runs: int = 3):
    """
    Емпіричне порівняння якості між одностартовим і багатостартовим NNA.
    """
    Ns = []
    single_quality = []
    multi_quality = []

    print("\n Поглиблений аналіз: одностартовість і багатостартовість \n")

    for N in range(10, max_N + 1, step):
        ratios_single = []
        ratios_multi = []

        for _ in range(num_runs):
            matrix = generate_distance_matrix(N)

            tour1, l1 = nearest_neighbor_tsp(matrix)
            avg_random = np.mean([nearest_neighbor_tsp(matrix, np.random.randint(0, N))[1] for _ in range(3)])
            ratios_single.append(l1 / avg_random)

            res = multistart_nna(matrix)
            ratios_multi.append(res["best_length"] / avg_random)

        Ns.append(N)
        single_quality.append(np.mean(ratios_single))
        multi_quality.append(np.mean(ratios_multi))

        print(f"N={N:4d} | Single: {np.mean(ratios_single):.3f} | Multi: {np.mean(ratios_multi):.3f}")

    plt.figure(figsize=(9, 5))
    plt.plot(Ns, single_quality, 'o-', label='Одностартовий NNA')
    plt.plot(Ns, multi_quality, 's-', label='Багатостартовий NNA')
    plt.title('Порівняння якості маршрутів (нижче — краще)')
    plt.xlabel('Кількість міст (N)')
    plt.ylabel('Відносна довжина маршруту')
    plt.legend()
    plt.grid(True)
    plt.show()


# 5. RANDOM VS NNA VS MULTI-START

def random_vs_nna_experiment(max_N: int = 200, step: int = 20, num_runs: int = 5):
    """
    Порівнює середню якість маршрутів:
      - Random Tour
      - NNA (один старт)
      - Multi-start NNA
    """
    Ns = []
    random_len = []
    nna_len = []
    multi_len = []

    print("\n Порівняння Random Tour vs NNA vs Multi-start\n")

    for N in range(10, max_N + 1, step):

        R_list = []
        N_list = []
        M_list = []

        for _ in range(num_runs):
            matrix = generate_distance_matrix(N)

            _, Lr = random_tour(matrix)
            R_list.append(Lr)

            _, Ln = nearest_neighbor_tsp(matrix)
            N_list.append(Ln)

            res_multi = multistart_nna(matrix, num_starts=min(10, N))
            Lm = res_multi["best_length"]
            M_list.append(Lm)

        Ns.append(N)
        random_len.append(np.mean(R_list))
        nna_len.append(np.mean(N_list))
        multi_len.append(np.mean(M_list))

        print(f"N={N:4d} | Random={np.mean(R_list):.1f} | NNA={np.mean(N_list):.1f} | Multi-start={np.mean(M_list):.1f}")

    plt.figure(figsize=(10, 6))
    plt.plot(Ns, random_len, 'o-', label='Random Tour')
    plt.plot(Ns, nna_len, 's-', label='Одностартовий NNA')
    plt.plot(Ns, multi_len, 'd-', label='Multi-start NNA')
    plt.title("Порівняння середньої довжини маршруту")
    plt.xlabel("Кількість міст (N)")
    plt.ylabel("Середня довжина маршруту")
    plt.grid(True)
    plt.legend()
    plt.show()



# 6. ВІЗУАЛІЗАЦІЯ ОБХОДУ ДЛЯ 5000 МІСТ

def plot_tour_circle(tour: List[int], N: int, title: str = "") -> None:
    """
    Візуалізація обходу на колі з двома масштабами:
      • зліва — весь маршрут на колі, точки пофарбовані за ходом обходу
      • справа — збільшений фрагмент маршруту (частина послідовних ребер).
    Геометрія умовна, але порядок обходу відповідає реальному туру NNA.
    """
    # координати N міст на одиничному колі
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False)
    x = np.cos(angles)
    y = np.sin(angles)

    xs = np.array([x[i] for i in tour])
    ys = np.array([y[i] for i in tour])

    progress = np.linspace(0.0, 1.0, len(tour))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

    # 1) Загальний вигляд маршруту на колі
    ax1.plot(xs, ys, linewidth=0.2, alpha=0.4)
    sc1 = ax1.scatter(xs, ys, c=progress, s=3, cmap="viridis")
    ax1.set_title(title + "\n(загальний вигляд маршруту)")
    ax1.axis("equal")
    ax1.axis("off")

    cbar = fig.colorbar(sc1, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("Хід маршруту (0 → початок, 1 → кінець)")

    # 2) Збільшений фрагмент маршруту
    segment_len = min(400, len(tour) - 1)
    start_idx = max(0, len(tour) // 2 - segment_len // 2)
    end_idx = start_idx + segment_len

    seg_xs = xs[start_idx:end_idx + 1]
    seg_ys = ys[start_idx:end_idx + 1]
    seg_progress = progress[start_idx:end_idx + 1]

    ax2.plot(seg_xs, seg_ys, linewidth=1.2, alpha=0.8)
    ax2.scatter(seg_xs, seg_ys, c=seg_progress, s=15, cmap="viridis")
    ax2.set_title(f"Збільшений фрагмент маршруту (≈{segment_len} ребер)")
    ax2.axis("equal")
    ax2.axis("off")

    fig.tight_layout()
    plt.show()


def plot_tour_spiral(tour: List[int], N: int, title: str = "") -> None:
    """
    Альтернативна візуалізація того самого обходу:
    всі N міст розташовуємо на архімедовій спіралі.
    Менше накладання ребер, краще видно структуру маршруту.
    """
    angles = np.linspace(0, 6 * np.pi, N, endpoint=False)  # ~3 оберти
    radii = np.linspace(0.1, 1.0, N)

    x = radii * np.cos(angles)
    y = radii * np.sin(angles)

    xs = np.array([x[i] for i in tour])
    ys = np.array([y[i] for i in tour])

    progress = np.linspace(0.0, 1.0, len(tour))

    plt.figure(figsize=(7, 7))
    plt.plot(xs, ys, linewidth=0.4, alpha=0.6)
    sc = plt.scatter(xs, ys, c=progress, s=4, cmap="plasma")

    plt.title(title + "\nспіральне розташування міст")
    plt.axis("equal")
    plt.axis("off")

    cbar = plt.colorbar(sc, fraction=0.046, pad=0.04)
    cbar.set_label("Хід маршруту (0 → початок, 1 → кінець)")

    plt.tight_layout()
    plt.show()


def visualize_tour_for_5000_cities():
    """
    Візуалізація обходу NNA для N=5000:
      • коло + зум-фрагмент
      • спіраль (менше накладання, краще видно структуру)
    """
    N = 5000
    print(f"\n--- Візуалізація обходу NNA для {N} міст ---")
    matrix = generate_distance_matrix(N)
    tour, length = nearest_neighbor_tsp(matrix, start_node=0)

    print(f"Довжина маршруту для N={N}: {length:.2f}")

    plot_tour_circle(
        tour,
        N,
        title=f"Обхід методом найближчого сусіда для N={N}"
    )

    plot_tour_spiral(
        tour,
        N,
        title=f"Обхід методом найближчого сусіда для N={N}"
    )



# MAIN
if __name__ == "__main__":
    
    print("--- Приклад роботи NNA (Фіксована тестова матриця 10 міст) ---")
    
    # ФІКСОВАНА СИМЕТРИЧНА МАТРИЦЯ ВІДСТАНЕЙ (10x10)
    M10_FIXED = np.array([
        [ 0, 15, 60, 45, 80, 55, 30, 70, 20, 95],
        [15,  0, 40, 70, 90, 85, 25, 50, 65, 35],
        [60, 40,  0, 50, 10, 30, 75, 20, 55, 45],
        [45, 70, 50,  0, 35, 10, 60, 90, 15, 80],
        [80, 90, 10, 35,  0, 25, 40, 15, 50, 75],
        [55, 85, 30, 10, 25,  0, 15, 70, 45, 60],
        [30, 25, 75, 60, 40, 15,  0, 10, 50, 20],
        [70, 50, 20, 90, 15, 70, 10,  0, 85, 65],
        [20, 65, 55, 15, 50, 45, 50, 85,  0, 70],
        [95, 35, 45, 80, 75, 60, 20, 65, 70,  0]
    ])
    
    tour_10_fixed, length_10_fixed = nearest_neighbor_tsp(M10_FIXED, start_node=0)
    print(f"Вхідна матриця (N=10, фіксована):\n{M10_FIXED}")
    print(f"Знайдений тур (починаючи з 0): {tour_10_fixed}")
    print(f"Загальна довжина туру: {length_10_fixed}\n")
    
    
    MAX_CITIES = 5000
    STEP_SIZE = 50
    complexity_analysis(max_N=MAX_CITIES, step=STEP_SIZE)

    quality_experiment(max_N=200, step=20)

    random_vs_nna_experiment(max_N=200, step=20)

    # Візуалізація обходу для 5000 міст
    visualize_tour_for_5000_cities()
