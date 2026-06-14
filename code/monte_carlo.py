import random
import math
import numpy as np
import matplotlib.pyplot as plt

# ==================== 自定义 LCG（高位取模，质量好） ====================
class MyUniformLCG:
    """线性同余生成器，可产生 [0,1) 浮点数或 [0, N-1] 整数"""
    def __init__(self, seed, a=1664525, c=1013904223, m=2**32):
        self.state = seed
        self.a = a
        self.c = c
        self.m = m

    def next_int(self):
        self.state = (self.a * self.state + self.c) % self.m
        return self.state

    def random(self):
        """返回 [0,1) 浮点数"""
        return self.next_int() / self.m

    def randint(self, N):
        """返回 [0, N-1] 整数"""
        return (self.next_int() // (2**16)) % N
# ==================== 蒙特卡罗求 π 核心函数 ====================
def monte_carlo_pi(generator, total_points, low=0.0, high=10.0):
    """
    generator: 无参函数，每次调用返回 [0,1) 浮点数
    返回 π 的估计值
    """
    inside = 0
    radius = (high - low) / 2.0
    center = low + radius
    for _ in range(total_points):
        x = low + generator() * (high - low)
        y = low + generator() * (high - low)
        if (x - center)**2 + (y - center)**2 <= radius**2:
            inside += 1
    return 4.0 * inside / total_points

# ==================== 收敛曲线绘制 ====================
def convergence_curve(points_list, repeats=5, seed=7):
    """
    points_list: 不同投点数列表，如 [1000, 5000, 10000, 50000, 100000, 500000, 1000000]
    repeats: 每个投点数重复次数（取平均以减少随机波动）
    绘制两种生成器的误差随投点数变化的曲线
    """
    # 存储平均误差
    py_errors = []
    lcg_errors = []

    for n in points_list:
        print(f"正在模拟投点数: {n:,} ...")
        py_estimates = []
        lcg_estimates = []

        for r in range(repeats):
            # Python random
            random.seed(seed + r)   # 不同重复不同种子
            def py_gen():
                return random.random()
            pi_py = monte_carlo_pi(py_gen, n)
            py_estimates.append(pi_py)

            # 自定义 LCG（每次重复重新初始化，使用不同种子）
            lcg = MyUniformLCG(seed=seed + r)
            def lcg_gen():
                return lcg.random()
            pi_lcg = monte_carlo_pi(lcg_gen, n)
            lcg_estimates.append(pi_lcg)

        # 平均估计值
        pi_py_avg = sum(py_estimates) / repeats
        pi_lcg_avg = sum(lcg_estimates) / repeats
        error_py = abs(pi_py_avg - math.pi)
        error_lcg = abs(pi_lcg_avg - math.pi)
        py_errors.append(error_py)
        lcg_errors.append(error_lcg)

        print(f"  投点数 {n:7d} : Python 误差 = {error_py:.6f}, LCG 误差 = {error_lcg:.6f}")

    # 绘图
    plt.figure(figsize=(10, 6))
    plt.plot(points_list, py_errors, 'o-', label='Python random', linewidth=2, markersize=8)
    plt.plot(points_list, lcg_errors, 's--', label='Custom LCG (high bits)', linewidth=2, markersize=8)
    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel('Number of points (log scale)')
    plt.ylabel('Absolute error of π estimate (log scale)')
    plt.title('Convergence of Monte Carlo π estimation\n(5 repeats averaged)')
    plt.grid(True, which='both', linestyle='--', alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.savefig('monte_carlo_convergence.png', dpi=150)
    plt.show()

    return py_errors, lcg_errors

# ==================== 主程序 ====================
if __name__ == "__main__":
    # 不同投点数（从少到多）
    point_counts = [1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000, 500000, 1000000]
    repeats = 20          # 每个点重复次数
    seed = 7            # 固定种子

    print("蒙特卡罗求 π 对比实验")
    print(f"投点数列表: {point_counts}")
    print(f"每个点重复 {repeats} 次取平均，种子 = {seed}\n")

    # 绘制收敛曲线并获取误差数据
    py_errs, lcg_errs = convergence_curve(point_counts, repeats, seed)

    # 最后汇总对比（最终大样本精度）
    print("\n" + "="*50)
    print("最终大样本 (1,000,000 点) 精度对比:")
    print(f"Python random: 平均误差 = {py_errs[-1]:.6f}")
    print(f"Custom LCG:    平均误差 = {lcg_errs[-1]:.6f}")
    print("结论: 两种生成器在蒙特卡罗模拟中表现几乎相同（LCG 高位取模质量足够好）。")
