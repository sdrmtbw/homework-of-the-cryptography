import random
import math
import numpy as np
from scipy.stats import kstest, norm
import random_tests as rt          # 导入已有的五个检验函数

# ==================== 1. 自定义均匀生成器（LCG）====================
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

# ==================== 2. 自定义正态生成器（Box‑Muller，基于 LCG）====================
class MyNormal:
    """使用 Box‑Muller 变换生成正态分布随机数，基于给定的 LCG"""
    def __init__(self, lcg, mu=0.0, sigma=1.0):
        self.lcg = lcg          # MyUniformLCG 实例
        self.mu = mu
        self.sigma = sigma

    def generate_float(self):
        """生成一个正态分布浮点数"""
        u1 = self.lcg.random()
        u2 = self.lcg.random()
        if u1 == 0:            # 避免 log(0)
            u1 = 1e-12
        z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
        return self.mu + self.sigma * z

    def generate_float_sequence(self, length):
        return [self.generate_float() for _ in range(length)]

    def generate_int_sequence(self, length, N, mu=None, sigma=None):
        """生成 [0, N-1] 范围内的整数序列（正态分布映射）"""
        if mu is None:
            mu = (N-1) / 2.0
        if sigma is None:
            sigma = (N-1) / 6.0
        old_mu, old_sigma = self.mu, self.sigma
        self.mu, self.sigma = mu, sigma
        values = []
        for _ in range(length):
            x = self.generate_float()
            x_int = int(round(x))
            x_int = max(0, min(N-1, x_int))
            values.append(x_int)
        self.mu, self.sigma = old_mu, old_sigma
        return values

# ==================== 主程序 ====================
if __name__ == "__main__":
    N = 100          # 整数范围 [0, N-1]
    M = 500000       # 样本量
    SEED = 7

    print(f"参数：N={N}, M={M}, 随机种子={SEED}\n")

    # ---------- 2.1 Python random.randint（基准） ----------
    random.seed(SEED)
    py_seq = [random.randint(0, N-1) for _ in range(M)]
    print("============ Python random.randint ============")
    chi2_f, p_f = rt.chi_square_frequency(py_seq, N)
    print(f"1. 卡方频率检验: χ² = {chi2_f:.2f}, p = {p_f:.6f} -> {'通过' if p_f > 0.05 else '未通过'}")
    runs, p_runs = rt.runs_test(py_seq, N)
    print(f"2. 游程检验: 游程数 = {runs}, p = {p_runs:.6f} -> {'通过' if p_runs > 0.05 else '未通过'}")
    lag, p_auto = rt.autocorrelation_test(py_seq)
    print(f"3. 自相关检验: 最显著滞后 = {lag}, p = {p_auto:.6f} -> {'通过' if p_auto > 0.05 else '未通过'}")
    chi2_poker, p_poker = rt.poker_test(py_seq, k=2, base=10)
    print(f"4. 扑克检验: χ² = {chi2_poker:.2f}, p = {p_poker:.6f} -> {'通过' if p_poker > 0.05 else '未通过'}")
    chi2_gap, p_gap = rt.gap_test(py_seq, N)
    print(f"5. 间隔分布检验: χ² = {chi2_gap:.2f}, p = {p_gap:.6f} -> {'通过' if p_gap > 0.05 else '未通过'}")

    # ---------- 2.2 自定义均匀 LCG ----------
    lcg = MyUniformLCG(seed=SEED)
    lcg_seq = [lcg.randint(N) for _ in range(M)]
    print("\n============ 自定义均匀生成器 (LCG) ============")
    chi2_f, p_f = rt.chi_square_frequency(lcg_seq, N)
    print(f"1. 卡方频率检验: χ² = {chi2_f:.2f}, p = {p_f:.6f} -> {'通过' if p_f > 0.05 else '未通过'}")
    runs, p_runs = rt.runs_test(lcg_seq, N)
    print(f"2. 游程检验: 游程数 = {runs}, p = {p_runs:.6f} -> {'通过' if p_runs > 0.05 else '未通过'}")
    lag, p_auto = rt.autocorrelation_test(lcg_seq)
    print(f"3. 自相关检验: 最显著滞后 = {lag}, p = {p_auto:.6f} -> {'通过' if p_auto > 0.05 else '未通过'}")
    chi2_poker, p_poker = rt.poker_test(lcg_seq, k=2, base=10)
    print(f"4. 扑克检验: χ² = {chi2_poker:.2f}, p = {p_poker:.6f} -> {'通过' if p_poker > 0.05 else '未通过'}")
    chi2_gap, p_gap = rt.gap_test(lcg_seq, N)
    print(f"5. 间隔分布检验: χ² = {chi2_gap:.2f}, p = {p_gap:.6f} -> {'通过' if p_gap > 0.05 else '未通过'}")

    # ---------- 2.3 自定义正态分布（映射到 [0, N-1] 整数） ----------
    lcg_norm = MyUniformLCG(seed=SEED)      # 重新初始化，保证独立
    norm_gen = MyNormal(lcg_norm)
    norm_int_seq = norm_gen.generate_int_sequence(M, N)
    print("\n============ 自定义正态分布 (映射到整数 [0,99]) ============")
    chi2_f, p_f = rt.chi_square_frequency(norm_int_seq, N)
    print(f"1. 卡方频率检验: χ² = {chi2_f:.2f}, p = {p_f:.6f} -> {'通过' if p_f > 0.05 else '未通过'}")
    runs, p_runs = rt.runs_test(norm_int_seq, N)
    print(f"2. 游程检验: 游程数 = {runs}, p = {p_runs:.6f} -> {'通过' if p_runs > 0.05 else '未通过'}")
    lag, p_auto = rt.autocorrelation_test(norm_int_seq)
    print(f"3. 自相关检验: 最显著滞后 = {lag}, p = {p_auto:.6f} -> {'通过' if p_auto > 0.05 else '未通过'}")
    chi2_poker, p_poker = rt.poker_test(norm_int_seq, k=2, base=10)
    print(f"4. 扑克检验: χ² = {chi2_poker:.2f}, p = {p_poker:.6f} -> {'通过' if p_poker > 0.05 else '未通过'}")
    chi2_gap, p_gap = rt.gap_test(norm_int_seq, N)
    print(f"5. 间隔分布检验: χ² = {chi2_gap:.2f}, p = {p_gap:.6f} -> {'通过' if p_gap > 0.05 else '未通过'}")

    # ---------- 2.4 正态分布特性检测（对原始浮点数据做 KS 检验） ----------
    lcg_ks = MyUniformLCG(seed=SEED+1)      # 新种子，避免复用状态
    norm_gen_ks = MyNormal(lcg_ks, mu=0.0, sigma=1.0)
    norm_floats = norm_gen_ks.generate_float_sequence(10000)   # 1 万个浮点数
    ks_stat, ks_p = kstest(norm_floats, 'norm')
    print("\n============ 正态分布特性检测（原始浮点样本，标准正态） ============")
    print(f"Kolmogorov-Smirnov 检验: 统计量 = {ks_stat:.6f}, p = {ks_p:.6f} -> {'符合正态分布' if ks_p > 0.05 else '不符合正态分布'}")
    print(f"样本均值 = {np.mean(norm_floats):.6f}, 样本标准差 = {np.std(norm_floats):.6f}")