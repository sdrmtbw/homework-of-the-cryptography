import numpy as np
from scipy.stats import chisquare, norm
from collections import Counter

# ------------------------------
# 1. 卡方拟合优度检验（频率检验）
# ------------------------------
def chi_square_frequency(rand_seq, N):
    """
    检验每个数字出现次数是否与均匀分布有显著差异
    """
    observed = np.bincount(rand_seq, minlength=N)
    expected = len(rand_seq) / N
    chi2, p = chisquare(observed, f_exp=[expected] * N)
    return chi2, p

# ------------------------------
# 2. 游程检验（基于中位数二分）
# ------------------------------
def runs_test(rand_seq, N):
    """
    将序列转化为0/1（>=中位数为1，否则0），计算游程数并检验
    """
    # 中位数（可改为 N//2 阈值）
    median = N // 2
    binary_seq = [1 if x >= median else 0 for x in rand_seq]
    
    # 计算游程数
    runs = 1
    for i in range(1, len(binary_seq)):
        if binary_seq[i] != binary_seq[i-1]:
            runs += 1
    
    n1 = sum(binary_seq)   # 1的个数
    n0 = len(binary_seq) - n1   # 0的个数
    
    # 游程数的期望和方差（正态近似）
    if n1 == 0 or n0 == 0:
        p = 0.0
    else:
        expected_runs = (2 * n0 * n1) / (n0 + n1) + 1
        var_runs = (2 * n0 * n1 * (2 * n0 * n1 - n0 - n1)) / ((n0 + n1)**2 * (n0 + n1 - 1))
        z = (runs - expected_runs) / np.sqrt(var_runs)
        p = 2 * (1 - norm.cdf(abs(z)))   # 双尾检验
    return runs, p

# ------------------------------
# 3. 自相关检验（滞后 d=1 到 10，取最大显著性的最小p值）
# ------------------------------
def autocorrelation_test(rand_seq, max_lag=10):
    """
    计算滞后 d 的自相关系数，检验是否显著不为0。
    返回所有滞后中的最小p值（最显著的）。
    """
    n = len(rand_seq)
    min_p = 1.0
    best_d = 0
    for d in range(1, min(max_lag, n//2)):
        # 自相关系数公式： ρ(d) = Cov(X_t, X_{t+d}) / Var
        seq1 = rand_seq[:-d]
        seq2 = rand_seq[d:]
        mean = np.mean(rand_seq)
        cov = np.sum((seq1 - mean) * (seq2 - mean)) / len(seq1)
        var = np.var(rand_seq)
        if var == 0:
            r = 0
        else:
            r = cov / var
        # 检验统计量 t = r * sqrt(n-d-2) / sqrt(1-r^2) 近似正态
        if abs(r) == 1:
            p = 0.0
        else:
            t = r * np.sqrt((n - d - 2) / (1 - r**2))
            p = 2 * (1 - norm.cdf(abs(t)))   # 双尾
        if p < min_p:
            min_p = p
            best_d = d
    return best_d, min_p

# ------------------------------
# 4. 扑克检验（Poker Test）
# 将数字映射到 0~9（取个位数），每连续 k=2 个数字组成一个模式，统计频率做卡方
# ------------------------------
def poker_test(rand_seq, k=2, base=10):
    """
    将每个数字映射到 0~base-1（如 base=10 取个位数），然后每 k 个为一组，
    统计所有可能模式（共 base^k 种）的频数，与均匀分布比较。
    """
    # 映射到 0..base-1
    mapped = [x % base for x in rand_seq]
    # 确保序列长度是 k 的整数倍
    n_groups = len(mapped) // k
    # 分组并统计模式
    patterns = []
    for i in range(n_groups):
        pattern = tuple(mapped[i*k : (i+1)*k])
        patterns.append(pattern)
    
    observed = Counter(patterns)
    total_patterns = n_groups
    expected_count = total_patterns / (base ** k)
    
    # 构造观察频数和期望频数数组（包括未出现的模式）
    all_patterns = [tuple(int_to_tuple(j, k, base)) for j in range(base**k)]
    observed_counts = [observed.get(p, 0) for p in all_patterns]
    expected_counts = [expected_count] * len(all_patterns)
    
    # 卡方检验（只保留期望>0的项，这里均为正）
    chi2, p = chisquare(observed_counts, f_exp=expected_counts)
    return chi2, p

def int_to_tuple(num, k, base):
    """将整数转为指定基数的 k 位元组"""
    digits = []
    for _ in range(k):
        digits.append(num % base)
        num //= base
    return tuple(reversed(digits))

# ------------------------------
# 5. 间隔分布卡方检验（Gap Test）
# 统计每个数值重复出现的间隔，并与理论几何分布比较
# ------------------------------
def gap_test(rand_seq, N, max_gap=200):
    """
    计算所有间隔的频数分布，并与几何分布进行卡方拟合优度检验。
    max_gap: 将大于此值的间隔合并为一个尾部区间。
    """
    last_pos = [-1] * N
    gaps = []
    for idx, val in enumerate(rand_seq):
        if last_pos[val] != -1:
            gaps.append(idx - last_pos[val])
        last_pos[val] = idx
    
    # 统计间隔频数
    gap_counter = Counter(gaps)
    # 构建观察频数数组（1 到 max_gap-1，以及 >=max_gap）
    observed = []
    for g in range(1, max_gap):
        observed.append(gap_counter.get(g, 0))
    observed.append(sum(gap_counter[g] for g in gap_counter if g >= max_gap))
    
    # 理论几何分布概率 P(gap = k) = (1/N)*(1-1/N)^(k-1)
    p_geom = [(1/N) * ((1 - 1/N)**(k-1)) for k in range(1, max_gap)]
    p_tail = (1 - 1/N)**(max_gap-1)   # 间隔 >= max_gap 的概率
    p_geom.append(p_tail)
    
    total_gaps = len(gaps)
    expected = [p * total_gaps for p in p_geom]
    
    # 合并期望频数<5的尾部（如果必要）
    # 简单起见，如果某期望频数<5，可合并，这里假设样本足够大，期望均>=5
    # 进行卡方检验
    chi2, p = chisquare(observed, f_exp=expected)
    return chi2, p
