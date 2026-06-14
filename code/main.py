import random
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict
import random_tests as rt
plt.rcParams['font.sans-serif'] = ['SimHei']        # 使用黑体显示中文
plt.rcParams['axes.unicode_minus'] = False          # 解决负号 '-' 显示为方块的问题
# ==================== 参数设置 ====================
N = 100               # 随机数范围 [0, N-1]
M = 500000            # 生成的随机数总个数（样本量）

# ==================== 1. 生成随机数序列 ====================
# 使用 Python 最常用的 random.randint
random.seed(7)       # 固定种子，以便结果可复现
rand_seq = [random.randint(0, N-1) for _ in range(M)]

# ==================== 2. 统计每个数的出现概率 ====================
freq = [0] * N
for num in rand_seq:
    freq[num] += 1

prob = [f / M for f in freq]

print("=" * 60)
print(f"随机数范围: [0, {N-1}], 样本量: {M}")
print("每个数的出现概率（前20个展示）:")
for i in range(min(20, N)):
    print(f"  {i:3d}: {prob[i]:.6f}  ({freq[i]} 次)")
print("  ...")
print(f"理论均匀概率: {1/N:.6f}")
print("=" * 60)

# 可选：绘制频率分布直方图
plt.figure(figsize=(12, 5))
plt.bar(range(N), freq, width=1.0, edgecolor='black', linewidth=0.2)
plt.xlabel("随机数值")
plt.ylabel("出现次数")
plt.title(f"随机数频率分布 (N={N}, M={M})")
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()

# ==================== 3. 统计重复出现的间隔分布 ====================
# 记录每个数值上一次出现的位置（索引），-1 表示从未出现
last_pos = [-1] * N
# 存储每个数值的间隔列表（可选，为了节省内存，直接统计间隔频数）
# 但我们使用字典统计间隔长度出现的次数
interval_counter = defaultdict(int)

# 遍历序列，记录间隔
for idx, val in enumerate(rand_seq):
    if last_pos[val] != -1:
        gap = idx - last_pos[val]   # 间隔步数
        interval_counter[gap] += 1
    last_pos[val] = idx

# 间隔分布统计结果：按间隔长度排序并打印前若干项
sorted_intervals = sorted(interval_counter.items())

print("\n重复出现间隔分布（前30个间隔长度）:")
print("间隔长度 : 出现次数")
for gap, cnt in sorted_intervals[:30]:
    print(f"{gap:6d} : {cnt:8d}")

# 理论上，均匀独立随机数的间隔服从几何分布：P(gap = k) = (1/N)*(1-1/N)^(k-1)
# 我们可以画出实际分布与理论分布对比图
# 为了绘图，取间隔长度范围从1到最大实际间隔（或限制到200）
max_gap_plot = min(200, max(sorted_intervals, key=lambda x: x[0])[0])
theory_prob = [(1/N) * ((1 - 1/N) ** (k-1)) for k in range(1, max_gap_plot+1)]
theory_counts = [p * M for p in theory_prob]   # 理论期望出现次数（注意：总的间隔次数 ≈ M - 每个值的首次出现次数，但近似用M即可）

# 实际间隔次数（只取1~max_gap_plot）
actual_counts = [interval_counter.get(k, 0) for k in range(1, max_gap_plot+1)]

plt.figure(figsize=(12, 6))
plt.bar(range(1, max_gap_plot+1), actual_counts, width=0.8, label='实际间隔频数', alpha=0.7)
plt.plot(range(1, max_gap_plot+1), theory_counts, 'r-', label='理论几何分布期望频数', linewidth=2)
plt.xlabel("间隔长度 (步数)")
plt.ylabel("频数")
plt.title(f"随机数重复间隔分布对比 (N={N})")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

# 可选：打印间隔分布的基本统计信息
total_intervals = sum(interval_counter.values())
print(f"\n总间隔数量: {total_intervals} (除去每个数值第一次出现)")
print(f"平均间隔: {sum(k*cnt for k,cnt in interval_counter.items())/total_intervals:.2f}")
print(f"理论平均间隔: {N:.2f} (对于均匀独立随机数)")

chi2_f, p_f = rt.chi_square_frequency(rand_seq, N)
print(f"1. 卡方频率检验: χ² = {chi2_f:.2f}, p = {p_f:.6f} -> {'通过' if p_f > 0.05 else '未通过'}")
    
# 2. 游程检验
runs, p_runs = rt.runs_test(rand_seq, N)
print(f"2. 游程检验: 游程数 = {runs}, p = {p_runs:.6f} -> {'通过' if p_runs > 0.05 else '未通过'}")

# 3. 自相关检验
lag, p_auto = rt.autocorrelation_test(rand_seq)
print(f"3. 自相关检验: 最显著滞后 = {lag}, p = {p_auto:.6f} -> {'通过' if p_auto > 0.05 else '未通过'}")

# 4. 扑克检验
chi2_poker, p_poker = rt.poker_test(rand_seq, k=2, base=10)
print(f"4. 扑克检验: χ² = {chi2_poker:.2f}, p = {p_poker:.6f} -> {'通过' if p_poker > 0.05 else '未通过'}")

# 5. 间隔分布卡方检验
chi2_gap, p_gap = rt.gap_test(rand_seq, N)
print(f"5. 间隔分布检验: χ² = {chi2_gap:.2f}, p = {p_gap:.6f} -> {'通过' if p_gap > 0.05 else '未通过'}")