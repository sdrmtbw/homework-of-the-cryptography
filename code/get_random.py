import random

# ==================== 自定义 LCG（高位版） ====================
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

# ==================== 生成比特序列函数 ====================
def generate_bits(rng_func, bit_length, file_path):
    """
    rng_func: 返回 [0,1) 浮点数的无参函数
    bit_length: 需要生成的比特数
    file_path: 保存的文件路径（文本文件，每行一个比特）
    """
    with open(file_path, 'w') as f:
        for _ in range(bit_length):
            bit = '1' if rng_func() > 0.5 else '0'
            f.write(bit + '\n')
    print(f"已生成 {bit_length} 比特 → {file_path}")

# ==================== 参数 ====================
BIT_LENGTH = 1_000_000   # 1,000,000 bits
SEED = 7

# ---- Python random ----
random.seed(SEED)
generate_bits(random.random, BIT_LENGTH, "python_random_bits.txt")

# ---- 自定义 LCG ----
lcg = MyUniformLCG(seed=SEED)
generate_bits(lcg.random, BIT_LENGTH, "my_lcg_bits.txt")