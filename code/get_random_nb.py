import random

# ==================== 改进的非线性 LCG ====================
class NonLinearLCG:
    def __init__(self, seed=42, a=1664525, c=1013904223, m=2**32):
        self.state = seed & 0xFFFFFFFF
        self.a = a
        self.c = c
        self.m = m

    def next_int(self):
        self.state = (self.a * self.state + self.c) % self.m
        return self.state

    def random(self):
        x = self.next_int()
        x = x ^ (x >> 17)
        x = (x * 0x9E3779B9) & 0xFFFFFFFF
        x = x ^ (x >> 11)
        x = (x * 0x85EBCA6B) & 0xFFFFFFFF
        x = x ^ (x >> 16)
        return x / (2**32)

    def random_bit(self):
        # 修正：先将浮点数转为整数再位移
        return int(self.random() * (2**32)) >> 31

    def generate_bits_file(self, bit_length, filename):
        with open(filename, 'w') as f:
            for _ in range(bit_length):
                bit = '1' if self.random_bit() else '0'
                f.write(bit + '\n')
        print(f"Generated {bit_length} bits -> {filename}")


# ==================== 使用示例 ====================
if __name__ == "__main__":
    BIT_LEN = 1_000_000   # 1 million bits
    SEED = 7

    # 生成改进 LCG 的比特文件
    nlcg = NonLinearLCG(seed=SEED)
    nlcg.generate_bits_file(BIT_LEN, "nlcg_bits.txt")
