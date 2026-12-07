//! 移植元: https://maspypy.github.io/library/ds/bit_vector.hpp

// region: BitVector
/// 0/1 の列に対して「[0, k) にある 1 の個数」を O(1) で答える(rank)。wavelet matrix の部品。
/// 64 ビットごとに、そのブロックより前の 1 の個数を持っておき、ブロック内は popcount で数える。
/// `set` をすべて終えてから `build` を呼ぶ。
pub struct BitVector {
    dat: Vec<(u64, u32)>,
}

impl BitVector {
    pub fn new(n: usize) -> Self {
        // 末尾に1ブロック余分に持ち、count_prefix(n) で範囲外を読まないようにする
        BitVector {
            dat: vec![(0, 0); (n + 127) >> 6],
        }
    }

    pub fn set(&mut self, i: usize) {
        self.dat[i >> 6].0 |= 1 << (i & 63);
    }

    pub fn build(&mut self) {
        for i in 0..self.dat.len() - 1 {
            self.dat[i + 1].1 = self.dat[i].1 + self.dat[i].0.count_ones();
        }
    }

    pub fn get(&self, i: usize) -> bool {
        self.dat[i >> 6].0 & (1 << (i & 63)) != 0
    }

    /// [0, k) にある 1 の個数
    pub fn count_prefix(&self, k: usize) -> usize {
        let (a, b) = self.dat[k >> 6];
        b as usize + (a & ((1u64 << (k & 63)) - 1)).count_ones() as usize
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_naive() {
        let mut s = 2463534242u64;
        for n in [0usize, 1, 63, 64, 65, 200] {
            let bits: Vec<bool> = (0..n)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    s % 3 == 0
                })
                .collect();
            let mut bv = BitVector::new(n);
            for i in 0..n {
                if bits[i] {
                    bv.set(i);
                }
            }
            bv.build();
            for k in 0..=n {
                assert_eq!(bv.count_prefix(k), bits[..k].iter().filter(|&&b| b).count());
            }
            for i in 0..n {
                assert_eq!(bv.get(i), bits[i]);
            }
        }
    }
}
