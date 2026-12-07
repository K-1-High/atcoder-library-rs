//! 移植元: https://maspypy.github.io/library/string/rolling_hash.hpp

use crate::modint::modint61::ModInt61;
use std::time::{SystemTime, UNIX_EPOCH};

// region: StringRollingHash requires=ModInt61
/// mod 2^61 - 1 のローリングハッシュ。基数は時刻から作る乱数(狙い撃ちの反例を避ける)。
/// `build(s)` で接頭辞のハッシュ列を作り、`query(&h, l, r)` で s[l..r) のハッシュを O(1) で返す。
pub struct RollingHash {
    base: ModInt61,
    power: Vec<ModInt61>,
}

impl Default for RollingHash {
    fn default() -> Self {
        Self::new()
    }
}

impl RollingHash {
    pub fn new() -> Self {
        let t = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos() as u64;
        let mut x = t ^ 0x9E37_79B9_7F4A_7C15;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        Self::with_base(ModInt61::new(x % ((1 << 61) - 2) + 1))
    }

    pub fn with_base(base: ModInt61) -> Self {
        Self {
            base,
            power: vec![ModInt61::new(1)],
        }
    }

    /// 冪の表を n 乗まで伸ばす。`build` が呼ぶので、query / combine / lcp を &self で呼べる。
    fn expand(&mut self, n: usize) {
        while self.power.len() <= n {
            let p = *self.power.last().unwrap() * self.base;
            self.power.push(p);
        }
    }

    /// 接頭辞のハッシュ列を作り、冪の表も s.len() 乗まで作っておく。
    /// 以降 query / combine / lcp は &self で呼べる(クロージャの中で借用に詰まらない)。
    /// 表の長さを超える長さの query / combine は panic するので、長い文字列は先に build しておく。
    pub fn build<T: Copy + Into<u64>>(&mut self, s: &[T]) -> Vec<ModInt61> {
        self.expand(s.len());
        let mut h = vec![ModInt61::new(0); s.len() + 1];
        for (i, &c) in s.iter().enumerate() {
            h[i + 1] = h[i] * self.base + ModInt61::new(c.into());
        }
        h
    }

    pub fn eval<T: Copy + Into<u64>>(&self, s: &[T]) -> ModInt61 {
        s.iter()
            .fold(ModInt61::new(0), |x, &c| x * self.base + ModInt61::new(c.into()))
    }

    pub fn query(&self, h: &[ModInt61], l: usize, r: usize) -> ModInt61 {
        h[r] - h[l] * self.power[r - l]
    }

    /// 文字列 A のハッシュ h1 と長さ len2 の文字列 B のハッシュ h2 から、A + B のハッシュ。
    pub fn combine(&self, h1: ModInt61, h2: ModInt61, len2: usize) -> ModInt61 {
        h1 * self.power[len2] + h2
    }

    /// a[l1..r1) と b[l2..r2) の最長共通接頭辞の長さ(二分探索)。
    pub fn lcp(&self, a: &[ModInt61], l1: usize, r1: usize, b: &[ModInt61], l2: usize, r2: usize) -> usize {
        let (mut lo, mut hi) = (0, (r1 - l1).min(r2 - l2) + 1);
        while hi - lo > 1 {
            let m = (lo + hi) / 2;
            if self.query(a, l1, l1 + m) == self.query(b, l2, l2 + m) {
                lo = m;
            } else {
                hi = m;
            }
        }
        lo
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    #[test]
    fn naive() {
        let mut rh = RollingHash::new();
        for _ in 0..200 {
            let n = 1 + rng(20) as usize;
            let s: Vec<u8> = (0..n).map(|_| b'a' + rng(2) as u8).collect();
            let h = rh.build(&s);
            for _ in 0..20 {
                let (l1, l2) = (rng(n as u64) as usize, rng(n as u64) as usize);
                let (r1, r2) = (
                    l1 + rng((n - l1) as u64 + 1) as usize,
                    l2 + rng((n - l2) as u64 + 1) as usize,
                );
                assert_eq!(rh.query(&h, l1, r1) == rh.query(&h, l2, r2), s[l1..r1] == s[l2..r2]);
                let lcp = s[l1..r1].iter().zip(&s[l2..r2]).take_while(|(a, b)| a == b).count();
                assert_eq!(rh.lcp(&h, l1, r1, &h, l2, r2), lcp);
                let (a, b) = (rh.query(&h, l1, r1), rh.query(&h, l2, r2));
                let cat: Vec<u8> = [&s[l1..r1], &s[l2..r2]].concat();
                assert_eq!(rh.combine(a, b, r2 - l2), rh.eval(&cat));
            }
            // &self だけで、クロージャの中から比較できる
            let same = |l1: usize, l2: usize, k: usize| rh.query(&h, l1, l1 + k) == rh.query(&h, l2, l2 + k);
            assert!(same(0, 0, n));
        }
    }

    #[test]
    fn build_after_build_keeps_power() {
        let mut rh = RollingHash::new();
        let long = rh.build(&[1u8; 30]);
        let short = rh.build(&[1u8; 5]);
        assert_eq!(rh.query(&long, 3, 8), rh.query(&short, 0, 5));
    }
}
