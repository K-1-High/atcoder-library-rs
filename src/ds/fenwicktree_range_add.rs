//! 移植元: https://maspypy.github.io/library/ds/fenwicktree/fenwicktree_range_add.hpp

use ac_library::FenwickTree;
use std::ops::{Add, AddAssign, Mul, Neg, Sub};

// region: FenwickRangeAdd
/// 区間加算・区間和を Fenwick 木 2 本で行う。遅延セグ木より数倍速く、書くのも短い。
/// 接頭辞和を `S(x) = bit1(x) * x + bit0(x)` の一次式で持ち、区間 [l, r) への +v を
/// 両端の2点の更新で表す。C++ は可換群一般(`power` を使う)だが、ここでは数(`i64`・`ModInt`)に絞った。
pub struct FenwickRangeAdd<T> {
    n: usize,
    bit0: FenwickTree<T>,
    bit1: FenwickTree<T>,
}

impl<T> FenwickRangeAdd<T>
where
    T: Copy + Default + AddAssign + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Neg<Output = T> + From<i64>,
{
    pub fn new(n: usize) -> Self {
        FenwickRangeAdd {
            n,
            bit0: FenwickTree::new(n + 1, T::default()),
            bit1: FenwickTree::new(n + 1, T::default()),
        }
    }

    pub fn from_slice(v: &[T]) -> Self {
        let mut f = Self::new(v.len());
        for (i, &x) in v.iter().enumerate() {
            f.bit0.add(i, x);
        }
        f
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// i 番目に x を足す。
    pub fn add_at(&mut self, i: usize, x: T) {
        assert!(i < self.n);
        self.bit0.add(i, x);
    }

    /// [l, r) に x を足す。
    pub fn add(&mut self, l: usize, r: usize, x: T) {
        assert!(l <= r && r <= self.n);
        let (tl, tr) = (T::from(l as i64), T::from(r as i64));
        self.bit0.add(l, -(x * tl));
        self.bit0.add(r, x * tr);
        self.bit1.add(l, x);
        self.bit1.add(r, -x);
    }

    /// [0, x) の和。
    fn prefix(&self, x: usize) -> T {
        self.bit1.accum(x) * T::from(x as i64) + self.bit0.accum(x)
    }

    /// [l, r) の和。
    pub fn sum(&self, l: usize, r: usize) -> T {
        assert!(l <= r && r <= self.n);
        self.prefix(r) - self.prefix(l)
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use ac_library::ModInt998244353 as Mint;

    #[test]
    fn matches_naive() {
        let mut s = 60601u64;
        let mut next = |m: u64| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % m) as usize
        };
        for n in [1usize, 2, 17, 100] {
            let init: Vec<i64> = (0..n).map(|_| next(100) as i64 - 50).collect();
            let mut f = FenwickRangeAdd::from_slice(&init);
            let mut g: FenwickRangeAdd<Mint> = FenwickRangeAdd::new(n);
            let mut naive = init.clone();
            let mut naive_m = vec![Mint::new(0); n];
            for _ in 0..2000 {
                let (a, b) = (next(n as u64 + 1), next(n as u64 + 1));
                let (l, r) = (a.min(b), a.max(b));
                let x = next(200) as i64 - 100;
                if next(4) == 0 {
                    let i = next(n as u64);
                    f.add_at(i, x);
                    naive[i] += x;
                } else {
                    f.add(l, r, x);
                    g.add(l, r, Mint::from(x));
                    naive[l..r].iter_mut().for_each(|v| *v += x);
                    naive_m[l..r].iter_mut().for_each(|v| *v += Mint::from(x));
                }
                let (a, b) = (next(n as u64 + 1), next(n as u64 + 1));
                let (l, r) = (a.min(b), a.max(b));
                assert_eq!(f.sum(l, r), naive[l..r].iter().sum::<i64>());
                assert_eq!(g.sum(l, r), naive_m[l..r].iter().sum::<Mint>());
            }
        }
    }
}
