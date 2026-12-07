//! 移植元: https://maspypy.github.io/library/ds/segtree/range_assignment_segtree.hpp

use crate::ds::fastset::FastSet;
use ac_library::{Monoid, Segtree};

// region: RangeAssignmentSegtree requires=FastSet,MonoidPow
/// 区間 [l, r) を同じ値 x で塗る `assign` と、区間の積 `prod` を O(log n) 償却で行う。
/// 同じ値が続く塊の左端を `FastSet` で持ち、セグ木には塊の左端に「x を塊の長さ回掛けたもの」を置く。
/// 遅延セグ木と違い、作用(代入)を合成するための型が要らず、x^k は繰り返し二乗で求める。
pub struct RangeAssignmentSegtree<M: Monoid> {
    n: usize,
    seg: Segtree<M>,
    cut: FastSet,
    dat: Vec<M::S>,
}

impl<M: Monoid> RangeAssignmentSegtree<M> {
    pub fn new(v: Vec<M::S>) -> Self {
        let n = v.len();
        let mut cut = FastSet::new(n + 1);
        (0..=n).for_each(|i| cut.insert(i));
        Self {
            n,
            seg: Segtree::from(v.clone()),
            cut,
            dat: v,
        }
    }

    pub fn prod(&self, l: usize, r: usize) -> M::S {
        if l == r {
            return M::identity();
        }
        let a = self.cut.prev(l).unwrap();
        let c = self.cut.prev(r - 1).unwrap();
        if a == c {
            return monoid_pow::<M>(&self.dat[a], r - l);
        }
        let b = self.cut.next(l + 1).unwrap();
        let x = monoid_pow::<M>(&self.dat[a], b - l);
        let y = self.seg.prod(b..c);
        let z = monoid_pow::<M>(&self.dat[c], r - c);
        M::binary_operation(&M::binary_operation(&x, &y), &z)
    }

    pub fn all_prod(&self) -> M::S {
        self.seg.all_prod()
    }

    pub fn assign(&mut self, l: usize, r: usize, x: M::S) {
        if l == r {
            return;
        }
        let a = self.cut.prev(l).unwrap();
        let b = self.cut.next(r).unwrap();
        if a < l {
            // 左にはみ出す塊を [a, l) に縮める
            self.seg.set(a, monoid_pow::<M>(&self.dat[a], l - a));
        }
        if r < b {
            // 右にはみ出す塊を [r, b) として切り出す
            let y = self.dat[self.cut.prev(r).unwrap()].clone();
            self.seg.set(r, monoid_pow::<M>(&y, b - r));
            self.dat[r] = y;
            self.cut.insert(r);
        }
        let inner: Vec<usize> = self.cut.range(l + 1, r).collect();
        for i in inner {
            self.seg.set(i, M::identity());
            self.cut.remove(i);
        }
        self.seg.set(l, monoid_pow::<M>(&x, r - l));
        self.dat[l] = x;
        self.cut.insert(l);
    }

    pub fn get_all(&self) -> Vec<M::S> {
        let mut out = Vec::with_capacity(self.n);
        let mut p = 0;
        while p < self.n {
            let q = self.cut.next(p + 1).unwrap();
            out.extend(std::iter::repeat_n(self.dat[p].clone(), q - p));
            p = q;
        }
        out
    }
}
// endregion

// region: MonoidPow
/// x を k 回掛けた積(繰り返し二乗)。O(log k) 回の演算。
/// Segtree 無しで Affine の k 回合成や行列のべき乗を書くときに、二分累乗を手書きせずに済む。
pub fn monoid_pow<M: Monoid>(x: &M::S, mut k: usize) -> M::S {
    let (mut res, mut x) = (M::identity(), x.clone());
    while k > 0 {
        if k & 1 == 1 {
            res = M::binary_operation(&res, &x);
        }
        x = M::binary_operation(&x, &x);
        k >>= 1;
    }
    res
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;
    use ac_library::Additive;

    #[test]
    fn monoid_pow_naive() {
        use crate::alg::monoid::Affine;
        for k in 0..20usize {
            let f = (rng(5) as i64 - 2, rng(5) as i64 - 2);
            let mut naive = Affine::<i64>::identity();
            for _ in 0..k {
                naive = Affine::<i64>::binary_operation(&naive, &f);
            }
            assert_eq!(monoid_pow::<Affine<i64>>(&f, k), naive);
            assert_eq!(monoid_pow::<Additive<i64>>(&f.0, k), f.0 * k as i64);
        }
    }

    #[test]
    fn naive() {
        for n in [1, 2, 10, 40] {
            let mut a: Vec<i64> = (0..n).map(|_| rng(10) as i64).collect();
            let mut s = RangeAssignmentSegtree::<Additive<i64>>::new(a.clone());
            for _ in 0..500 {
                let (x, y) = (rng(n as u64 + 1) as usize, rng(n as u64 + 1) as usize);
                let (l, r) = (x.min(y), x.max(y));
                if rng(2) == 0 {
                    let v = rng(10) as i64;
                    s.assign(l, r, v);
                    a[l..r].iter_mut().for_each(|e| *e = v);
                } else {
                    assert_eq!(s.prod(l, r), a[l..r].iter().sum::<i64>());
                }
                assert_eq!(s.all_prod(), a.iter().sum::<i64>());
                assert_eq!(s.get_all(), a);
            }
        }
    }
}
