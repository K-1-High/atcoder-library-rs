//! 移植元: https://maspypy.github.io/library/ds/sparse_table/sparse_table.hpp
//!         https://maspypy.github.io/library/ds/sparse_table/disjoint_sparse_table.hpp
//!         https://maspypy.github.io/library/ds/static_range_product.hpp

use ac_library::Monoid;

// region: SparseTable
/// 書き換えの無い列の区間積を O(1) で答える。ただし演算が冪等(`x * x = x`)であること
/// (min・max・gcd・and・or)。長さ 2^k の区間の積を全部持ち、[l, r) を重なってよい2区間で覆う。
pub struct SparseTable<M: Monoid> {
    dat: Vec<Vec<M::S>>,
}

impl<M: Monoid> From<Vec<M::S>> for SparseTable<M> {
    fn from(v: Vec<M::S>) -> Self {
        let mut dat = vec![v];
        let mut k = 0;
        while (2usize << k) <= dat[0].len() {
            let prev = &dat[k];
            let next: Vec<M::S> = (0..prev.len() - (1 << k))
                .map(|j| M::binary_operation(&prev[j], &prev[j + (1 << k)]))
                .collect();
            dat.push(next);
            k += 1;
        }
        SparseTable { dat }
    }
}

impl<M: Monoid> SparseTable<M> {
    pub fn len(&self) -> usize {
        self.dat[0].len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// [l, r) の積。
    pub fn prod(&self, l: usize, r: usize) -> M::S {
        assert!(l <= r && r <= self.len());
        if l == r {
            return M::identity();
        }
        let k = (r - l).ilog2() as usize;
        M::binary_operation(&self.dat[k][l], &self.dat[k][r - (1 << k)])
    }

    /// `check(prod(l, r))` が true である最大の r。check は単位元で true、r について単調であること。
    pub fn max_right(&self, l: usize, check: impl Fn(&M::S) -> bool) -> usize {
        assert!(l <= self.len() && check(&M::identity()));
        let (mut ok, mut ng) = (l, self.len() + 1);
        while ok + 1 < ng {
            let k = (ok + ng) / 2;
            if check(&self.prod(l, k)) {
                ok = k;
            } else {
                ng = k;
            }
        }
        ok
    }

    /// `check(prod(l, r))` が true である最小の l。
    pub fn min_left(&self, r: usize, check: impl Fn(&M::S) -> bool) -> usize {
        assert!(r <= self.len() && check(&M::identity()));
        // ok は true と分かっている l、ng + 1 が探索の下限
        let (mut ok, mut ng) = (r as isize, -1isize);
        while ng + 1 < ok {
            let k = (ok + ng) / 2;
            if check(&self.prod(k as usize, r)) {
                ok = k;
            } else {
                ng = k;
            }
        }
        ok as usize
    }
}
// endregion

// region: DisjointSparseTable
/// 書き換えの無い列の区間積を O(1) で答える。任意のモノイドでよい(冪等でなくてよい)。
/// 各段 i で列を長さ 2^(i+1) のブロックに分け、ブロックの中央から左右へ累積した積を持つ。
/// [l, r-1] が初めて別の半分に分かれる段(`l ^ (r-1)` の最上位ビット)を見れば、左の累積と右の累積の積になる。
pub struct DisjointSparseTable<M: Monoid> {
    dat: Vec<Vec<M::S>>,
}

impl<M: Monoid> From<Vec<M::S>> for DisjointSparseTable<M> {
    fn from(v: Vec<M::S>) -> Self {
        let n = v.len();
        let log = n.next_power_of_two().trailing_zeros().max(1) as usize;
        let mut dat = vec![v];
        for i in 1..log {
            let mut v = dat[0].clone();
            let b = 1 << i;
            let mut m = b;
            while m <= n {
                let (lo, hi) = (m - b, n.min(m + b));
                for j in (lo + 1..m).rev() {
                    v[j - 1] = M::binary_operation(&v[j - 1], &v[j]);
                }
                for j in m..hi.saturating_sub(1) {
                    v[j + 1] = M::binary_operation(&v[j], &v[j + 1]);
                }
                m += 2 * b;
            }
            dat.push(v);
        }
        DisjointSparseTable { dat }
    }
}

impl<M: Monoid> DisjointSparseTable<M> {
    pub fn len(&self) -> usize {
        self.dat[0].len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// [l, r) の積。
    pub fn prod(&self, l: usize, r: usize) -> M::S {
        assert!(l <= r && r <= self.len());
        if l == r {
            return M::identity();
        }
        let r = r - 1;
        if l == r {
            return self.dat[0][l].clone();
        }
        let k = (l ^ r).ilog2() as usize;
        M::binary_operation(&self.dat[k][l], &self.dat[k][r])
    }

    /// `check(prod(l, r))` が true である最大の r。check は単位元で true、r について単調であること。
    pub fn max_right(&self, l: usize, check: impl Fn(&M::S) -> bool) -> usize {
        assert!(l <= self.len() && check(&M::identity()));
        let (mut ok, mut ng) = (l, self.len() + 1);
        while ok + 1 < ng {
            let k = (ok + ng) / 2;
            if check(&self.prod(l, k)) {
                ok = k;
            } else {
                ng = k;
            }
        }
        ok
    }

    /// `check(prod(l, r))` が true である最小の l。
    pub fn min_left(&self, r: usize, check: impl Fn(&M::S) -> bool) -> usize {
        assert!(r <= self.len() && check(&M::identity()));
        // ok は true と分かっている l、ng + 1 が探索の下限
        let (mut ok, mut ng) = (r as isize, -1isize);
        while ng + 1 < ok {
            let k = (ok + ng) / 2;
            if check(&self.prod(k as usize, r)) {
                ok = k;
            } else {
                ng = k;
            }
        }
        ok as usize
    }
}
// endregion

// region: StaticRangeProduct requires=DisjointSparseTable
/// 書き換えの無い列の区間積。列を長さ 16 のブロックに分け、ブロック内の接頭辞・接尾辞の積と、
/// ブロック積の列の `DisjointSparseTable` を持つ。ブロックをまたぐ区間は O(1)、
/// 1ブロックに収まる短い区間は愚直に O(16)。前計算は O(n log n / 16) と軽い。
pub struct StaticRangeProduct<M: Monoid> {
    a: Vec<M::S>,
    pre: Vec<M::S>,
    suf: Vec<M::S>,
    st: DisjointSparseTable<M>,
}

impl<M: Monoid> From<Vec<M::S>> for StaticRangeProduct<M> {
    fn from(a: Vec<M::S>) -> Self {
        const LOG: usize = 4;
        let mask = (1 << LOG) - 1;
        let n = a.len();
        let (mut pre, mut suf) = (a.clone(), a.clone());
        for i in 1..n {
            if i & mask != 0 {
                pre[i] = M::binary_operation(&pre[i - 1], &a[i]);
            }
        }
        for i in (1..n).rev() {
            if i & mask != 0 {
                suf[i - 1] = M::binary_operation(&a[i - 1], &suf[i]);
            }
        }
        let st = DisjointSparseTable::from((0..n >> LOG).map(|i| suf[i << LOG].clone()).collect::<Vec<_>>());
        StaticRangeProduct { a, pre, suf, st }
    }
}

impl<M: Monoid> StaticRangeProduct<M> {
    pub fn len(&self) -> usize {
        self.a.len()
    }

    pub fn is_empty(&self) -> bool {
        self.a.is_empty()
    }

    /// [l, r) の積。
    pub fn prod(&self, l: usize, r: usize) -> M::S {
        assert!(l <= r && r <= self.len());
        if l == r {
            return M::identity();
        }
        let r = r - 1;
        let (a, b) = (l >> 4, r >> 4);
        if a < b {
            let mid = self.st.prod(a + 1, b);
            return M::binary_operation(&M::binary_operation(&self.suf[l], &mid), &self.pre[r]);
        }
        self.a[l + 1..=r]
            .iter()
            .fold(self.a[l].clone(), |x, y| M::binary_operation(&x, y))
    }

    /// `check(prod(l, r))` が true になる最大の r(二分探索、O(log n) 回の `prod`)。
    pub fn max_right(&self, l: usize, check: impl Fn(&M::S) -> bool) -> usize {
        assert!(l <= self.len() && check(&M::identity()));
        let (mut ok, mut ng) = (l, self.len() + 1);
        while ok + 1 < ng {
            let k = (ok + ng) / 2;
            if check(&self.prod(l, k)) { ok = k } else { ng = k }
        }
        ok
    }

    /// `check(prod(l, r))` が true になる最小の l。
    pub fn min_left(&self, r: usize, check: impl Fn(&M::S) -> bool) -> usize {
        assert!(r <= self.len() && check(&M::identity()));
        let (mut ok, mut ng) = (r as isize, -1isize);
        while ng + 1 < ok {
            let k = (ok + ng) / 2;
            if check(&self.prod(k as usize, r)) {
                ok = k
            } else {
                ng = k
            }
        }
        ok as usize
    }
}
// endregion

#[cfg(test)]
mod tests {
    #[test]
    fn search() {
        use crate::random::rng;
        for _ in 0..300 {
            let n = rng(30) as usize;
            let a: Vec<i64> = (0..n).map(|_| rng(10) as i64).collect();
            let st = SparseTable::<ac_library::Max<i64>>::from(a.clone());
            let dst = DisjointSparseTable::<ac_library::Additive<i64>>::from(a.clone());
            for i in 0..=n {
                let lim = rng(40) as i64;
                let r1 = (i..=n).rev().find(|&r| a[i..r].iter().all(|&x| x <= lim)).unwrap();
                assert_eq!(st.max_right(i, |&m| m <= lim), r1);
                let l1 = (0..=i).find(|&l| a[l..i].iter().all(|&x| x <= lim)).unwrap();
                assert_eq!(st.min_left(i, |&m| m <= lim), l1);
                let r2 = (i..=n).rev().find(|&r| a[i..r].iter().sum::<i64>() <= lim).unwrap();
                assert_eq!(dst.max_right(i, |&m| m <= lim), r2);
                let l2 = (0..=i).find(|&l| a[l..i].iter().sum::<i64>() <= lim).unwrap();
                assert_eq!(dst.min_left(i, |&m| m <= lim), l2);
            }
        }
    }

    use super::*;
    use crate::alg::monoid::Affine;
    use ac_library::{Additive, Min, ModInt998244353 as Mint};

    type A = Affine<Mint>;

    #[test]
    fn matches_naive() {
        let mut s = 8642u64;
        let mut next = |m: u64| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s % m
        };
        for n in [0usize, 1, 2, 3, 15, 16, 17, 33, 100, 257] {
            let aff: Vec<(Mint, Mint)> = (0..n).map(|_| (Mint::new(next(5) + 1), Mint::new(next(5)))).collect();
            let mins: Vec<i64> = (0..n).map(|_| next(100) as i64).collect();
            let adds: Vec<i64> = (0..n).map(|_| next(10) as i64).collect();
            let st: SparseTable<Min<i64>> = mins.clone().into();
            let dst: DisjointSparseTable<A> = aff.clone().into();
            let srp: StaticRangeProduct<A> = aff.clone().into();
            let sadd: StaticRangeProduct<Additive<i64>> = adds.clone().into();
            for _ in 0..300 {
                let (a, b) = (next(n as u64 + 1) as usize, next(n as u64 + 1) as usize);
                let (l, r) = (a.min(b), a.max(b));
                let want = aff[l..r].iter().fold(A::identity(), |x, y| A::binary_operation(&x, y));
                assert_eq!(dst.prod(l, r), want);
                assert_eq!(srp.prod(l, r), want);
                assert_eq!(st.prod(l, r), mins[l..r].iter().copied().min().unwrap_or(i64::MAX));

                let k = next(40) as i64;
                let mr = (l..=n)
                    .take_while(|&r| adds[l..r].iter().sum::<i64>() <= k)
                    .last()
                    .unwrap();
                assert_eq!(sadd.max_right(l, |&x| x <= k), mr);
                let ml = (0..=r)
                    .rev()
                    .take_while(|&l| adds[l..r].iter().sum::<i64>() <= k)
                    .last()
                    .unwrap();
                assert_eq!(sadd.min_left(r, |&x| x <= k), ml);
            }
        }
    }
}
