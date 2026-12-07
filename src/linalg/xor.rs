//! 移植元: https://maspypy.github.io/library/linalg/xor/ の
//! basis, mat_inv, maximum_weighted_basis, solve_linear

use crate::linalg::xor_space::xor_transpose;
use std::ops::{Add, Sub};

// region: XorBasis
/// xor の基底を、元のベクトルの組み合わせとしての表し方つきで持つ(u64、MAX_DIM <= 64)。
/// 空間そのものだけでよいなら `XorVectorSpace`。
#[derive(Clone, Debug)]
pub struct XorBasis<const MAX_DIM: usize> {
    pub rank: usize,
    /// i 番目に追加に成功したベクトル
    pub basis: [u64; MAX_DIM],
    // 上三角にした基底と、それを作る basis の集合(ビット列、最下位ビットの位置で引く)
    rbasis: [u64; MAX_DIM],
    pub way: [u64; MAX_DIM],
}

impl<const MAX_DIM: usize> Default for XorBasis<MAX_DIM> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const MAX_DIM: usize> XorBasis<MAX_DIM> {
    pub fn new() -> Self {
        assert!(MAX_DIM <= 64);
        Self {
            rank: 0,
            basis: [0; MAX_DIM],
            rbasis: [0; MAX_DIM],
            way: [0; MAX_DIM],
        }
    }

    fn reduce(&self, mut x: u64) -> (u64, u64) {
        let mut c = 0;
        for i in 0..MAX_DIM {
            if x & (1 << i) != 0 && self.rbasis[i] != 0 {
                c ^= self.way[i];
                x ^= self.rbasis[i];
            }
        }
        (x, c)
    }

    /// x を basis の xor で作れるなら、使う basis の集合(ビット列)。
    pub fn solve(&self, x: u64) -> Option<u64> {
        let (x, c) = self.reduce(x);
        (x == 0).then_some(c)
    }

    /// 作れるなら使う basis の集合。作れなければ基底に加えて `None`。
    pub fn solve_or_add(&mut self, x: u64) -> Option<u64> {
        let (r, c) = self.reduce(x);
        if r == 0 {
            return Some(c);
        }
        let k = r.trailing_zeros() as usize;
        self.basis[self.rank] = x;
        self.rbasis[k] = r;
        self.way[k] = c | 1 << self.rank;
        self.rank += 1;
        None
    }
}
// endregion

// region: XorLinear requires=XorVectorSpace
/// F_2 上の逆行列(行を u64 で持つ、N <= 64)。正則でなければ `None`。
pub fn xor_mat_inv(a: &[u64]) -> Option<Vec<u64>> {
    let n = a.len();
    assert!(n <= 64);
    let mut a = a.to_vec();
    let mut b: Vec<u64> = (0..n).map(|i| 1 << i).collect();
    for k in 0..n {
        let p = (k..n).find(|&i| a[i] & (1 << k) != 0)?;
        a.swap(k, p);
        b.swap(k, p);
        for i in 0..n {
            if i != k && a[i] & (1 << k) != 0 {
                a[i] ^= a[k];
                b[i] ^= b[k];
            }
        }
    }
    Some(b)
}

/// F_2 上の連立一次方程式 A x = b(A は n 行 m 列、行を u64 で持つ。b の i bit 目が i 行目の右辺)。
/// 解がなければ `None`。あれば [解の 1 つ, 解空間の基底...]。
pub fn xor_solve_linear(m: usize, a: &[u64], b: u64) -> Option<Vec<u64>> {
    assert!(m <= 64 && a.len() <= 64);
    // mat[j]: 最上位が j bit 目の行(簡約済み)。rhs の j bit 目がその右辺
    let mut mat = vec![0u64; m];
    let mut rhs = 0u64;
    for (i, &row) in a.iter().enumerate() {
        let mut x = row;
        let mut c = b >> i & 1;
        for j in (0..m).rev() {
            if x ^ mat[j] < x {
                x ^= mat[j];
                c ^= rhs >> j & 1;
            }
        }
        if x == 0 {
            if c == 1 {
                return None;
            }
            continue;
        }
        let k = x.ilog2() as usize;
        for j in k..m {
            if mat[j] ^ x < mat[j] {
                mat[j] ^= x;
                rhs ^= c << j;
            }
        }
        mat[k] = x;
        rhs |= c << k;
    }
    let mut ans = vec![rhs];
    let t = xor_transpose(m, m, &mat);
    for i in 0..m {
        if t[i] & (1 << i) == 0 {
            ans.push(t[i] | 1 << i);
        }
    }
    Some(ans)
}
// endregion

// region: XorMaximumWeightedBasis
/// 重みつきの xor ベクトルを順に追加し、重みの和が最大の基底を持ち続ける。
/// https://codeforces.com/gym/102331/problem/E
#[derive(Clone, Debug)]
pub struct XorMaximumWeightedBasis<W, const LIM: usize> {
    /// `idx[k]`: 最上位が k bit 目の基底ベクトルの追加番号
    pub idx: [Option<usize>; LIM],
    pub basis: [u64; LIM],
    wt: [W; LIM],
    pub wt_sum: W,
    pub dim: usize,
    nxt_idx: usize,
}

impl<W: Copy + Default + PartialOrd + Add<Output = W> + Sub<Output = W>, const LIM: usize> Default
    for XorMaximumWeightedBasis<W, LIM>
{
    fn default() -> Self {
        Self::new()
    }
}

impl<W: Copy + Default + PartialOrd + Add<Output = W> + Sub<Output = W>, const LIM: usize>
    XorMaximumWeightedBasis<W, LIM>
{
    pub fn new() -> Self {
        assert!(LIM <= 64);
        Self {
            idx: [None; LIM],
            basis: [0; LIM],
            wt: [W::default(); LIM],
            wt_sum: W::default(),
            dim: 0,
            nxt_idx: 0,
        }
    }

    /// x(重み w)を追加する。基底から外れたものの追加番号(x 自身のこともある)を返す。外れなければ `None`。
    pub fn add(&mut self, mut x: u64, mut w: W) -> Option<usize> {
        let mut p = self.nxt_idx;
        self.nxt_idx += 1;
        while x != 0 {
            let k = x.ilog2() as usize;
            let Some(cur) = self.idx[k].as_mut() else {
                self.idx[k] = Some(p);
                self.wt[k] = w;
                self.basis[k] = x;
                self.dim += 1;
                self.wt_sum = self.wt_sum + w;
                return None;
            };
            if self.wt[k] < w {
                self.wt_sum = self.wt_sum - self.wt[k] + w;
                std::mem::swap(cur, &mut p);
                std::mem::swap(&mut self.wt[k], &mut w);
                std::mem::swap(&mut self.basis[k], &mut x);
            }
            x ^= self.basis[k];
        }
        Some(p)
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    #[test]
    fn basis() {
        for _ in 0..500 {
            let d = 1 + rng(6) as usize;
            let mut b = XorBasis::<8>::new();
            let mut span = vec![false; 1 << d];
            span[0] = true;
            for _ in 0..10 {
                let x = rng(1 << d);
                let res = if rng(2) == 0 { b.solve(x) } else { b.solve_or_add(x) };
                match res {
                    Some(c) => {
                        assert!(span[x as usize]);
                        assert!(c >> b.rank == 0);
                        let s = (0..b.rank).filter(|i| c & (1 << i) != 0).fold(0, |s, i| s ^ b.basis[i]);
                        assert_eq!(s, x);
                    }
                    None => assert!(!span[x as usize]),
                }
                span = vec![false; 1 << d];
                for s in 0..1u64 << b.rank {
                    let v = (0..b.rank).filter(|i| s & (1 << i) != 0).fold(0, |s, i| s ^ b.basis[i]);
                    span[v as usize] = true;
                }
            }
        }
    }

    #[test]
    fn inv_and_solve() {
        for it in 0..500 {
            let n = it % 8 + if it % 40 == 0 { 57 } else { 0 };
            let mask = if n == 64 { !0 } else { (1u64 << n) - 1 };
            let a: Vec<u64> = (0..n).map(|_| crate::random::rng_64() & mask).collect();
            let mul = |x: &[u64], y: &[u64]| -> Vec<u64> {
                x.iter()
                    .map(|&r| (0..n).filter(|j| r & (1 << j) != 0).fold(0, |s, j| s ^ y[j]))
                    .collect()
            };
            // 階数を別の掃き出しで数える
            let mut rows = a.clone();
            let mut rk = 0;
            for j in 0..n {
                if let Some(i) = (rk..n).find(|&i| rows[i] & (1 << j) != 0) {
                    rows.swap(rk, i);
                    for k in 0..n {
                        if k != rk && rows[k] & (1 << j) != 0 {
                            rows[k] ^= rows[rk];
                        }
                    }
                    rk += 1;
                }
            }
            match xor_mat_inv(&a) {
                Some(b) => {
                    assert_eq!(rk, n);
                    assert_eq!(mul(&a, &b), (0..n).map(|i| 1u64 << i).collect::<Vec<_>>());
                }
                None => assert!(rk < n),
            }
        }
        for _ in 0..2000 {
            let (n, m) = (rng(7) as usize, rng(7) as usize);
            let a: Vec<u64> = (0..n).map(|_| rng(1 << m)).collect();
            let b = rng(1 << n);
            let apply = |x: u64| (0..n).fold(0u64, |s, i| s | (((a[i] & x).count_ones() as u64 & 1) << i));
            let cnt = (0..1u64 << m).filter(|&x| apply(x) == b).count();
            match xor_solve_linear(m, &a, b) {
                None => assert_eq!(cnt, 0),
                Some(res) => {
                    assert_eq!(apply(res[0]), b);
                    assert!(res.iter().all(|x| x >> m == 0));
                    assert!(res[1..].iter().all(|&x| x != 0 && apply(x) == 0));
                    assert_eq!(cnt, 1 << (res.len() - 1));
                    // 基底が独立
                    let mut sp = XorBasis::<8>::new();
                    assert!(res[1..].iter().all(|&x| sp.solve_or_add(x).is_none()));
                }
            }
        }
    }

    #[test]
    fn max_weighted() {
        for _ in 0..500 {
            let d = 1 + rng(4);
            let mut x = XorMaximumWeightedBasis::<i64, 8>::new();
            let mut vs: Vec<(u64, i64)> = vec![];
            let mut alive = vec![];
            for _ in 0..rng(10) {
                let (v, w) = (rng(1 << d), rng(20) as i64);
                if let Some(p) = x.add(v, w) {
                    alive.push(true);
                    assert!(alive[p]);
                    alive[p] = false;
                } else {
                    alive.push(true);
                }
                vs.push((v, w));
                let m = vs.len();
                let mut best = 0;
                for s in 0..1usize << m {
                    let mut sp = XorBasis::<8>::new();
                    if (0..m)
                        .filter(|i| s & (1 << i) != 0)
                        .all(|i| sp.solve_or_add(vs[i].0).is_none())
                    {
                        best = best.max((0..m).filter(|i| s & (1 << i) != 0).map(|i| vs[i].1).sum());
                    }
                }
                assert_eq!(x.wt_sum, best);
                let keep: Vec<usize> = (0..m).filter(|&i| alive[i]).collect();
                assert_eq!(keep.len(), x.dim);
                assert_eq!(keep.iter().map(|&i| vs[i].1).sum::<i64>(), best);
                let mut ids: Vec<usize> = x.idx.iter().flatten().copied().collect();
                ids.sort();
                assert_eq!(ids, keep);
            }
        }
    }
}
