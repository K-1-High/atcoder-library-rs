//! 移植元: https://maspypy.github.io/library/seq/famous/bernoulli.hpp
//!         https://maspypy.github.io/library/seq/famous/faulhaber.hpp
//!         https://maspypy.github.io/library/seq/geometric_sequence_sum_formula.hpp

use crate::modint::binomial::Binomial;
use crate::modint::linear::power_table_2;
use crate::poly::fps::{fps_div, fps_inv};
use ac_library::{Modulus, StaticModInt};

// region: Bernoulli requires=Binomial,Fps,PowerTable
/// ベルヌーイ数 B_0, ..., B_n(B_1 = -1/2)。x / (e^x - 1) の偶数次だけを冪級数の割り算で求める。$O(N \log N)$。
pub fn bernoulli_number<M: Modulus>(n: usize) -> Vec<StaticModInt<M>> {
    let h = n / 2;
    let mut binom = Binomial::<StaticModInt<M>>::new(2 * h + 1);
    let inv4 = StaticModInt::<M>::new(4).inv();
    let (mut f, mut g) = (Vec::with_capacity(h + 1), Vec::with_capacity(h + 1));
    let mut pow = StaticModInt::<M>::new(1);
    for i in 0..=h {
        f.push(binom.ifact(2 * i) * pow);
        g.push(binom.ifact(2 * i + 1) * pow);
        pow *= inv4;
    }
    let f = fps_div(&f, &g);
    let mut b = vec![StaticModInt::<M>::new(0); n + 1];
    if n >= 1 {
        b[1] = -StaticModInt::<M>::new(2).inv();
    }
    for i in 0..=h {
        b[2 * i] = f[i] * binom.fact(2 * i);
    }
    b
}

/// B_n ひとつだけ。$O(N)$(累乗の表を除けば逆元と二項係数だけ)。
/// https://atcoder.jp/contests/xmascon23/tasks/xmascon23_e
pub fn single_bernoulli<M: Modulus>(n: usize) -> StaticModInt<M> {
    if n == 0 {
        return StaticModInt::new(1);
    }
    if n == 1 {
        return -StaticModInt::<M>::new(2).inv();
    }
    let mut binom = Binomial::<StaticModInt<M>>::new(n + 1);
    let mut g = vec![StaticModInt::<M>::new(0); n + 2];
    let mut sm = StaticModInt::<M>::new(0);
    for i in 1..n + 2 {
        let c = binom.c(n as i64 + 1, i as i64);
        let inv = binom.inv(i);
        g[i] = if i % 2 == 0 { c } else { -c } * inv;
        sm += inv;
    }
    g[0] = sm;
    for i in 0..n {
        let x = g[i];
        g[i + 1] += x;
    }
    let pow = power_table_2::<M>(n, n);
    (0..=n).map(|i| pow[i] * g[i]).sum()
}
// endregion

// region: Faulhaber requires=Bernoulli
/// Σ_{i=1}^{n} i^k = f(n) となる k + 1 次多項式 f の係数(低い次数から)。
pub fn faulhaber_formula<M: Modulus>(k: usize) -> Vec<StaticModInt<M>> {
    let mut f = bernoulli_number::<M>(k + 1);
    if k >= 1 {
        f[1] = StaticModInt::<M>::new(2).inv();
    }
    f.reverse();
    f[0] = StaticModInt::new(0);
    let mut binom = Binomial::<StaticModInt<M>>::new(k + 1);
    for r in 0..=k {
        f[k - r + 1] *= binom.fact(k) * binom.ifact(r) * binom.ifact(k + 1 - r);
    }
    f
}

/// `faulhaber_formula(k)` を k = 0, ..., n についてまとめて。res[k] は長さ k + 2。
pub fn faulhaber_formula_2d<M: Modulus>(n: usize) -> Vec<Vec<StaticModInt<M>>> {
    let mut b = bernoulli_number::<M>(n);
    if n >= 1 {
        b[1] = StaticModInt::<M>::new(2).inv();
    }
    let mut binom = Binomial::<StaticModInt<M>>::new(n + 1);
    (0..=n)
        .map(|k| {
            let mut row = vec![StaticModInt::<M>::new(0); k + 2];
            for j in 0..=k {
                row[k + 1 - j] = binom.inv(k + 1) * binom.c(k as i64 + 1, j as i64) * b[j];
            }
            row
        })
        .collect()
}
// endregion

// region: GeometricSequenceSumFormula requires=Binomial,Fps
/// r != 1 のとき Σ_{i=0}^{n-1} i^k r^i = c + r^n f(n) と書ける。その定数 c と k 次多項式 f を返す。
/// https://codeforces.com/contest/1677/problem/F
pub fn geometric_sequence_sum_formula<M: Modulus>(
    r: StaticModInt<M>,
    k: usize,
) -> (StaticModInt<M>, Vec<StaticModInt<M>>) {
    assert!(r.val() != 1);
    let mut binom = Binomial::<StaticModInt<M>>::new(k);
    let mut f: Vec<StaticModInt<M>> = (0..=k).map(|i| -r * binom.ifact(i)).collect();
    f[0] += 1;
    let mut f = fps_inv(&f);
    let c = f[k] * binom.fact(k);
    f.reverse();
    for (i, x) in f.iter_mut().enumerate() {
        *x *= -binom.ifact(i) * binom.fact(k);
    }
    (c, f)
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use ac_library::{Mod998244353 as M, ModInt998244353 as Mint};

    fn eval(f: &[Mint], x: i64) -> Mint {
        f.iter().rev().fold(Mint::new(0), |acc, &c| acc * x + c)
    }

    #[test]
    fn bernoulli() {
        let b = bernoulli_number::<M>(6);
        let want = [(1, 1), (-1, 2), (1, 6), (0, 1), (-1, 30), (0, 1), (1, 42)];
        for i in 0..=6 {
            assert_eq!(b[i], Mint::new(want[i].0) / Mint::new(want[i].1));
        }
        for n in 0..60 {
            let b = bernoulli_number::<M>(n);
            assert_eq!(b.len(), n + 1);
            assert_eq!(single_bernoulli::<M>(n), b[n]);
        }
    }

    #[test]
    fn faulhaber() {
        let all = faulhaber_formula_2d::<M>(12);
        for k in 0..=12usize {
            let f = faulhaber_formula::<M>(k);
            assert_eq!(f, all[k]);
            let mut s = Mint::new(0);
            for n in 0..30i64 {
                s += Mint::new(n).pow(k as u64) * (n > 0 || k > 0) as u32;
                assert_eq!(eval(&f, n), s, "{k} {n}");
            }
        }
    }

    #[test]
    fn geometric_formula() {
        for r in [0i64, 2, 3, 998244352, 123456789] {
            let r = Mint::new(r);
            for k in 0..8usize {
                let (c, f) = geometric_sequence_sum_formula(r, k);
                assert_eq!(f.len(), k + 1);
                let mut s = Mint::new(0);
                for n in 0..30i64 {
                    assert_eq!(c + r.pow(n as u64) * eval(&f, n), s);
                    s += if n == 0 && k == 0 {
                        Mint::new(1)
                    } else {
                        Mint::new(n).pow(k as u64) * r.pow(n as u64)
                    };
                }
            }
        }
    }
}
