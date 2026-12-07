//! 移植元: https://maspypy.github.io/library/poly/poly_gcd.hpp
//! https://maspypy.github.io/library/seq/find_linear_rec.hpp

use crate::poly::fps::poly_divmod;
use crate::poly::ntt::convolution;
use ac_library::{Modulus, StaticModInt};

// region: PolyGcd requires=Fps
type Poly<M> = Vec<StaticModInt<M>>;
/// 2x2 の多項式行列 [[m0, m1], [m2, m3]]
type PolyMat<M> = [Poly<M>; 4];

fn shrink<M: Modulus>(a: &mut Poly<M>) {
    while a.last().is_some_and(|x| x.val() == 0) {
        a.pop();
    }
}

fn padd<M: Modulus>(a: &[StaticModInt<M>], b: &[StaticModInt<M>]) -> Poly<M> {
    let mut c = vec![StaticModInt::raw(0); a.len().max(b.len())];
    a.iter().enumerate().for_each(|(i, &x)| c[i] += x);
    b.iter().enumerate().for_each(|(i, &x)| c[i] += x);
    shrink(&mut c);
    c
}

fn psub<M: Modulus>(a: &[StaticModInt<M>], b: &[StaticModInt<M>]) -> Poly<M> {
    let mut c = vec![StaticModInt::raw(0); a.len().max(b.len())];
    a.iter().enumerate().for_each(|(i, &x)| c[i] += x);
    b.iter().enumerate().for_each(|(i, &x)| c[i] -= x);
    shrink(&mut c);
    c
}

fn mat_mul<M: Modulus>(a: &PolyMat<M>, b: &PolyMat<M>) -> PolyMat<M> {
    let f = |i: usize, j: usize, k: usize, l: usize| padd(&convolution(&a[i], &b[j]), &convolution(&a[k], &b[l]));
    [f(0, 0, 1, 2), f(0, 1, 1, 3), f(2, 0, 3, 2), f(2, 1, 3, 3)]
}

fn mat_apply<M: Modulus>(a: &PolyMat<M>, b: &[Poly<M>; 2]) -> [Poly<M>; 2] {
    let f = |i: usize, j: usize| padd(&convolution(&a[i], &b[0]), &convolution(&a[j], &b[1]));
    [f(0, 1), f(2, 3)]
}

/// ユークリッドの互除法の1歩 (a, b) -> (b, a - q b) を表す行列 [[0, 1], [1, -q]]
fn step<M: Modulus>(q: &[StaticModInt<M>]) -> PolyMat<M> {
    let one = vec![StaticModInt::raw(1)];
    [vec![], one.clone(), one, psub(&[], q)]
}

/// half-GCD。a[0] の次数が半分になるところまで互除法を進める行列を、上半分の係数だけで再帰的に求める。
fn hgcd<M: Modulus>(mut a: [Poly<M>; 2]) -> PolyMat<M> {
    assert!(a[0].len() > a[1].len() && !a[1].is_empty());
    let m = a[0].len() / 2;
    let one = vec![StaticModInt::raw(1)];
    if a[1].len() <= m {
        return [one.clone(), vec![], vec![], one];
    }
    let mut r = hgcd([a[0][m..].to_vec(), a[1][m..].to_vec()]);
    a = mat_apply(&r, &a);
    if a[1].len() <= m {
        return r;
    }
    let q = step(&poly_divmod(&a[0], &a[1]).0);
    r = mat_mul(&q, &r);
    a = mat_apply(&q, &a);
    if a[1].len() <= m {
        return r;
    }
    let k = 2 * m + 1 - a[0].len();
    let h = hgcd([a[0][k..].to_vec(), a[1][k..].to_vec()]);
    mat_mul(&h, &r)
}

fn cgcd<M: Modulus>(mut a: [Poly<M>; 2]) -> PolyMat<M> {
    assert!(a[0].len() > a[1].len() && !a[1].is_empty());
    let mut m0 = hgcd(a.clone());
    a = mat_apply(&m0, &a);
    if a[1].is_empty() {
        return m0;
    }
    let q = step(&poly_divmod(&a[0], &a[1]).0);
    m0 = mat_mul(&q, &m0);
    a = mat_apply(&q, &a);
    if a[1].is_empty() {
        return m0;
    }
    mat_mul(&cgcd(a), &m0)
}

/// (gcd, fi, gi)。gcd = f * fi + g * gi。f, g は最高次が 0 でなく、g は空でないこと。O(n log^2 n)。
pub fn poly_ext_gcd<M: Modulus>(f: &[StaticModInt<M>], g: &[StaticModInt<M>]) -> (Poly<M>, Poly<M>, Poly<M>) {
    let q = step(&poly_divmod(f, g).0);
    let mut m = q.clone();
    let ap = mat_apply(&q, &[f.to_vec(), g.to_vec()]);
    if !ap[1].is_empty() {
        m = mat_mul(&cgcd(ap), &m);
    }
    (
        padd(&convolution(f, &m[0]), &convolution(g, &m[1])),
        m[0].clone(),
        m[1].clone(),
    )
}

/// 多項式の gcd(最高次の係数を 1 にそろえる)。
pub fn poly_gcd<M: Modulus>(f: &[StaticModInt<M>], g: &[StaticModInt<M>]) -> Poly<M> {
    let (mut f, mut g) = (f.to_vec(), g.to_vec());
    shrink(&mut f);
    shrink(&mut g);
    if f.is_empty() {
        return g;
    }
    if g.is_empty() {
        return f;
    }
    let mut d = poly_ext_gcd(&f, &g).0;
    let c = d.last().unwrap().inv();
    d.iter_mut().for_each(|x| *x *= c);
    d
}

/// 数列 a を生成する最短の線形漸化式 c(c[0] = 1、Σ_j c[j] a[i-j] = 0)。half-GCD で O(n log^2 n)。
pub fn find_linear_rec<M: Modulus>(a: &[StaticModInt<M>]) -> Poly<M> {
    let d = a.len();
    let mut f: Poly<M> = a.iter().rev().copied().collect();
    shrink(&mut f);
    if f.is_empty() {
        return vec![StaticModInt::raw(1)];
    }
    let mut g = vec![StaticModInt::raw(0); d + 1];
    g[d] = StaticModInt::raw(1);
    let pair = [g, f];
    let mut m = hgcd(pair.clone());
    let a2 = mat_apply(&m, &pair);
    if a2[1].len() > d + 1 - a2[0].len() {
        m = mat_mul(&step(&poly_divmod(&a2[0], &a2[1]).0), &m);
    }
    let mut q = m[3].clone();
    let v = q.last().unwrap().inv();
    q.iter_mut().for_each(|x| *x *= v);
    q.reverse();
    q
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;
    use crate::seq::basic::berlekamp_massey;
    use ac_library::ModInt998244353 as Mint;

    fn rp(n: usize) -> Vec<Mint> {
        let mut v: Vec<Mint> = (0..n).map(|_| Mint::new(rng(998244353))).collect();
        if let Some(x) = v.last_mut() {
            *x = Mint::new(1 + rng(100));
        }
        v
    }

    #[test]
    fn naive() {
        for _ in 0..200 {
            let (d, a, b) = (
                rp(1 + rng(6) as usize),
                rp(1 + rng(40) as usize),
                rp(1 + rng(40) as usize),
            );
            let (f, g) = (convolution(&d, &a), convolution(&d, &b));
            let h = poly_gcd(&f, &g);
            // gcd は d の倍数で、f と g を割り切る
            assert!(h.len() >= d.len());
            assert!(poly_divmod(&f, &h).1.is_empty() && poly_divmod(&g, &h).1.is_empty());
            assert!(poly_divmod(&h, &d).1.is_empty());
            let (gg, fi, gi) = poly_ext_gcd(&f, &g);
            assert_eq!(padd(&convolution(&f, &fi), &convolution(&g, &gi)), gg);
            assert!(poly_divmod(&gg, &h).1.is_empty() && gg.len() == h.len());
        }
        for _ in 0..300 {
            let d = rng(40) as usize;
            let c: Vec<Mint> = (0..d).map(|_| Mint::new(rng(998244353))).collect();
            let mut a: Vec<Mint> = (0..d).map(|_| Mint::new(rng(3))).collect();
            let n = 2 * d + rng(5) as usize;
            for i in d..n {
                let x = (0..d).map(|j| c[j] * a[i - 1 - j]).sum::<Mint>();
                a.push(x);
            }
            assert_eq!(find_linear_rec(&a), berlekamp_massey(&a), "{:?}", a.len());
        }
    }
}
