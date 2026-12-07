//! 移植元: https://maspypy.github.io/library/mod/multiplicative_convolution_mod_p.hpp
//!         https://maspypy.github.io/library/mod/multiplicative_convolution_mod_2n.hpp

use crate::modint::binomial::primitive_root;
use crate::poly::ntt::{convolution, ntt};
use ac_library::{Modulus, StaticModInt};

// region: MultiplicativeConvolutionModP requires=Ntt,PrimitiveRoot
/// c[k] = Σ_{i j ≡ k (mod p)} a[i] b[j]。p は素数、a と b の長さは p。
/// 原始根の指数に直すと、添字の掛け算が足し算(長さ p - 1 の巡回畳み込み)になる。$O(p \log p)$。
pub fn multiplicative_convolution_mod_p<M: Modulus>(
    p: usize,
    a: &[StaticModInt<M>],
    b: &[StaticModInt<M>],
) -> Vec<StaticModInt<M>> {
    assert!(a.len() == p && b.len() == p);
    let zero = StaticModInt::<M>::raw(0);
    let r = primitive_root(p);
    let mut exp = vec![1usize; p - 1];
    let mut log = vec![0usize; p];
    for i in 0..p - 1 {
        if i > 0 {
            exp[i] = exp[i - 1] * r % p;
        }
        log[exp[i]] = i;
    }
    let fa: Vec<_> = exp.iter().map(|&e| a[e]).collect();
    let fb: Vec<_> = exp.iter().map(|&e| b[e]).collect();
    let mut fc = convolution(&fa, &fb);
    for i in p - 1..fc.len() {
        let x = fc[i];
        fc[i - (p - 1)] += x;
    }
    let mut c = vec![zero; p];
    for i in 1..p {
        c[i] = fc[log[i]];
    }
    let (sa, sb): (StaticModInt<M>, StaticModInt<M>) = (a.iter().copied().sum(), b.iter().copied().sum());
    c[0] = sa * b[0] + sb * a[0] - a[0] * b[0];
    c
}
// endregion

// region: MultiplicativeConvolutionMod2n requires=Ntt
/// c[k] = Σ_{i j ≡ k (mod 2^N)} a[i] b[j]。a と b の長さは 2^N。NTT ができる法であること。
/// 2 でちょうど n 回割れる添字は ±5^j 2^n と書けるので、n ごとに (符号) × (5 の指数) の巡回畳み込みになる。$O(N 2^N)$。
pub fn multiplicative_convolution_mod_2n<M: Modulus>(
    a: &[StaticModInt<M>],
    b: &[StaticModInt<M>],
) -> Vec<StaticModInt<M>> {
    let len = a.len();
    assert!(len.is_power_of_two() && b.len() == len);
    let nn = len.trailing_zeros() as usize;
    let mask = len - 1;
    let zero = StaticModInt::<M>::raw(0);
    // (符号の数, 5 の指数の周期)
    let shape = |n: usize| -> (usize, usize) { (if nn - n >= 2 { 2 } else { 1 }, 1 << (nn - n).saturating_sub(2)) };
    // 2 で n 回割れる添字を、5 の指数の順に並べる
    let gather = |src: &[StaticModInt<M>]| -> Vec<Vec<Vec<StaticModInt<M>>>> {
        (0..=nn)
            .map(|n| {
                let (h, w) = shape(n);
                let mut t = vec![vec![zero; w]; h];
                let mut x = (1usize << n) & mask;
                for j in 0..w {
                    t[0][j] = src[x];
                    if h == 2 {
                        t[1][j] = src[len - x];
                    }
                    x = (5 * x) & mask;
                }
                // 各軸方向に変換する
                for row in t.iter_mut() {
                    ntt(row, false);
                }
                if h == 2 {
                    for j in 0..w {
                        (t[0][j], t[1][j]) = (t[0][j] + t[1][j], t[0][j] - t[1][j]);
                    }
                }
                t
            })
            .collect()
    };
    let (aa, bb) = (gather(a), gather(b));
    let mut cc: Vec<Vec<Vec<StaticModInt<M>>>> = (0..=nn)
        .map(|n| {
            let (h, w) = shape(n);
            vec![vec![zero; w]; h]
        })
        .collect();
    for n1 in 0..=nn {
        for n2 in 0..=nn {
            let n3 = nn.min(n1 + n2);
            let (h, w) = shape(n3);
            for i in 0..h {
                for j in 0..w {
                    cc[n3][i][j] += aa[n1][i][j] * bb[n2][i][j];
                }
            }
        }
    }
    let mut c = vec![zero; len];
    for n in 0..=nn {
        let (h, w) = shape(n);
        let t = &mut cc[n];
        for row in t.iter_mut() {
            ntt(row, true);
        }
        if h == 2 {
            let inv2 = StaticModInt::<M>::new(2).inv();
            for j in 0..w {
                (t[0][j], t[1][j]) = ((t[0][j] + t[1][j]) * inv2, (t[0][j] - t[1][j]) * inv2);
            }
        }
        let mut x = (1usize << n) & mask;
        for j in 0..w {
            c[x] = t[0][j];
            if h == 2 {
                c[len - x] = t[1][j];
            }
            x = (5 * x) & mask;
        }
    }
    c
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;
    use ac_library::{Mod998244353 as M, ModInt998244353 as Mint};

    fn brute(m: usize, a: &[Mint], b: &[Mint]) -> Vec<Mint> {
        let mut c = vec![Mint::new(0); m];
        for i in 0..m {
            for j in 0..m {
                c[i * j % m] += a[i] * b[j];
            }
        }
        c
    }

    #[test]
    fn mod_p() {
        for p in [2usize, 3, 5, 7, 11, 13, 97, 101] {
            for _ in 0..20 {
                let a: Vec<Mint> = (0..p).map(|_| Mint::new(rng(998244353))).collect();
                let b: Vec<Mint> = (0..p).map(|_| Mint::new(rng(998244353))).collect();
                assert_eq!(multiplicative_convolution_mod_p::<M>(p, &a, &b), brute(p, &a, &b));
            }
        }
    }

    #[test]
    fn mod_2n() {
        for n in 0..=8 {
            for _ in 0..20 {
                let a: Vec<Mint> = (0..1 << n).map(|_| Mint::new(rng(998244353))).collect();
                let b: Vec<Mint> = (0..1 << n).map(|_| Mint::new(rng(998244353))).collect();
                assert_eq!(
                    multiplicative_convolution_mod_2n::<M>(&a, &b),
                    brute(1 << n, &a, &b),
                    "{n}"
                );
            }
        }
    }
}
