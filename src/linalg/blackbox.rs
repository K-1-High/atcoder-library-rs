//! 移植元: https://maspypy.github.io/library/linalg/blackbox/ の
//! min_poly, det, pascal, solve_linear, vandermonde

use crate::poly::fps::{SubproductTree, fact_table, fps_div, multipoint_eval, multipoint_interpolate};
use crate::poly::misc::sum_of_rationals_1;
use crate::poly::ntt::convolution;
use crate::poly::poly_gcd::find_linear_rec;
use crate::random::rng;
use ac_library::{Modulus, StaticModInt};

// region: BlackboxLinear requires=PolyGcd,Rng
/// 「行列 A を掛ける」関数だけから A の最小多項式を求める(Wiedemann 法)。低い次数から、最高次の係数は 1。
/// 関数を 2N + 10 回呼ぶ(線形漸化式の復元に 2N 項あれば足り、余りは乱択の取りこぼしへの余裕)。乱択で、誤る確率は O(N / mod)。
pub fn blackbox_min_poly<M: Modulus>(
    n: usize,
    mut f: impl FnMut(Vec<StaticModInt<M>>) -> Vec<StaticModInt<M>>,
) -> Vec<StaticModInt<M>> {
    let rv = || -> Vec<StaticModInt<M>> { (0..n).map(|_| StaticModInt::new(rng(M::VALUE as u64))).collect() };
    let (c, mut v) = (rv(), rv());
    let mut s = Vec::with_capacity(2 * n + 10);
    for _ in 0..2 * n + 10 {
        s.push(
            c.iter()
                .zip(&v)
                .fold(StaticModInt::<M>::raw(0), |s, (&x, &y)| s + x * y),
        );
        v = f(v);
    }
    let mut s = find_linear_rec(&s);
    s.reverse();
    s
}

/// 「行列 A を掛ける」関数だけから det A を求める。疎行列なら $O(N (N + \text{nnz}))$。
pub fn blackbox_det<M: Modulus>(
    n: usize,
    mut apply: impl FnMut(Vec<StaticModInt<M>>) -> Vec<StaticModInt<M>>,
) -> StaticModInt<M> {
    // ランダムな対角行列を掛けて、最小多項式と固有多項式を一致させる
    let c: Vec<StaticModInt<M>> = (0..n)
        .map(|_| StaticModInt::new(1 + rng(M::VALUE as u64 - 1)))
        .collect();
    let r = c.iter().fold(StaticModInt::<M>::raw(1), |s, &x| s * x);
    let f = blackbox_min_poly(n, |mut v: Vec<StaticModInt<M>>| {
        v.iter_mut().zip(&c).for_each(|(x, &y)| *x *= y);
        apply(v)
    });
    let det = if f.len() == n + 1 { f[0] } else { StaticModInt::raw(0) };
    (if n & 1 == 1 { -det } else { det }) / r
}

/// 「A を掛ける」「A^T を掛ける」関数だけから A x = b(A は n 行 m 列)の解を 1 つ求める。解がない・失敗なら `None`。
/// Lanczos 法の有限体版。関数を O(min(n, m)) 回呼ぶ。https://arxiv.org/pdf/1204.3735
pub fn blackbox_solve_linear<M: Modulus>(
    n: usize,
    m: usize,
    mut apply_a: impl FnMut(Vec<StaticModInt<M>>) -> Vec<StaticModInt<M>>,
    mut apply_at: impl FnMut(Vec<StaticModInt<M>>) -> Vec<StaticModInt<M>>,
    b: &[StaticModInt<M>],
) -> Option<Vec<StaticModInt<M>>> {
    assert_eq!(b.len(), n);
    let zero = StaticModInt::<M>::raw(0);
    let rv = |k: usize| -> Vec<StaticModInt<M>> { (0..k).map(|_| StaticModInt::new(rng(M::VALUE as u64))).collect() };
    let (d1, d2) = (rv(m), rv(n));
    let scale = |v: &mut [StaticModInt<M>], d: &[StaticModInt<M>]| v.iter_mut().zip(d).for_each(|(x, &y)| *x *= y);
    let dot = |a: &[StaticModInt<M>], b: &[StaticModInt<M>]| a.iter().zip(b).fold(zero, |s, (&x, &y)| s + x * y);
    let is_zero = |a: &[StaticModInt<M>]| a.iter().all(|x| *x == zero);
    // c = D1 A^T D2 b
    let mut c = b.to_vec();
    scale(&mut c, &d2);
    let mut c = apply_at(c);
    scale(&mut c, &d1);
    // Ã = D1 A^T D2 A D1(対称)。Ã x = Ã v + c を解いて v を引く
    let mut apply_tilde = |mut v: Vec<StaticModInt<M>>| -> Vec<StaticModInt<M>> {
        scale(&mut v, &d1);
        let mut v = apply_a(v);
        scale(&mut v, &d2);
        let mut v = apply_at(v);
        scale(&mut v, &d1);
        v
    };
    let v = rv(m);
    let mut tilde_b = apply_tilde(v.clone());
    tilde_b.iter_mut().zip(&c).for_each(|(x, &y)| *x += y);
    // Ã x = b̃ を共役方向の列で解く
    let bt = tilde_b;
    let mut x = vec![zero; m];
    if !is_zero(&bt) {
        let (mut w0, mut v0, mut t0) = (vec![zero; m], vec![zero; m], StaticModInt::<M>::raw(1));
        let mut w1 = bt.clone();
        let mut v1 = apply_tilde(bt.clone());
        let mut t1 = dot(&v1, &w1);
        if t1 == zero {
            return None;
        }
        let c = dot(&bt, &w1) / t1;
        for i in 0..m {
            x[i] = c * w1[i];
        }
        loop {
            let (c1, c0) = (dot(&v1, &v1) / t1, dot(&v1, &v0) / t0);
            let w2: Vec<StaticModInt<M>> = (0..m).map(|i| v1[i] - c1 * w1[i] - c0 * w0[i]).collect();
            if is_zero(&w2) {
                break;
            }
            let v2 = apply_tilde(w2.clone());
            let t2 = dot(&w2, &v2);
            if t2 == zero {
                return None;
            }
            let c = dot(&bt, &w2) / t2;
            for i in 0..m {
                x[i] += c * w2[i];
            }
            (v0, v1) = (v1, v2);
            (w0, w1) = (w1, w2);
            (t0, t1) = (t1, t2);
        }
    }
    for i in 0..m {
        x[i] -= v[i];
    }
    scale(&mut x, &d1);
    (apply_a(x.clone()) == b).then_some(x)
}

/// 疎行列(`(行, 列, 値)` の列)の連立一次方程式 A x = b の解を 1 つ。$O(\min(N, M) (N + M + \text{nnz}))$。
pub fn sparse_solve_linear<M: Modulus>(
    n: usize,
    m: usize,
    mat: &[(usize, usize, StaticModInt<M>)],
    b: &[StaticModInt<M>],
) -> Option<Vec<StaticModInt<M>>> {
    let zero = StaticModInt::<M>::raw(0);
    blackbox_solve_linear(
        n,
        m,
        |a| {
            let mut r = vec![zero; n];
            for &(i, j, x) in mat {
                r[i] += a[j] * x;
            }
            r
        },
        |a| {
            let mut r = vec![zero; m];
            for &(i, j, x) in mat {
                r[j] += a[i] * x;
            }
            r
        },
        b,
    )
}
// endregion

// region: PascalVandermonde requires=Fps,SumOfRationals
/// パスカル行列を掛ける。`transpose = false`: g[p] = Σ_q C(p, q) f[q]、`true`: g[p] = Σ_q C(q, p) f[q]。
/// `inverse` なら逆行列(符号つきの二項係数)。畳み込み 1 回、$O(N \log N)$。
pub fn pascal<M: Modulus>(f: &[StaticModInt<M>], transpose: bool, inverse: bool) -> Vec<StaticModInt<M>> {
    let n = f.len();
    if n == 0 {
        return vec![];
    }
    let (fact, ifact) = fact_table::<M>(n);
    let g: Vec<StaticModInt<M>> = (0..n)
        .map(|i| if inverse && i & 1 == 1 { -ifact[i] } else { ifact[i] })
        .collect();
    if !transpose {
        let f: Vec<StaticModInt<M>> = (0..n).map(|i| f[i] * ifact[i]).collect();
        let f = convolution(&f, &g);
        (0..n).map(|i| f[i] * fact[i]).collect()
    } else {
        let f: Vec<StaticModInt<M>> = (0..n).rev().map(|i| f[i] * fact[i]).collect();
        let f = convolution(&f, &g);
        (0..n).map(|i| f[n - 1 - i] * ifact[i]).collect()
    }
}

/// ヴァンデルモンド行列 V[p][q] = a_p^q を掛ける。`transpose = false`: g[p] = Σ_q a_p^q f[q]、`true`: g[p] = Σ_q a_q^p f[q]。
/// (false, false) は多点評価、(false, true) は補間、(true, false) は Σ f_q / (1 - a_q x) の展開、(true, true) はその逆(部分分数分解)。
/// f と a は同じ長さ。`inverse` では a が相異なること。$O(N \log^2 N)$。
pub fn vandermonde<M: Modulus>(
    f: &[StaticModInt<M>],
    a: &[StaticModInt<M>],
    transpose: bool,
    inverse: bool,
) -> Vec<StaticModInt<M>> {
    let n = f.len();
    if n == 0 {
        return vec![];
    }
    assert_eq!(a.len(), n);
    let zero = StaticModInt::<M>::raw(0);
    match (transpose, inverse) {
        (false, false) => multipoint_eval(f, a),
        (false, true) => {
            let mut g = multipoint_interpolate(a, f);
            g.resize(n, zero);
            g
        }
        (true, false) => {
            let (mut num, den) = sum_of_rationals_1(a, f);
            num.resize(n, zero);
            fps_div(&num, &den)
        }
        (true, true) => {
            let x = SubproductTree::new(a);
            // g = ∏ (1 - a x)。f g を n 次で打ち切ると分子、係数を逆順にして a_i で評価する
            let mut g = x.top().to_vec();
            g.resize(n + 1, zero);
            let mut num = convolution(f, &g);
            num.truncate(n);
            num.reverse();
            g.reverse();
            let dg: Vec<StaticModInt<M>> = (0..n).map(|i| g[i + 1] * StaticModInt::<M>::new(i + 1)).collect();
            let (num, den) = (x.evaluation(&num), x.evaluation(&dg));
            (0..n).map(|i| num[i] / den[i]).collect()
        }
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::matrix::{det, matrix_rank, solve_linear};
    use ac_library::{Mod998244353, Mod1000000007};

    type Mi<M> = StaticModInt<M>;

    fn check<M: Modulus>() {
        let md = M::VALUE as u64;
        for it in 0..200 {
            let n = it % 8;
            // 疎な行列・ランク落ちも混ぜる
            let a: Vec<Vec<Mi<M>>> = (0..n)
                .map(|_| {
                    (0..n)
                        .map(|_| {
                            if rng(3) == 0 {
                                Mi::<M>::new(rng(md))
                            } else {
                                Mi::<M>::raw(0)
                            }
                        })
                        .collect()
                })
                .collect();
            let apply = |v: Vec<Mi<M>>| -> Vec<Mi<M>> {
                a.iter()
                    .map(|r| r.iter().zip(&v).fold(Mi::<M>::raw(0), |s, (&x, &y)| s + x * y))
                    .collect()
            };
            let want = if n == 0 { Mi::<M>::raw(1) } else { det(&a) };
            assert_eq!(blackbox_det(n, apply), want);
            // 最小多項式は A を代入すると 0 になり、次数は n 以下
            let f = blackbox_min_poly(n, apply);
            assert!(f.len() <= n + 1 && f.last().unwrap().val() == 1 % M::VALUE);
            let v: Vec<Mi<M>> = (0..n).map(|_| Mi::<M>::new(rng(md))).collect();
            let mut acc = vec![Mi::<M>::raw(0); n];
            let mut pw = v.clone();
            for &c in &f {
                for i in 0..n {
                    acc[i] += c * pw[i];
                }
                pw = apply(pw);
            }
            assert!(acc.iter().all(|x| x.val() == 0));
        }
        let (mut solved, mut total) = (0, 0);
        for it in 0..300 {
            let (n, m) = (1 + it % 6, 1 + (it / 6) % 6);
            let mut mat = vec![];
            let mut dense = vec![vec![Mi::<M>::raw(0); m]; n];
            for i in 0..n {
                for j in 0..m {
                    if rng(2) == 0 {
                        let x = Mi::<M>::new(1 + rng(md - 1));
                        mat.push((i, j, x));
                        dense[i][j] = x;
                    }
                }
            }
            let consistent = rng(2) == 0;
            let b: Vec<Mi<M>> = if consistent {
                let x: Vec<Mi<M>> = (0..m).map(|_| Mi::<M>::new(rng(md))).collect();
                (0..n)
                    .map(|i| (0..m).fold(Mi::<M>::raw(0), |s, j| s + dense[i][j] * x[j]))
                    .collect()
            } else {
                (0..n).map(|_| Mi::<M>::new(rng(md))).collect()
            };
            let has = solve_linear(&dense, &b).is_some();
            let got = sparse_solve_linear(n, m, &mat, &b);
            if let Some(x) = &got {
                assert!(has);
                let ax: Vec<Mi<M>> = (0..n)
                    .map(|i| (0..m).fold(Mi::<M>::raw(0), |s, j| s + dense[i][j] * x[j]))
                    .collect();
                assert_eq!(ax, b);
            }
            if has {
                total += 1;
                solved += got.is_some() as usize;
            }
            let _ = matrix_rank(&dense);
        }
        // 解があるのに失敗するのは確率 O(N / mod) なので、まず起きない
        assert_eq!(solved, total);

        for n in [0, 1, 2, 5, 30] {
            let f: Vec<Mi<M>> = (0..n).map(|_| Mi::<M>::new(rng(md))).collect();
            let mut c = vec![vec![Mi::<M>::raw(0); n + 1]; n + 1];
            for i in 0..=n {
                c[i][0] = Mi::<M>::raw(1);
                for j in 1..=i {
                    c[i][j] = c[i - 1][j - 1] + c[i - 1][j];
                }
            }
            let g: Vec<Mi<M>> = (0..n)
                .map(|p| (0..n).fold(Mi::<M>::raw(0), |s, q| s + c[p][q] * f[q]))
                .collect();
            let gt: Vec<Mi<M>> = (0..n)
                .map(|p| (0..n).fold(Mi::<M>::raw(0), |s, q| s + c[q][p] * f[q]))
                .collect();
            assert_eq!(pascal(&f, false, false), g);
            assert_eq!(pascal(&f, true, false), gt);
            assert_eq!(pascal(&g, false, true), f);
            assert_eq!(pascal(&gt, true, true), f);

            // 相異なる点
            let a: Vec<Mi<M>> = (0..n).map(|i| Mi::<M>::new(i as u64 * 1000 + rng(1000))).collect();
            let g: Vec<Mi<M>> = (0..n)
                .map(|p| (0..n).fold(Mi::<M>::raw(0), |s, q| s + a[p].pow(q as u64) * f[q]))
                .collect();
            let gt: Vec<Mi<M>> = (0..n)
                .map(|p| (0..n).fold(Mi::<M>::raw(0), |s, q| s + a[q].pow(p as u64) * f[q]))
                .collect();
            assert_eq!(vandermonde(&f, &a, false, false), g);
            assert_eq!(vandermonde(&f, &a, true, false), gt);
            assert_eq!(vandermonde(&g, &a, false, true), f);
            assert_eq!(vandermonde(&gt, &a, true, true), f);
        }
    }

    #[test]
    fn blackbox() {
        check::<Mod998244353>();
        check::<Mod1000000007>();
    }
}
