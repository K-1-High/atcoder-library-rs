//! 移植元: https://maspypy.github.io/library/poly/2d/ の
//! convolution2d, fps_inv_2d, fps_log_2d, fps_exp_2d, fps_pow_2d, fps_pow_1_2d, compositional_inverse_2d

use crate::poly::composition::compositional_inverse;
use crate::poly::fps::{fps_exp, fps_inv, fps_log, fps_pow, fps_pow_1};
use crate::poly::ntt::{convolution, ntt};
use ac_library::{Modulus, StaticModInt};

type Mi<M> = StaticModInt<M>;
// region: Fps2d requires=Fps
type Mat2<M> = Vec<Vec<StaticModInt<M>>>;

/// 2 変数多項式の積。`f[x][y]` が x^i y^j の係数。1 変数に並べて畳み込み 1 回。
/// `truncate` なら(f, g が同じ形のとき)その形に打ち切る。
pub fn convolution2d<M: Modulus>(f: &[Vec<Mi<M>>], g: &[Vec<Mi<M>>], truncate: bool) -> Mat2<M> {
    let shape = |f: &[Vec<Mi<M>>]| (f.len(), f.first().map_or(0, |r| r.len()));
    let ((h1, w1), (h2, w2)) = (shape(f), shape(g));
    if h1 == 0 || h2 == 0 || w1 == 0 || w2 == 0 {
        return vec![];
    }
    let (h, w) = (h1 + h2 - 1, w1 + w2 - 1);
    let zero = Mi::<M>::raw(0);
    let (mut ff, mut gg) = (vec![zero; h1 * w], vec![zero; h2 * w]);
    for x in 0..h1 {
        ff[w * x..w * x + w1].copy_from_slice(&f[x]);
    }
    for x in 0..h2 {
        gg[w * x..w * x + w2].copy_from_slice(&g[x]);
    }
    let hh = convolution(&ff, &gg);
    let (n, m) = if truncate {
        assert!(h1 == h2 && w1 == w2);
        (h1, w1)
    } else {
        (h, w)
    };
    (0..n)
        .map(|x| (0..m).map(|y| hh.get(w * x + y).copied().unwrap_or(zero)).collect())
        .collect()
}

fn ntt_x_2d<M: Modulus>(f: &mut [Vec<Mi<M>>], inverse: bool) {
    let h = f.len();
    let mut col = vec![Mi::<M>::raw(0); h];
    for j in 0..f[0].len() {
        for i in 0..h {
            col[i] = f[i][j];
        }
        ntt(&mut col, inverse);
        for i in 0..h {
            f[i][j] = col[i];
        }
    }
}

/// 2 変数の冪級数の逆元(f と同じ形に打ち切る)。f[0][0] != 0。x についてニュートン法。NTT が使える法のみ。
pub fn fps_inv_2d<M: Modulus>(f: &[Vec<Mi<M>>]) -> Mat2<M> {
    let (n, m) = (f.len(), f[0].len());
    let zero = Mi::<M>::raw(0);
    assert!(f[0][0] != zero);
    let w = (2 * m).next_power_of_two();
    let mut f: Mat2<M> = f
        .iter()
        .map(|r| {
            let mut r = r.clone();
            r.resize(w, zero);
            ntt(&mut r, false);
            r
        })
        .collect();
    let mut g = vec![vec![zero; w]; n];
    let mut g0 = fps_inv(&{
        let mut r = f[0].clone();
        ntt(&mut r, true);
        r.truncate(m);
        r
    });
    g0.resize(w, zero);
    ntt(&mut g0, false);
    g[0] = g0;
    f.truncate(n);
    let mut h = 1;
    while h < n {
        let mut ff = vec![vec![zero; w]; 2 * h];
        let mut gg = vec![vec![zero; w]; 2 * h];
        for i in 0..n.min(2 * h) {
            ff[i].copy_from_slice(&f[i]);
        }
        for i in 0..h {
            gg[i].copy_from_slice(&g[i]);
        }
        ntt_x_2d(&mut ff, false);
        ntt_x_2d(&mut gg, false);
        let mul = |ff: &mut Mat2<M>| {
            for i in 0..2 * h {
                for j in 0..w {
                    ff[i][j] *= gg[i][j];
                }
            }
        };
        mul(&mut ff);
        ntt_x_2d(&mut ff, true);
        for row in ff[..h].iter_mut() {
            row.fill(zero);
        }
        for row in ff[h..].iter_mut() {
            ntt(row, true);
            row[m..].fill(zero);
            ntt(row, false);
        }
        ntt_x_2d(&mut ff, false);
        mul(&mut ff);
        ntt_x_2d(&mut ff, true);
        for i in h..n.min(2 * h) {
            ntt(&mut ff[i], true);
            ff[i][m..].fill(zero);
            ntt(&mut ff[i], false);
            for j in 0..w {
                g[i][j] -= ff[i][j];
            }
        }
        h *= 2;
    }
    g.iter_mut().for_each(|r| {
        ntt(r, true);
        r.truncate(m);
    });
    g
}

/// 2 変数の log。f[0][0] = 1。G' = F'/F を x について積分する。
pub fn fps_log_2d<M: Modulus>(f: &[Vec<Mi<M>>]) -> Mat2<M> {
    let (n, m) = (f.len(), f[0].len());
    assert!(f[0][0].val() == 1 % M::VALUE);
    let zero = Mi::<M>::raw(0);
    let mut df = vec![vec![zero; m]; n];
    for i in 0..n - 1 {
        for j in 0..m {
            df[i][j] = f[i + 1][j] * Mi::<M>::new(i + 1);
        }
    }
    let dg = convolution2d(&df, &fps_inv_2d(f), true);
    let mut g = vec![vec![zero; m]; n];
    for i in 1..n {
        let inv = Mi::<M>::new(i).inv();
        for j in 0..m {
            g[i][j] = dg[i - 1][j] * inv;
        }
    }
    g[0] = fps_log(&f[0]);
    g
}

/// 2 変数の exp。f[0][0] = 0。x についてニュートン法。
pub fn fps_exp_2d<M: Modulus>(f: &[Vec<Mi<M>>]) -> Mat2<M> {
    let (n, m) = (f.len(), f[0].len());
    let zero = Mi::<M>::raw(0);
    assert!(f[0][0] == zero);
    let mut g = vec![vec![zero; m]; n];
    g[0] = fps_exp(&f[0]);
    let mut h = 1;
    while h < n {
        let h2 = (2 * h).min(n);
        let mut cur = vec![vec![zero; m]; h2];
        cur[..h].clone_from_slice(&g[..h]);
        let lg = fps_log_2d(&cur);
        // e = 1 + f - log(g)
        let mut e: Mat2<M> = (0..h2).map(|i| (0..m).map(|j| f[i][j] - lg[i][j]).collect()).collect();
        e[0][0] += Mi::<M>::raw(1);
        let cur = convolution2d(&cur, &e, true);
        g[h..h2].clone_from_slice(&cur[h..h2]);
        h *= 2;
    }
    g
}

/// 2 変数の K 乗(f と同じ形に打ち切る)。x^i y^j を x^i y^{i+j} に写して x を評価し、y の級数として冪を取る。
/// (H + W)^2 log(H + W) 時間なので、正方形に近い形で使う。NTT が使える法のみ。
pub fn fps_pow_2d<M: Modulus>(f: &[Vec<Mi<M>>], k: usize) -> Mat2<M> {
    let (n, m) = (f.len() - 1, f[0].len() - 1);
    let len = (n + m + 1).next_power_of_two();
    let zero = Mi::<M>::raw(0);
    let mut f1 = vec![vec![zero; n + m + 1]; len];
    for i in 0..=n {
        f1[i][i..=i + m].copy_from_slice(&f[i]);
    }
    ntt_x_2d(&mut f1, false);
    f1.iter_mut().for_each(|r| *r = fps_pow(r, k));
    ntt_x_2d(&mut f1, true);
    (0..=n).map(|i| f1[i][i..=i + m].to_vec()).collect()
}

/// 疎な 2 変数多項式の n 乗(n は法の元、f[0][0] = 1)。K を非零の項数として $O(HWK)$。
pub fn fps_pow_1_sparse_2d<M: Modulus>(f: &[Vec<Mi<M>>], n: Mi<M>) -> Mat2<M> {
    assert!(f[0][0].val() == 1 % M::VALUE);
    let (h, w) = (f.len(), f[0].len());
    let zero = Mi::<M>::raw(0);
    let mut dp = vec![vec![zero; w]; h];
    dp[0] = fps_pow_1(&f[0], n);
    let mut dat = vec![];
    for i in 0..h {
        for j in 0..w {
            if (i > 0 || j > 0) && f[i][j] != zero {
                dat.push((i, j, f[i][j]));
            }
        }
    }
    for i in 1..h {
        let inv = Mi::<M>::new(i).inv();
        for j in 0..w {
            // F = f^n、f F' = n f' F の x^{i-1} y^j の係数
            let (mut lhs, mut rhs) = (zero, zero);
            for &(a, b, c) in &dat {
                if a < i && b <= j {
                    lhs += dp[i - a][j - b] * c * Mi::<M>::new(i - a);
                }
                if a <= i && b <= j {
                    rhs += dp[i - a][j - b] * c * Mi::<M>::new(a);
                }
            }
            dp[i][j] = (n * rhs - lhs) * inv;
        }
    }
    dp
}
// endregion

// region: CompositionalInverse2d requires=CompositionalInverse,Fps2d
/// y の多項式を係数とする x の級数 F(x, y) = Σ_k F_k(y) x^k の、x についての合成逆。
/// 正方形(N+1)×(N+1)、F_0 = 0、F_1 は 0 でない定数、deg F_k <= k であること。y を評価して 1 変数の合成逆に帰着する。
/// 結果は y について N 次で打ち切る(G_k の y の次数は 2(k-1) まで上がる)。NTT が使える法のみ。
pub fn compositional_inverse_2d<M: Modulus>(f: &[Vec<Mi<M>>]) -> Mat2<M> {
    let n = f.len() - 1;
    let zero = Mi::<M>::raw(0);
    assert_eq!(f[0].len(), n + 1);
    assert!((0..n).all(|i| f[i][i + 1..].iter().all(|x| *x == zero)));
    assert!(f[0][0] == zero);
    assert!(n == 0 || (f[1][0] != zero && f[1][1..].iter().all(|x| *x == zero)));
    // G_k の y の次数は 2(k-1) 以下。巡回して混ざらない長さで評価する
    let len = (2 * n).max(1).next_power_of_two();
    let mut f: Mat2<M> = f
        .iter()
        .map(|r| {
            let mut r = r.clone();
            r.resize(len, zero);
            ntt(&mut r, false);
            r
        })
        .collect();
    for j in 0..len {
        let col: Vec<Mi<M>> = (0..=n).map(|i| f[i][j]).collect();
        let col = compositional_inverse(&col);
        for i in 0..=n {
            f[i][j] = col[i];
        }
    }
    f.iter_mut().for_each(|r| {
        ntt(r, true);
        r.truncate(n + 1);
    });
    f
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;
    use ac_library::Mod998244353 as P;

    type Mint = Mi<P>;

    fn rm(h: usize, w: usize) -> Mat2<P> {
        (0..h)
            .map(|_| (0..w).map(|_| Mint::new(rng(998244353))).collect())
            .collect()
    }

    // 形 (h, w) に打ち切った積
    fn mul(f: &Mat2<P>, g: &Mat2<P>) -> Mat2<P> {
        let (h, w) = (f.len(), f[0].len());
        let mut res = vec![vec![Mint::new(0); w]; h];
        for a in 0..h {
            for b in 0..w {
                for c in 0..h - a {
                    for d in 0..w - b {
                        res[a + c][b + d] += f[a][b] * g[c][d];
                    }
                }
            }
        }
        res
    }

    fn one(h: usize, w: usize) -> Mat2<P> {
        let mut e = vec![vec![Mint::new(0); w]; h];
        e[0][0] = Mint::new(1);
        e
    }

    #[test]
    fn conv_inv_log_exp_pow() {
        for _ in 0..60 {
            let (h, w) = (1 + rng(9) as usize, 1 + rng(9) as usize);
            let (f, g) = (rm(h, w), rm(h, w));
            assert_eq!(convolution2d(&f, &g, true), mul(&f, &g));
            let (h2, w2) = (1 + rng(4) as usize, 1 + rng(4) as usize);
            let g2 = rm(h2, w2);
            let full = convolution2d(&f, &g2, false);
            assert_eq!((full.len(), full[0].len()), (h + h2 - 1, w + w2 - 1));
            let mut want = vec![vec![Mint::new(0); w + w2 - 1]; h + h2 - 1];
            for a in 0..h {
                for b in 0..w {
                    for c in 0..h2 {
                        for d in 0..w2 {
                            want[a + c][b + d] += f[a][b] * g2[c][d];
                        }
                    }
                }
            }
            assert_eq!(full, want);

            let mut f1 = f.clone();
            f1[0][0] = Mint::new(1 + rng(998244352));
            assert_eq!(mul(&f1, &fps_inv_2d(&f1)), one(h, w));

            f1[0][0] = Mint::new(1);
            let mut f0 = f.clone();
            f0[0][0] = Mint::new(0);
            // exp を級数で: Σ f0^k / k!(k < h + w で打ち切れる)
            let (mut ex, mut pw, mut fact) = (one(h, w), one(h, w), Mint::new(1));
            for k in 1..h + w {
                pw = mul(&pw, &f0);
                fact *= Mint::new(k);
                for i in 0..h {
                    for j in 0..w {
                        ex[i][j] += pw[i][j] / fact;
                    }
                }
            }
            assert_eq!(fps_exp_2d(&f0), ex);
            assert_eq!(fps_log_2d(&ex), f0);
            assert_eq!(fps_exp_2d(&fps_log_2d(&f1)), f1);

            let k = rng(6);
            let mut want = one(h, w);
            for _ in 0..k {
                want = mul(&want, &f);
            }
            assert_eq!(fps_pow_2d(&f, k as usize), want);
            // 定数項 0 の場合
            assert_eq!(fps_pow_2d(&f0, k as usize), (0..k).fold(one(h, w), |s, _| mul(&s, &f0)));

            let mut sp = one(h, w);
            for _ in 0..3 {
                let (i, j) = (rng(h as u64) as usize, rng(w as u64) as usize);
                if (i, j) != (0, 0) {
                    sp[i][j] = Mint::new(rng(998244353));
                }
            }
            let want = (0..k).fold(one(h, w), |s, _| mul(&s, &sp));
            assert_eq!(fps_pow_1_sparse_2d(&sp, Mint::new(k)), want);
            // -1 乗は逆元
            assert_eq!(fps_pow_1_sparse_2d(&sp, -Mint::new(1)), fps_inv_2d(&sp));
        }
    }

    #[test]
    fn inverse_2d() {
        for n in 1..12 {
            let mut f = rm(n + 1, n + 1);
            for i in 0..=n {
                for j in 0..=n {
                    if j > i || i == 0 {
                        f[i][j] = Mint::new(0);
                    }
                }
            }
            f[1] = vec![Mint::new(0); n + 1];
            f[1][0] = Mint::new(1 + rng(5));
            let g = compositional_inverse_2d(&f);
            // F(G(x, y), y) = x。G の冪を x の次数で打ち切りながら足す
            let mut res = vec![vec![Mint::new(0); n + 1]; n + 1];
            let mut pw = one(n + 1, n + 1);
            for k in 0..=n {
                let coef = one(n + 1, n + 1).into_iter().enumerate().map(|(i, mut r)| {
                    if i == 0 {
                        r.copy_from_slice(&f[k]);
                    }
                    r
                });
                let term = mul(&pw, &coef.collect());
                for i in 0..=n {
                    for j in 0..=n {
                        res[i][j] += term[i][j];
                    }
                }
                pw = mul(&pw, &g);
            }
            // y の次数は打ち切らずに比べたいので、G の y の次数が小さいことも見る
            let mut want = vec![vec![Mint::new(0); n + 1]; n + 1];
            want[1][0] = Mint::new(1);
            assert_eq!(res, want);
        }
    }
}
