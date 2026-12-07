//! 移植元: https://maspypy.github.io/library/setfunc/subset_convolution.hpp
//!         https://maspypy.github.io/library/setfunc/sps_exp.hpp
//!         https://maspypy.github.io/library/setfunc/sps_inv.hpp
//!         https://maspypy.github.io/library/setfunc/sps_log.hpp
//!         https://maspypy.github.io/library/setfunc/sps_composition.hpp
//!         https://maspypy.github.io/library/setfunc/power_projection_of_sps.hpp

use super::transform::{ranked_mobius, ranked_zeta, subset_convolution};
use std::ops::{Add, Mul, Sub};

// region: Sps requires=BitwiseTransform
/// 集合べき級数(長さ $2^n$ の列、積は部分集合畳み込み)の2乗。K は n + 1 以上の定数。
pub fn subset_convolution_square<T, const K: usize>(a: &[T]) -> Vec<T>
where
    T: Copy + Default + Add<Output = T> + Sub<Output = T> + Mul<Output = T>,
{
    let mut ra = ranked_zeta::<T, K>(a);
    let n = a.len().trailing_zeros() as usize;
    for f in ra.iter_mut() {
        for d in (0..=n).rev() {
            let mut x = T::default();
            for i in 0..=d {
                x = x + f[i] * f[d - i];
            }
            f[d] = x;
        }
    }
    ranked_mobius(ra)
}

/// exp(s) = Σ s^i / i!。s[0] = 0 であること。`one` は乗法の単位元。
/// 連結な部分集合ごとの数え上げ s から、「連結成分に分ける」数え上げを作る。
pub fn sps_exp<T, const K: usize>(s: &[T], one: T) -> Vec<T>
where
    T: Copy + Default + Add<Output = T> + Sub<Output = T> + Mul<Output = T>,
{
    let n = s.len().trailing_zeros() as usize;
    assert_eq!(s.len(), 1 << n);
    let mut dp = vec![T::default(); 1 << n];
    dp[0] = one;
    // 要素 i を含む集合の欄 = s の上半分 × それまでの dp
    for i in 0..n {
        let a = subset_convolution::<T, K>(&s[1 << i..2 << i], &dp[..1 << i]);
        dp[1 << i..2 << i].copy_from_slice(&a);
    }
    dp
}

/// 部分集合畳み込みでの逆元。a[0] = 1 であること。
pub fn sps_inv<T, const K: usize>(a: &[T], one: T) -> Vec<T>
where
    T: Copy + Default + Add<Output = T> + Sub<Output = T> + Mul<Output = T>,
{
    let n = a.len().trailing_zeros() as usize;
    assert_eq!(a.len(), 1 << n);
    let mut ra = ranked_zeta::<T, K>(a);
    for f in ra.iter_mut() {
        let mut g = [T::default(); K];
        g[0] = one;
        for k in 1..=n {
            for i in 0..k {
                g[k] = g[k] - g[i] * f[k - i];
            }
        }
        *f = g;
    }
    ranked_mobius(ra)
}

/// log(a)。a[0] = 1 であること。`sps_exp` の逆。
pub fn sps_log<T, const K: usize>(a: &[T]) -> Vec<T>
where
    T: Copy + Default + Add<Output = T> + Sub<Output = T> + Mul<Output = T>,
{
    let n = a.len().trailing_zeros() as usize;
    assert_eq!(a.len(), 1 << n);
    let mut s = vec![T::default(); 1 << n];
    // exp の手順を逆にたどる: 上半分 = (求める s の上半分) × 下半分、を s について解く
    for i in (0..n).rev() {
        let mut ra = ranked_zeta::<T, K>(&a[1 << i..2 << i]);
        let rb = ranked_zeta::<T, K>(&a[..1 << i]);
        for (f, g) in ra.iter_mut().zip(&rb) {
            for d in 0..=i {
                for j in 0..d {
                    f[d] = f[d] - f[j] * g[d - j];
                }
            }
        }
        s[1 << i..2 << i].copy_from_slice(&ranked_mobius(ra));
    }
    s
}

/// Σ f[i] s^i / i!(s^i は部分集合畳み込みでの i 乗)。s[0] = 0 であること。
pub fn sps_composition_egf<T, const K: usize>(f: &[T], s: &[T]) -> Vec<T>
where
    T: Copy + Default + Add<Output = T> + Sub<Output = T> + Mul<Output = T>,
{
    let n = s.len().trailing_zeros() as usize;
    assert_eq!(s.len(), 1 << n);
    if f.is_empty() {
        return vec![T::default(); 1 << n];
    }
    let f = &f[..f.len().min(n + 1)];
    let deg = f.len() - 1;
    let zs: Vec<Vec<[T; K]>> = (0..n).map(|i| ranked_zeta::<T, K>(&s[1 << i..2 << i])).collect();
    // dp = f の d 階導関数に s を入れたもの(下位 n - d 個の要素の上で)。d = deg から下げていく
    let mut dp = vec![T::default(); 1 << (n - deg)];
    dp[0] = f[deg];
    for d in (0..deg).rev() {
        let mut newdp = vec![T::default(); 1 << (n - d)];
        newdp[0] = f[d];
        let zdp = ranked_zeta::<T, K>(&dp);
        for i in 0..n - d {
            let mut znew = vec![[T::default(); K]; 1 << i];
            for k in 0..1 << i {
                for p in 0..=i {
                    for q in 0..=i - p {
                        znew[k][p + q] = znew[k][p + q] + zdp[k][p] * zs[i][k][q];
                    }
                }
            }
            newdp[1 << i..2 << i].copy_from_slice(&ranked_mobius(znew));
        }
        dp = newdp;
    }
    dp
}

/// Σ f[i] s^i。s[0] は 0 でなくてよい。`one` は乗法の単位元。
pub fn sps_composition_poly<T, const K: usize>(f: &[T], s: &[T], one: T) -> Vec<T>
where
    T: Copy + Default + Add<Output = T> + Sub<Output = T> + Mul<Output = T>,
{
    let n = s.len().trailing_zeros() as usize;
    assert_eq!(s.len(), 1 << n);
    if f.is_empty() {
        return vec![T::default(); 1 << n];
    }
    // f(x + c) の n 次までの係数を求め、s[0] = 0 の場合に帰着する
    let deg = (f.len() - 1).min(n);
    let mut g = vec![T::default(); deg + 1];
    let mut s = s.to_vec();
    let c = s[0];
    s[0] = T::default();
    let mut pow = vec![T::default(); deg + 1];
    pow[0] = one;
    for &fi in f {
        for j in 0..=deg {
            g[j] = g[j] + fi * pow[j];
        }
        for j in (0..=deg).rev() {
            pow[j] = pow[j] * c + if j == 0 { T::default() } else { pow[j - 1] };
        }
    }
    // next_j は j + 1 を環の元として持ったもの(整数から環への変換がないので足して作る)
    let (mut factorial, mut next_j) = (one, one);
    for gj in g.iter_mut() {
        *gj = *gj * factorial;
        factorial = factorial * next_j;
        next_j = next_j + one;
    }
    sps_composition_egf::<T, K>(&g, &s)
}

/// a -> (a と s の部分集合畳み込み)という線形写像の転置を x に当てる。
/// y[i] = Σ_{j ⊇ i} x[j] s[j \ i]。
pub fn transposed_subset_convolution<T, const K: usize>(s: &[T], x: &[T]) -> Vec<T>
where
    T: Copy + Default + Add<Output = T> + Sub<Output = T> + Mul<Output = T>,
{
    let rev: Vec<T> = x.iter().rev().copied().collect();
    let mut y = subset_convolution::<T, K>(&rev, s);
    y.reverse();
    y
}

/// k = 0..=n について Σ_i wt[i] (s^k / k!)[i]。s[0] = 0 であること。
pub fn power_projection_of_sps_egf<T, const K: usize>(wt: &[T], s: &[T]) -> Vec<T>
where
    T: Copy + Default + Add<Output = T> + Sub<Output = T> + Mul<Output = T>,
{
    let n = s.len().trailing_zeros() as usize;
    assert!(s.len() == 1 << n && wt.len() == 1 << n);
    let mut y = vec![T::default(); n + 1];
    y[0] = wt[0];
    let mut dp = wt.to_vec();
    for i in 0..n {
        let mut newdp = vec![T::default(); 1 << (n - 1 - i)];
        for j in 0..n - i {
            let b = transposed_subset_convolution::<T, K>(&s[1 << j..2 << j], &dp[1 << j..2 << j]);
            for (k, &v) in b.iter().enumerate() {
                newdp[k] = newdp[k] + v;
            }
        }
        dp = newdp;
        y[1 + i] = dp[0];
    }
    y
}

/// k = 0..m について Σ_i wt[i] (s^k)[i]。s[0] は 0 でなくてよい。`one` は乗法の単位元。
///
/// 元は階乗の逆元と畳み込みで戻すが、ここは k!/(k-j)! を直接掛ける($O(n m)$、割り算なし)。
pub fn power_projection_of_sps<T, const K: usize>(wt: &[T], s: &[T], m: usize, one: T) -> Vec<T>
where
    T: Copy + Default + Add<Output = T> + Sub<Output = T> + Mul<Output = T>,
{
    let n = s.len().trailing_zeros() as usize;
    let mut s = s.to_vec();
    let c = s[0];
    s[0] = T::default();
    let x = power_projection_of_sps_egf::<T, K>(wt, &s);
    // (s0 + c)^k = Σ_j C(k, j) c^(k-j) s0^j なので、答え[k] = Σ_j x[j] c^(k-j) k (k-1) ... (k-j+1)
    let mut res = vec![T::default(); m];
    // cpow[t] = c^t、ints[t] = t
    let (mut cpow, mut ints) = (vec![one; m.max(1)], vec![T::default(); m.max(1)]);
    for t in 1..m {
        cpow[t] = cpow[t - 1] * c;
        ints[t] = ints[t - 1] + one;
    }
    for k in 0..m {
        let mut falling = one;
        for j in 0..=k.min(n) {
            res[k] = res[k] + x[j] * cpow[k - j] * falling;
            falling = falling * ints[k - j];
        }
    }
    res
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;
    use ac_library::ModInt998244353 as Mint;

    const K: usize = 8;

    fn random(n: usize, a0: Option<u32>) -> Vec<Mint> {
        let mut a: Vec<Mint> = (0..1 << n).map(|_| Mint::new(rng(998244353))).collect();
        if let Some(v) = a0 {
            a[0] = Mint::new(v);
        }
        a
    }

    fn conv(a: &[Mint], b: &[Mint]) -> Vec<Mint> {
        let mut c = vec![Mint::new(0); a.len()];
        for s in 0..a.len() {
            for t in 0..a.len() {
                if s & t == 0 {
                    c[s | t] += a[s] * b[t];
                }
            }
        }
        c
    }

    /// s^0, s^1, ..., s^(m-1)
    fn powers(s: &[Mint], m: usize) -> Vec<Vec<Mint>> {
        let mut p = vec![Mint::new(0); s.len()];
        p[0] = Mint::new(1);
        let mut res = Vec::new();
        for _ in 0..m {
            res.push(p.clone());
            p = conv(&p, s);
        }
        res
    }

    fn fact(k: usize) -> Mint {
        (1..=k).map(Mint::new).product()
    }

    #[test]
    fn naive() {
        let one = Mint::new(1);
        for n in 0..=6 {
            for _ in 0..5 {
                let a = random(n, None);
                assert_eq!(subset_convolution_square::<Mint, K>(&a), conv(&a, &a));

                let s = random(n, Some(0));
                let pw = powers(&s, n + 1);
                let mut want = vec![Mint::new(0); 1 << n];
                for (k, p) in pw.iter().enumerate() {
                    for i in 0..1 << n {
                        want[i] += p[i] / fact(k);
                    }
                }
                let e = sps_exp::<Mint, K>(&s, one);
                assert_eq!(e, want);
                assert_eq!(sps_log::<Mint, K>(&e), s);

                let a = random(n, Some(1));
                let mut unit = vec![Mint::new(0); 1 << n];
                unit[0] = one;
                assert_eq!(conv(&a, &sps_inv::<Mint, K>(&a, one)), unit);

                let f: Vec<Mint> = (0..rng(10)).map(|_| Mint::new(rng(998244353))).collect();
                let mut want = vec![Mint::new(0); 1 << n];
                for (k, p) in pw.iter().enumerate().take(f.len()) {
                    for i in 0..1 << n {
                        want[i] += f[k] * p[i] / fact(k);
                    }
                }
                assert_eq!(sps_composition_egf::<Mint, K>(&f, &s), want);

                // s[0] != 0 なら s^k は n 乗より先も消えない
                let t = random(n, None);
                let pw = powers(&t, f.len());
                let mut want = vec![Mint::new(0); 1 << n];
                for (k, p) in pw.iter().enumerate() {
                    for i in 0..1 << n {
                        want[i] += f[k] * p[i];
                    }
                }
                assert_eq!(sps_composition_poly::<Mint, K>(&f, &t, one), want);

                let wt = random(n, None);
                let dot = |p: &[Mint]| (0..1 << n).map(|i| wt[i] * p[i]).sum::<Mint>();
                let x = random(n, None);
                let y = transposed_subset_convolution::<Mint, K>(&s, &x);
                assert_eq!(
                    (0..1 << n).map(|i| x[i] * conv(&a, &s)[i]).sum::<Mint>(),
                    (0..1 << n).map(|i| y[i] * a[i]).sum::<Mint>()
                );
                let want: Vec<Mint> = powers(&s, n + 1)
                    .iter()
                    .enumerate()
                    .map(|(k, p)| dot(p) / fact(k))
                    .collect();
                assert_eq!(power_projection_of_sps_egf::<Mint, K>(&wt, &s), want);
                let m = rng(12) as usize;
                let want: Vec<Mint> = powers(&t, m).iter().map(|p| dot(p)).collect();
                assert_eq!(power_projection_of_sps::<Mint, K>(&wt, &t, m, one), want);
            }
        }
    }
}
