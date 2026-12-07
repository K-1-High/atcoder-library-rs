//! 移植元: https://maspypy.github.io/library/nt/array_on_divisors.hpp
//!         https://maspypy.github.io/library/nt/dirichlet.hpp

use crate::nt::prime::{factor, integer_kth_root};
use rustc_hash::FxHashMap;
use std::ops::{Add, Div, Mul, Sub};

// region: ArrayOnDivisors requires=Factor
/// N の約数を添字にした配列。約数を「素因数ごとの指数の混合進法」の順に並べるので、
/// 約数・倍数についてのゼータ変換とメビウス変換が、素因数ごとの累積和で書ける。
pub struct ArrayOnDivisors<T> {
    pub pf: Vec<(usize, u32)>,
    /// 約数の一覧(`dat` と同じ並び。昇順ではない)。
    pub divs: Vec<usize>,
    pub dat: Vec<T>,
    mp: FxHashMap<usize, usize>,
}

impl<T: Copy + Default> ArrayOnDivisors<T> {
    pub fn new(n: usize) -> Self {
        Self::from_factor(factor(n).into_iter().map(|(p, e)| (p, e as u32)).collect())
    }

    pub fn from_factor(pf: Vec<(usize, u32)>) -> Self {
        let mut divs = vec![1usize];
        for &(p, e) in &pf {
            let l = divs.len();
            let mut q = p;
            for _ in 0..e {
                for i in 0..l {
                    divs.push(divs[i] * q);
                }
                q = q.wrapping_mul(p);
            }
        }
        let mp = divs.iter().enumerate().map(|(i, &d)| (d, i)).collect();
        Self {
            pf,
            dat: vec![T::default(); divs.len()],
            divs,
            mp,
        }
    }

    /// 約数 d の値。
    pub fn get(&self, d: usize) -> T {
        self.dat[self.mp[&d]]
    }

    pub fn get_mut(&mut self, d: usize) -> &mut T {
        let i = self.mp[&d];
        &mut self.dat[i]
    }

    /// 全部の約数 d に f(d) を入れる。
    pub fn set(&mut self, f: impl Fn(usize) -> T) {
        for i in 0..self.divs.len() {
            self.dat[i] = f(self.divs[i]);
        }
    }

    /// (約数, 値) を並びの順に。
    pub fn iter(&self) -> impl Iterator<Item = (usize, T)> + '_ {
        self.divs.iter().copied().zip(self.dat.iter().copied())
    }

    /// 素数冪での値 f(p, k) から、乗法的関数として全部の約数での値を作る(`one` は 1 での値)。
    pub fn set_multiplicative(&mut self, one: T, f: impl Fn(usize, u32) -> T)
    where
        T: Mul<Output = T>,
    {
        self.dat.clear();
        self.dat.push(one);
        for &(p, e) in &self.pf {
            let n = self.dat.len();
            for k in 1..=e {
                for i in 0..n {
                    let v = self.dat[i] * f(p, k);
                    self.dat.push(v);
                }
            }
        }
    }

    // 素因数ごとに、指数が 1 違う隣どうし (lo, hi) について op を呼ぶ。rev なら指数の大きい方から
    fn sweep(&mut self, rev: bool, mut op: impl FnMut(&mut [T], usize, usize)) {
        let mut k = 1;
        for &(_, e) in &self.pf {
            let md = k * (e as usize + 1);
            for i in 0..self.divs.len() / md {
                if rev {
                    for j in (0..md - k).rev() {
                        op(&mut self.dat, md * i + j, md * i + j + k);
                    }
                } else {
                    for j in 0..md - k {
                        op(&mut self.dat, md * i + j, md * i + j + k);
                    }
                }
            }
            k = md;
        }
    }

    /// dat[d] ← Σ_{d | m} dat[m](`add` で足す)。
    pub fn multiple_zeta_by(&mut self, add: impl Fn(T, T) -> T) {
        self.sweep(true, |d, lo, hi| d[lo] = add(d[lo], d[hi]));
    }
    /// `multiple_zeta_by` の逆。
    pub fn multiple_mobius_by(&mut self, sub: impl Fn(T, T) -> T) {
        self.sweep(false, |d, lo, hi| d[lo] = sub(d[lo], d[hi]));
    }
    /// dat[d] ← Σ_{m | d} dat[m]。
    pub fn divisor_zeta_by(&mut self, add: impl Fn(T, T) -> T) {
        self.sweep(false, |d, lo, hi| d[hi] = add(d[hi], d[lo]));
    }
    /// `divisor_zeta_by` の逆。
    pub fn divisor_mobius_by(&mut self, sub: impl Fn(T, T) -> T) {
        self.sweep(true, |d, lo, hi| d[hi] = sub(d[hi], d[lo]));
    }

    /// n(N の約数)の約数の一覧。
    pub fn get_divisors(&self, n: usize) -> Vec<usize> {
    let mut n = n;
        let mut dp = vec![1usize];
        for &(p, _) in &self.pf {
            let mut e = 0;
            while n % p == 0 {
                n /= p;
                e += 1;
            }
            for i in 0..dp.len() {
                let mut x = dp[i];
                for _ in 0..e {
                    x *= p;
                    dp.push(x);
                }
            }
        }
        dp
    }
}

impl<T: Copy + Default + Add<Output = T> + Sub<Output = T>> ArrayOnDivisors<T> {
    pub fn multiple_zeta(&mut self) {
        self.multiple_zeta_by(|a, b| a + b);
    }
    pub fn multiple_mobius(&mut self) {
        self.multiple_mobius_by(|a, b| a - b);
    }
    pub fn divisor_zeta(&mut self) {
        self.divisor_zeta_by(|a, b| a + b);
    }
    pub fn divisor_mobius(&mut self) {
        self.divisor_mobius_by(|a, b| a - b);
    }
}

impl<T: Copy + Default + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + From<i64>> ArrayOnDivisors<T> {
    /// オイラーの φ 関数を入れる。
    pub fn set_euler_phi(&mut self) {
        self.set(|d| T::from(d as i64));
        self.divisor_mobius();
    }
    /// メビウス関数を入れる。
    pub fn set_mobius(&mut self) {
        self.set_multiplicative(T::from(1), |_, k| T::from(if k == 1 { -1 } else { 0 }));
    }
}
// endregion

// region: Dirichlet requires=IntegerKthRoot
/// ディリクレ級数(数論的関数)を「x = floor(N / d) の形の x での累積和」の表で持ち、その積と商を $O(N^{2/3})$ で計算する。
/// 表は長さ `n` の `Vec<T>` で、添字は `get_index(x)`。0 番目は使わない。N <= 2^50。
pub struct Dirichlet {
    pub nn: usize,
    t: usize,
    sq: usize,
    /// 表の長さ。
    pub n: usize,
}

impl Dirichlet {
    pub fn new(nn: usize) -> Self {
        assert!(1 <= nn && nn <= 1 << 50);
        let sq = nn.isqrt();
        let t = if sq * sq + sq <= nn { sq } else { sq - 1 };
        // 添字は [0, 1, ..., t, N / sq, ..., N / 1]
        Self {
            nn,
            t,
            sq,
            n: (t + sq + 1),
        }
    }

    #[inline]
    pub fn get_index(&self, d: usize) -> usize {
        if d <= self.t {
            d
        } else {
            self.n - (self.nn as f64 / d as f64) as usize
        }
    }

    #[inline]
    pub fn get_floor(&self, i: usize) -> usize {
        if i <= self.t {
            i
        } else {
            (self.nn as f64 / (self.n - i) as f64) as usize
        }
    }

    /// 累積和の関数 f(x) = Σ_{k <= x} a(k) から表を作る。
    pub fn gen_sum_table<T: Copy + Default>(&self, f: impl Fn(usize) -> T) -> Vec<T> {
        let mut s = vec![T::default(); self.n];
        for i in 1..self.n {
            s[i] = f(self.get_floor(i));
        }
        s
    }

    /// ディリクレ積 h = f * g の累積和の表。
    pub fn convolution<T>(&self, ff: &[T], gg: &[T]) -> Vec<T>
    where
        T: Copy + Default + Add<Output = T> + Sub<Output = T> + Mul<Output = T>,
    {
        let (n, nn, t, sq) = (self.n, self.nn, self.t, self.sq);
        assert!(ff.len() == n && gg.len() == n);
        if nn == 1 {
            return vec![T::default(), ff[1] * gg[1]];
        }
        let diff = |s: &[T]| {
            let mut d = vec![T::default(); n];
            for i in 1..n {
                d[i] = s[i] - s[i - 1];
            }
            d
        };
        let (f, g) = (diff(ff), diff(gg));
        let mut h = vec![T::default(); n];
        let k = integer_kth_root(3, nn);
        let s = k * k;
        // 積が大きくならない(商が S 以下の)組は、点ごとに足す
        for a in 1..=k {
            let au = a;
            let idx = if a * a <= sq {
                a * a
            } else {
                n - (nn / (a * a))
            };
            h[idx] = h[idx] + f[au] * g[au];
            if a * (a + 1) <= t {
                // 小 × 小 = 小
                for b in a + 1..=t / a {
                    let bu = b;
                    h[a * b] = h[a * b] + f[au] * g[bu] + f[bu] * g[au];
                }
            }
            // 小 × 小 = 大
            for b in a.max(t / a) + 1..=(s / a).min(t) {
                let (bu, idx) = (b, n - (nn / (a * b)));
                h[idx] = h[idx] + f[au] * g[bu] + f[bu] * g[au];
            }
            // 小 × 大 = 大
            if nn / sq <= s / a {
                for b in nn / (s / a + 1) + 1..=sq {
                    let (bu, idx) = (n - b, n - (nn / (a * (nn / b))));
                    h[idx] = h[idx] + f[au] * g[bu] + g[au] * f[bu];
                }
            }
        }
        for i in 1..n {
            h[i] = h[i] + h[i - 1];
        }
        // 残りの大きい所は、双曲線法で 1 つずつ
        let mut z = 1;
        while nn / z > s {
            let m = nn / z;
            let ub = num::integer::sqrt(m);
            let mut acc = T::default();
            for a in 1..=ub {
                let idx = self.get_index(m / a);
                acc = acc + f[a] * gg[idx] + g[a] * ff[idx];
            }
            h[n - z] = acc - ff[ub as usize] * gg[ub as usize];
            z += 1;
        }
        h
    }

    /// g = h / f(f * g = h となる g)の累積和の表。f(1) の逆元が取れること。`one` は T の 1。
    pub fn div<T>(&self, hh: &[T], ff: &[T], one: T) -> Vec<T>
    where
        T: Copy + Default + PartialEq + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T>,
    {
        let (n, nn, sq) = (self.n, self.nn, self.sq);
        assert!(ff.len() == n && hh.len() == n && ff[1] != T::default());
        if nn == 1 {
            return vec![T::default(), hh[1] / ff[1]];
        }
        // f(1) = 1 に正規化する
        let c = one / ff[1];
        let ff: Vec<T> = ff.iter().map(|&x| x * c).collect();
        let (mut f, mut g, mut h) = (vec![T::default(); n], vec![T::default(); n], vec![T::default(); n]);
        for i in 1..n {
            f[i] = ff[i] - ff[i - 1];
            h[i] = hh[i] - hh[i - 1];
        }
        let k = integer_kth_root(3, nn);
        let s = sq.max(k * k);
        g[1] = hh[1];
        for i in 2..n {
            let a = self.get_floor(i);
            if a > s {
                break;
            }
            g[i] = h[i] - g[1] * f[i];
            if a * a <= s {
                let idx = self.get_index(a * a);
                h[idx] = h[idx] - f[i] * g[i];
            }
            for b in 2..=(i - 1).min(s / a) {
                let (bu, idx) = (b, self.get_index(a * b));
                h[idx] = h[idx] - (f[i] * g[bu] + f[bu] * g[i]);
            }
        }
        let mut gs = vec![T::default(); n];
        for i in 1..n {
            gs[i] = gs[i - 1] + g[i];
        }
        for z in (1..=nn / (s + 1)).rev() {
            let zi = n - z;
            let m = nn / z;
            let ub = num::integer::sqrt(m);
            let mut acc = hh[zi] - g[1] * ff[zi] + ff[ub as usize] * gs[ub as usize];
            for a in 2..=ub {
                let idx = self.get_index(m / a);
                acc = acc - (f[a] * gs[idx] + g[a] * ff[idx]);
            }
            gs[zi] = acc;
        }
        gs.iter().map(|&x| x * c).collect()
    }

    /// ζ(s - 1)(a(k) = k)の表。
    pub fn zeta<T: Copy + Default + From<i64> + Mul<Output = T> + Div<Output = T>>(&self) -> Vec<T> {
        self.gen_sum_table(|x| {
            // x (x + 1) / 2 を、先に 2 で割ってから掛ける
            let (a, b) = if x % 2 == 0 { (x / 2, x + 1) } else { (x, x.div_ceil(2)) };
            T::from(a as i64) * T::from(b as i64)
        })
    }

    /// ζ(s)(a(k) = 1)の表。
    pub fn unit<T: Copy + Default + From<i64>>(&self) -> Vec<T> {
        self.gen_sum_table(|x| T::from(x as i64))
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    fn rng(lim: usize) -> usize {
        crate::random::rng(lim as u64) as usize
    }
    use ac_library::ModInt998244353 as Mint;

    #[test]
    fn array_on_divisors() {
        for n in 1..400usize {
            let mut a = ArrayOnDivisors::<i64>::new(n);
            let mut ds = a.divs.clone();
            ds.sort_unstable();
            let want: Vec<usize> = (1..=n).filter(|d| n % d == 0).collect();
            assert_eq!(ds, want);
            let val = |d: usize| (d * 7 % 13) as i64 - 6;
            a.set(val);
            for &d in &want {
                assert_eq!(a.get(d), val(d));
                let mut sub = a.get_divisors(d);
                sub.sort_unstable();
                assert_eq!(sub, want.iter().copied().filter(|x| d % x == 0).collect::<Vec<_>>());
            }
            a.divisor_zeta();
            for &d in &want {
                assert_eq!(
                    a.get(d),
                    want.iter().filter(|&&x| d % x == 0).map(|&x| val(x)).sum::<i64>()
                );
            }
            a.divisor_mobius();
            assert!(want.iter().all(|&d| a.get(d) == val(d)));
            a.multiple_zeta();
            for &d in &want {
                assert_eq!(
                    a.get(d),
                    want.iter().filter(|&&x| x % d == 0).map(|&x| val(x)).sum::<i64>()
                );
            }
            a.multiple_mobius();
            assert!(want.iter().all(|&d| a.get(d) == val(d)));
            *a.get_mut(n) += 5;
            assert_eq!(a.get(n), val(n) + 5);
            a.set_euler_phi();
            let gcd = |mut x: usize, mut y: usize| {
                while y != 0 {
                    (x, y) = (y, x % y);
                }
                x
            };
            for &d in &want {
                assert_eq!(a.get(d), (1..=d).filter(|&x| gcd(x, d) == 1).count() as i64);
            }
            a.set_mobius();
            let mu = crate::nt::prime::mobius_table(n);
            for &d in &want {
                assert_eq!(a.get(d), mu[d]);
            }
            assert_eq!(a.iter().count(), want.len());
        }
    }

    #[test]
    fn dirichlet() {
        for nn in (1..120usize).chain([200, 500, 1000, 3000]) {
            let d = Dirichlet::new(nn);
            for i in 1..d.n {
                assert_eq!(d.get_index(d.get_floor(i)), i);
            }
            let m = nn;
            let f: Vec<Mint> = (0..=m)
                .map(|i| if i == 0 { Mint::new(0) } else { Mint::new(1 + rng(20)) })
                .collect();
            let g: Vec<Mint> = (0..=m)
                .map(|i| if i == 0 { Mint::new(0) } else { Mint::new(rng(20)) })
                .collect();
            let mut h = vec![Mint::new(0); m + 1];
            for a in 1..=m {
                for b in 1..=m / a {
                    h[a * b] += f[a] * g[b];
                }
            }
            let pre = |v: &[Mint]| {
                let mut s = v.to_vec();
                for i in 1..=m {
                    let x = s[i - 1];
                    s[i] += x;
                }
                s
            };
            let (pf, pg, ph) = (pre(&f), pre(&g), pre(&h));
            let (tf, tg, th) = (
                d.gen_sum_table(|x| pf[x]),
                d.gen_sum_table(|x| pg[x]),
                d.gen_sum_table(|x| ph[x]),
            );
            assert_eq!(d.convolution(&tf, &tg), th, "{nn}");
            assert_eq!(d.div(&th, &tf, Mint::new(1)), tg, "{nn}");
        }
        // 1 / ζ = μ(累積和はメルテンス関数)
        let nn = 5000usize;
        let d = Dirichlet::new(nn);
        let mu = crate::nt::prime::mobius_table(nn);
        let mut e = vec![0i64; d.n];
        for x in e.iter_mut().skip(1) {
            *x = 1;
        }
        let mob = d.div(&e, &d.unit::<i64>(), 1);
        for i in 1..d.n {
            let x = d.get_floor(i);
            assert_eq!(mob[i], (1..=x).map(|k| mu[k]).sum::<i64>());
        }
        // Σ φ = ζ(s-1) / ζ(s)
        let phi = d.div(&d.zeta::<i64>(), &d.unit::<i64>(), 1);
        let pt = crate::nt::arith::euler_phi_table(nn);
        assert_eq!(phi[d.n - 1], pt[1..].iter().map(|&x| x as i64).sum::<i64>());
    }
}
