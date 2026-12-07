//! 移植元: https://maspypy.github.io/library/nt/array_on_floor.hpp
//!         https://maspypy.github.io/library/nt/prime_sum.hpp
//!         https://maspypy.github.io/library/nt/multiplicative_sum.hpp

use super::prime::prime_table;
use std::ops::{Add, Mul, Sub};

// region: ArrayOnFloor
/// floor(N / i) として現れる値(約 $2\sqrt N$ 個)だけを添字にできる配列。
/// N = 10 なら添字は 1, 2, 3, 5, 10。
pub struct ArrayOnFloor<T> {
    n: usize,
    t: usize,
    sq: usize,
    pub dat: Vec<T>,
}

impl<T: Clone> ArrayOnFloor<T> {
    pub fn new(n: usize, default_value: T) -> Self {
        assert!(n <= 1 << 50);
        let sq = n.isqrt();
        let t = if sq * sq + sq <= n { sq } else { sq.saturating_sub(1) };
        Self {
            n,
            t,
            sq,
            dat: vec![default_value; t + sq],
        }
    }

    pub fn len(&self) -> usize {
        self.dat.len()
    }

    /// 添字 d(floor(N / i) の形の値)が `dat` の何番目か。
    #[inline]
    pub fn get_index(&self, d: usize) -> usize {
        assert!(d > 0);
        if d <= self.t {
            return d - 1;
        }
        // N <= 2^50 なので、倍精度の割り算で floor(N / d) が正しく出る
        self.dat.len() - (self.n as f64 / d as f64) as usize
    }

    /// `dat[i]` に対応する添字。
    #[inline]
    pub fn get_floor(&self, i: usize) -> usize {
        if i < self.t {
            1 + i
        } else {
            (self.n as f64 / (self.t + self.sq - i) as f64) as usize
        }
    }

    #[inline]
    pub fn get(&self, d: usize) -> &T {
        &self.dat[self.get_index(d)]
    }

    #[inline]
    pub fn get_mut(&mut self, d: usize) -> &mut T {
        let i = self.get_index(d);
        &mut self.dat[i]
    }

    /// (添字, 値) を添字の昇順に。
    pub fn iter(&self) -> impl Iterator<Item = (usize, &T)> + '_ {
        self.dat.iter().enumerate().map(|(i, v)| (self.get_floor(i), v))
    }
}
// endregion

// region: PrimeSum requires=PrimeTable
/// 完全乗法的な関数 f について、n = floor(N / d) の形の n すべてに対する Σ_{素数 p <= n} f(p)。
/// 素数の個数、素数の和、mod ごとの素数の個数などが求まる。時間 $O(N^{3/4} / \log N)$、空間 $O(\sqrt N)$。
pub struct PrimeSum<T> {
    n: usize,
    sq: usize,
    sum_lo: Vec<T>,
    sum_hi: Vec<T>,
}

impl<T: Copy + Default + Sub<Output = T> + Mul<Output = T>> PrimeSum<T> {
    /// `f(x)` は「1 から x までの f の和」(f(1) = 1 を含む)。
    pub fn new(n: usize, f: impl Fn(usize) -> T) -> Self {
        let sq = n.isqrt();
        let s = sq;
        let one = f(1);
        let mut sum_lo = vec![T::default(); s + 1];
        let mut sum_hi = vec![T::default(); s + 1];
        for i in 1..=s {
            sum_lo[i] = f(i) - one;
            sum_hi[i] = f((n as f64 / i as f64) as usize) - one;
        }
        // p の倍数のうち、最小素因数が p のものをふるい落としていく
        for p in prime_table(s) {
            let pp = p * p;
            if pp > n {
                break;
            }
            let r = sq.min(n / pp);
            let m = s / p;
            let x = sum_lo[p - 1];
            let fp = sum_lo[p] - sum_lo[p - 1];
            for i in 1..=m {
                sum_hi[i] = sum_hi[i] - fp * (sum_hi[i * p] - x);
            }
            for i in m + 1..=r {
                sum_hi[i] = sum_hi[i] - fp * (sum_lo[(n as f64 / (i as f64 * p as f64)) as usize] - x);
            }
            for k in (pp..=s).rev() {
                sum_lo[k] = sum_lo[k] - fp * (sum_lo[k / p] - x);
            }
        }
        Self { n, sq, sum_lo, sum_hi }
    }

    /// Σ_{素数 p <= x} f(p)。x は floor(N / i) の形の値。
    #[inline]
    pub fn get(&self, x: usize) -> T {
        if x <= self.sq {
            self.sum_lo[x]
        } else {
            self.sum_hi[(self.n as f64 / x as f64) as usize]
        }
    }
}

impl<T: Copy + Default + Sub<Output = T> + Mul<Output = T> + From<i64>> PrimeSum<T> {
    /// 素数の個数。
    pub fn count(n: usize) -> Self {
        Self::new(n, |x| T::from(x as i64))
    }

    /// 素数の和。
    pub fn sum(n: usize) -> Self {
        Self::new(n, |x| {
            let (mut a, mut b) = (x as i64, x as i64 + 1);
            if a % 2 == 0 {
                a /= 2;
            } else {
                b /= 2;
            }
            T::from(a) * T::from(b)
        })
    }
}
// endregion

// region: MultiplicativeSum requires=PrimeTable,PrimeSum
/// 乗法的関数 f の和 Σ_{k=1}^{N} f(k)。
///
/// `f_pe(p, e)` は f(p^e)、`f_psum(x)` は Σ_{素数 p <= x} f(p)(x は floor(N / i) の形。`PrimeSum` で用意する)。
/// `one` は乗法の単位元。
pub fn multiplicative_sum<T>(n: usize, f_pe: impl Fn(usize, u32) -> T, f_psum: impl Fn(usize) -> T, one: T) -> T
where
    T: Copy + Add<Output = T> + Sub<Output = T> + Mul<Output = T>,
{
    struct Ctx<'a, T, F1, F2> {
        n: usize,
        ps: &'a [usize],
        f_pe: F1,
        f_psum: F2,
        ans: T,
    }
    // t = u * p_i^k(p_i は t の最大の素因数)。ft = f(t)、fu = f(u)
    fn dfs<T, F1, F2>(c: &mut Ctx<T, F1, F2>, t: usize, i: usize, k: u32, ft: T, fu: T)
    where
        T: Copy + Add<Output = T> + Sub<Output = T> + Mul<Output = T>,
        F1: Fn(usize, u32) -> T,
        F2: Fn(usize) -> T,
    {
        let p = c.ps[i];
        let f_nxt = fu * (c.f_pe)(p, k + 1);
        // t * p_i と、t * (p_i より大きい素数 1 つ) をまとめて足す
        c.ans = c.ans + f_nxt;
        c.ans = c.ans + ft * ((c.f_psum)((c.n as f64 / t as f64) as usize) - (c.f_psum)(p));
        let lim = usize::isqrt((c.n as f64 / t as f64) as usize);
        if p <= lim {
            dfs(c, t * p, i, k + 1, f_nxt, fu);
        }
        for j in i + 1..c.ps.len() {
            let q = c.ps[j];
            if q > lim {
                break;
            }
            let fq = ft * (c.f_pe)(q, 1);
            dfs(c, t * q, j, 1, fq, ft);
        }
    }
    let ps = prime_table(n.isqrt());
    // 1 と素数
    let ans = one + f_psum(n);
    let mut c = Ctx {
        n,
        ps: &ps,
        f_pe,
        f_psum,
        ans,
    };
    for i in 0..ps.len() {
        let f1 = (c.f_pe)(ps[i], 1);
        dfs(&mut c, ps[i], i, 1, f1, one);
    }
    c.ans
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    fn rng(lim: usize) -> usize {
        crate::random::rng(lim as u64) as usize
    }

    #[test]
    fn array_on_floor() {
        for n in 0..300usize {
            let mut a = ArrayOnFloor::new(n, 0usize);
            let mut floors: Vec<usize> = (1..=n).map(|i| n / i).collect();
            floors.sort_unstable();
            floors.dedup();
            assert_eq!(a.len(), floors.len());
            for (i, &d) in floors.iter().enumerate() {
                assert_eq!(a.get_index(d), i);
                assert_eq!(a.get_floor(i), d);
                *a.get_mut(d) = d * 2;
            }
            assert_eq!(
                a.iter().map(|(d, &v)| (d, v)).collect::<Vec<_>>(),
                floors.iter().map(|&d| (d, 2 * d)).collect::<Vec<_>>()
            );
        }
        let n = 1usize << 50;
        let a = ArrayOnFloor::new(n, 0u8);
        for i in [1, 2, 3, 1 << 24, (1 << 25) - 1, 1 << 25, (1 << 25) + 1, 1 << 40, n] {
            assert_eq!(a.get_floor(a.get_index(n / i)), n / i);
        }
    }

    #[test]
    fn prime_sum() {
        let lim = 3000usize;
        let ps = prime_table(lim);
        let mut is_p = vec![false; lim + 1];
        ps.iter().for_each(|&p| is_p[p] = true);
        let mut ns: Vec<usize> = (0..120).collect();
        ns.extend((0..40).map(|_| rng(lim + 1)));
        for n in ns {
            let cnt = PrimeSum::<i64>::count(n);
            let sum = PrimeSum::<i128>::sum(n);
            // 4 で割って 1 余る素数の数 - 3 余る素数の数。χ(k) は完全乗法的
            let chi = PrimeSum::<i64>::new(n, |x| [0, 1, 1, 0][x % 4]);
            for i in 1..=n {
                let x = n / i;
                let primes = || (2..=x).filter(|&k| is_p[k]);
                assert_eq!(cnt.get(x), primes().count() as i64);
                assert_eq!(sum.get(x), primes().sum::<usize>() as i128);
                assert_eq!(chi.get(x), primes().map(|p| [0, 1, 0, -1][p % 4]).sum::<i64>());
            }
        }
        assert_eq!(PrimeSum::<i64>::count(100_000_000).get(100_000_000), 5_761_455);
    }

    #[test]
    fn multiplicative() {
        let lim = 3000usize;
        // 約数の個数と φ をふるいで
        let mut d = vec![0i64; lim + 1];
        let mut phi: Vec<i64> = (0..=lim as i64).collect();
        for i in 1..=lim {
            for j in (i..=lim).step_by(i) {
                d[j] += 1;
            }
        }
        for i in 2..=lim {
            if phi[i] == i as i64 {
                for j in (i..=lim).step_by(i) {
                    phi[j] -= phi[j] / i as i64;
                }
            }
        }
        let mut ns: Vec<usize> = (1..150).collect();
        ns.extend((0..40).map(|_| 1 + rng(lim)));
        for n in ns {
            let cnt = PrimeSum::<i64>::count(n);
            let sum = PrimeSum::<i64>::sum(n);
            let got = multiplicative_sum(n, |_, e| e as i64 + 1, |x| 2 * cnt.get(x), 1);
            assert_eq!(got, d[1..=n].iter().sum::<i64>());
            let got = multiplicative_sum(
                n,
                |p, e| (p.pow(e) - p.pow(e - 1)) as i64,
                |x| sum.get(x) - cnt.get(x),
                1,
            );
            assert_eq!(got, phi[1..=n].iter().sum::<i64>());
        }
    }
}
