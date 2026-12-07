//! 移植元: https://maspypy.github.io/library/seq/ の
//! interpolate_linear_rec, interpolate_periodic_sequence, interpolate_poly_exp, interpolate_poly_exp_sum,
//! limit_poly_exp_sum, reeds_sloane

use crate::modint::binomial::Binomial;
use crate::nt::prime::factor;
use crate::poly::fps::{coef_of_rational_fps, lagrange_interpolate_iota};
use crate::poly::ntt::convolution;
use crate::poly::poly_gcd::find_linear_rec;
use ac_library::{Modulus, StaticModInt};

// region: InterpolateLinearRec requires=PolyGcd
/// 先頭の項 a から線形漸化式を推定して、第 n 項を求める。`off` 項目より前は漸化式に従わないとして捨てる。
pub fn interpolate_linear_rec<M: Modulus>(a: &[StaticModInt<M>], n: usize, off: usize) -> StaticModInt<M> {
    if n < a.len() {
        return a[n];
    }
    let a = &a[off..];
    let g = find_linear_rec(a);
    let mut f = convolution(a, &g);
    f.truncate(g.len() - 1);
    coef_of_rational_fps(&f, &g, n - off)
}
// endregion

// region: InterpolatePeriodicSequence
// 列の末尾から見た最短の周期(逆順にした列の Z 配列の最大の位置)
fn ips_period<T: PartialEq>(a: &[T]) -> usize {
    let n = a.len();
    let at = |i: usize| &a[n - 1 - i];
    let mut z = vec![0usize; n];
    let (mut l, mut r) = (0, 0);
    for i in 1..n {
        if i < r {
            z[i] = z[i - l].min(r - i);
        }
        while i + z[i] < n && at(z[i]) == at(i + z[i]) {
            z[i] += 1;
        }
        if i + z[i] > r {
            (l, r) = (i, i + z[i]);
        }
    }
    (0..n).max_by_key(|&i| (z[i], std::cmp::Reverse(i))).unwrap_or(0)
}

/// 0 1 2 [3 4 5] [3 4 5] ... のように、途中から周期的になる列を、先頭の項から推定して先まで引く。
/// 末尾にいちばん長く繰り返しが現れる周期を採る。
pub struct InterpolatePeriodicSequence<T> {
    dat: Vec<T>,
    pub p: usize,
}

impl<T: PartialEq + Clone> InterpolatePeriodicSequence<T> {
    pub fn new(a: Vec<T>) -> Self {
        let p = ips_period(&a);
        // 末尾が一度も繰り返されないと周期が 0 になり、get が 0 で割る
        assert!(p > 0, "InterpolatePeriodicSequence: 末尾が繰り返されておらず周期が定まらない(長さ {})", a.len());
        Self { dat: a, p }
    }

    pub fn get(&self, n: usize) -> T {
        let len = self.dat.len();
        if n < len {
            return self.dat[n].clone();
        }
        let k = (n - (len - 1)).div_ceil(self.p);
        self.dat[n - k * self.p].clone()
    }
}

/// 差分が途中から周期的になる列(1周期ごとに一定量ずつ増える列)を先まで引く。
pub struct InterpolateDifferencePeriodicSequence {
    dat: Vec<i64>,
    d: i64,
    pub p: usize,
}

impl InterpolateDifferencePeriodicSequence {
    /// a の長さは 2 以上。
    pub fn new(a: Vec<i64>) -> Self {
        assert!(a.len() >= 2, "InterpolateDifferencePeriodicSequence: 長さが 2 未満");
        let diff: Vec<i64> = a.windows(2).map(|w| w[1] - w[0]).collect();
        let p = ips_period(&diff);
        assert!(p > 0, "InterpolateDifferencePeriodicSequence: 差分の末尾が繰り返されておらず周期が定まらない");
        let n = a.len();
        let d = a[n - 1] - a[n - p - 1];
        Self { dat: a, d, p }
    }

    pub fn get(&self, n: usize) -> i64 {
        let len = self.dat.len();
        if n < len {
            return self.dat[n];
        }
        let k = (n - (len - 1)).div_ceil(self.p);
        self.dat[n - k * self.p] + k as i64 * self.d
    }
}
// endregion

// region: InterpolatePolyExp requires=Fps,Binomial
/// a[i] = r^i × (i の多項式) の形の列の第 n 項。多項式の次数は a の長さ未満であること。
pub fn interpolate_poly_exp<M: Modulus>(a: &[StaticModInt<M>], r: StaticModInt<M>, n: usize) -> StaticModInt<M> {
    let n = n as u64;
    if r.val() == 0 {
        return if n == 0 { a[0] } else { StaticModInt::raw(0) };
    }
    let inv_r = r.inv();
    let mut p = StaticModInt::<M>::raw(1);
    let b: Vec<_> = a
        .iter()
        .map(|&x| {
            let y = x * p;
            p *= inv_r;
            y
        })
        .collect();
    lagrange_interpolate_iota(&b, StaticModInt::new(n)) * r.pow(n)
}

// a が「r^i × 多項式」の累積和のとき、a[i] = g(i) r^i + c と書ける。その定数 c
fn ipe_const<M: Modulus>(a: &[StaticModInt<M>], r: StaticModInt<M>) -> StaticModInt<M> {
    let d = a.len() - 1;
    let mut binom = Binomial::<StaticModInt<M>>::new(d);
    let mut c = StaticModInt::<M>::raw(0);
    let mut p = StaticModInt::<M>::raw(1);
    for i in 0..=d {
        c += a[d - i] * p * binom.c(d as i64, i as i64);
        p *= -r;
    }
    c / (StaticModInt::<M>::raw(1) - r).pow(d as u64)
}

/// a[i] = Σ_{j <= i} r^j × (j の多項式) の形の列の第 n 項。
pub fn interpolate_poly_exp_sum<M: Modulus>(a: &[StaticModInt<M>], r: StaticModInt<M>, n: usize) -> StaticModInt<M> {
    if r.val() == 1 {
        return lagrange_interpolate_iota(a, StaticModInt::new(n));
    }
    let c = ipe_const(a, r);
    let b: Vec<_> = a.iter().map(|&x| x - c).collect();
    interpolate_poly_exp(&b, r, n) + c
}

/// a[i] = Σ_{j <= i} r^j × (j の多項式) の、i → ∞ での極限(形式的に r^i の項を捨てた定数)。r != 1。
pub fn limit_poly_exp_sum<M: Modulus>(a: &[StaticModInt<M>], r: StaticModInt<M>) -> StaticModInt<M> {
    ipe_const(a, r)
}
// endregion

// region: ReedsSloane requires=Factor
fn rs_pow(mut a: u64, mut n: u64, m: u64) -> u64 {
    let mut res = 1 % m;
    while n > 0 {
        if n & 1 == 1 {
            res = res * a % m;
        }
        a = a * a % m;
        n >>= 1;
    }
    res
}

// 法 p^e での最短の漸化式 Q(Q[0] = 1)。Berlekamp-Massey 法を、差 delta の p 進付値 u ごとに分けて回す。
// q[j] は Q の候補(p^j 倍で始まる)、l[j] はその長さ。b, lb, nb, tb は BM 法の B・その長さ・伸ばした位置・差に当たり、
// 付値の組 k = e - 1 - u ごとに持つ
fn reeds_sloane_prime_power(s: &[u64], p: u64, e: usize) -> Vec<u64> {
    let m = p.pow(e as u32);
    if s.is_empty() {
        return vec![1 % m];
    }
    // x = t p^u(t は p と素)。0 は (1, e)
    let decompose = |x: u64| -> (u64, usize) {
        if x == 0 {
            return (1, e);
        }
        let (mut t, mut u) = (x, 0);
        while t % p == 0 {
            t /= p;
            u += 1;
        }
        (t, u)
    };
    let inv = |a: u64| rs_pow(a, m - m / p - 1, m);
    let mut q: Vec<Vec<u64>> = (0..e).map(|j| vec![p.pow(j as u32)]).collect();
    let mut l = vec![0usize; e];
    let mut b: Vec<Vec<u64>> = vec![Vec::new(); e];
    let mut lb = vec![0usize; e];
    let mut nb: Vec<Option<usize>> = vec![None; e];
    let mut tb = vec![0u64; e];
    for n in 0..s.len() {
        let tu: Vec<(u64, usize)> = (0..e)
            .map(|j| {
                let delta = q[j]
                    .iter()
                    .enumerate()
                    .fold(0u64, |acc, (k, &c)| (acc + c * s[n - k]) % m);
                decompose(delta)
            })
            .collect();
        let (mut q_next, mut l_next) = (q.clone(), l.clone());
        for j in 0..e {
            let (t, u) = tu[j];
            if u == e {
                continue;
            }
            let k = e - 1 - u;
            match nb[k] {
                None => {
                    q_next[j].resize(n + 2, 0);
                    l_next[j] = n + 1;
                }
                Some(nk) => {
                    l_next[j] = l[j].max(lb[k] + n - nk);
                    q_next[j].resize(l_next[j] + 1, 0);
                    let c = t * inv(tb[k]) % m;
                    for (i, &x) in b[k].iter().enumerate() {
                        let v = &mut q_next[j][i + n - nk];
                        *v = (*v + m - c * x % m) % m;
                    }
                }
            }
        }
        for j in 0..e {
            if l[j] < l_next[j] {
                let k = e - 1 - tu[j].1;
                b[j] = q[k].clone();
                lb[j] = l[k];
                nb[j] = Some(n);
                tb[j] = tu[k].0;
            }
        }
        q = q_next;
        l = l_next;
    }
    q.swap_remove(0)
}

/// 法が素数でなくても使える Berlekamp-Massey(Reeds-Sloane)。
/// S(x) = P(x) / Q(x) mod x^N、Q[0] = 1 で、max(deg P + 1, deg Q) が最小の (P, Q) を返す。
/// 素数冪ごとに解いて中国剰余定理で合わせる。$O(N^2 \sum e_i)$。
pub fn reeds_sloane<M: Modulus>(s: &[StaticModInt<M>]) -> (Vec<StaticModInt<M>>, Vec<StaticModInt<M>>) {
    let md = M::VALUE as u64;
    if md == 1 {
        return (Vec::new(), vec![StaticModInt::raw(0)]);
    }
    let mut q: Vec<StaticModInt<M>> = Vec::new();
    for (p, e) in factor(md as usize) {
        let (p, e) = (p as u64, e as u32);
        let a = p.pow(e);
        let b = md / a;
        // a で割ると 1、b で割ると 0 余る数
        let coef = rs_pow(b % a, a - a / p - 1, a) * b % md;
        let t: Vec<u64> = s.iter().map(|x| x.val() as u64 % a).collect();
        let qk = reeds_sloane_prime_power(&t, p, e as usize);
        if q.len() < qk.len() {
            q.resize(qk.len(), StaticModInt::raw(0));
        }
        for (i, &x) in qk.iter().enumerate() {
            q[i] += StaticModInt::<M>::new(x) * StaticModInt::<M>::new(coef);
        }
    }
    let p = (0..q.len() - 1)
        .map(|i| (0..=i).map(|j| q[j] * s[i - j]).sum())
        .collect();
    (p, q)
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "周期")]
    fn periodic_without_repeat_panics() {
        InterpolatePeriodicSequence::new(vec![1, 2, 3]);
    }

    #[test]
    #[should_panic(expected = "周期")]
    fn difference_periodic_without_repeat_panics() {
        InterpolateDifferencePeriodicSequence::new(vec![1, 2, 4, 7]);
    }

    #[test]
    #[should_panic(expected = "2 未満")]
    fn difference_periodic_too_short_panics() {
        InterpolateDifferencePeriodicSequence::new(vec![1]);
    }

    use crate::random::rng;
    use ac_library::ModInt998244353 as Mint;
    use ac_library::modint::ButterflyCache;
    use std::cell::RefCell;
    use std::thread::LocalKey;

    macro_rules! test_mod {
        ($name:ident, $p:expr) => {
            #[derive(Copy, Clone, Eq, PartialEq, Debug)]
            enum $name {}
            impl Modulus for $name {
                const VALUE: u32 = $p;
                const HINT_VALUE_IS_PRIME: bool = false;
                fn butterfly_cache() -> &'static LocalKey<RefCell<Option<ButterflyCache<Self>>>> {
                    thread_local! {
                        static CACHE: RefCell<Option<ButterflyCache<$name>>> = RefCell::default();
                    }
                    &CACHE
                }
            }
        };
    }
    test_mod!(Mod8, 8);
    test_mod!(Mod9, 9);
    test_mod!(Mod12, 12);
    test_mod!(Mod7, 7);
    test_mod!(Mod3600, 3600);
    test_mod!(Mod1024, 1024);

    #[test]
    fn linear_rec() {
        for _ in 0..300 {
            let d = 1 + rng(5) as usize;
            let off = rng(3) as usize;
            let c: Vec<Mint> = (0..d).map(|_| Mint::new(rng(998244353))).collect();
            let mut a: Vec<Mint> = (0..off + d).map(|_| Mint::new(rng(998244353))).collect();
            for i in off + d..off + 2 * d + 60 {
                let v = (0..d).map(|j| c[j] * a[i - 1 - j]).sum();
                a.push(v);
            }
            let head = &a[..off + 2 * d + 2];
            for n in 0..a.len() {
                assert_eq!(interpolate_linear_rec(head, n, off), a[n]);
            }
        }
    }

    #[test]
    fn periodic() {
        for _ in 0..2000 {
            let pre = rng(5) as usize;
            let p = 1 + rng(5) as usize;
            let head: Vec<i64> = (0..pre).map(|_| rng(3) as i64).collect();
            let cyc: Vec<i64> = (0..p).map(|_| rng(3) as i64).collect();
            let full = |n: usize| if n < pre { head[n] } else { cyc[(n - pre) % p] };
            // 周期部分が前置きより十分長く見えていれば推定できる(短いと「前置きごと繰り返す」解釈と区別できない)
            let len = pre + 2 * (pre + p) + p + rng(4) as usize;
            let seq = InterpolatePeriodicSequence::new((0..len).map(full).collect::<Vec<_>>());
            for n in 0..len + 40 {
                assert_eq!(seq.get(n), full(n), "{head:?} {cyc:?} {len} {} {n}", seq.p);
            }
            // 累積和にすると、差分が周期的な列になる
            let mut acc = vec![rng(10) as i64];
            for n in 0..len + 40 {
                acc.push(acc[n] + full(n));
            }
            let seq = InterpolateDifferencePeriodicSequence::new(acc[..len + 1].to_vec());
            for n in 0..acc.len() {
                assert_eq!(seq.get(n), acc[n], "{head:?} {cyc:?} {len} {} {n}", seq.p);
            }
        }
    }

    #[test]
    fn poly_exp() {
        for _ in 0..500 {
            let deg = rng(4) as usize;
            let poly: Vec<Mint> = (0..=deg).map(|_| Mint::new(rng(998244353))).collect();
            let r = Mint::new(if rng(4) == 0 { rng(2) } else { rng(998244353) });
            let term = |i: u64| poly.iter().rev().fold(Mint::new(0), |acc, &c| acc * i + c) * r.pow(i);
            let a: Vec<Mint> = (0..deg as u64 + 1).map(term).collect();
            let mut s = Mint::new(0);
            let mut sums = Vec::new();
            for i in 0..60u64 {
                assert_eq!(interpolate_poly_exp(&a, r, i as usize), term(i));
                s += term(i);
                sums.push(s);
            }
            // 累積和は項が 1 つ多く要る
            let head = &sums[..deg + 2];
            for i in 0..60usize {
                assert_eq!(interpolate_poly_exp_sum(head, r, i), sums[i]);
            }
            if r.val() != 1 {
                // c + r^n g(n) の c。n を進めた差 r^n g(n) が「r^i × 多項式」になっている
                let c = limit_poly_exp_sum(head, r);
                let rest: Vec<Mint> = head.iter().map(|&x| x - c).collect();
                for i in 0..60usize {
                    assert_eq!(interpolate_poly_exp(&rest, r, i) + c, sums[i]);
                }
            }
        }
    }

    fn run_reeds_sloane<P: Modulus>() {
        let md = P::VALUE as u64;
        for _ in 0..300 {
            let (dp, dq) = (rng(4) as usize, rng(4) as usize);
            let pp: Vec<StaticModInt<P>> = (0..dp).map(|_| StaticModInt::new(rng(md))).collect();
            let mut qq: Vec<StaticModInt<P>> = (0..=dq).map(|_| StaticModInt::new(rng(md))).collect();
            qq[0] = StaticModInt::new(1);
            let n = 30;
            // S = P / Q
            let mut s: Vec<StaticModInt<P>> = Vec::new();
            for i in 0..n {
                let mut v = if i < dp { pp[i] } else { StaticModInt::new(0) };
                for j in 1..=dq.min(i) {
                    v -= qq[j] * s[i - j];
                }
                s.push(v);
            }
            let (p, q) = reeds_sloane(&s);
            assert_eq!(q[0].val(), 1 % md as u32);
            assert_eq!(p.len() + 1, q.len());
            assert!(p.len() <= dp.max(dq), "{} {} {}", p.len(), dp, dq);
            for i in 0..n {
                let v: StaticModInt<P> = (0..q.len().min(i + 1)).map(|j| q[j] * s[i - j]).sum();
                assert_eq!(v, if i < p.len() { p[i] } else { StaticModInt::new(0) });
            }
        }
    }

    #[test]
    fn reeds_sloane_composite() {
        run_reeds_sloane::<Mod7>();
        run_reeds_sloane::<Mod8>();
        run_reeds_sloane::<Mod9>();
        run_reeds_sloane::<Mod12>();
        run_reeds_sloane::<Mod1024>();
        run_reeds_sloane::<Mod3600>();
    }
}
