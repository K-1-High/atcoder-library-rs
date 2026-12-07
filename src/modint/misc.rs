//! 移植元: https://maspypy.github.io/library/mod/first_mod_range_of_linear.hpp
//!         https://maspypy.github.io/library/mod/max_of_linear_segments.hpp
//!         https://maspypy.github.io/library/mod/mod_sum_of_linear.hpp
//!         https://maspypy.github.io/library/mod/range_freq_mod.hpp
//!         https://maspypy.github.io/library/mod/range_freq_of_linear.hpp
//!         https://maspypy.github.io/library/mod/binomial_u64.hpp
//!         https://maspypy.github.io/library/mod/mod_inv_u64.hpp
//!         https://maspypy.github.io/library/mod/mod_log_u64.hpp
//!         https://maspypy.github.io/library/mod/crt3.hpp
//!         https://maspypy.github.io/library/mod/O1_inverse.hpp
//!         https://maspypy.github.io/library/mod/prefix_sum_of_binom.hpp

use super::binomial::Binomial;
use super::linear::{floor_sum_of_linear, min_of_linear_segments};
use crate::ds::mo::{Mo, MoOp};
use ac_library::{Modulus, StaticModInt};

// region: LinearModRange requires=MinOfLinear,FloorSumOfLinear
/// (a x + b) mod m が [l, r) に入る最小の x >= 0。「mod m で [l, r)」なので、l < 0 や m <= r でもよい
/// (たとえば m - 1 を狙うなら [-1, 0))。なければ `None`。
pub fn first_mod_range_of_linear(l: i64, r: i64, a: i64, b: i64, m: i64) -> Option<i64> {
    assert!(l <= r && m > 0);
    let (b, r) = (b - l, r - l);
    if r >= m {
        return Some(0);
    }
    let (a, b) = (a.rem_euclid(m), b.rem_euclid(m));
    if b < r {
        return Some(0);
    }
    let (xs, dxs) = min_of_linear_segments(a, b, m);
    let val = |x: i64| ((a as i128 * x as i128 + b as i128) % m as i128) as i64;
    for i in 0..dxs.len() {
        let (x1, x2) = (xs[i], xs[i + 1]);
        let y2 = val(x2);
        if y2 >= r {
            continue;
        }
        let y1 = val(x1);
        // この区間では x を dxs[i] 進めるごとに値が d 下がる
        let d = (y1 - y2) / ((x2 - x1) / dxs[i]);
        let k = (y1 - r).div_euclid(d) + 1;
        return Some(x1 + k * dxs[i]);
    }
    None
}

/// (a x + b) mod m(x >= 0)が「それまでの最大」を更新する x の全体を、
/// `min_of_linear_segments` と同じ形(境界と公差)で返す。0 <= a, b < m。
pub fn max_of_linear_segments(a: i64, b: i64, m: i64) -> (Vec<i64>, Vec<i64>) {
    min_of_linear_segments(if a == 0 { 0 } else { m - a }, m - 1 - b, m)
}

/// Σ_{x=l}^{r-1} ((a x + b) mod m)。
pub fn mod_sum_of_linear(l: i64, r: i64, a: i64, b: i64, m: i64) -> i128 {
    let s = a as i128 * l as i128 + b as i128;
    let t = a as i128 * (r - 1) as i128 + b as i128;
    (s + t) * (r - l) as i128 / 2 - floor_sum_of_linear(l, r, a, b, m) * m as i128
}

/// l <= x < r で、x mod m が [lo, hi) に入る x の個数。0 <= lo <= hi <= m。
pub fn range_freq_mod(l: i64, r: i64, lo: i64, hi: i64, m: i64) -> i64 {
    assert!(0 <= lo && lo <= hi && hi <= m);
    let f = |x: i64| x.div_euclid(m) * (hi - lo) + (hi.min(x.rem_euclid(m)) - lo).max(0);
    f(r) - f(l)
}

/// l <= x < r で、(a x + b) mod m が [lo, hi) に入る x の個数。
pub fn range_freq_of_linear(l: i64, r: i64, a: i64, b: i64, m: i64, lo: i64, hi: i64) -> i64 {
    if lo >= hi {
        return 0;
    }
    assert!(0 <= lo && hi <= m);
    (floor_sum_of_linear(l, r, a, b - lo, m) - floor_sum_of_linear(l, r, a, b - hi, m)) as i64
}
// endregion

// region: BinomialU64
/// 奇数 a の、2^64 を法とする逆元(ニュートン法)。
/// x = a は下位 3 bit が正しい逆元で、1 回の反復ごとに正しい桁数が倍になるので、5 回(3 → 96 bit)で足りる。
pub fn mod_inv_u64(a: u64) -> u64 {
    assert!(a & 1 == 1);
    let mut x = a;
    for _ in 0..5 {
        x = x.wrapping_mul(2u64.wrapping_sub(a.wrapping_mul(x)));
    }
    x
}

/// 2^64 を法とする二項係数。階乗から 2 の冪を抜いた奇数部分と、2 の指数を別々に持つ。
pub struct BinomialU64 {
    fact: Vec<u64>,
    ifact: Vec<u64>,
    exp: Vec<u32>,
}

impl BinomialU64 {
    /// n <= lim の範囲で使える。
    pub fn new(lim: usize) -> Self {
        let (mut fact, mut ifact, mut exp) = (vec![1u64; lim + 1], vec![1u64; lim + 1], vec![0u32; lim + 1]);
        for i in 1..=lim {
            let k = i.trailing_zeros();
            fact[i] = fact[i - 1].wrapping_mul((i >> k) as u64);
            exp[i] = exp[i - 1] + k;
        }
        ifact[lim] = mod_inv_u64(fact[lim]);
        for i in (1..=lim).rev() {
            ifact[i - 1] = ifact[i].wrapping_mul((i >> i.trailing_zeros()) as u64);
        }
        Self { fact, ifact, exp }
    }

    /// C(n, k) mod 2^64。
    pub fn c(&self, n: usize, k: usize) -> u64 {
        if n < k {
            return 0;
        }
        let e = self.exp[n] - self.exp[k] - self.exp[n - k];
        if e >= 64 {
            return 0;
        }
        self.fact[n].wrapping_mul(self.ifact[k]).wrapping_mul(self.ifact[n - k]) << e
    }
}
// endregion

// region: ModLogU64 requires=BinomialU64
// 奇数 a を (-1)^s 5^k mod 2^64 と表す (s, k)
fn mod_log_u64_primitive_root(mut a: u64) -> (u64, u64) {
    let mut sgn = 0;
    if a & 2 != 0 {
        sgn = 1;
        a = a.wrapping_neg();
    }
    let (mut k, mut x, mut y) = (0u64, 1u64, 5u64);
    for n in 2..64 {
        if x.wrapping_sub(a) & (1 << n) != 0 {
            k += 1 << (n - 2);
            x = x.wrapping_mul(y);
        }
        y = y.wrapping_mul(y);
    }
    (sgn, k)
}

/// 2^64 を法として a^n = b となる最小の n >= 0。なければ `None`。$O(64)$。
pub fn mod_log_u64(a: u64, b: u64) -> Option<u64> {
    if a % 2 == 0 {
        // a が偶数なら 64 乗までに 0 になるので、a^n が b に一致するのは n <= 64 に限る
        let mut x = 1u64;
        for n in 0..65 {
            if x == b {
                return Some(n);
            }
            x = x.wrapping_mul(a);
        }
    }
    if a.wrapping_mul(b) % 2 == 0 {
        return None;
    }
    // x1 n = x2 (mod 2)、y1 n = y2 (mod 2^62) を解く
    let ((x1, y1), (x2, y2)) = (mod_log_u64_primitive_root(a), mod_log_u64_primitive_root(b));
    let k = if y1 == 0 { 62 } else { y1.trailing_zeros() };
    if y2 & ((1u64 << k) - 1) != 0 {
        return None;
    }
    let m = (1u64 << 62) >> k;
    let mut n = if m == 1 {
        0
    } else {
        mod_inv_u64(y1 >> k).wrapping_mul(y2 >> k) % m
    };
    for _ in 0..2 {
        if x1 * n % 2 == x2 {
            return Some(n);
        }
        n += m;
    }
    None
}
// endregion

// region: Crt3
const fn crt_pow(a: u64, mut n: u64, m: u32) -> u64 {
    let m = m as u64;
    let (mut a, mut res) = (a % m, 1u64);
    while n > 0 {
        if n & 1 == 1 {
            res = res * a % m;
        }
        a = a * a % m;
        n /= 2;
    }
    res
}

struct CrtConst<const P0: u32, const P1: u32, const P2: u32, const P3: u32>;
impl<const P0: u32, const P1: u32, const P2: u32, const P3: u32> CrtConst<P0, P1, P2, P3> {
    const X1: u64 = crt_pow(P0 as u64, P1 as u64 - 2, P1);
    const X2: u64 = crt_pow(P0 as u64 * P1 as u64 % P2 as u64, P2 as u64 - 2, P2);
    const X3: u64 = crt_pow(
        P0 as u64 * P1 as u64 % P3 as u64 * P2 as u64 % P3 as u64,
        P3 as u64 - 2,
        P3,
    );
    const P01: u64 = P0 as u64 * P1 as u64;
}

/// x ≡ a0 (mod P0), x ≡ a1 (mod P1) となる 0 <= x < P0 P1。P0 < P1 は相異なる素数、a_i < P_i。
/// 逆元は型引数からコンパイル時に求めるので、1回あたり掛け算と剰余が数回で済む。
pub fn crt2<const P0: u32, const P1: u32>(a0: u64, a1: u64) -> u64 {
    let p1 = P1 as u64;
    let c = (a1 + p1 - a0 % p1) * CrtConst::<P0, P1, 3, 3>::X1 % p1;
    a0 + c * P0 as u64
}

/// 3つの素数 P0 < P1 < P2 についての中国剰余定理。0 <= x < P0 P1 P2。
pub fn crt3<const P0: u32, const P1: u32, const P2: u32>(a0: u64, a1: u64, a2: u64) -> u128 {
    let ans_1 = crt2::<P0, P1>(a0, a1);
    let p2 = P2 as u64;
    let c = (a2 + p2 - ans_1 % p2) * CrtConst::<P0, P1, P2, 3>::X2 % p2;
    ans_1 as u128 + c as u128 * CrtConst::<P0, P1, P2, 3>::P01 as u128
}

/// 4つの素数 P0 < P1 < P2 < P3 についての中国剰余定理。積が 2^128 未満であること。
pub fn crt4<const P0: u32, const P1: u32, const P2: u32, const P3: u32>(a0: u64, a1: u64, a2: u64, a3: u64) -> u128 {
    let ans_2 = crt3::<P0, P1, P2>(a0, a1, a2);
    let p3 = P3 as u64;
    let c = (a3 + p3 - (ans_2 % p3 as u128) as u64) * CrtConst::<P0, P1, P2, P3>::X3 % p3;
    ans_2 + c as u128 * CrtConst::<P0, P1, P2, P3>::P01 as u128 * P2 as u128
}
// endregion

// region: O1Inverse
/// 素数の法 p <= 2^30 での逆元を、前計算 $O(p^{2/3})$・1回 $O(1)$ で返す。
/// a / p を分母 1024 未満の分数 x / y で近似すると |a y - p x| が小さくなり、表にある逆元から求まる。
pub struct O1Inverse<M: Modulus> {
    p: i64,
    cp: f64,
    frac: Vec<i32>,
    invs: Vec<StaticModInt<M>>,
}

impl<M: Modulus> Default for O1Inverse<M> {
    fn default() -> Self {
        Self::new()
    }
}

impl<M: Modulus> O1Inverse<M> {
    pub fn new() -> Self {
        let p = M::VALUE as usize;
        assert!(p <= 1 << 30);
        let k = (2usize << 20).min(p);
        let mut invs = vec![StaticModInt::<M>::new(0); k];
        if k > 1 {
            invs[1] = StaticModInt::new(1);
        }
        for i in 2..k {
            let q = (p + i - 1) / i;
            invs[i] = invs[i * q - p] * StaticModInt::raw(q as u32);
        }
        // frac[t] = 分数 x / y(x < y < 1024)を x << 10 | y と詰めた値。t / 2^20 に近い分数を入れる
        let mut frac = vec![-1i32; 1 << 20];
        for y in (1..=1023usize).rev() {
            for x in 0..y {
                frac[(x << 20) / y] = (x << 10 | y) as i32;
            }
        }
        for i in 1..frac.len() {
            if frac[i] == -1 {
                frac[i] = frac[i - 1];
            }
        }
        // 前の分数と後ろの分数のうち、近い方を選ぶ
        let mut nxt = 1025i32;
        for i in (1..frac.len()).rev() {
            if frac[i] != frac[i - 1] {
                nxt = frac[i];
                continue;
            }
            let (x1, y1) = ((frac[i] >> 10) as i64, (frac[i] & 1023) as i64);
            let (x2, y2) = ((nxt >> 10) as i64, (nxt & 1023) as i64);
            let c1 = i as i64 * y1 - (x1 << 20);
            let c2 = i as i64 * y2 - (x2 << 20);
            if c2.abs() < c1.abs() {
                frac[i] = nxt;
            }
        }
        Self {
            p: p as i64,
            cp: (1u64 << 20) as f64 / p as f64,
            frac,
            invs,
        }
    }

    /// a の逆元。1 <= a < p。
    pub fn inv(&self, a: u32) -> StaticModInt<M> {
        debug_assert!(1 <= a && (a as i64) < self.p);
        if (a as usize) < self.invs.len() {
            return self.invs[a as usize];
        }
        let f = self.frac[(a as f64 * self.cp) as usize];
        let (x, mut y) = ((f >> 10) as i64, (f & 1023) as i64);
        let mut c = a as i64 * y - self.p * x;
        if c < 0 {
            c = -c;
            y = -y;
        }
        self.invs[c as usize] * StaticModInt::new(y)
    }
}
// endregion

// region: PrefixSumOfBinom requires=Binomial
/// Σ_{k < m} C(n, k) を、前計算 $O(N \sqrt N)$・1回 $O(\sqrt N)$ でオンラインに答える。
/// m が √N の倍数のときの和を n ごとに表で持ち、端数を足し引きする。
pub struct PrefixSumOfBinom<M: Modulus> {
    b: usize,
    pow: Vec<StaticModInt<M>>,
    dat: Vec<Vec<StaticModInt<M>>>,
    binom: Binomial<StaticModInt<M>>,
}

impl<M: Modulus> PrefixSumOfBinom<M> {
    /// n <= max_n の範囲で使える。
    pub fn new(max_n: usize) -> Self {
        let b = (max_n + 1).isqrt().max(1);
        let k = max_n.div_ceil(2 * b) + 2;
        let p = max_n.max(k * b);
        let mut binom = Binomial::<StaticModInt<M>>::new(p);
        let mut pow = vec![StaticModInt::<M>::new(1); p + 1];
        for i in 0..p {
            pow[i + 1] = pow[i] + pow[i];
        }
        let mut dat = vec![Vec::new(); k];
        for (j, f) in dat.iter_mut().enumerate() {
            // f[i] = (jb)! × Σ_{t <= jb} C(i + jb, t)
            let m = j * b;
            if max_n < m {
                continue;
            }
            f.reserve(max_n + 1 - m);
            f.push(pow[m] * binom.fact(m));
            for i in 0..max_n - m {
                let last = f[i];
                f.push(last + last - binom.fact(i + m) * binom.ifact(i));
            }
        }
        Self { b, pow, dat, binom }
    }

    /// Σ_{k=0}^{m-1} C(n, k)。
    pub fn query(&mut self, n: usize, m: usize) -> StaticModInt<M> {
        let m = m.min(n + 1);
        if m == 0 {
            return StaticModInt::new(0);
        }
        if 2 * m > n + 1 {
            return self.pow[n] - self.query(n, n + 1 - m);
        }
        let (m, b) = (m - 1, self.b);
        let a = m / b;
        let md = M::VALUE as u128;
        // 階乗の逆元どうしの積を、剰余を取らずに 128 bit で足しためる
        let sum = |lo: usize, hi: usize, binom: &mut Binomial<StaticModInt<M>>| -> StaticModInt<M> {
            let t: u128 = (lo..hi)
                .map(|i| binom.ifact(i).val() as u128 * binom.ifact(n - i).val() as u128)
                .sum();
            StaticModInt::raw((t % md) as u32) * binom.fact(n)
        };
        if m <= a * b + b / 2 {
            let t = sum(a * b + 1, m + 1, &mut self.binom);
            self.get(n, a) + t
        } else {
            let t = sum(m + 1, (a + 1) * b + 1, &mut self.binom);
            self.get(n, a + 1) - t
        }
    }

    fn get(&mut self, n: usize, k: usize) -> StaticModInt<M> {
        let m = k * self.b;
        if n <= m {
            self.pow[n]
        } else {
            self.dat[k][n - m] * self.binom.ifact(m)
        }
    }
}
// endregion

// region: PrefixSumOfBinomOffline requires=Binomial,Mo
/// Σ_{k < m} C(n, k) のクエリをまとめて答える(Mo の順に n, m を 1 ずつ動かす)。$O(N \sqrt Q)$。
pub fn prefix_sum_of_binom_offline<M: Modulus>(query: &[(usize, usize)]) -> Vec<StaticModInt<M>> {
    let mut mo = Mo::new();
    for &(n, m) in query {
        mo.add(n, m);
    }
    let mut binom = Binomial::<StaticModInt<M>>::new(0);
    let inv2 = StaticModInt::<M>::new(2).inv();
    let mut ans = vec![StaticModInt::<M>::new(0); query.len()];
    let (mut n, mut m) = (0usize, 0usize);
    let mut cur = StaticModInt::<M>::new(0);
    mo.calc(|op| match op {
        // n を 1 減らす: S(n, m) = (S(n + 1, m) + C(n, m - 1)) / 2
        MoOp::AddLeft(i) => {
            cur = (cur + binom.c(i as i64, m as i64 - 1)) * inv2;
            n = i;
        }
        MoOp::RemoveLeft(i) => {
            cur = cur + cur - binom.c(i as i64, m as i64 - 1);
            n = i + 1;
        }
        MoOp::AddRight(i) => {
            cur += binom.c(n as i64, i as i64);
            m = i + 1;
        }
        MoOp::RemoveRight(i) => {
            cur -= binom.c(n as i64, i as i64);
            m = i;
        }
        MoOp::Query(q) => ans[q] = cur,
    });
    ans
}
// endregion

// region: PrefixSumOfBinomAll requires=PrefixSumOfBinom,PrefixSumOfBinomOffline
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::{rng, rng_64};
    use ac_library::{Mod998244353, Mod1000000007, ModInt998244353 as Mint};

    fn rnd(lo: i64, hi: i64) -> i64 {
        lo + rng((hi - lo) as u64) as i64
    }

    #[test]
    fn linear_mod_range() {
        for _ in 0..20000 {
            let m = rnd(1, 30);
            let (a, b) = (rnd(-40, 41), rnd(-40, 41));
            let l = rnd(-40, 41);
            let r = l + rnd(0, 40);
            let hit = |x: i64| (l..r).any(|t| (a * x + b - t).rem_euclid(m) == 0);
            assert_eq!(first_mod_range_of_linear(l, r, a, b, m), (0..m).find(|&x| hit(x)));

            let (xl, xr) = (rnd(-30, 31), rnd(-30, 31));
            let (xl, xr) = (xl.min(xr), xl.max(xr));
            assert_eq!(
                mod_sum_of_linear(xl, xr, a, b, m),
                (xl..xr).map(|x| (a * x + b).rem_euclid(m) as i128).sum::<i128>()
            );
            let lo = rnd(0, m + 1);
            let hi = rnd(lo, m + 1);
            assert_eq!(
                range_freq_mod(xl, xr, lo, hi, m),
                (xl..xr).filter(|x| (lo..hi).contains(&x.rem_euclid(m))).count() as i64
            );
            assert_eq!(
                range_freq_of_linear(xl, xr, a, b, m, lo, hi),
                (xl..xr)
                    .filter(|x| (lo..hi).contains(&(a * x + b).rem_euclid(m)))
                    .count() as i64
            );

            // 最大を更新する x の列
            let (a, b) = (a.rem_euclid(m), b.rem_euclid(m));
            let (xs, dxs) = max_of_linear_segments(a, b, m);
            let mut got = vec![0];
            for i in 0..dxs.len() {
                let mut x = xs[i];
                while x < xs[i + 1] {
                    x += dxs[i];
                    got.push(x);
                }
            }
            let mut want = vec![0];
            let mut best = b;
            for x in 1..m {
                let v = (a * x + b) % m;
                if v > best {
                    best = v;
                    want.push(x);
                }
            }
            assert_eq!(got, want);
        }
    }

    #[test]
    fn binomial_u64() {
        let lim = 300;
        let bi = BinomialU64::new(lim);
        let mut row = vec![1u64];
        for n in 0..=lim {
            for k in 0..=n + 1 {
                assert_eq!(bi.c(n, k), if k <= n { row[k] } else { 0 });
            }
            let mut nx = vec![1u64; n + 2];
            for k in 1..=n {
                nx[k] = row[k - 1].wrapping_add(row[k]);
            }
            row = nx;
        }
        for _ in 0..1000 {
            let a = rng_64() | 1;
            assert_eq!(a.wrapping_mul(mod_inv_u64(a)), 1);
        }
    }

    #[test]
    fn mod_log_u64_brute() {
        let pow = |a: u64, mut n: u64| {
            let (mut x, mut res) = (a, 1u64);
            while n > 0 {
                if n & 1 == 1 {
                    res = res.wrapping_mul(x);
                }
                x = x.wrapping_mul(x);
                n >>= 1;
            }
            res
        };
        for _ in 0..20000 {
            // 位数が小さくなるように、下位ビットを固定した数も混ぜる
            let a = match rng(4) {
                0 => rng_64(),
                1 => rng(8),
                2 => (rng_64() << (40 + rng(24))).wrapping_add(if rng(2) == 0 { 1 } else { u64::MAX }),
                _ => rng_64() << rng(64),
            };
            let n = rng(300);
            let b = if rng(4) == 0 { rng_64() } else { pow(a, n) };
            let got = mod_log_u64(a, b);
            // 小さい範囲は全探索と比べる
            let mut x = 1u64;
            let mut small = None;
            for i in 0..2000 {
                if x == b {
                    small = Some(i);
                    break;
                }
                x = x.wrapping_mul(a);
            }
            match got {
                Some(r) => {
                    assert_eq!(pow(a, r), b);
                    if let Some(s) = small {
                        assert_eq!(r, s);
                    }
                }
                None => assert_eq!(small, None),
            }
        }
    }

    #[test]
    fn crt() {
        const P: [u32; 4] = [998244353, 1004535809, 1045430273, 1051721729];
        for _ in 0..10000 {
            let x: u128 = (rng_64() as u128) << 64 | rng_64() as u128;
            let r = |m: u128| (x % m) as u64;
            let (p0, p1, p2, p3) = (P[0] as u128, P[1] as u128, P[2] as u128, P[3] as u128);
            assert_eq!(crt2::<{ P[0] }, { P[1] }>(r(p0), r(p1)) as u128, x % (p0 * p1));
            assert_eq!(
                crt3::<{ P[0] }, { P[1] }, { P[2] }>(r(p0), r(p1), r(p2)),
                x % (p0 * p1 * p2)
            );
            assert_eq!(
                crt4::<{ P[0] }, { P[1] }, { P[2] }, { P[3] }>(r(p0), r(p1), r(p2), r(p3)),
                x % (p0 * p1 * p2 * p3)
            );
        }
    }

    #[test]
    fn o1_inverse() {
        let t = O1Inverse::<Mod998244353>::new();
        for i in 0..200000u32 {
            let a = if i < 1000 {
                i + 1
            } else if i < 2000 {
                998244353 - 1 - (i - 1000)
            } else {
                1 + rng(998244352) as u32
            };
            assert_eq!(t.inv(a), Mint::new(a).inv());
        }
        let t = O1Inverse::<Mod1000000007>::new();
        for _ in 0..200000 {
            let a = 1 + rng(1000000006) as u32;
            assert_eq!(t.inv(a), ac_library::ModInt1000000007::new(a).inv());
        }
    }

    #[test]
    fn prefix_sum_of_binom() {
        for max_n in [0usize, 1, 2, 3, 7, 30, 61, 100] {
            let mut ps = PrefixSumOfBinom::<Mod998244353>::new(max_n);
            let mut binom = Binomial::<ac_library::ModInt998244353>::new(0);
            let mut qs = Vec::new();
            let mut want = Vec::new();
            for n in 0..=max_n {
                let mut s = Mint::new(0);
                for m in 0..=n + 3 {
                    assert_eq!(ps.query(n, m), s, "{max_n} {n} {m}");
                    qs.push((n, m));
                    want.push(s);
                    s += binom.c(n as i64, m as i64);
                }
            }
            // 順番を混ぜてオフライン版に渡す
            let mut ord: Vec<usize> = (0..qs.len()).collect();
            for i in 1..ord.len() {
                ord.swap(i, rng(i as u64 + 1) as usize);
            }
            let shuffled: Vec<(usize, usize)> = ord.iter().map(|&i| qs[i]).collect();
            let got = prefix_sum_of_binom_offline::<Mod998244353>(&shuffled);
            for (j, &i) in ord.iter().enumerate() {
                assert_eq!(got[j], want[i]);
            }
        }
    }
}
