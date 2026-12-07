//! 移植元: https://maspypy.github.io/library/nt/ の
//! gaussian_integers, two_square, three_square, four_square, three_triangular, hurwitz, rational, GF2

use crate::nt::prime::{factor, is_prime};
use std::ops::{Add, Div, Mul, Neg, Rem, Sub};

// region: GaussianInteger requires=Factor
/// ガウス整数 x + y i。ノルムを取るので、成分の 2 乗があふれない範囲で使う(i128)。
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct GaussianInteger {
    pub x: i128,
    pub y: i128,
}

impl GaussianInteger {
    pub fn new(x: i128, y: i128) -> Self {
        Self { x, y }
    }
    pub fn norm(self) -> i128 {
        self.x * self.x + self.y * self.y
    }
    pub fn conjugate(self) -> Self {
        Self::new(self.x, -self.y)
    }
    pub fn is_zero(self) -> bool {
        self.x == 0 && self.y == 0
    }
    /// ユークリッドの互除法(割り算は最も近いガウス整数への丸め)。単数倍の違いは残る。
    pub fn gcd(mut a: Self, mut b: Self) -> Self {
        while !b.is_zero() {
            (a, b) = (b, a % b);
        }
        a
    }
    pub fn pow(self, n: usize) -> Self {
        let mut n = n as u64;
        let (mut ret, mut mul) = (Self::new(1, 0), self);
        while n > 0 {
            if n & 1 == 1 {
                ret = ret * mul;
            }
            mul = mul * mul;
            n >>= 1;
        }
        ret
    }
    /// (g, s, t) で a s + b t = g。
    pub fn ext_gcd(a: Self, b: Self) -> (Self, Self, Self) {
        if b.is_zero() {
            return (a, Self::new(1, 0), Self::new(0, 0));
        }
        let q = a / b;
        let (g, x, y) = Self::ext_gcd(b, a - q * b);
        (g, y, x - q * y)
    }
}

impl Add for GaussianInteger {
    type Output = Self;
    fn add(self, g: Self) -> Self {
        Self::new(self.x + g.x, self.y + g.y)
    }
}
impl Sub for GaussianInteger {
    type Output = Self;
    fn sub(self, g: Self) -> Self {
        Self::new(self.x - g.x, self.y - g.y)
    }
}
impl Mul for GaussianInteger {
    type Output = Self;
    fn mul(self, g: Self) -> Self {
        Self::new(self.x * g.x - self.y * g.y, self.x * g.y + self.y * g.x)
    }
}
impl Div for GaussianInteger {
    type Output = Self;
    fn div(self, g: Self) -> Self {
        let (t, n) = (self * g.conjugate(), g.norm());
        Self::new((t.x + n / 2).div_euclid(n), (t.y + n / 2).div_euclid(n))
    }
}
impl Rem for GaussianInteger {
    type Output = Self;
    fn rem(self, g: Self) -> Self {
        self - self / g * g
    }
}
impl Neg for GaussianInteger {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y)
    }
}

/// 素数 p(p = 2 または p ≡ 1 mod 4)について x^2 + y^2 = p の解をひとつ。
pub fn solve_norm_equation_prime(p: u64) -> (i128, i128) {
    assert!(p == 2 || p % 4 == 1);
    if p == 2 {
        return (1, 1);
    }
    let pw = |a: u64, mut n: u64| {
        let (mut a, mut r) = (a as u128, 1u128);
        while n > 0 {
            if n & 1 == 1 {
                r = r * a % p as u128;
            }
            a = a * a % p as u128;
            n >>= 1;
        }
        r
    };
    // z^2 ≡ -1 となる z を探し、gcd(p, z + i) を取る
    let z = (2..)
        .map(|x| pw(x, (p - 1) / 4))
        .find(|&z| z * z % p as u128 == p as u128 - 1)
        .unwrap();
    let a = GaussianInteger::gcd(GaussianInteger::new(p as i128, 0), GaussianInteger::new(z as i128, 1));
    debug_assert_eq!(a.norm(), p as i128);
    (a.x, a.y)
}

/// 素因数分解から x^2 + y^2 = N の解を作る。x > 0, y >= 0 のものだけ(単数倍は作らない)。
pub fn solve_norm_equation_factor(pfs: &[(u64, u32)]) -> Vec<GaussianInteger> {
    type G = GaussianInteger;
    if pfs.iter().any(|&(p, e)| p % 4 == 3 && e % 2 == 1) {
        return Vec::new();
    }
    let mut res = vec![G::new(1, 0)];
    for &(p, e) in pfs {
        if p % 4 == 3 {
            let pp = (p as i128).pow(e / 2);
            for g in res.iter_mut() {
                g.x *= pp;
                g.y *= pp;
            }
            continue;
        }
        let (pix, piy) = solve_norm_equation_prime(p);
        let pi = G::new(pix, piy);
        let mut pows = vec![G::new(1, 0)];
        for i in 0..e as usize {
            pows.push(pows[i] * pi);
        }
        if p == 2 {
            for g in res.iter_mut() {
                *g = *g * pows[e as usize];
            }
            continue;
        }
        let pis: Vec<G> = (0..=e as usize)
            .map(|j| pows[j] * pows[e as usize - j].conjugate())
            .collect();
        res = res.iter().flat_map(|&g| pis.iter().map(move |&a| g * a)).collect();
    }
    for g in res.iter_mut() {
        while g.x <= 0 || g.y < 0 {
            *g = G::new(-g.y, g.x);
        }
    }
    res
}

/// x^2 + y^2 = n の解のうち x > 0, y >= 0 のもの(n = 0 は (0, 0) だけ)。
pub fn solve_norm_equation(n: u64) -> Vec<GaussianInteger> {
    if n == 0 {
        return vec![GaussianInteger::new(0, 0)];
    }
    solve_norm_equation_factor(&factor(n as usize).into_iter().map(|(p, e)| (p as u64, e as u32)).collect::<Vec<_>>())
}

/// n = x^2 + y^2 となる (x, y) の全部。`only_nonnegative` なら x, y >= 0 のものだけ。
pub fn two_square(n: u64, only_nonnegative: bool) -> Vec<(i64, i64)> {
    if n == 0 {
        return vec![(0, 0)];
    }
    let sol = solve_norm_equation(n);
    let mut ans = Vec::new();
    if only_nonnegative {
        ans.extend(sol.iter().map(|g| (g.x as i64, g.y as i64)));
        let sq = n.isqrt();
        if sq * sq == n {
            ans.push((0, sq as i64));
        }
        return ans;
    }
    for g in sol {
        let (mut x, mut y) = (g.x as i64, g.y as i64);
        for _ in 0..4 {
            ans.push((x, y));
            (x, y) = (-y, x);
        }
    }
    ans
}
// endregion

// region: ThreeSquare requires=GaussianInteger,IsPrime
/// n = a^2 + b^2 + c^2 となる非負整数をひとつ。4^k (8m + 7) の形なら存在しないので `None`。
/// c を大きい方から試し、残りが素数(またはその 2 倍)になったら 2 平方和に分ける。
/// https://math.stackexchange.com/questions/483101/rabin-and-shallit-algorithm
pub fn three_square(n: u64) -> Option<(u64, u64, u64)> {
    if n == 0 {
        return Some((0, 0, 0));
    }
    let mut n = n;
    let mut e = 0;
    while n % 4 == 0 {
        n /= 4;
        e += 1;
    }
    if n % 8 == 7 {
        return None;
    }
    // 下の探索で見つからない例外
    const TABLE: [(u64, (u64, u64, u64)); 17] = [
        (2, (1, 1, 0)),
        (3, (1, 1, 1)),
        (10, (3, 1, 0)),
        (34, (5, 3, 0)),
        (58, (7, 3, 0)),
        (85, (9, 2, 0)),
        (130, (11, 3, 0)),
        (214, (14, 3, 3)),
        (226, (15, 1, 0)),
        (370, (19, 3, 0)),
        (526, (21, 9, 2)),
        (706, (25, 9, 0)),
        (730, (27, 1, 0)),
        (1414, (33, 18, 1)),
        (1906, (41, 15, 0)),
        (2986, (45, 31, 0)),
        (9634, (97, 15, 0)),
    ];
    let (a, b, c) = if let Some(&(_, t)) = TABLE.iter().find(|t| t.0 == n) {
        t
    } else {
        let mut x = n.isqrt();
        if x * x == n {
            (x, 0, 0)
        } else {
            if (n % 4 != 1 && x % 2 == 0) || (n % 4 == 1 && x % 2 == 1) {
                x -= 1;
            }
            loop {
                let k = n - x * x;
                if k % 2 == 1 && is_prime(k as usize) {
                    let (a, b) = solve_norm_equation_prime(k);
                    break (a.unsigned_abs() as u64, b.unsigned_abs() as u64, x);
                }
                if k % 2 == 0 && is_prime((k / 2) as usize) {
                    let (a, b) = solve_norm_equation_prime(k / 2);
                    break ((a + b).unsigned_abs() as u64, (a - b).unsigned_abs() as u64, x);
                }
                assert!(x >= 2, "three_square: 見つからない");
                x -= 2;
            }
        }
    };
    Some((a << e, b << e, c << e))
}

/// n = a^2 + b^2 + c^2 + d^2 となる非負整数(必ず存在する)。
pub fn four_square(n: u64) -> (u64, u64, u64, u64) {
    if n == 0 {
        return (0, 0, 0, 0);
    }
    let mut n = n;
    let mut e = 0;
    while n % 4 == 0 {
        n /= 4;
        e += 1;
    }
    if let Some((a, b, c)) = three_square(n) {
        return (a << e, b << e, c << e, 0);
    }
    let (a, b, c) = three_square(n - 1).unwrap();
    (a << e, b << e, c << e, 1 << e)
}

/// n を 3 つの三角数 x (x - 1) / 2 の和にする(x の組を返す。必ず存在する)。
pub fn three_triangular(n: u64) -> (u64, u64, u64) {
    let (a, b, c) = three_square(8 * n + 3).unwrap();
    (a.div_ceil(2), b.div_ceil(2), c.div_ceil(2))
}
// endregion

// region: Hurwitz
/// フルヴィッツ整数(成分が全部整数か全部半整数の四元数)。内部では 2 倍した (a + b i + c j + d k) / 2 の a, b, c, d を持つ。
/// 右・左のユークリッド除法ができるので、四平方和や立方格子の問題に使う。
/// https://codeforces.com/contest/1375/problem/I
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Hurwitz {
    pub a: i128,
    pub b: i128,
    pub c: i128,
    pub d: i128,
}

impl Hurwitz {
    /// (a + b i + c j + d k) / 2。a, b, c, d の偶奇は全部同じであること。
    pub fn new(a: i128, b: i128, c: i128, d: i128) -> Self {
        assert!((a + b) % 2 == 0 && (a + c) % 2 == 0 && (a + d) % 2 == 0);
        Self { a, b, c, d }
    }
    /// 整数 x。
    pub fn from_int(x: i128) -> Self {
        Self {
            a: 2 * x,
            b: 0,
            c: 0,
            d: 0,
        }
    }
    pub fn conjugate(self) -> Self {
        Self {
            a: self.a,
            b: -self.b,
            c: -self.c,
            d: -self.d,
        }
    }
    pub fn is_real(self) -> bool {
        self.b == 0 && self.c == 0 && self.d == 0
    }
    pub fn is_pure_imaginary(self) -> bool {
        self.a == 0
    }
    pub fn is_zero(self) -> bool {
        self.a == 0 && self.is_real()
    }
    pub fn norm(self) -> i128 {
        (self.a * self.a + self.b * self.b + self.c * self.c + self.d * self.d) / 4
    }

    // 商の候補: 成分を全部偶数に、または全部奇数に切り上げる
    fn round(z: Self, k: i128, odd: bool) -> Self {
        let f = |v: i128| {
            let q = v.div_euclid(k);
            if odd { q + 1 - (q & 1) } else { q + (q & 1) }
        };
        Self {
            a: f(z.a),
            b: f(z.b),
            c: f(z.c),
            d: f(z.d),
        }
    }

    /// x = y q + r となる (q, r)。r のノルムは y のノルムより小さい。
    pub fn left_division(x: Self, y: Self) -> (Self, Self) {
        let (z, k) = (y.conjugate() * x, y.norm());
        let (q0, q1) = (Self::round(z, k, false), Self::round(z, k, true));
        let (r0, r1) = (x - y * q0, x - y * q1);
        if r0.norm() < r1.norm() { (q0, r0) } else { (q1, r1) }
    }

    /// x = q y + r となる (q, r)。
    pub fn right_division(x: Self, y: Self) -> (Self, Self) {
        let (z, k) = (x * y.conjugate(), y.norm());
        let (q0, q1) = (Self::round(z, k, false), Self::round(z, k, true));
        let (r0, r1) = (x - q0 * y, x - q1 * y);
        if r0.norm() < r1.norm() { (q0, r0) } else { (q1, r1) }
    }

    /// x = g s, y = g t, g = x u + y v と書ける g。
    pub fn left_gcd(mut x: Self, mut y: Self) -> Self {
        while !y.is_zero() {
            (x, y) = (y, Self::left_division(x, y).1);
        }
        x
    }

    /// x = s g, y = t g, g = u x + v y と書ける g。
    pub fn right_gcd(mut x: Self, mut y: Self) -> Self {
        while !y.is_zero() {
            (x, y) = (y, Self::right_division(x, y).1);
        }
        x
    }
}

impl Add for Hurwitz {
    type Output = Self;
    fn add(self, p: Self) -> Self {
        Self {
            a: self.a + p.a,
            b: self.b + p.b,
            c: self.c + p.c,
            d: self.d + p.d,
        }
    }
}
impl Sub for Hurwitz {
    type Output = Self;
    fn sub(self, p: Self) -> Self {
        Self {
            a: self.a - p.a,
            b: self.b - p.b,
            c: self.c - p.c,
            d: self.d - p.d,
        }
    }
}
impl Mul for Hurwitz {
    type Output = Self;
    fn mul(self, p: Self) -> Self {
        let Self { a, b, c, d } = self;
        Self {
            a: (a * p.a - b * p.b - c * p.c - d * p.d) / 2,
            b: (a * p.b + b * p.a + c * p.d - d * p.c) / 2,
            c: (a * p.c - b * p.d + c * p.a + d * p.b) / 2,
            d: (a * p.d + b * p.c - c * p.b + d * p.a) / 2,
        }
    }
}
impl Neg for Hurwitz {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            a: -self.a,
            b: -self.b,
            c: -self.c,
            d: -self.d,
        }
    }
}
// endregion

// region: Rational
/// 有理数 num / den(den > 0)。`REDUCE = true` なら常に既約に保つ。
/// `false` は約分をしないぶん速いが、分母が掛け算のたびに大きくなる。比較は通分して行う。
#[derive(Clone, Copy, Debug)]
pub struct Rational<const REDUCE: bool> {
    pub num: i128,
    pub den: i128,
}

impl<const REDUCE: bool> Rational<REDUCE> {
    pub fn new(a: i128, b: i128) -> Self {
        assert!(b != 0);
        let mut r = if b < 0 {
            Self { num: -a, den: -b }
        } else {
            Self { num: a, den: b }
        };
        r.reduce();
        r
    }

    pub fn from_int(x: i128) -> Self {
        Self { num: x, den: 1 }
    }

    fn reduce(&mut self) {
        if REDUCE {
            let g = num::integer::gcd(self.num, self.den);
            self.num /= g;
            self.den /= g;
        }
    }

    pub fn to_f64(self) -> f64 {
        self.num as f64 / self.den as f64
    }
}

impl<const REDUCE: bool> std::fmt::Display for Rational<REDUCE> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/{}", self.num, self.den)
    }
}

impl<const REDUCE: bool> Add for Rational<REDUCE> {
    type Output = Self;
    fn add(self, p: Self) -> Self {
        let g = if REDUCE { num::integer::gcd(self.den, p.den) } else { 1 };
        let mut r = Self {
            num: self.num * (p.den / g) + p.num * (self.den / g),
            den: self.den * (p.den / g),
        };
        r.reduce();
        r
    }
}
impl<const REDUCE: bool> Sub for Rational<REDUCE> {
    type Output = Self;
    fn sub(self, p: Self) -> Self {
        self + (-p)
    }
}
impl<const REDUCE: bool> Mul for Rational<REDUCE> {
    type Output = Self;
    fn mul(self, p: Self) -> Self {
        let (g1, g2) = if REDUCE {
            (num::integer::gcd(self.num, p.den), num::integer::gcd(self.den, p.num))
        } else {
            (1, 1)
        };
        Self {
            num: (self.num / g1) * (p.num / g2),
            den: (self.den / g2) * (p.den / g1),
        }
    }
}
impl<const REDUCE: bool> Div for Rational<REDUCE> {
    type Output = Self;
    fn div(self, p: Self) -> Self {
        assert!(p.num != 0);
        let (g1, g2) = if REDUCE {
            (num::integer::gcd(self.num, p.num), num::integer::gcd(self.den, p.den))
        } else {
            (1, 1)
        };
        let (num, den) = ((self.num / g1) * (p.den / g2), (self.den / g2) * (p.num / g1));
        if den < 0 {
            Self { num: -num, den: -den }
        } else {
            Self { num, den }
        }
    }
}
impl<const REDUCE: bool> Neg for Rational<REDUCE> {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            num: -self.num,
            den: self.den,
        }
    }
}
impl<const REDUCE: bool> PartialEq for Rational<REDUCE> {
    fn eq(&self, p: &Self) -> bool {
        self.num * p.den == p.num * self.den
    }
}
impl<const REDUCE: bool> Eq for Rational<REDUCE> {}
impl<const REDUCE: bool> PartialOrd for Rational<REDUCE> {
    fn partial_cmp(&self, p: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(p))
    }
}
impl<const REDUCE: bool> Ord for Rational<REDUCE> {
    fn cmp(&self, p: &Self) -> std::cmp::Ordering {
        (self.num * p.den).cmp(&(p.num * self.den))
    }
}
// endregion

// region: Gf2
/// 2^K 元体(1 <= K <= 64 のうち K >= 2)。元は F_2 上の K 次未満の多項式で、下の既約多項式を法とする。
/// 足し算は xor。掛け算は繰り上がりなしの掛け算(4 bit ずつ)のあと、上の桁から畳む。
/// 元の実装は x86 の PCLMUL 命令と 4 MB の表を使うが、ここは命令に依らない書き方にしてある。
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Gf2<const K: usize> {
    pub val: u64,
}

impl<const K: usize> Gf2<K> {
    // 既約多項式 x^K + POLY[K](https://oeis.org/A344141)
    const POLY: [u64; 65] = [
        0, 0, 3, 3, 3, 5, 3, 3, 27, 3, 9, 5, 9, 27, 33, 3, 43, 9, 9, 39, 9, 5, 3, 33, 27, 9, 27, 39, 3, 5, 3, 9, 141,
        75, 27, 5, 53, 63, 99, 17, 57, 9, 39, 89, 33, 27, 3, 33, 45, 113, 29, 75, 9, 71, 125, 71, 149, 17, 99, 123, 3,
        39, 105, 3, 27,
    ];

    #[inline]
    fn mask() -> u64 {
        !0 >> (64 - K)
    }

    pub fn new(val: u64) -> Self {
        assert!((2..=64).contains(&K));
        Self {
            val: val & Self::mask(),
        }
    }

    pub fn inv(self) -> Self {
        // 乗法群の位数は 2^K - 1
        self.pow((Self::mask() - 1) as usize)
    }

    pub fn pow(self, n: usize) -> Self {
        let mut n = n as u64;
        let (mut ret, mut mul) = (Self::new(1), self);
        while n > 0 {
            if n & 1 == 1 {
                ret = ret * mul;
            }
            mul = mul * mul;
            n >>= 1;
        }
        ret
    }
}

impl<const K: usize> Add for Gf2<K> {
    type Output = Self;
    #[allow(clippy::suspicious_arithmetic_impl)]
    fn add(self, p: Self) -> Self {
        Self { val: self.val ^ p.val }
    }
}
impl<const K: usize> Sub for Gf2<K> {
    type Output = Self;
    #[allow(clippy::suspicious_arithmetic_impl)]
    fn sub(self, p: Self) -> Self {
        Self { val: self.val ^ p.val }
    }
}
impl<const K: usize> Neg for Gf2<K> {
    type Output = Self;
    fn neg(self) -> Self {
        self
    }
}
impl<const K: usize> Mul for Gf2<K> {
    type Output = Self;
    fn mul(self, p: Self) -> Self {
        // a の 0..16 倍の表を作り、b を 4 bit ずつ見る
        let a = self.val as u128;
        let mut tab = [0u128; 16];
        for i in 1..16 {
            tab[i] = (tab[i >> 1] << 1) ^ if i & 1 == 1 { a } else { 0 };
        }
        let mut c = 0u128;
        for i in (0..16).rev() {
            c = (c << 4) ^ tab[(p.val >> (4 * i) & 15) as usize];
        }
        // x^K = POLY[K] で上の桁を消す
        let poly = Self::POLY[K] as u128;
        for i in (K..2 * K - 1).rev() {
            if c & (1 << i) != 0 {
                c ^= (1u128 << i) ^ (poly << (i - K));
            }
        }
        Self { val: c as u64 }
    }
}
impl<const K: usize> Div for Gf2<K> {
    type Output = Self;
    #[allow(clippy::suspicious_arithmetic_impl)]
    fn div(self, p: Self) -> Self {
        self * p.inv()
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::{rng, rng_64};

    fn rnd(lo: i64, hi: i64) -> i128 {
        (lo + rng((hi - lo) as u64) as i64) as i128
    }

    #[test]
    fn gaussian() {
        type G = GaussianInteger;
        for _ in 0..3000 {
            let (a, b) = (G::new(rnd(-50, 51), rnd(-50, 51)), G::new(rnd(-50, 51), rnd(-50, 51)));
            assert_eq!((a * b).norm(), a.norm() * b.norm());
            if !b.is_zero() {
                let (q, r) = (a / b, a % b);
                assert_eq!(q * b + r, a);
                assert!(2 * r.norm() <= b.norm());
            }
            let (g, s, t) = G::ext_gcd(a, b);
            assert_eq!(a * s + b * t, g);
            if !g.is_zero() {
                assert!((a % g).is_zero() && (b % g).is_zero());
                // ノルムが、ノルムの gcd を割り切る
                assert_eq!(G::gcd(a, b).norm(), g.norm());
            }
            assert_eq!(a.pow(3), a * a * a);
        }
    }

    #[test]
    fn squares() {
        for n in 0..3000u64 {
            let mut want: Vec<(i64, i64)> = Vec::new();
            let lim = (n as f64).sqrt() as i64 + 1;
            for x in -lim..=lim {
                for y in -lim..=lim {
                    if (x * x + y * y) as u64 == n {
                        want.push((x, y));
                    }
                }
            }
            let mut got = two_square(n, false);
            got.sort_unstable();
            assert_eq!(got, want, "{n}");
            let mut got = two_square(n, true);
            got.sort_unstable();
            let nonneg: Vec<(i64, i64)> = want.iter().copied().filter(|&(x, y)| x >= 0 && y >= 0).collect();
            assert_eq!(got, nonneg, "{n}");

            let mut m = n;
            while m > 0 && m % 4 == 0 {
                m /= 4;
            }
            match three_square(n) {
                None => assert_eq!(m % 8, 7),
                Some((a, b, c)) => assert_eq!(a * a + b * b + c * c, n),
            }
            let (a, b, c, d) = four_square(n);
            assert_eq!(a * a + b * b + c * c + d * d, n);
            let (a, b, c) = three_triangular(n);
            let tri = |x: u64| if x == 0 { 0 } else { x * (x - 1) / 2 };
            assert_eq!(tri(a) + tri(b) + tri(c), n);
        }
        for _ in 0..2000 {
            let n = rng(1 << (1 + rng(60)));
            let (a, b, c, d) = four_square(n);
            assert_eq!(
                a as u128 * a as u128 + b as u128 * b as u128 + c as u128 * c as u128 + d as u128 * d as u128,
                n as u128
            );
            for (x, y) in two_square(n, true) {
                assert_eq!(x as i128 * x as i128 + y as i128 * y as i128, n as i128);
            }
        }
    }

    #[test]
    fn hurwitz() {
        let random = || {
            let odd = rng(2) as i128;
            let f = || 2 * rnd(-20, 21) + odd;
            Hurwitz::new(f(), f(), f(), f())
        };
        for _ in 0..3000 {
            let (x, y, z) = (random(), random(), random());
            assert_eq!((x * y).norm(), x.norm() * y.norm());
            assert_eq!((x * y) * z, x * (y * z));
            assert_eq!(x * x.conjugate(), Hurwitz::from_int(x.norm()));
            if !y.is_zero() {
                let (q, r) = Hurwitz::left_division(x, y);
                assert_eq!(y * q + r, x);
                assert!(r.norm() < y.norm());
                let (q, r) = Hurwitz::right_division(x, y);
                assert_eq!(q * y + r, x);
                assert!(r.norm() < y.norm());
            }
            let g = Hurwitz::left_gcd(x, y);
            if !g.is_zero() {
                assert!(Hurwitz::left_division(x, g).1.is_zero() && Hurwitz::left_division(y, g).1.is_zero());
            }
            let g = Hurwitz::right_gcd(x, y);
            if !g.is_zero() {
                assert!(Hurwitz::right_division(x, g).1.is_zero() && Hurwitz::right_division(y, g).1.is_zero());
            }
        }
    }

    fn run_rational<const R: bool>() {
        for _ in 0..3000 {
            let mk = || (rnd(-9, 10), rnd(1, 10) * if rng(2) == 0 { 1 } else { -1 });
            let ((a, b), (c, d)) = (mk(), mk());
            let (x, y) = (Rational::<R>::new(a, b), Rational::<R>::new(c, d));
            let (fx, fy) = (a as f64 / b as f64, c as f64 / d as f64);
            assert!(((x + y).to_f64() - (fx + fy)).abs() < 1e-9);
            assert!(((x - y).to_f64() - (fx - fy)).abs() < 1e-9);
            assert!(((x * y).to_f64() - (fx * fy)).abs() < 1e-9);
            if c != 0 {
                assert!(((x / y).to_f64() - (fx / fy)).abs() < 1e-9);
                assert_eq!(x / y * y, x);
                assert!((x / y).den > 0);
            }
            assert_eq!(x < y, a * d * (b * d).signum() < c * b * (b * d).signum());
            assert_eq!(x == y, a * d == c * b);
            assert_eq!(x + y - y, x);
            assert!(x.den > 0);
            if R {
                let s = x + y;
                assert_eq!(num::integer::gcd(s.num, s.den), 1);
            }
        }
    }

    #[test]
    fn rational() {
        run_rational::<true>();
        run_rational::<false>();
        assert_eq!(Rational::<true>::new(6, -4).to_string(), "-3/2");
    }

    fn run_gf2<const K: usize>() {
        let poly = Gf2::<K>::POLY[K];
        let naive = |a: u64, b: u64| {
            let (mut res, mut a) = (0u64, a);
            for i in 0..K {
                if b & (1 << i) != 0 {
                    res ^= a;
                }
                let top = a >> (K - 1) & 1;
                a = (a << 1) & Gf2::<K>::mask();
                if top == 1 {
                    a ^= poly;
                }
            }
            res
        };
        for _ in 0..3000 {
            let (a, b, c) = (
                Gf2::<K>::new(rng_64()),
                Gf2::<K>::new(rng_64()),
                Gf2::<K>::new(rng_64()),
            );
            assert_eq!((a * b).val, naive(a.val, b.val));
            assert_eq!(a * (b + c), a * b + a * c);
            assert_eq!((a * b) * c, a * (b * c));
            if a.val != 0 {
                assert_eq!(a * a.inv(), Gf2::<K>::new(1));
                assert_eq!(b / a * a, b);
            }
        }
    }

    #[test]
    fn gf2() {
        run_gf2::<2>();
        run_gf2::<3>();
        run_gf2::<8>();
        run_gf2::<16>();
        run_gf2::<31>();
        run_gf2::<32>();
        run_gf2::<63>();
        run_gf2::<64>();
        // 位数 2^K - 1 の乗法群: 0 でない元は全部 (2^K - 1) 乗で 1
        for v in 1..16u64 {
            assert_eq!(Gf2::<4>::new(v).pow(15), Gf2::<4>::new(1));
        }
    }
}
