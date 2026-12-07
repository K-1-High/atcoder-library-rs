//! 移植元: https://maspypy.github.io/library/bigint/base.hpp
//!         https://maspypy.github.io/library/bigint/binary.hpp
//!         https://maspypy.github.io/library/bigint/redundant_binary_number.hpp

use crate::ds::fastset::FastSet;
use crate::modint::misc::crt3;
use crate::poly::ntt::{G0, G1, G2, convolution_ntt};
use ac_library::StaticModInt;
use std::collections::BTreeMap;
use std::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};

// region: BigInteger requires=Ntt,Crt3
/// 多倍長整数。符号 `sgn`(-1, 0, 1)と、`MOD` 進法の桁 `dat`(下の桁から、最上位は 0 でない)で持つ。
/// `BigInteger` は 10^9 進、`BigIntegerBinary` は 2^30 進。掛け算は 500 桁以下なら筆算、それより長ければ NTT。
#[derive(Clone, Debug, PartialEq, Eq, Default, Hash)]
pub struct BigIntBase<const MOD: u32> {
    pub sgn: i8,
    pub dat: Vec<u32>,
}

/// 10 進の文字列との変換が速い版。
pub type BigInteger = BigIntBase<1_000_000_000>;
/// 2 進の文字列との変換、ビット単位の操作ができる版。
pub type BigIntegerBinary = BigIntBase<{ 1 << 30 }>;

impl<const MOD: u32> BigIntBase<MOD> {
    pub fn zero() -> Self {
        Self { sgn: 0, dat: vec![] }
    }

    pub fn is_zero(&self) -> bool {
        self.sgn == 0
    }

    fn trim(&mut self) {
        while self.dat.last() == Some(&0) {
            self.dat.pop();
        }
        if self.dat.is_empty() {
            self.sgn = 0;
        }
    }

    fn cmp_abs(a: &[u32], b: &[u32]) -> std::cmp::Ordering {
        a.len().cmp(&b.len()).then_with(|| a.iter().rev().cmp(b.iter().rev()))
    }

    // a += b(絶対値どうし)
    fn add_abs(a: &mut Vec<u32>, b: &[u32]) {
        let n = a.len().max(b.len());
        a.resize(n + 1, 0);
        for i in 0..n {
            if i < b.len() {
                a[i] += b[i];
            }
            if a[i] >= MOD {
                a[i] -= MOD;
                a[i + 1] += 1;
            }
        }
    }

    // a -= b(絶対値どうし、a >= b)
    fn sub_abs(a: &mut [u32], b: &[u32]) {
        let mut borrow = 0;
        for i in 0..a.len() {
            let sub = b.get(i).copied().unwrap_or(0) + borrow;
            if a[i] >= sub {
                a[i] -= sub;
                borrow = 0;
            } else {
                a[i] = a[i] + MOD - sub;
                borrow = 1;
            }
        }
    }

    // self += osgn * |o|
    fn add_signed(&mut self, o: &[u32], osgn: i8) {
        if osgn == 0 {
            return;
        }
        if self.sgn == 0 || self.sgn == osgn {
            self.sgn = osgn;
            Self::add_abs(&mut self.dat, o);
        } else if Self::cmp_abs(&self.dat, o) != std::cmp::Ordering::Less {
            Self::sub_abs(&mut self.dat, o);
        } else {
            let mut res = o.to_vec();
            Self::sub_abs(&mut res, &self.dat);
            self.dat = res;
            self.sgn = osgn;
        }
        self.trim();
    }

    fn convolve(a: &[u32], b: &[u32]) -> Vec<u32> {
        let (n, m) = (a.len(), b.len());
        if n == 0 || m == 0 {
            return vec![];
        }
        let mut c = Vec::with_capacity(n + m);
        let mut x: u128 = 0;
        if n.min(m) <= 500 {
            for k in 0..n + m - 1 {
                let (s, t) = ((k + 1).saturating_sub(m), k.min(n - 1));
                for i in s..=t {
                    x += a[i] as u64 as u128 * b[k - i] as u128;
                }
                c.push((x % MOD as u128) as u32);
                x /= MOD as u128;
            }
        } else {
            fn conv<P: ac_library::Modulus>(a: &[u32], b: &[u32]) -> Vec<StaticModInt<P>> {
                let f = |v: &[u32]| v.iter().map(|&x| StaticModInt::<P>::new(x)).collect::<Vec<_>>();
                let fa = f(a);
                if a == b {
                    convolution_ntt(&fa, &fa)
                } else {
                    convolution_ntt(&fa, &f(b))
                }
            }
            let (c0, c1, c2) = (conv::<G0>(a, b), conv::<G1>(a, b), conv::<G2>(a, b));
            for i in 0..n + m - 1 {
                x +=
                    crt3::<167772161, 469762049, 754974721>(c0[i].val() as u64, c1[i].val() as u64, c2[i].val() as u64);
                c.push((x % MOD as u128) as u32);
                x /= MOD as u128;
            }
        }
        while x > 0 {
            c.push((x % MOD as u128) as u32);
            x /= MOD as u128;
        }
        c
    }

    /// n 乗(`n >= 0`)。繰り返し二乗法。
    pub fn pow(&self, n: usize) -> Self {
        let n = n as u64;
        if n == 0 {
            return Self::from(1i64);
        }
        let mut x = self.clone();
        for i in (0..63 - n.leading_zeros()).rev() {
            x = &x * &x;
            if n & (1 << i) != 0 {
                x *= self;
            }
        }
        x
    }

    /// 小さい正の数 p で割った商と余り(余りは 0 以上 p 未満、商は切り下げ)。O(桁数)。
    pub fn divmod(&self, p: usize) -> (Self, usize) {
        let mut q = Self {
            sgn: self.sgn,
            dat: vec![0; self.dat.len()],
        };
        let mut rm = 0u64;
        for i in (0..self.dat.len()).rev() {
            rm = rm * MOD as u64 + self.dat[i] as u64;
            q.dat[i] = (rm / p as u64) as u32;
            rm %= p as u64;
        }
        q.trim();
        if self.sgn < 0 && rm > 0 {
            rm = p as u64 - rm;
            q -= &Self::from(1i64);
        }
        (q, rm as usize)
    }

    /// p で割った余り(0 以上 p 未満)。
    pub fn bmod(&self, p: usize) -> usize {
        let mut rm = 0u64;
        for &d in self.dat.iter().rev() {
            rm = (rm * MOD as u64 + d as u64) % p as u64;
        }
        if self.sgn < 0 && rm > 0 {
            rm = p as u64 - rm;
        }
        rm as usize
    }

    /// 絶対値の p 進表記(上の桁から)。0 なら空。O(桁数²)。
    pub fn base_p_representation(&self, p: usize) -> Vec<usize> {
        let mut a = self.dat.clone();
        let mut res = vec![];
        loop {
            while a.last() == Some(&0) {
                a.pop();
            }
            if a.is_empty() {
                break;
            }
            let mut rm = 0u64;
            for d in a.iter_mut().rev() {
                rm = rm * MOD as u64 + *d as u64;
                *d = (rm / p as u64) as u32;
                rm %= p as u64;
            }
            res.push(rm as usize);
        }
        res.reverse();
        res
    }

    /// `i64` にする。収まらないときは下位 64 bit が残る(あふれは無視)。
    pub fn to_i64_wrapping(&self) -> i64 {
        let x = self
            .dat
            .iter()
            .rev()
            .fold(0i64, |x, &d| x.wrapping_mul(MOD as i64).wrapping_add(d as i64));
        x.wrapping_mul(self.sgn as i64)
    }
}

impl<const MOD: u32> From<i128> for BigIntBase<MOD> {
    fn from(val: i128) -> Self {
        let mut x = val.unsigned_abs();
        let mut dat = vec![];
        while x > 0 {
            dat.push((x % MOD as u128) as u32);
            x /= MOD as u128;
        }
        Self {
            sgn: val.signum() as i8,
            dat,
        }
    }
}

impl<const MOD: u32> From<i64> for BigIntBase<MOD> {
    fn from(val: i64) -> Self {
        Self::from(val as i128)
    }
}

impl<const MOD: u32> Ord for BigIntBase<MOD> {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.sgn.cmp(&o.sgn).then_with(|| {
            let c = Self::cmp_abs(&self.dat, &o.dat);
            if self.sgn < 0 { c.reverse() } else { c }
        })
    }
}

impl<const MOD: u32> PartialOrd for BigIntBase<MOD> {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}

impl<const MOD: u32> AddAssign<&BigIntBase<MOD>> for BigIntBase<MOD> {
    fn add_assign(&mut self, o: &Self) {
        self.add_signed(&o.dat, o.sgn);
    }
}

impl<const MOD: u32> SubAssign<&BigIntBase<MOD>> for BigIntBase<MOD> {
    fn sub_assign(&mut self, o: &Self) {
        self.add_signed(&o.dat, -o.sgn);
    }
}

impl<const MOD: u32> MulAssign<&BigIntBase<MOD>> for BigIntBase<MOD> {
    fn mul_assign(&mut self, o: &Self) {
        *self = &*self * o;
    }
}

impl<const MOD: u32> Add for &BigIntBase<MOD> {
    type Output = BigIntBase<MOD>;
    fn add(self, o: Self) -> BigIntBase<MOD> {
        let mut res = self.clone();
        res += o;
        res
    }
}

impl<const MOD: u32> Sub for &BigIntBase<MOD> {
    type Output = BigIntBase<MOD>;
    fn sub(self, o: Self) -> BigIntBase<MOD> {
        let mut res = self.clone();
        res -= o;
        res
    }
}

impl<const MOD: u32> Mul for &BigIntBase<MOD> {
    type Output = BigIntBase<MOD>;
    fn mul(self, o: Self) -> BigIntBase<MOD> {
        let sgn = self.sgn * o.sgn;
        BigIntBase {
            sgn,
            dat: if sgn == 0 {
                vec![]
            } else {
                BigIntBase::<MOD>::convolve(&self.dat, &o.dat)
            },
        }
    }
}

impl<const MOD: u32> Neg for BigIntBase<MOD> {
    type Output = Self;
    fn neg(mut self) -> Self {
        self.sgn = -self.sgn;
        self
    }
}

impl std::str::FromStr for BigIntBase<1_000_000_000> {
    type Err = ();
    /// 10 進の文字列から(先頭の `-` と、余分な 0 を許す)。
    fn from_str(s: &str) -> Result<Self, ()> {
        let (neg, digits) = match s.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, s),
        };
        if digits.is_empty() || !digits.bytes().all(|c| c.is_ascii_digit()) {
            return Err(());
        }
        let dat = digits
            .as_bytes()
            .rchunks(9)
            .map(|ch| ch.iter().fold(0u32, |x, &c| x * 10 + (c - b'0') as u32))
            .collect();
        let mut res = Self {
            sgn: if neg { -1 } else { 1 },
            dat,
        };
        res.trim();
        Ok(res)
    }
}

impl std::fmt::Display for BigIntBase<1_000_000_000> {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let Some(top) = self.dat.last() else {
            return write!(f, "0");
        };
        let mut s = if self.sgn < 0 {
            format!("-{top}")
        } else {
            top.to_string()
        };
        for d in self.dat[..self.dat.len() - 1].iter().rev() {
            s += &format!("{d:09}");
        }
        f.pad(&s)
    }
}

impl BigIntBase<1_000_000_000> {
    /// 2 進表記(0 以上であること)。O(桁数²)。
    pub fn to_binary_string(&self) -> String {
        assert!(self.sgn >= 0);
        let mut a = self.dat.clone();
        let mut ans = vec![];
        loop {
            while a.last() == Some(&0) {
                a.pop();
            }
            if a.is_empty() {
                break;
            }
            let mut rem = 0u64;
            for d in a.iter_mut().rev() {
                rem = rem * 1_000_000_000 + *d as u64;
                *d = (rem >> 32) as u32;
                rem &= u32::MAX as u64;
            }
            ans.extend((0..32).map(|i| b'0' + (rem >> i & 1) as u8));
        }
        while ans.last() == Some(&b'0') {
            ans.pop();
        }
        if ans.is_empty() {
            ans.push(b'0');
        }
        ans.reverse();
        String::from_utf8(ans).unwrap()
    }

    /// 常用対数(正であること)。上位 4 桁ぶんだけ見る。
    pub fn log10(&self) -> f64 {
        assert!(self.sgn == 1);
        let k = self.dat.len().min(4);
        let x = self.dat.iter().rev().take(k).fold(0.0, |x, &d| x * 1e9 + d as f64);
        x.log10() + 9.0 * (self.dat.len() - k) as f64
    }

    /// 10 進での各桁の和。
    pub fn digit_sum(&self) -> usize {
        let sum = |mut x: u32| {
            let mut s = 0;
            while x > 0 {
                s += x % 10;
                x /= 10;
            }
            s as usize
        };
        self.dat.iter().map(|&d| sum(d)).sum()
    }
}

impl std::str::FromStr for BigIntBase<{ 1 << 30 }> {
    type Err = ();
    /// 2 進の文字列から(先頭の `-` と、余分な 0 を許す)。
    fn from_str(s: &str) -> Result<Self, ()> {
        let (neg, digits) = match s.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, s),
        };
        if digits.is_empty() || !digits.bytes().all(|c| c == b'0' || c == b'1') {
            return Err(());
        }
        let dat = digits
            .as_bytes()
            .rchunks(30)
            .map(|ch| ch.iter().fold(0u32, |x, &c| x << 1 | (c - b'0') as u32))
            .collect();
        let mut res = Self {
            sgn: if neg { -1 } else { 1 },
            dat,
        };
        res.trim();
        Ok(res)
    }
}

impl std::fmt::Display for BigIntBase<{ 1 << 30 }> {
    /// 2 進表記。
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let Some(top) = self.dat.last() else {
            return write!(f, "0");
        };
        let mut s = if self.sgn < 0 {
            format!("-{top:b}")
        } else {
            format!("{top:b}")
        };
        for d in self.dat[..self.dat.len() - 1].iter().rev() {
            s += &format!("{d:030b}");
        }
        f.pad(&s)
    }
}

impl BigIntBase<{ 1 << 30 }> {
    const LOG: usize = 30;

    /// 10 進表記。O(桁数²)。
    pub fn to_decimal_string(&self) -> String {
        // 10^9 進の桁へ、上の桁から 1 つずつ掛けて足す
        let mut a: Vec<u64> = vec![];
        for &d in self.dat.iter().rev() {
            let mut carry = d as u64;
            for x in a.iter_mut() {
                let v = (*x << Self::LOG) + carry;
                *x = v % 1_000_000_000;
                carry = v / 1_000_000_000;
            }
            while carry > 0 {
                a.push(carry % 1_000_000_000);
                carry /= 1_000_000_000;
            }
        }
        let Some(top) = a.last() else { return "0".to_string() };
        let mut s = if self.sgn < 0 {
            format!("-{top}")
        } else {
            top.to_string()
        };
        for d in a[..a.len() - 1].iter().rev() {
            s += &format!("{d:09}");
        }
        s
    }

    /// 2^k を足す(0 以上であること)。繰り上がりが続かなければ O(1)。
    pub fn add_power_of_2(&mut self, k: usize) {
        assert!(self.sgn >= 0);
        let (mut q, r) = (k / Self::LOG, k % Self::LOG);
        self.sgn = 1;
        if q >= self.dat.len() {
            self.dat.resize(q + 1, 0);
        }
        self.dat[q] += 1 << r;
        while self.dat[q] >= 1 << Self::LOG {
            self.dat[q] -= 1 << Self::LOG;
            if q + 1 >= self.dat.len() {
                self.dat.push(0);
            }
            self.dat[q + 1] += 1;
            q += 1;
        }
    }

    /// 絶対値の最上位ビットの位置。0 なら `None`。
    pub fn topbit(&self) -> Option<usize> {
        let k = self.dat.len().checked_sub(1)?;
        Some(Self::LOG * k + (31 - self.dat[k].leading_zeros() as usize))
    }

    /// 絶対値の最下位ビットの位置。0 なら `None`。
    pub fn lowbit(&self) -> Option<usize> {
        let i = self.dat.iter().position(|&d| d != 0)?;
        Some(Self::LOG * i + self.dat[i].trailing_zeros() as usize)
    }

    /// `k > 0` なら 2^k 倍、`k < 0` なら 2^(-k) で割って切り捨てる(0 以上であること)。
    pub fn shift(&mut self, k: i64) {
        assert!(self.sgn >= 0);
        if self.sgn == 0 || k == 0 {
            return;
        }
        let (q, r) = (
            k.unsigned_abs() as usize / Self::LOG,
            k.unsigned_abs() as usize % Self::LOG,
        );
        let mask = (1u32 << Self::LOG) - 1;
        if k > 0 {
            self.dat.splice(0..0, std::iter::repeat(0).take(q));
            if r > 0 {
                let mut carry = 0;
                for d in self.dat.iter_mut() {
                    let x = ((*d as u64) << r) + carry;
                    *d = x as u32 & mask;
                    carry = x >> Self::LOG;
                }
                if carry > 0 {
                    self.dat.push(carry as u32);
                }
            }
        } else {
            if q >= self.dat.len() {
                *self = Self::zero();
                return;
            }
            self.dat.drain(..q);
            if r > 0 {
                let mut carry = 0;
                for d in self.dat.iter_mut().rev() {
                    let new_carry = *d & ((1 << r) - 1);
                    *d = (*d >> r) | (carry << (Self::LOG - r));
                    carry = new_carry;
                }
            }
            self.trim();
        }
    }
}
// endregion

// region: RedundantBinaryNumber requires=FastSet
/// 各桁が -1, 0, 1 の 2 進数(冗長 2 進表現)。2^k を足す・引くがならし O(log n) で、繰り上がりが連鎖しない。
/// 桁の位置は 0 以上 n 未満。0 でない桁を `FastSet` で持つ。
pub struct RedundantBinaryNumberFast {
    n: usize,
    dat: Vec<i8>,
    s: FastSet,
}

impl RedundantBinaryNumberFast {
    pub fn new(n: usize) -> Self {
        Self {
            n,
            dat: vec![0; n],
            s: FastSet::new(n),
        }
    }

    /// 符号(-1, 0, 1)。
    pub fn sgn(&self) -> i64 {
        self.s.prev(self.n).map_or(0, |k| self.dat[k] as i64)
    }

    /// 普通の 2 進表記(負の数は 2 の補数)での k 桁目。
    pub fn kth(&self, k: usize) -> u8 {
        // 下の桁の合計が負なら、k 桁目から 1 借りている
        let lower = if k == 0 { None } else { self.s.prev(k - 1) };
        let borrow = lower.is_some_and(|j| self.dat[j] < 0);
        ((self.dat[k] != 0) != borrow) as u8
    }

    /// 2^k * x を足す。
    pub fn add(&mut self, mut k: usize, mut x: i64) {
        while x != 0 {
            x += self.dat[k] as i64;
            self.dat[k] = (x % 2) as i8;
            if self.dat[k] == 0 {
                self.s.remove(k);
            } else {
                self.s.insert(k);
            }
            k += 1;
            x /= 2;
        }
    }

    /// 桁を下から順に、`0` `+` `-` で表した文字列。
    pub fn to_digit_string(&self) -> String {
        self.dat.iter().map(|&x| ['-', '0', '+'][(x + 1) as usize]).collect()
    }
}

/// 冗長 2 進表現の、桁の位置を `BTreeMap` で持つ版。桁の位置は `i64` の範囲で疎に使える。
#[derive(Clone, Default)]
pub struct RedundantBinaryNumber {
    dat: BTreeMap<i64, i8>,
}

impl RedundantBinaryNumber {
    pub fn new() -> Self {
        Self::default()
    }

    /// 符号(-1, 0, 1)。
    pub fn sgn(&self) -> i64 {
        self.dat.values().next_back().map_or(0, |&x| x as i64)
    }

    /// 普通の 2 進表記(負の数は 2 の補数)での k 桁目。
    pub fn kth(&self, k: i64) -> u8 {
        let borrow = self.dat.range(..k).next_back().is_some_and(|(_, &y)| y < 0);
        (self.dat.contains_key(&k) != borrow) as u8
    }

    /// 2^k * x を足す。
    pub fn add(&mut self, mut k: i64, mut x: i64) {
        while x != 0 {
            x += self.dat.get(&k).copied().unwrap_or(0) as i64;
            if x % 2 == 0 {
                self.dat.remove(&k);
            } else {
                self.dat.insert(k, (x % 2) as i8);
            }
            k += 1;
            x /= 2;
        }
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::{rng, rng_64};

    fn rnd_i128(bits: u32) -> i128 {
        let x = ((rng_64() as u128) << 64 | rng_64() as u128) >> (128 - bits);
        if rng(2) == 0 { x as i128 } else { -(x as i128) }
    }

    fn rnd_decimal(len: usize) -> String {
        let mut s: String = (0..len)
            .map(|i| (b'0' + if i == 0 { 1 + rng(9) } else { rng(10) } as u8) as char)
            .collect();
        if rng(2) == 0 {
            s.insert(0, '-');
        }
        s
    }

    fn arithmetic<const MOD: u32>() {
        type B<const MOD: u32> = BigIntBase<MOD>;
        for _ in 0..20000 {
            let (bx, by) = (rng(62) as u32 + 1, rng(62) as u32 + 1);
            let (x, y) = (rnd_i128(bx), rnd_i128(by));
            let (a, b) = (B::<MOD>::from(x), B::<MOD>::from(y));
            assert_eq!(&a + &b, B::from(x + y));
            assert_eq!(&a - &b, B::from(x - y));
            assert_eq!(&a * &b, B::from(x * y));
            assert_eq!(-a.clone(), B::from(-x));
            assert_eq!(a.cmp(&b), x.cmp(&y));
            assert_eq!(a.to_i64_wrapping(), x as i64);
            let p = rng(1_000_000_000) as usize + 1;
            let (q, r) = a.divmod(p);
            assert_eq!(
                (q, r as i128),
                (B::from(x.div_euclid(p as i128)), x.rem_euclid(p as i128))
            );
            assert_eq!(a.bmod(p) as i128, x.rem_euclid(p as i128));
            let base = rng(20) as usize + 2;
            let mut want = vec![];
            let mut v = x.unsigned_abs();
            while v > 0 {
                want.push((v % base as u128) as usize);
                v /= base as u128;
            }
            want.reverse();
            assert_eq!(a.base_p_representation(base), want);
        }
        let small = B::<MOD>::from(-7i64);
        let mut want = 1i128;
        for n in 0..40u64 {
            assert_eq!(small.pow(n as usize), B::from(want));
            want *= -7;
        }
    }

    #[test]
    fn arithmetic_matches_i128() {
        arithmetic::<1_000_000_000>();
        arithmetic::<{ 1 << 30 }>();
    }

    #[test]
    fn decimal_strings_and_big_products() {
        const PRIMES: [u32; 3] = [998_244_353, 1_000_000_007, 999_999_937];
        for iter in 0..300 {
            let (la, lb) = if iter < 6 {
                (6000, 5500)
            } else {
                (1 + rng(60) as usize, 1 + rng(60) as usize)
            };
            let (sa, sb) = (rnd_decimal(la), rnd_decimal(lb));
            let (a, b): (BigInteger, BigInteger) = (sa.parse().unwrap(), sb.parse().unwrap());
            assert_eq!(a.to_string(), sa);
            let c = &a * &b;
            for p in PRIMES {
                let p = p as usize;
                assert_eq!(c.bmod(p), a.bmod(p) * b.bmod(p) % p);
            }
            assert_eq!(&(&c + &a) - &c, a);
            assert_eq!(&(&a - &b) + &b, a);
            let digits: u64 = sa
                .bytes()
                .filter(|c| c.is_ascii_digit())
                .map(|c| (c - b'0') as u64)
                .sum();
            assert_eq!(a.digit_sum(), ((digits) as usize));
            // 2 進版を経由して 10 進へ戻す
            let abs: BigInteger = sa.trim_start_matches('-').parse().unwrap();
            let bin: BigIntegerBinary = abs.to_binary_string().parse().unwrap();
            assert_eq!(bin.to_string(), abs.to_binary_string());
            assert_eq!(bin.to_decimal_string(), abs.to_string());
            let neg: BigIntegerBinary = format!("-{}", abs.to_binary_string()).parse().unwrap();
            assert_eq!(neg.to_decimal_string(), format!("-{abs}"));
            // 2 進版の掛け算も同じ値になる
            let bbin: BigIntegerBinary = sb
                .trim_start_matches('-')
                .parse::<BigInteger>()
                .unwrap()
                .to_binary_string()
                .parse()
                .unwrap();
            let want = &abs * &sb.trim_start_matches('-').parse::<BigInteger>().unwrap();
            assert_eq!((&bin * &bbin).to_decimal_string(), want.to_string());
            let lg = abs.log10();
            assert!((lg - (la as f64 - 1.0)).abs() < 1.0 + 1e-9 && lg >= la as f64 - 1.0 - 1e-9);
        }
        assert_eq!("-000".parse::<BigInteger>().unwrap(), BigInteger::zero());
        assert_eq!("0".parse::<BigInteger>().unwrap().to_binary_string(), "0");
        assert!("12a".parse::<BigInteger>().is_err() && "".parse::<BigInteger>().is_err());
        assert_eq!(
            BigInteger::from(2i64).pow(200).to_string(),
            "1606938044258990275541962092341162602522202993782792835301376"
        );
    }

    #[test]
    fn binary_bit_operations() {
        for _ in 0..20000 {
            let x = rnd_i128(1 + rng(100) as u32).abs();
            let mut a = BigIntegerBinary::from(x);
            assert_eq!(a.topbit(), (x > 0).then(|| 127 - x.leading_zeros() as usize));
            assert_eq!(a.lowbit(), (x > 0).then(|| x.trailing_zeros() as usize));
            let k = rng(26) as usize;
            a.add_power_of_2(k);
            assert_eq!(a, BigIntegerBinary::from(x + (1 << k)));
            let s = rng(27) as i64;
            let mut b = BigIntegerBinary::from(x);
            b.shift(s);
            assert_eq!(b, BigIntegerBinary::from(x << s));
            let s = rng(120) as i64;
            let mut b = BigIntegerBinary::from(x);
            b.shift(-s);
            assert_eq!(b, BigIntegerBinary::from(x >> s));
        }
    }

    #[test]
    fn redundant_binary_matches_i128() {
        for _ in 0..500 {
            let mut fast = RedundantBinaryNumberFast::new(110);
            let mut sparse = RedundantBinaryNumber::new();
            let mut v: i128 = 0;
            for _ in 0..60 {
                let (k, x) = (rng(60) as usize, rng(2001) as i64 - 1000);
                fast.add(k, x);
                sparse.add(k as i64, x);
                v += (x as i128) << k;
                assert_eq!((fast.sgn(), sparse.sgn()), (v.signum() as i64, v.signum() as i64));
                for j in 0..100 {
                    let bit = (v >> j & 1) as u8;
                    assert_eq!((fast.kth(j), sparse.kth(j as i64)), (bit, bit), "{v} {j}");
                }
            }
            assert_eq!(fast.to_digit_string().len(), 110);
        }
    }
}
