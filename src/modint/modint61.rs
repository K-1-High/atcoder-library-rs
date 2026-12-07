//! 移植元: https://maspypy.github.io/library/mod/modint61.hpp

use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

// region: ModInt61
/// 法 $2^{61} - 1$(メルセンヌ素数)の modint。ローリングハッシュ用。
/// 法が大きいので衝突しにくく、掛け算は u128 の積をビット演算で畳むだけで速い。
/// ac-library の `StaticModInt` は法が u32 までなので別に用意する。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ModInt61(u64);

impl ModInt61 {
    pub const MOD: u64 = (1 << 61) - 1;

    pub fn new(x: u64) -> Self {
        ModInt61(x % Self::MOD)
    }
    pub fn val(self) -> u64 {
        self.0
    }
    pub fn pow(self, n: usize) -> Self {
        let mut n = n as u64;
        let (mut ret, mut mul) = (ModInt61(1), self);
        while n > 0 {
            if n & 1 == 1 {
                ret *= mul;
            }
            mul *= mul;
            n >>= 1;
        }
        ret
    }
    /// 逆元。0 の逆元は存在しないので `None`。
    pub fn inv(self) -> Option<Self> {
        if self.0 == 0 {
            return None;
        }
        // 法が素数なので x^(p-2)
        Some(self.pow((Self::MOD - 2) as usize))
    }
}

impl From<u64> for ModInt61 {
    fn from(x: u64) -> Self {
        Self::new(x)
    }
}
impl From<i64> for ModInt61 {
    fn from(x: i64) -> Self {
        ModInt61(x.rem_euclid(Self::MOD as i64) as u64)
    }
}
impl From<u8> for ModInt61 {
    fn from(x: u8) -> Self {
        ModInt61(x as u64)
    }
}

impl Add for ModInt61 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        let v = self.0 + rhs.0;
        ModInt61(if v >= Self::MOD { v - Self::MOD } else { v })
    }
}
impl Sub for ModInt61 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        ModInt61(if self.0 >= rhs.0 {
            self.0 - rhs.0
        } else {
            self.0 + Self::MOD - rhs.0
        })
    }
}
impl Mul for ModInt61 {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        let y = self.0 as u128 * rhs.0 as u128;
        // 2^61 ≡ 1 (mod 2^61-1) なので、上位ビットをそのまま下位に足せば剰余になる
        let v = (y >> 61) as u64 + (y as u64 & Self::MOD);
        ModInt61(if v >= Self::MOD { v - Self::MOD } else { v })
    }
}
impl Div for ModInt61 {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        self * rhs.inv().expect("0 で割った")
    }
}
impl Neg for ModInt61 {
    type Output = Self;
    fn neg(self) -> Self {
        ModInt61(if self.0 == 0 { 0 } else { Self::MOD - self.0 })
    }
}
impl AddAssign for ModInt61 {
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}
impl SubAssign for ModInt61 {
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}
impl MulAssign for ModInt61 {
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}
impl DivAssign for ModInt61 {
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_u128_arithmetic() {
        let p = ModInt61::MOD as u128;
        let mut s = 12345u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for _ in 0..10000 {
            let (a, b) = (next(), next());
            let (x, y) = (ModInt61::new(a), ModInt61::new(b));
            let (a, b) = (a as u128 % p, b as u128 % p);
            assert_eq!((x + y).val() as u128, (a + b) % p);
            assert_eq!((x - y).val() as u128, (a + p - b) % p);
            assert_eq!((x * y).val() as u128, a * b % p);
            assert_eq!((-x).val() as u128, (p - a) % p);
            if a != 0 {
                assert_eq!(x * x.inv().unwrap(), ModInt61(1));
                assert_eq!(y / x * x, y);
            }
        }
        assert_eq!(ModInt61::from(-1i64).val(), ModInt61::MOD - 1);
        assert_eq!(ModInt61::new(0).inv(), None);
        assert_eq!(ModInt61::new(3).pow(4), ModInt61::new(81));
    }
}
