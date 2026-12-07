//! 移植元: https://maspypy.github.io/library/nt/nimber/ の
//! base, nimber_impl, nimber_log, solve_quadratic

use crate::linalg::xor::XorBasis;
use crate::modint::misc::crt2;
use rustc_hash::FxHashMap;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};
use std::sync::OnceLock;

// region: Nimber
// 2^16 未満は原始根 10279 の指数・対数表で掛ける。二乗と平方根は線形なので 16 bit ごとの表にする
struct NimTable {
    e: Vec<u16>,
    l: Vec<u16>,
    s: Vec<u64>,
    sr: Vec<u64>,
}

impl NimTable {
    fn new() -> Self {
        let mut t = Self {
            e: vec![0; 65535 * 2 + 7],
            l: vec![0; 65536],
            s: vec![0; 4 << 16],
            sr: vec![0; 4 << 16],
        };
        // 原始根と 2^k の積
        let tmp: [u16; 16] = [
            10279, 15417, 35722, 52687, 44124, 62628, 15661, 5686, 3862, 1323, 334, 647, 61560, 20636, 4267, 8445,
        ];
        let mut nxt = vec![0u16; 65536];
        for i in 0..16 {
            for s in 0..1usize << i {
                nxt[s | 1 << i] = nxt[s] ^ tmp[i];
            }
        }
        t.e[0] = 1;
        for i in 0..65534 {
            t.e[i + 1] = nxt[t.e[i] as usize];
        }
        t.e.copy_within(0..65535, 65535);
        t.e.copy_within(0..7, 131070);
        for i in 0..65535 {
            t.l[t.e[i] as usize] = i as u16;
        }
        for k in 0..64 {
            let (b, i) = (k / 16, k % 16);
            let x = t.prod64(1 << k, 1 << k);
            for s in 0..1usize << i {
                t.s[b << 16 | s | 1 << i] = t.s[b << 16 | s] ^ x;
            }
        }
        for k in 0..64 {
            let (b, i) = (k / 16, k % 16);
            let mut x = 1u64 << k;
            for _ in 0..63 {
                x = t.square64(x);
            }
            for s in 0..1usize << i {
                t.sr[b << 16 | s | 1 << i] = t.sr[b << 16 | s] ^ x;
            }
        }
        t
    }

    #[inline]
    fn exp_sum(&self, a: u16, b: u16, add: usize) -> u16 {
        if a != 0 && b != 0 {
            self.e[self.l[a as usize] as usize + self.l[b as usize] as usize + add]
        } else {
            0
        }
    }
    #[inline]
    fn mul_15(&self, a: u16, add: usize) -> u16 {
        if a != 0 {
            self.e[add + self.l[a as usize] as usize]
        } else {
            0
        }
    }
    #[inline]
    fn prod16(&self, a: u16, b: u16) -> u16 {
        self.exp_sum(a, b, 0)
    }
    #[inline]
    fn p32_mul_31(&self, a: u32, b: u32) -> u32 {
        let (al, ah, bl, bh) = (a as u16, (a >> 16) as u16, b as u16, (b >> 16) as u16);
        let x = self.exp_sum(al, bl, 3);
        let y = self.exp_sum(ah, bh, 6);
        let z = self.exp_sum(al ^ ah, bl ^ bh, 3);
        ((y ^ z) as u32) << 16 | self.mul_15(z ^ x, 3) as u32
    }
    #[inline]
    fn mul_31(&self, a: u32) -> u32 {
        let (al, ah) = (a as u16, (a >> 16) as u16);
        (self.mul_15(al ^ ah, 3) as u32) << 16 | self.mul_15(ah, 6) as u32
    }
    #[inline]
    fn prod32(&self, a: u32, b: u32) -> u32 {
        let (al, ah, bl, bh) = (a as u16, (a >> 16) as u16, b as u16, (b >> 16) as u16);
        let c = self.prod16(al, bl);
        ((self.prod16(al ^ ah, bl ^ bh) ^ c) as u32) << 16 | (self.exp_sum(ah, bh, 3) ^ c) as u32
    }
    #[inline]
    fn prod64(&self, a: u64, b: u64) -> u64 {
        let (al, ah, bl, bh) = (a as u32, (a >> 32) as u32, b as u32, (b >> 32) as u32);
        let c = self.prod32(al, bl);
        ((self.prod32(al ^ ah, bl ^ bh) ^ c) as u64) << 32 ^ (self.p32_mul_31(ah, bh) ^ c) as u64
    }
    #[inline]
    fn lin(tbl: &[u64], a: u64) -> u64 {
        tbl[(a & 65535) as usize]
            ^ tbl[1 << 16 | (a >> 16 & 65535) as usize]
            ^ tbl[2 << 16 | (a >> 32 & 65535) as usize]
            ^ tbl[3 << 16 | (a >> 48) as usize]
    }
    #[inline]
    fn square64(&self, a: u64) -> u64 {
        Self::lin(&self.s, a)
    }
    // 2^16 の共役が 2^16 + 1 であることなどを使い、x^{-1} = y (xy)^{-1} の形で下の体の逆元に帰着する
    fn inverse16(&self, a: u16) -> u16 {
        self.e[65535 - self.l[a as usize] as usize]
    }
    fn inverse32(&self, a: u32) -> u32 {
        if a < 65536 {
            return self.inverse16(a as u16) as u32;
        }
        let (al, ah) = (a as u16, (a >> 16) as u16);
        let norm = self.prod16(al, al ^ ah) ^ self.e[self.l[ah as usize] as usize * 2 + 3];
        let k = 65535 - self.l[norm as usize] as usize;
        let lo = if al ^ ah != 0 {
            self.e[self.l[(al ^ ah) as usize] as usize + k]
        } else {
            0
        };
        let hi = self.e[self.l[ah as usize] as usize + k];
        lo as u32 | (hi as u32) << 16
    }
    fn inverse64(&self, a: u64) -> u64 {
        if a <= u32::MAX as u64 {
            return self.inverse32(a as u32) as u64;
        }
        let (al, ah) = (a as u32, (a >> 32) as u32);
        let norm = self.prod32(al, al ^ ah) ^ self.mul_31(self.square64(ah as u64) as u32);
        let i = self.inverse32(norm);
        self.prod32(al ^ ah, i) as u64 | (self.prod32(ah, i) as u64) << 32
    }
}

fn nim_table() -> &'static NimTable {
    static TABLE: OnceLock<NimTable> = OnceLock::new();
    TABLE.get_or_init(NimTable::new)
}

macro_rules! impl_nimber {
    ($name:ident, $t:ty, $prod:ident, $inv:ident) => {
        /// Nim 積の体(標数 2 の有限体)の元。加法は xor。最初に使うとき 4.5 MB の表を作る。
        #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, PartialOrd, Ord)]
        pub struct $name(pub $t);

        impl $name {
            pub fn new(x: $t) -> Self {
                Self(x)
            }
            pub fn val(self) -> $t {
                self.0
            }
            /// 0 でないこと。
            pub fn inverse(self) -> Self {
                assert!(self.0 != 0);
                Self(nim_table().$inv(self.0))
            }
            pub fn pow(self, n: impl TryInto<u64>) -> Self {
                let mut n: u64 = n.try_into().ok().expect("n は 0 以上");
                let t = nim_table();
                let (mut ret, mut mul): ($t, $t) = (1, self.0);
                while n > 0 {
                    if n & 1 == 1 {
                        ret = t.$prod(ret, mul);
                    }
                    mul = NimTable::lin(&t.s, mul as u64) as $t;
                    n >>= 1;
                }
                Self(ret)
            }
            pub fn square(self) -> Self {
                Self(NimTable::lin(&nim_table().s, self.0 as u64) as $t)
            }
            /// 平方根(標数 2 なので、どの元にもちょうど 1 つある)。
            pub fn sqrt(self) -> Self {
                Self(NimTable::lin(&nim_table().sr, self.0 as u64) as $t)
            }
        }
        impl Add for $name {
            type Output = Self;
            #[allow(clippy::suspicious_arithmetic_impl)]
            fn add(self, p: Self) -> Self {
                Self(self.0 ^ p.0)
            }
        }
        impl Sub for $name {
            type Output = Self;
            #[allow(clippy::suspicious_arithmetic_impl)]
            fn sub(self, p: Self) -> Self {
                Self(self.0 ^ p.0)
            }
        }
        impl Mul for $name {
            type Output = Self;
            fn mul(self, p: Self) -> Self {
                Self(nim_table().$prod(self.0, p.0))
            }
        }
        impl Div for $name {
            type Output = Self;
            #[allow(clippy::suspicious_arithmetic_impl)]
            fn div(self, p: Self) -> Self {
                self * p.inverse()
            }
        }
        impl Neg for $name {
            type Output = Self;
            fn neg(self) -> Self {
                self
            }
        }
        impl AddAssign for $name {
            fn add_assign(&mut self, p: Self) {
                *self = *self + p;
            }
        }
        impl SubAssign for $name {
            fn sub_assign(&mut self, p: Self) {
                *self = *self - p;
            }
        }
        impl MulAssign for $name {
            fn mul_assign(&mut self, p: Self) {
                *self = *self * p;
            }
        }
        impl DivAssign for $name {
            fn div_assign(&mut self, p: Self) {
                *self = *self / p;
            }
        }
    };
}
impl_nimber!(Nimber16, u16, prod16, inverse16);
impl_nimber!(Nimber32, u32, prod32, inverse32);
impl_nimber!(Nimber64, u64, prod64, inverse64);
// endregion

// region: NimberLog requires=Nimber,Crt3
/// 乗法群の原始根(`nimber_log_*` の底)。
pub const NIMBER_ROOT_16: Nimber16 = Nimber16(41899);
pub const NIMBER_ROOT_32: Nimber32 = Nimber32(2147483651);
pub const NIMBER_ROOT_64: Nimber64 = Nimber64(1 << 32 | 6);

/// root^k = x となる k(0 <= k < 65535)。x != 0。
pub fn nimber_log_16(x: Nimber16) -> u64 {
    assert!(x.0 != 0);
    (37991u32.wrapping_mul(nim_table().l[x.0 as usize] as u32) % 65535) as u64
}

/// root^k = x となる k(0 <= k < 2^32 - 1)。位数 65535 × 65537 を分けて、65537 のほうは baby-step giant-step。
pub fn nimber_log_32(x: Nimber32) -> u64 {
    assert!(x.0 != 0);
    static MP: OnceLock<(FxHashMap<u32, u32>, Nimber32)> = OnceLock::new();
    let (mp, g) = MP.get_or_init(|| {
        // g は 1 の 65537 乗根
        let g = NIMBER_ROOT_32.pow(65535);
        let gg = g.pow(200);
        let mut mp = FxHashMap::default();
        let mut pw = Nimber32(1);
        for i in 0..330 {
            mp.insert(pw.0, i);
            pw *= gg;
        }
        (mp, g)
    });
    let mut x1 = x.pow(65535);
    let mut a = None;
    for i in 0..200u64 {
        if let Some(&k) = mp.get(&x1.0) {
            a = Some((65537 + 200 * k as u64 - i) % 65537);
            break;
        }
        x1 *= *g;
    }
    let b = nimber_log_16(Nimber16(x.pow(65537).0 as u16));
    crt2::<65535, 65537>(b, a.unwrap())
}

/// root^k = x となる k(0 <= k < 2^64 - 1)。2^32 + 1 = 641 × 6700417 を分けて解く。
pub fn nimber_log_64(x: Nimber64) -> u64 {
    assert!(x.0 != 0);
    const MOD1: u64 = u32::MAX as u64;
    const MOD2: u64 = MOD1 + 2;
    const P1: u64 = 641;
    const P2: u64 = 6700417;
    type Maps = (FxHashMap<u64, u32>, FxHashMap<u64, u32>, Nimber64);
    static MP: OnceLock<Maps> = OnceLock::new();
    let (mp1, mp2, g1) = MP.get_or_init(|| {
        let g1 = NIMBER_ROOT_64.pow(MOD1 * P1); // 1 の P2 乗根
        let g2 = NIMBER_ROOT_64.pow(MOD1 * P2); // 1 の P1 乗根
        let gg = g1.pow(2000);
        let (mut mp1, mut mp2) = (FxHashMap::default(), FxHashMap::default());
        let mut pw = Nimber64(1);
        for i in 0..3400 {
            mp1.insert(pw.0, i);
            pw *= gg;
        }
        let mut pw = Nimber64(1);
        for i in 0..641 {
            mp2.insert(pw.0, i);
            pw *= g2;
        }
        (mp1, mp2, g1)
    });
    let mut x1 = x.pow(MOD1 * P1);
    let mut a1 = None;
    for i in 0..2000u64 {
        if let Some(&k) = mp1.get(&x1.0) {
            a1 = Some((P2 + 2000 * k as u64 - i) % P2);
            break;
        }
        x1 *= *g1;
    }
    let a2 = mp2[&x.pow(MOD1 * P2).0] as u64;
    let b = nimber_log_32(Nimber32(x.pow(MOD2).0 as u32));
    let a = crt2::<641, 6700417>(a2, a1.unwrap());
    let mut ans = a as u128 * (u64::MAX - MOD1) as u128 + b as u128 * MOD2 as u128;
    if ans & 1 == 1 {
        ans += u64::MAX as u128;
    }
    ((ans / 2) % u64::MAX as u128) as u64
}

// X n ≡ Y (mod ord) の最小の非負解
fn nimber_log_solve(x: u64, y: u64, ord: u64) -> Option<u64> {
    let eg = num::Integer::extended_gcd(&(x as i128), &(ord as i128));
    let (g, u) = (eg.gcd as u64, eg.x);
    if y % g != 0 {
        return None;
    }
    let m = (ord / g) as i128;
    let u = u.rem_euclid(m) as u128;
    Some(((y / g) as u128 * u % m as u128) as u64)
}

/// x^n = y となる最小の n >= 0。なければ `None`。x, y != 0。
pub fn nimber_log_pair_16(x: Nimber16, y: Nimber16) -> Option<u64> {
    nimber_log_solve(nimber_log_16(x), nimber_log_16(y), 65535)
}
pub fn nimber_log_pair_32(x: Nimber32, y: Nimber32) -> Option<u64> {
    nimber_log_solve(nimber_log_32(x), nimber_log_32(y), u32::MAX as u64)
}
pub fn nimber_log_pair_64(x: Nimber64, y: Nimber64) -> Option<u64> {
    nimber_log_solve(nimber_log_64(x), nimber_log_64(y), u64::MAX)
}
// endregion

// region: NimberQuadratic requires=Nimber,XorBasis
// x^2 + x = a の解 x(偶数のほう)を与える線形写像の表。a の最上位ビット(トレース)が 0 のときだけ解がある
fn nimber_quadratic_table() -> &'static [u64] {
    static TABLE: OnceLock<Vec<u64>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut b = XorBasis::<63>::new();
        for i in 0..63 {
            let x = Nimber64(1 << (i + 1));
            let added = b.solve_or_add((x.square() + x).0).is_none();
            assert!(added);
        }
        let mut q = vec![0u64; 4 << 16];
        for k in 0..63 {
            let (t, i) = (k / 16, k % 16);
            let x = b.way[k] * 2;
            for s in 0..1usize << i {
                q[t << 16 | s | 1 << i] = q[t << 16 | s] ^ x;
            }
        }
        q
    })
}

macro_rules! impl_nimber_quadratic {
    ($fname:ident, $name:ident, $t:ty) => {
        /// x^2 + a x + b = 0 の解をすべて返す(0〜2 個)。
        pub fn $fname(a: $name, b: $name) -> Vec<$name> {
            if a.0 == 0 {
                return vec![b.sqrt()];
            }
            // x = a y とおくと y^2 + y = b / a^2
            let c = (b / a.square()).0;
            if c & (1 << (<$t>::BITS - 1)) != 0 {
                return vec![];
            }
            let f = NimTable::lin(nimber_quadratic_table(), c as u64) as $t;
            vec![a * $name(f), a * $name(f | 1)]
        }
    };
}
impl_nimber_quadratic!(nimber_solve_quadratic_16, Nimber16, u16);
impl_nimber_quadratic!(nimber_solve_quadratic_32, Nimber32, u32);
impl_nimber_quadratic!(nimber_solve_quadratic_64, Nimber64, u64);
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::{rng, rng_64};

    // 定義どおりの Nim 積(小さい範囲)
    fn naive_table(n: usize) -> Vec<Vec<usize>> {
        let mut t = vec![vec![0; n]; n];
        for a in 0..n {
            for b in 0..n {
                let mut seen = vec![false; 2 * n * n + 2];
                for x in 0..a {
                    for y in 0..b {
                        let v = t[x][b] ^ t[a][y] ^ t[x][y];
                        if v < seen.len() {
                            seen[v] = true;
                        }
                    }
                }
                t[a][b] = seen.iter().position(|&s| !s).unwrap();
            }
        }
        t
    }

    #[test]
    fn product() {
        let t = naive_table(64);
        for a in 0..64u64 {
            for b in 0..64u64 {
                let want = t[a as usize][b as usize] as u64;
                assert_eq!((Nimber64(a) * Nimber64(b)).0, want);
                assert_eq!((Nimber32(a as u32) * Nimber32(b as u32)).0 as u64, want);
                assert_eq!((Nimber16(a as u16) * Nimber16(b as u16)).0 as u64, want);
            }
        }
        // 2^{2^k} の二乗は 3/2 倍
        assert_eq!(Nimber64(1 << 32) * Nimber64(1 << 32), Nimber64(3 << 31));
        assert_eq!(Nimber32(1 << 16).square(), Nimber32(3 << 15));
        for _ in 0..20000 {
            let (a, b, c) = (Nimber64(rng_64()), Nimber64(rng_64()), Nimber64(rng_64()));
            assert_eq!((a * b) * c, a * (b * c));
            assert_eq!(a * b, b * a);
            assert_eq!(a * (b + c), a * b + a * c);
            assert_eq!(a.square(), a * a);
            assert_eq!(a.sqrt().square(), a);
            if a.0 != 0 {
                assert_eq!(a * a.inverse(), Nimber64(1));
                assert_eq!(b / a * a, b);
            }
            // 下の体は部分体になっている
            let (a32, b32) = (Nimber32(a.0 as u32), Nimber32(b.0 as u32));
            assert_eq!(
                (a32 * b32).0 as u64,
                (Nimber64(a32.0 as u64) * Nimber64(b32.0 as u64)).0
            );
            assert_eq!(a32.sqrt().square(), a32);
            if a32.0 != 0 {
                assert_eq!(a32 * a32.inverse(), Nimber32(1));
            }
            let (a16, b16) = (Nimber16(a.0 as u16), Nimber16(b.0 as u16));
            assert_eq!(
                (a16 * b16).0 as u64,
                (Nimber64(a16.0 as u64) * Nimber64(b16.0 as u64)).0
            );
            assert_eq!(a16.sqrt().square(), a16);
            if a16.0 != 0 {
                assert_eq!(a16 * a16.inverse(), Nimber16(1));
            }
            let e = rng(50);
            assert_eq!(a.pow(e), (0..e).fold(Nimber64(1), |s, _| s * a));
        }
        // 位数
        assert_eq!(Nimber64(rng_64() | 1).pow(u64::MAX), Nimber64(1));
    }

    #[test]
    fn log() {
        for _ in 0..300 {
            let x = Nimber16(1 + rng(65535) as u16);
            assert_eq!(NIMBER_ROOT_16.pow(nimber_log_16(x)), x);
            let x = Nimber32(1 + rng(u32::MAX as u64) as u32);
            let k = nimber_log_32(x);
            assert!(k < u32::MAX as u64);
            assert_eq!(NIMBER_ROOT_32.pow(k), x);
            let x = Nimber64(rng_64().max(1));
            let k = nimber_log_64(x);
            assert!(k < u64::MAX);
            assert_eq!(NIMBER_ROOT_64.pow(k), x);
        }
        // x^n = y の最小解を、16 bit で全探索と比べる
        for _ in 0..40 {
            // 位数の小さい元も混ぜる
            let x = NIMBER_ROOT_16.pow([1, 3, 5, 17, 257, 255, 4369][rng(7) as usize] * (1 + rng(100)));
            let y = if rng(2) == 0 {
                x.pow(rng(65535))
            } else {
                Nimber16(1 + rng(65535) as u16)
            };
            let mut want = None;
            let mut pw = Nimber16(1);
            for n in 0..65535 {
                if pw == y {
                    want = Some(n);
                    break;
                }
                pw *= x;
            }
            assert_eq!(nimber_log_pair_16(x, y), want);
        }
        for _ in 0..100 {
            let x = Nimber64(rng_64().max(1));
            let n = rng_64() % u64::MAX;
            let y = x.pow(n);
            let got = nimber_log_pair_64(x, y).unwrap();
            assert!(got <= n);
            assert_eq!(x.pow(got), y);
            let x = Nimber32(1 + rng(u32::MAX as u64) as u32);
            let n = rng(u32::MAX as u64);
            let y = x.pow(n);
            let got = nimber_log_pair_32(x, y).unwrap();
            assert!(got <= n);
            assert_eq!(x.pow(got), y);
        }
        // 部分体の元は、外の元の冪では書けないことがある
        assert_eq!(nimber_log_pair_64(Nimber64(1), Nimber64(2)), None);
        assert_eq!(nimber_log_pair_64(Nimber64(2), Nimber64(1)), Some(0));
    }

    #[test]
    fn quadratic() {
        // 係数が小さいときを、16 bit の体の全探索と比べる(解は部分体の外にあることがある)
        for a in 0..16u16 {
            for b in 0..16u16 {
                let mut want: Vec<u16> = (0..=u16::MAX)
                    .filter(|&x| (Nimber16(x).square() + Nimber16(a) * Nimber16(x) + Nimber16(b)).0 == 0)
                    .collect();
                let mut got: Vec<u16> = nimber_solve_quadratic_16(Nimber16(a), Nimber16(b))
                    .iter()
                    .map(|x| x.0)
                    .collect();
                got.sort();
                want.sort();
                assert_eq!(got, want, "a = {a}, b = {b}");
            }
        }
        let (mut none, mut two) = (0, 0);
        for _ in 0..3000 {
            let (a, b) = (Nimber64(rng_64()), Nimber64(rng_64()));
            let sol = nimber_solve_quadratic_64(a, b);
            assert!(sol.iter().all(|&x| x.square() + a * x + b == Nimber64(0)));
            assert!(sol.len() != 1 && (sol.len() < 2 || sol[0] != sol[1]));
            none += sol.is_empty() as usize;
            two += (sol.len() == 2) as usize;
            // 解から作った方程式は必ず解ける
            let (p, q) = (Nimber64(rng_64()), Nimber64(rng_64()));
            let mut sol: Vec<Nimber64> = nimber_solve_quadratic_64(p + q, p * q);
            sol.sort();
            let mut want = vec![p, q];
            want.sort();
            assert_eq!(sol, want);
            let (p, q) = (Nimber32(rng_64() as u32), Nimber32(rng_64() as u32));
            let mut sol = nimber_solve_quadratic_32(p + q, p * q);
            sol.sort();
            let mut want = vec![p, q];
            want.sort();
            want.dedup();
            assert_eq!(sol, want);
        }
        // 解があるのはちょうど半分
        assert!(none > 1200 && two > 1200);
        assert_eq!(
            nimber_solve_quadratic_64(Nimber64(0), Nimber64(3)),
            vec![Nimber64(3).sqrt()]
        );
    }
}
