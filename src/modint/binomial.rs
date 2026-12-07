//! 移植元: https://maspypy.github.io/library/mod/binomial.hpp
//! https://maspypy.github.io/library/mod/mod_sqrt.hpp
//! https://maspypy.github.io/library/mod/mod_log.hpp
//! https://maspypy.github.io/library/mod/primitive_root.hpp

use ac_library::modint::ModIntBase;
use rustc_hash::FxHashSet;

// region: Binomial
/// 階乗・階乗の逆元の表を持ち、二項係数を O(1) で返す。表は必要な大きさまで自動で伸ばす。
/// 型引数は modint の型そのもの(`Binomial::<ModInt998244353>`、動的な `ModInt` も可)。
pub struct Binomial<T: ModIntBase> {
    fact: Vec<T>,
    ifact: Vec<T>,
}

impl<T: ModIntBase> Default for Binomial<T> {
    fn default() -> Self {
        Self::new(0)
    }
}

impl<T: ModIntBase> Binomial<T> {
    /// n までの表を先に作る。足りなければ後で自動で伸びるので 0 でもよい。
    pub fn new(n: usize) -> Self {
        let mut table = Self {
            fact: vec![T::new(1)],
            ifact: vec![T::new(1)],
        };
        table.expand(n);
        table
    }

    /// 添字 n まで使えるように表を伸ばす。
    fn expand(&mut self, n: usize) {
        let old_len = self.fact.len();
        if n < old_len {
            return;
        }
        // 法以上の階乗は 0 で、逆元が取れない
        assert!(n < T::modulus() as usize, "法以上の階乗は 0 になる");
        // 倍々に伸ばして伸ばす回数を log 回に抑える。ただし法の長さで止める
        let new_len = (n + 1).max((2 * old_len).min(T::modulus() as usize));
        for i in old_len..new_len {
            let f = self.fact[i - 1] * T::new(i);
            self.fact.push(f);
        }
        // 末尾の逆元を1回だけ求め、(i+1)!^{-1} × (i+1) = i!^{-1} で前へ戻る
        self.ifact.resize(new_len, T::new(0));
        self.ifact[new_len - 1] = self.fact[new_len - 1].inv();
        for i in (old_len..new_len - 1).rev() {
            self.ifact[i] = self.ifact[i + 1] * T::new(i + 1);
        }
    }

    /// n!
    pub fn fact(&mut self, n: impl TryInto<usize>) -> T {
        let n = Self::to_usize(n);
        self.expand(n);
        self.fact[n]
    }

    /// 1/n!
    pub fn ifact(&mut self, n: impl TryInto<usize>) -> T {
        let n = Self::to_usize(n);
        self.expand(n);
        self.ifact[n]
    }

    /// 1/n(n >= 1)
    pub fn inv(&mut self, n: impl TryInto<usize>) -> T {
        let n = Self::to_usize(n);
        self.expand(n);
        self.ifact[n] * self.fact[n - 1]
    }

    /// nCk。k < 0 や k > n は 0 を返すので、数え上げの式で範囲外を気にしなくてよい。
    pub fn c(&mut self, n: impl TryInto<i64>, k: impl TryInto<i64>) -> T {
        let (n, k) = (Self::to_i64(n), Self::to_i64(k));
        if k < 0 || n < k || n < 0 {
            return T::new(0);
        }
        let (n, k) = (n as usize, k as usize);
        self.expand(n);
        self.fact[n] * self.ifact[k] * self.ifact[n - k]
    }

    /// nPk(n 個から k 個を並べる)。範囲外は 0。
    pub fn p(&mut self, n: impl TryInto<i64>, k: impl TryInto<i64>) -> T {
        let (n, k) = (Self::to_i64(n), Self::to_i64(k));
        if k < 0 || n < k || n < 0 {
            return T::new(0);
        }
        let (n, k) = (n as usize, k as usize);
        self.expand(n);
        self.fact[n] * self.ifact[n - k]
    }

    /// 重複組合せ nHk = (n+k-1)Ck。n = k = 0 は 1。
    pub fn h(&mut self, n: impl TryInto<i64>, k: impl TryInto<i64>) -> T {
        let (n, k) = (Self::to_i64(n), Self::to_i64(k));
        if n == 0 && k == 0 {
            return T::new(1);
        }
        self.c(n + k - 1, k)
    }

    /// 多項係数 (k_1 + ... + k_m)! / (k_1! ... k_m!)。同じものを含む順列の数。
    pub fn multinomial<I: Copy + TryInto<usize>>(&mut self, ks: &[I]) -> T {
        let ks: Vec<usize> = ks.iter().map(|&k| Self::to_usize(k)).collect();
        let n: usize = ks.iter().sum();
        self.expand(n);
        ks.iter().fold(self.fact[n], |acc, &k| acc * self.ifact[k])
    }

    /// nCk を n が表に載らないほど大きいとき(k は小さい)に O(k) で求める。k > n は 0。
    pub fn c_large(&mut self, n: usize, k: impl TryInto<usize>) -> T {
        let n = n as u64;
        let k = Self::to_usize(k);
        if k as u64 > n {
            return T::new(0);
        }
        // n (n-1) ... (n-k+1) / k!
        let falling = (0..k as u64).fold(T::new(1), |acc, i| acc * T::new(n - i));
        falling * self.ifact(k)
    }

    // 引数は i64 でも usize でも渡せるようにし、ここで揃える
    fn to_i64(x: impl TryInto<i64>) -> i64 {
        x.try_into().ok().expect("i64 に収まらない")
    }

    fn to_usize(x: impl TryInto<usize>) -> usize {
        x.try_into().ok().expect("0 以上の値が要る")
    }
}
// endregion

// region: CountSurjection requires=Binomial
/// n 元集合から m 元集合への全射の個数(包除原理)。
pub fn count_surjection<T: ModIntBase>(n: usize, m: usize, binom: &mut Binomial<T>) -> T {
    let n = n as u64;
    if n < m as u64 {
        return T::new(0);
    }
    let mut res = T::new(0);
    for i in 0..=m {
        let term = T::new(i).pow(n) * binom.c(m as i64, i as i64);
        if (m - i) & 1 == 1 {
            res -= term;
        } else {
            res += term;
        }
    }
    res
}
// endregion

// region: ModSqrt
fn pw(mut a: usize, mut e: usize, m: usize) -> usize {
    let mut r = 1 % m;
    a %= m;
    while e > 0 {
        if e & 1 == 1 {
            r = (r as u128 * a as u128 % m as u128) as usize;
        }
        a = (a as u128 * a as u128 % m as u128) as usize;
        e >>= 1;
    }
    r
}

/// x^2 ≡ a (mod p) の解の1つ(p は素数)。なければ `None`。Cipolla 法。
pub fn mod_sqrt(a: usize, p: usize) -> Option<usize> {
    let a = a % p;
    if p == 2 || a == 0 {
        return Some(a);
    }
    if pw(a, (p - 1) / 2, p) != 1 {
        return None;
    }
    let mul = |x: usize, y: usize| (x as u128 * y as u128 % p as u128) as usize;
    // b^2 - a が平方非剰余になる b を探す
    let mut seed = 0x9E3779B97F4A7C15usize ^ a ^ p;
    let (b, d) = loop {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let b = seed % p;
        let d = (mul(b, b) + p - a) % p;
        if d == 0 {
            return Some(b);
        }
        if pw(d, (p - 1) / 2, p) != 1 {
            break (b, d);
        }
    };
    // (b + √d)^((p+1)/2) を F_p[√d] で計算
    let (mut f0, mut f1, mut g0, mut g1) = (b, 1usize, 1usize, 0usize);
    let mut k = (p + 1) / 2;
    while k > 0 {
        if k & 1 == 1 {
            (g0, g1) = ((mul(f0, g0) + mul(mul(d, f1), g1)) % p, (mul(f1, g0) + mul(f0, g1)) % p);
        }
        (f0, f1) = ((mul(f0, f0) + mul(mul(d, f1), f1)) % p, mul(2 % p, mul(f0, f1)));
        k >>= 1;
    }
    Some(g0)
}
// endregion

// region: ModLog
/// a^x ≡ b (mod m) を満たす最小の x ≥ 0。なければ `None`。m は素数でなくてよい(a と m が互いに素でなくてもよい)。
/// baby-step giant-step O(√m)。b a^j を `FxHashSet` に入れ、a^{K k} から K 歩ずつ進んで当たった塊の中を調べる。
pub fn mod_log(a: usize, b: usize, m: usize) -> Option<usize> {
    let mul = |x: usize, y: usize| {
        if m < 1 << 32 {
            x * y % m
        } else {
            (x as u128 * y as u128 % m as u128) as usize
        }
    };
    let (a, b) = (a % m, b % m);
    let k = m.isqrt() + 1;
    let mut mp = FxHashSet::default();
    mp.reserve(k);
    let mut t = b;
    for _ in 0..k {
        t = mul(t, a);
        mp.insert(t);
    }
    // y = a^K
    let (mut y, mut p, mut e) = (1 % m, a, k);
    while e > 0 {
        if e & 1 == 1 {
            y = mul(y, p);
        }
        p = mul(p, p);
        e >>= 1;
    }
    let mut s = 1 % m;
    // a が m と互いに素でないと、周期に入る前の部分で1回だけ空振りすることがある
    let mut failed = false;
    for i in 0..=k {
        let s1 = mul(s, y);
        if mp.contains(&s1) {
            for j in 0..k {
                if s == b {
                    let ans = i * k + j;
                    return (ans < m).then_some(ans);
                }
                s = mul(s, a);
            }
            if failed {
                return None;
            }
            failed = true;
        }
        s = s1;
    }
    None
}
// endregion

// region: PrimitiveRoot requires=Factor,ModSqrt
/// 素数 p の最小の原始根。
pub fn primitive_root(p: usize) -> usize {
    if p == 2 {
        return 1;
    }
    let pf = factor(p - 1);
    (1..p)
        .find(|&g| pf.iter().all(|&(q, _)| pw(g, (p - 1) / q, p) != 1))
        .unwrap()
}
/// 奇素数 p の冪 p^e を法とする原始根(位数が φ(p^e) の元)。p^e は $2^{63}$ 未満。
/// https://codeforces.com/contest/1190/problem/F
pub fn primitive_root_prime_power(p: usize, e: u32) -> usize {
    assert!(p >= 3);
    let mut g = primitive_root(p);
    let (mut q, mut phi) = (p, p - 1);
    for _ in 1..e {
        q *= p;
        phi *= p;
        // p を法とする原始根は、p^k でも原始根か、q / p を足せば原始根になる
        if pw(g, phi / p, q) == 1 {
            g += q / p;
        }
    }
    g
}
// endregion

use crate::nt::prime::factor;

#[cfg(test)]
mod tests {
    use super::*;
    fn rng(lim: usize) -> usize {
        crate::random::rng(lim as u64) as usize
    }
    use ac_library::ModInt998244353 as Mint;

    #[test]
    fn prime_power_root() {
        for (p, e) in [(3usize, 1u32), (3, 2), (3, 5), (5, 3), (7, 3), (11, 2), (13, 2), (29, 2)] {
            let q = p.pow(e);
            let phi = q / p * (p - 1);
            let g = primitive_root_prime_power(p, e);
            // 位数がちょうど φ
            let mut x = 1;
            let ord = (1..=phi).find(|_| {
                x = x * g % (q);
                x == 1
            });
            assert_eq!(ord, Some(phi), "{} {}", p, e);
        }
    }

    #[test]
    fn surjection() {
        let mut b = Binomial::<Mint>::new(0);
        // 全射の数 = m! × 第2種スターリング数
        for (n, m, want) in [
            (0usize, 0usize, 1u32),
            (3, 2, 6),
            (4, 2, 14),
            (4, 3, 36),
            (5, 5, 120),
            (2, 3, 0),
            (3, 0, 0),
            (5, 1, 1),
        ] {
            assert_eq!(count_surjection(n, m, &mut b), Mint::new(want), "{} {}", n, m);
        }
    }

    #[test]
    fn binom() {
        let mut b = Binomial::<Mint>::new(0);
        let mut pascal = vec![vec![Mint::new(0); 60]; 60];
        for n in 0..60 {
            pascal[n][0] = Mint::new(1);
            for k in 1..=n {
                pascal[n][k] = pascal[n - 1][k - 1] + pascal[n - 1][k];
            }
        }
        for n in -2i64..60 {
            for k in -2i64..62 {
                let want = if n >= 0 && k >= 0 && k <= n {
                    pascal[n as usize][k as usize]
                } else {
                    Mint::new(0)
                };
                assert_eq!(b.c(n, k), want);
            }
        }
        assert_eq!(b.inv(7) * Mint::new(7), Mint::new(1));
        assert_eq!(b.h(3, 2), Mint::new(6));
        assert_eq!(b.p(5, 2), Mint::new(20));
        // 多項係数: AABC の並べ方 4!/(2!1!1!) = 12。空なら 1
        assert_eq!(b.multinomial(&[2, 1, 1]), Mint::new(12));
        assert_eq!(b.multinomial::<usize>(&[]), Mint::new(1));
        // usize と i64 のどちらでも渡せる
        let (h, w) = (3usize, 2usize);
        assert_eq!(b.c(h + w, h), Mint::new(10));
        assert_eq!(b.c(5i64, 3usize), Mint::new(10));
        assert_eq!(b.fact(4i64), Mint::new(24));
        for n in 0..30usize {
            for k in 0..35usize {
                assert_eq!(b.c_large(n, k), b.c(n as i64, k as i64), "{} {}", n, k);
            }
        }
        // n = 10^18、k = 2 を u128 で直接計算した値と比べる
        let n = 1_000_000_000_000_000_000usize;
        let want = (n as u128 * (n - 1) as u128 / 2 % 998244353) as u32;
        assert_eq!(b.c_large(n, 2), Mint::new(want));
    }

    #[test]
    fn sqrt_log_root() {
        for &p in &[2usize, 3, 5, 7, 13, 998244353, 1_000_000_007] {
            for _ in 0..50 {
                let a = rng(p);
                let r = mod_sqrt(a, p);
                let exists = if p < 100 {
                    (0..p).any(|x| x * x % p == a)
                } else {
                    pw(a, (p - 1) / 2, p) == 1 || a == 0
                };
                assert_eq!(r.is_some(), exists);
                if let Some(x) = r {
                    assert_eq!((x as u128 * x as u128 % p as u128) as usize, a);
                }
            }
            let g = primitive_root(p);
            if p < 100 {
                let mut seen = std::collections::HashSet::new();
                (0..p - 1).for_each(|e| {
                    seen.insert(pw(g, e, p));
                });
                assert_eq!(seen.len(), p - 1);
                assert!((1..g).all(|h| (1..p - 1).any(|e| pw(h, e, p) == 1)));
            }
        }
        assert_eq!(primitive_root(998244353), 3);
        for m in 1..40usize {
            for a in 0..m {
                for b in 0..m {
                    let want = (0..2 * m + 2).find(|&x| pw(a, x, m) == (b % m));
                    assert_eq!(mod_log(a, b, m), want, "{} {} {}", a, b, m);
                }
            }
        }
    }
}
