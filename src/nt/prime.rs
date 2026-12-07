//! 移植元: https://maspypy.github.io/library/nt/is_prime.hpp ほか
//! (factor, divisors, primetable, spf_table, euler_phi, integer_kth_root, mobius_table)

// region: Montgomery64
/// 奇数の法 m(< 2^64)での Montgomery 乗算。値 x の代わりに x * 2^64 mod m を持ち、
/// 掛け算のたびの 128 bit 剰余を、掛け算とシフトだけの `reduce` に置き換える。
/// 値は常に [0, m) で持つ。[0, 2m) で持つ遅延 reduce は m < 2^62 でないと桁あふれするので、
/// u64 の上限まで使えるよう毎回 m 未満に直している。
#[derive(Clone, Copy)]
pub struct Montgomery64 {
    pub m: u64,
    r: u64,
    n2: u64,
}

impl Montgomery64 {
    pub fn new(m: u64) -> Self {
        assert!(m & 1 == 1);
        let n2 = ((m as u128).wrapping_neg() % m as u128) as u64;
        // m の mod 2^64 での逆元(ニュートン法で桁数が倍々に増える)
        let mut r = m;
        for _ in 0..6 {
            r = r.wrapping_mul(2u64.wrapping_sub(m.wrapping_mul(r)));
        }
        Self { m, r, n2 }
    }
    /// b < m * 2^64 のとき b / 2^64 mod m を [0, m) で返す。
    #[inline]
    pub fn reduce(&self, b: u128) -> u64 {
        let q = (b as u64).wrapping_mul(self.r);
        let t = ((q as u128 * self.m as u128) >> 64) as u64;
        let hi = (b >> 64) as u64;
        if hi >= t { hi - t } else { hi.wrapping_sub(t).wrapping_add(self.m) }
    }
    /// 普通の値 -> Montgomery 表現
    #[inline]
    pub fn from(&self, x: u64) -> u64 {
        self.reduce(x as u128 * self.n2 as u128)
    }
    /// Montgomery 表現 -> 普通の値(0..m)
    #[inline]
    pub fn val(&self, x: u64) -> u64 {
        self.reduce(x as u128)
    }
    #[inline]
    pub fn mul(&self, x: u64, y: u64) -> u64 {
        self.reduce(x as u128 * y as u128)
    }
    #[inline]
    pub fn add(&self, x: u64, y: u64) -> u64 {
        let (z, o) = x.overflowing_add(y);
        if o || z >= self.m { z.wrapping_sub(self.m) } else { z }
    }
    #[inline]
    pub fn sub(&self, x: u64, y: u64) -> u64 {
        if x >= y { x - y } else { x.wrapping_sub(y).wrapping_add(self.m) }
    }
    #[inline]
    pub fn eq(&self, x: u64, y: u64) -> bool {
        x == y
    }
    pub fn pow(&self, mut x: u64, mut e: u64) -> u64 {
        let mut y = self.from(1);
        while e > 0 {
            if e & 1 == 1 {
                y = self.mul(y, x);
            }
            x = self.mul(x, x);
            e >>= 1;
        }
        y
    }
}
// endregion

// region: IsPrime requires=Montgomery64
/// 決定的 Miller-Rabin。x < 2^64(usize の全域)。Montgomery 乗算を使う(C++ と同じ)。
pub fn is_prime(x: usize) -> bool {
    let x = x as u64;
    if x == 2 || x == 3 || x == 5 || x == 7 {
        return true;
    }
    if x % 2 == 0 || x % 3 == 0 || x % 5 == 0 || x % 7 == 0 {
        return false;
    }
    if x < 121 {
        return x > 1;
    }
    let d = (x - 1) >> (x - 1).trailing_zeros();
    let mt = Montgomery64::new(x);
    let (one, minus_one) = (mt.from(1), mt.from(x - 1));
    let ok = |a: u64| {
        let mut y = mt.pow(mt.from(a), d);
        let mut t = d;
        while !mt.eq(y, one) && !mt.eq(y, minus_one) && t != x - 1 {
            y = mt.mul(y, y);
            t <<= 1;
        }
        mt.eq(y, minus_one) || t % 2 == 1
    };
    let bases: &[u64] = if x < 1 << 32 {
        &[2, 7, 61]
    } else {
        &[2, 325, 9375, 28178, 450775, 9780504, 1795265022]
    };
    bases.iter().all(|&a| ok(a))
}
// endregion

// region: Factor requires=IsPrime
/// n の真の約数を1つ(Pollard の ρ 法、Brent の変形)。n は奇数の合成数。
fn rho(n: u64, c: u64) -> u64 {
    let mt = Montgomery64::new(n);
    let cc = mt.from(c);
    let f = |x: u64| mt.add(mt.mul(x, x), cc);
    let (mut x, mut y, mut z, mut q) = (mt.from(1), mt.from(2), mt.from(1), mt.from(1));
    let mut g = 1;
    let m = 1u64 << ((63 - n.leading_zeros()) / 5);
    let mut r = 1;
    while g == 1 {
        x = y;
        for _ in 0..r {
            y = f(y);
        }
        let mut k = 0;
        while k < r && g == 1 {
            z = y;
            for _ in 0..m.min(r - k) {
                y = f(y);
                q = mt.mul(q, mt.sub(x, y));
            }
            g = num::integer::gcd(mt.val(q), n);
            k += m;
        }
        r <<= 1;
    }
    if g == n {
        loop {
            z = f(z);
            g = num::integer::gcd(mt.val(mt.sub(x, z)), n);
            if g != 1 {
                break;
            }
        }
    }
    g
}

/// n の素因数を1つ。1 < n < 2^64。
fn find_prime_factor(mut n: u64) -> u64 {
    if n % 2 == 0 {
        return 2;
    }
    if is_prime(n as usize) {
        return n;
    }
    let mut seed = 0x2545F4914F6CDD1Du64 ^ n;
    loop {
        seed ^= seed << 7;
        seed ^= seed >> 9;
        let m = rho(n, seed % n);
        if is_prime(m as usize) {
            return m;
        }
        n = m;
    }
}

/// 素因数分解 [(素数, 指数)](素数の昇順)。1 <= n < 2^64(usize の全域)。O(n^{1/4}) 程度。
pub fn factor(n: usize) -> Vec<(usize, usize)> {
    let mut n = n as u64;
    assert!(1 <= n);
    let mut pf = vec![];
    // 小さい素因数は割り算で先に取り除き、残りだけを Pollard の ρ 法に回す
    for p in 2..100 {
        if p * p > n {
            break;
        }
        let mut e = 0;
        while n % p == 0 {
            n /= p;
            e += 1;
        }
        if e > 0 {
            pf.push((p, e));
        }
    }
    while n > 1 {
        let p = find_prime_factor(n);
        let mut e = 0;
        while n % p == 0 {
            n /= p;
            e += 1;
        }
        pf.push((p, e));
    }
    pf.sort_unstable();
    pf.into_iter().map(|(p, e)| (p as usize, e)).collect()
}

/// 約数の列挙(昇順に並べてはいない)。
pub fn divisors(n: usize) -> Vec<usize> {
    let mut divs = vec![1];
    for (p, e) in factor(n) {
        // ここまでの約数(p を含まない)に、p^1, ..., p^e を掛けたものを足す
        let base_len = divs.len();
        let mut pk = 1;
        for _ in 0..e {
            pk *= p;
            for j in 0..base_len {
                divs.push(divs[j] * pk);
            }
        }
    }
    divs
}

/// 約数を昇順で返す。小さい順に試して最初に条件を満たすものを探すときに使う。
/// O(d(n) log d(n)) + factor(n)。
pub fn divisors_sorted(n: usize) -> Vec<usize> {
    let mut d = divisors(n);
    d.sort_unstable();
    d
}

/// 約数の個数 d(n) = Π (e + 1)。約数を列挙せずに済む。
pub fn divisor_count(n: usize) -> usize {
    factor(n).iter().map(|&(_, e)| e + 1).product()
}

/// 約数の和 σ(n) = Π (1 + p + ... + p^e)。n が 2^64 に近いと usize を超えうるので i128 で返す(大きな値は i128 にそろえる)。
pub fn divisor_sum(n: usize) -> i128 {
    factor(n)
        .iter()
        .map(|&(p, e)| {
            let (mut s, mut pk) = (1i128, 1i128);
            for _ in 0..e {
                pk *= p as i128;
                s += pk;
            }
            s
        })
        .product()
}

/// オイラーの φ(n) = n 以下で n と互いに素な正整数の個数。
pub fn euler_phi(n: usize) -> usize {
    let n = n as u64;
    factor(n as usize).iter().fold(n as usize, |r, &(p, _)| r / p * (p - 1))
}

/// a^t ≡ 1 (mod m) となる最小の t ≥ 1(a の位数)。a と m が互いに素でなければ None。m ≥ 1。
/// t は φ(m) の約数なので、φ(m) から素因数を 1 つずつ外せるだけ外していく。
pub fn multiplicative_order(a: usize, m: usize) -> Option<usize> {
    if num::integer::gcd(a, m) != 1 {
        return None;
    }
    let pow = |e: usize| {
        let (mut r, mut x, mut p) = (1 % m as u128, a as u128 % m as u128, 1usize);
        while p <= e {
            if e & p != 0 {
                r = r * x % m as u128;
            }
            x = x * x % m as u128;
            match p.checked_mul(2) {
                Some(q) => p = q,
                None => break,
            }
        }
        r
    };
    let mut t = euler_phi(m);
    for &(p, _) in &factor(t) {
        while t % p == 0 && pow(t / p) == 1 % m as u128 {
            t /= p;
        }
    }
    Some(t)
}
// endregion

// region: PrimeTable
/// n 以下の素数の一覧(エラトステネスの篩)。
pub fn prime_table(n: usize) -> Vec<usize> {
    let mut is_prime = vec![true; n + 1];
    let mut primes = vec![];
    for i in 2..=n {
        if is_prime[i] {
            primes.push(i);
            // i より小さい倍数は、もっと小さい素数で消えているので i * i から
            (i * i..=n).step_by(i).for_each(|j| is_prime[j] = false);
        }
    }
    primes
}

/// spf[i] = i の最小素因数(spf[0] = spf[1] = 0)。素因数分解を O(log i) でできる。線形篩。
pub fn spf_table(n: usize) -> Vec<usize> {
    let mut spf = vec![0; n + 1];
    let mut primes = vec![];
    for i in 2..=n {
        // まだ誰も書いていなければ素数
        if spf[i] == 0 {
            spf[i] = i;
            primes.push(i);
        }
        // 合成数 j を「j の最小素因数 p」×「i = j / p」の 1 通りでだけ作る。
        // p <= spf[i] なら p が i * p の最小素因数になる。primes は昇順なので、外れたら後ろも全部外れる
        for &p in &primes {
            if p > spf[i] || i * p > n {
                break;
            }
            spf[i * p] = p;
        }
    }
    spf
}

/// spf_table の結果 spf を使った素因数分解 [(素数, 指数)](素数の昇順)。1 <= n < spf.len()。O(log n)。
/// 10^6 程度までの数を何度も分解するとき、spf を割り続けるループを毎回書かずに済む。
pub fn spf_factor(spf: &[usize], mut n: usize) -> Vec<(usize, usize)> {
    assert!(1 <= n && n < spf.len());
    let mut pf = vec![];
    while n > 1 {
        let p = spf[n];
        let mut e = 0;
        while n % p == 0 {
            n /= p;
            e += 1;
        }
        pf.push((p, e));
    }
    pf
}

/// メビウス関数 μ(0..=n)。
pub fn mobius_table(n: usize) -> Vec<i64> {
    let spf = spf_table(n);
    let mut mu = vec![0; n + 1];
    if n >= 1 {
        mu[1] = 1;
    }
    for i in 2..=n {
        let p = spf[i];
        // p^2 で割り切れれば 0、そうでなければ素因数が 1 つ増えるので符号が反転する
        mu[i] = if (i / p) % p == 0 { 0 } else { -mu[i / p] };
    }
    mu
}
// endregion

// region: IntegerKthRoot
/// floor(a^{1/k})。
pub fn integer_kth_root(k: usize, a: usize) -> usize {
    assert!(k >= 1);
    if a <= 1 || k == 1 {
        return a;
    }
    if k >= 64 {
        return 1;
    }
    num::integer::nth_root(a, k as u32)
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng_64;

    #[test]
    fn small() {
        let spf = spf_table(2000);
        let ps = prime_table(2000);
        let mu = mobius_table(2000);
        for n in 1..2000u64 {
            assert_eq!(spf_factor(&spf, n as usize), factor(n as usize));
            let naive_prime = n >= 2 && (2..n).all(|d| n % d != 0);
            assert_eq!(is_prime(n as usize), naive_prime, "{}", n);
            assert_eq!(ps.contains(&(n as usize)), naive_prime);
            if n >= 2 {
                assert_eq!(spf[n as usize] as u64, (2..=n).find(|d| n % d == 0).unwrap());
            }
            let f = factor(n as usize);
            assert_eq!(f.iter().map(|&(p, e)| p.pow(e as u32)).product::<usize>(), n as usize);
            assert!(f.iter().all(|&(p, _)| is_prime(p)));
            let d = divisors_sorted(n as usize);
            assert_eq!(d, (1..=n as usize).filter(|x| n as usize % x == 0).collect::<Vec<_>>());
            assert_eq!(divisor_count(n as usize), d.len());
            assert_eq!(divisor_sum(n as usize), d.iter().map(|&x| x as i128).sum::<i128>());
            assert_eq!(
                euler_phi(n as usize),
                (1..=n).filter(|&x| num::integer::gcd(x, n) == 1).count()
            );
            let m = if f.iter().any(|x| x.1 > 1) {
                0
            } else if f.len() % 2 == 0 {
                1
            } else {
                -1
            };
            assert_eq!(mu[n as usize], m);
        }
    }

    /// u128 の剰余だけで書いた素朴な Miller-Rabin(底は先頭 12 素数で 2^64 未満は決定的)。
    fn naive_is_prime(n: u64) -> bool {
        let ps = [2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
        if n < 2 {
            return false;
        }
        if ps.contains(&n) {
            return true;
        }
        if ps.iter().any(|p| n % p == 0) {
            return false;
        }
        let mulmod = |a: u64, b: u64| (a as u128 * b as u128 % n as u128) as u64;
        let s = (n - 1).trailing_zeros();
        let d = (n - 1) >> s;
        ps.iter().all(|&a| {
            let (mut y, mut x, mut e) = (1u64, a, d);
            while e > 0 {
                if e & 1 == 1 {
                    y = mulmod(y, x);
                }
                x = mulmod(x, x);
                e >>= 1;
            }
            y == 1 || y == n - 1 || (1..s).any(|_| { y = mulmod(y, y); y == n - 1 })
        })
    }

    #[test]
    fn order() {
        let gcd = |a: usize, b: usize| num::integer::gcd(a, b);
        for m in 1..2000usize {
            for a in 0..60usize {
                let want = (gcd(a, m) == 1).then(|| {
                    let (mut x, mut t) = (a % m, 1);
                    while x != 1 % m {
                        x = x * a % m;
                        t += 1;
                    }
                    t
                });
                assert_eq!(multiplicative_order(a, m), want, "{} {}", a, m);
            }
        }
        // m が 2^64 近くでも積があふれない
        let p = 18446744073709551557usize;
        let t = multiplicative_order(10, p).unwrap();
        assert_eq!((p - 1) % t, 0);
    }

    #[test]
    fn full_u64() {
        assert!(is_prime(18446744073709551557));
        assert!(!is_prime(usize::MAX));
        assert_eq!(factor(usize::MAX), vec![(3, 1), (5, 1), (17, 1), (257, 1), (641, 1), (65537, 1), (6700417, 1)]);
        let (p, q) = (4294967291usize, 4294967279usize);
        assert_eq!(factor(p * q), vec![(q, 1), (p, 1)]);
        assert_eq!(factor(p * p), vec![(p, 2)]);
        assert_eq!(factor(18446744073709551557), vec![(18446744073709551557, 1)]);
        for _ in 0..300 {
            let n = rng_64() >> (rng_64() % 3);
            let n = if n % 2 == 0 { n | 1 } else { n };
            assert_eq!(is_prime(n as usize), naive_is_prime(n), "{}", n);
            let f = factor(n.max(1) as usize);
            assert_eq!(f.iter().map(|&(p, e)| (p as u128).pow(e as u32)).product::<u128>(), n.max(1) as u128);
            assert!(f.iter().all(|&(p, _)| naive_is_prime(p as u64)));
        }
    }

    #[test]
    fn big() {
        for &p in &[998244353u64, 1_000_000_007, 4_611_686_018_427_387_847] {
            assert!(is_prime(p as usize));
        }
        for _ in 0..200 {
            let n = (rng_64() >> 2) >> (rng_64() % 62);
            let n = n.max(1);
            let f = factor(n as usize);
            assert_eq!(f.iter().map(|&(p, e)| (p as u128).pow(e as u32)).product::<u128>(), n as u128);
            assert!(f.iter().all(|&(p, _)| is_prime(p)));
            for k in 1..6 {
                let r = integer_kth_root(k, (n) as usize) as u128;
                assert!(r.pow(k as u32) <= n as u128 && (r + 1).pow(k as u32) > n as u128);
            }
        }
        assert_eq!(
            factor((1_000_000_007u64 * 998_244_353) as usize),
            vec![(998_244_353, 1), (1_000_000_007, 1)]
        );
    }
}
