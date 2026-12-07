//! 移植元: https://maspypy.github.io/library/mod/all_inverse.hpp
//!         https://maspypy.github.io/library/mod/power_table.hpp
//!         https://maspypy.github.io/library/mod/tetration.hpp
//!         https://maspypy.github.io/library/mod/mod_kth_root.hpp
//!         https://maspypy.github.io/library/mod/min_of_linear.hpp
//!         https://maspypy.github.io/library/mod/min_of_linear_segments.hpp
//!         https://maspypy.github.io/library/mod/floor_sum_of_linear.hpp
//!         https://maspypy.github.io/library/mod/floor_monoid_product.hpp

use super::binomial::primitive_root;
use crate::ds::range_assignment_segtree::monoid_pow;
use crate::nt::prime::{euler_phi, factor, is_prime, prime_table};
use ac_library::{Modulus, Monoid, StaticModInt};
use rustc_hash::FxHashMap;

// region: AllInverse
/// 各要素の逆元。逆元の計算は全体で1回だけ(積の逆元から戻す)。0 を含まないこと。
pub fn all_inverse<M: Modulus>(xs: &[StaticModInt<M>]) -> Vec<StaticModInt<M>> {
    let n = xs.len();
    let mut res = Vec::with_capacity(n + 1);
    res.push(StaticModInt::<M>::new(1));
    for i in 0..n {
        assert!(xs[i].val() != 0);
        res.push(res[i] * xs[i]);
    }
    let mut t = res.pop().unwrap().inv();
    for i in (0..n).rev() {
        res[i] *= t;
        t *= xs[i];
    }
    res
}
// endregion

// region: PowerTable requires=PrimeTable
/// a^0, a^1, ..., a^n。
pub fn power_table_1<M: Modulus>(a: StaticModInt<M>, n: usize) -> Vec<StaticModInt<M>> {
    let mut f = vec![StaticModInt::<M>::new(1); n + 1];
    for i in 0..n {
        f[i + 1] = a * f[i];
    }
    f
}

/// 0^e, 1^e, ..., n^e。素数でだけ累乗を計算し、あとは掛け合わせる。
pub fn power_table_2<M: Modulus>(e: usize, n: usize) -> Vec<StaticModInt<M>> {
    let e = e as u64;
    let mut f = vec![StaticModInt::<M>::new(1); n + 1];
    f[0] = StaticModInt::<M>::new(0).pow(e);
    for p in prime_table(n) {
        let xp = StaticModInt::<M>::new(p).pow(e);
        let mut pp = p;
        while pp <= n {
            for i in (pp..=n).step_by(pp) {
                f[i] *= xp;
            }
            pp *= p;
        }
    }
    f
}
// endregion

// region: Tetration requires=Factor
/// a[0]^(a[1]^(a[2]^...)) mod m。a の要素は正。m は $2^{31}$ 未満。
pub fn tetration(a: &[usize], m: usize) -> usize {
    assert!(a.iter().all(|&x| x > 0) && 0 < m && m < 1 << 31);
    // 指数は φ を取った法で見ればよい。法が 1 になった先は見なくてよい
    let mut mods = vec![m];
    while *mods.last().unwrap() > 1 {
        mods.push(euler_phi((*mods.last().unwrap()) as usize) as usize);
    }
    let len = a.len().min(mods.len());
    // 値が法以上になったら「法以上だった」ことを残すため、mod を取ったあと法を足しておく
    // 元は Barrett 還元。法が段ごとに変わり段数も少ないので、ここは % で計算する
    let pow = |mut x: usize, mut n: usize, md: usize| {
        let red = |v: usize| if v >= md { v % md + md } else { v };
        x = red(x);
        let mut v = 1usize;
        loop {
            if n & 1 == 1 {
                v = red(v * x);
            }
            x = red(x * x);
            n /= 2;
            if n == 0 {
                break;
            }
        }
        v
    };
    let mut v = 1;
    for i in (0..len).rev() {
        v = pow(a[i], v, mods[i]);
    }
    v % m
}
// endregion

// region: ModKthRoot requires=PrimitiveRoot
fn kth_root_pow(mut x: usize, mut n: usize, m: usize) -> usize {
    let mut r = 1 % m;
    x %= m;
    while n > 0 {
        if n & 1 == 1 {
            r = (r as u128 * x as u128 % m as u128) as usize;
        }
        x = (x as u128 * x as u128 % m as u128) as usize;
        n >>= 1;
    }
    r
}

/// x * a ≡ 1 (mod m) となる x。gcd(a, m) = 1 であること。
fn kth_root_inv(a: usize, m: usize) -> usize {
    let (mut s, mut t, mut x0, mut x1) = (m as i128, (a % m) as i128, 0i128, 1i128);
    while t != 0 {
        let q = s / t;
        (s, t) = (t, s - q * t);
        (x0, x1) = (x1, x0 - q * x1);
    }
    x0.rem_euclid(m as i128) as usize
}

/// x^k ≡ a (mod p) となる x を1つ。なければ `None`。p は素数。
pub fn mod_kth_root(k: usize, a: usize, p: usize) -> Option<usize> {
    assert!(is_prime(p) && a < p);
    if k == 0 {
        return (a == 1).then_some(1);
    }
    if a == 0 {
        return Some(0);
    }
    if p == 2 {
        return Some(a);
    }
    let mul = |x: usize, y: usize| (x as u128 * y as u128 % p as u128) as usize;
    let k = k % (p - 1);
    let g = {
        let (mut x, mut y) = (k, p - 1);
        while y != 0 {
            (x, y) = (y, x % y);
        }
        x
    };
    if kth_root_pow(a, (p - 1) / g, p) != 1 {
        return None;
    }
    // k を (p - 1) の約数 g に置き換える
    let c = kth_root_inv(k / g, (p - 1) / g);
    let mut a = kth_root_pow(a, c, p);
    let k = (k as u128 * c as u128 % (p - 1) as u128) as usize;
    if k == 0 {
        return Some(1);
    }
    let g = primitive_root(p);
    // a の q^e 乗根(あることは分かっている)
    let solve_pp = |q: usize, e: u32, a: usize| -> usize {
        let (mut f, mut pf) = (0u32, 1usize);
        while ((p - 1) / pf) % q == 0 {
            f += 1;
            pf *= q;
        }
        let m = (p - 1) / pf;
        // a / x^(q^e) = b を保ちながら、b の位数から q を1つずつ落としていく
        let (mut x, mut b, mut c) = (1usize, a, f - e);
        let mut pc = q.pow(c);
        let pe = q.pow(e);
        // 原始 q 乗根 gq についての離散対数を baby-step giant-step で解く準備
        let gq = kth_root_pow(g, (p - 1) / q, p);
        let mut steps = 0usize;
        let mut table: FxHashMap<usize, usize> = FxHashMap::default();
        let mut giant_inv = 0;
        if c > 0 {
            while steps * steps < q {
                steps += 1;
            }
            let mut gpow = 1;
            for i in 0..steps {
                table.insert(gpow, i);
                gpow = mul(gpow, gq);
            }
            giant_inv = kth_root_pow(gpow, p - 2, p);
        }
        while c > 0 {
            // b^(m q^c) = 1。x に g^(q^(f-c-e) t) を掛けて (b / x^(q^e))^(m q^(c-1)) = 1 にする
            let mut bb = kth_root_pow(b, pc / q * m, p);
            let mut t = 0;
            for i in 0..=steps {
                if let Some(&j) = table.get(&bb) {
                    t = i * steps + j;
                    break;
                }
                bb = mul(bb, giant_inv);
            }
            let ex = ((pf / pc / pe) as u128 * t as u128 % (p - 1) as u128) as usize;
            x = mul(x, kth_root_pow(g, ex, p));
            let ex = ((pf / pc) as u128 * t as u128 % (p - 1) as u128) as usize;
            b = mul(b, kth_root_pow(g, p - 1 - ex, p));
            c -= 1;
            pc /= q;
        }
        // b の位数は m の約数。q^e の逆元(mod m)乗で根が取れる
        let t = pe - kth_root_inv(m, pe);
        let t = ((t as u128 * m as u128 + 1) / pe as u128) as usize;
        mul(x, kth_root_pow(b, t, p))
    };
    for (q, e) in factor(k) {
        a = solve_pp(q, e as u32, a);
    }
    Some(a)
}
// endregion

// region: MinOfLinear
/// (a x + b) mod m(x >= 0)が「それまでの最小」を更新する x の全体は、等差数列をつないだ形になる。
/// その境界 x_0, ..., x_n と、区間ごとの公差 dx_0, ..., dx_{n-1} を返す。0 <= a, b < m。
pub fn min_of_linear_segments(a: i64, b: i64, m: i64) -> (Vec<i64>, Vec<i64>) {
    assert!(0 <= a && a < m && 0 <= b && b < m);
    let ceil = |x: i64, y: i64| x / y + ((x ^ y) > 0 && x % y != 0) as i64;
    let (mut xs, mut dxs) = (vec![0], Vec::new());
    let g = {
        let (mut x, mut y) = (a, m);
        while y != 0 {
            (x, y) = (y, x % y);
        }
        x
    };
    let (a, b, m) = (a / g, b / g, m / g);
    // p/q <= (m - a)/m <= r/s
    let (mut p, mut q, mut r, mut s) = (0i64, 1i64, 1i64, 1i64);
    let (mut det_l, mut det_r) = (m - a, a);
    let (mut x, mut y) = (0i64, b);
    while y != 0 {
        let mut k = det_r / det_l;
        det_r %= det_l;
        if det_r == 0 {
            k -= 1;
            det_r = det_l;
        }
        r += k * p;
        s += k * q;
        loop {
            let k = ceil(det_l - y, det_r).max(0);
            if det_l - k * det_r <= 0 {
                break;
            }
            det_l -= k * det_r;
            p += k * r;
            q += k * s;
            // x を q 進めるごとに値が det_l 下がる
            let k = y / det_l;
            y -= k * det_l;
            x += q * k;
            xs.push(x);
            dxs.push(q);
        }
        let k = det_l / det_r;
        det_l -= k * det_r;
        p += k * r;
        q += k * s;
    }
    (xs, dxs)
}

/// x が [l, r) を動くときの (a x + b) mod m の最小。(最小を取る x, その値)。l < r。
pub fn min_of_linear(l: i64, r: i64, a: i64, b: i64, m: i64) -> (i64, i64) {
    assert!(l < r && m > 0);
    let a = a.rem_euclid(m);
    let n = r - l;
    let b = ((b as i128 + a as i128 * l as i128).rem_euclid(m as i128)) as i64;
    let (xs, dxs) = min_of_linear_segments(a, b, m);
    let mut x = 0;
    for i in 0..dxs.len() {
        let (xl, xr) = (xs[i], xs[i + 1]);
        if xr < n {
            x = xr;
            continue;
        }
        x = xl + (n - 1 - x) / dxs[i] * dxs[i];
        break;
    }
    (l + x, ((a as i128 * x as i128 + b as i128) % m as i128) as i64)
}
// endregion

// region: FloorSumOfLinear
/// Σ_{x=l}^{r-1} floor((a x + b) / m)。a, b は負でもよい。範囲内で a x + b が i64 に収まること。
pub fn floor_sum_of_linear(l: i64, r: i64, mut a: i64, mut b: i64, mut m: i64) -> i128 {
    assert!(l <= r && m > 0);
    let mut res = 0i128;
    b += l * a;
    let mut n = r - l;
    if b < 0 {
        let k = (-b + m - 1) / m;
        b += k * m;
        res -= n as i128 * k as i128;
    }
    while n > 0 {
        let q = a.div_euclid(m);
        a = a.rem_euclid(m);
        res += n as i128 * (n - 1) as i128 / 2 * q as i128;
        if b >= m {
            res += n as i128 * (b / m) as i128;
            b %= m;
        }
        let t = a * n + b;
        (n, b) = (t / m, t % m);
        (a, m) = (m, a);
    }
    res
}
// endregion

// region: FloorMonoidProduct requires=MonoidPow
/// x を n 個並べ、k 個目(0 始まり)の x より前に y がちょうど floor((a k + b) / m) 個あり、
/// 全体では y が floor((a n + b) / m) 個になるように y をはさんだ列の積。
/// 直線 m y = a x + b の下の格子路を、辺の列として掛けていくことに当たる。
/// https://yukicoder.me/submissions/883884
pub fn floor_monoid_product<M: Monoid>(
    mut x: M::S,
    mut y: M::S,
    mut n: usize,
    mut a: usize,
    mut b: usize,
    mut m: usize,
) -> M::S {
    let mut c = (a * n + b) / m;
    let (mut pre, mut suf) = (M::identity(), M::identity());
    loop {
        let (p, q) = (a / m, b / m);
        a %= m;
        b %= m;
        x = M::binary_operation(&x, &monoid_pow::<M>(&y, p));
        pre = M::binary_operation(&pre, &monoid_pow::<M>(&y, q));
        c -= p * n + q;
        if c == 0 {
            break;
        }
        let d = (m * c - b - 1) / a + 1;
        suf = M::binary_operation(&y, &M::binary_operation(&monoid_pow::<M>(&x, n - d), &suf));
        b = m - b - 1 + a;
        n = c - 1;
        c = d;
        std::mem::swap(&mut m, &mut a);
        std::mem::swap(&mut x, &mut y);
    }
    let x = monoid_pow::<M>(&x, n);
    M::binary_operation(&M::binary_operation(&pre, &x), &suf)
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
    fn inverse_and_power_table() {
        let xs: Vec<Mint> = (0..50).map(|_| Mint::new(1 + rng(998244352))).collect();
        let inv = all_inverse(&xs);
        assert!(xs.iter().zip(&inv).all(|(&x, &y)| x * y == Mint::new(1)));
        assert!(all_inverse::<ac_library::Mod998244353>(&[]).is_empty());
        for e in [0, 1, 2, 5, 998244352] {
            let t = power_table_2::<ac_library::Mod998244353>(e, 60);
            for i in 0..=60 {
                assert_eq!(t[i], Mint::new(i).pow(e as u64));
            }
        }
        let t = power_table_1(Mint::new(3), 20);
        assert!((0..=20).all(|i| t[i] == Mint::new(3).pow(i as u64)));
    }

    #[test]
    fn tetration_naive() {
        // 塔を上から厳密に計算する。指数が大きくなりすぎる場合は比べない
        for _ in 0..3000 {
            let len = rng(5);
            let a: Vec<usize> = (0..len).map(|_| 1 + rng(4)).collect();
            let m = 1 + rng(200);
            let mut v: u128 = 1;
            let mut ok = true;
            for &x in a.iter().rev() {
                if x > 1 && v > 60 {
                    ok = false;
                    break;
                }
                v = if x == 1 { 1 } else { (x as u128).pow(v as u32) };
            }
            if ok {
                assert_eq!(tetration(&a, m) as u128, v % m as u128, "{:?} {}", a, m);
            }
        }
        assert_eq!(tetration(&[2, 2, 2, 2], 1_000_000_007), 65536);
        assert_eq!(tetration(&[3, 3, 3], 1_000_000_007), 7_625_597_484_987 % 1_000_000_007);
    }

    #[test]
    fn kth_root() {
        for p in [2usize, 3, 5, 7, 11, 13, 17, 31, 41, 97] {
            for k in 0..2 * p {
                for a in 0..p {
                    let exists = (0..p).any(|x| kth_root_pow(x, k, p) == (a % p) && (k > 0 || a == 1));
                    let got = mod_kth_root(k, a, p);
                    assert_eq!(got.is_some(), exists, "{} {} {}", k, a, p);
                    if let Some(x) = got {
                        assert_eq!(kth_root_pow(x, k, p), (a));
                    }
                }
            }
        }
        for p in [998244353usize, 1_000_000_007, 1_000_000_000_000_000_003, (1 << 61) - 1] {
            for _ in 0..30 {
                // 大きい素数 q で q^2 | p - 1 となる場合は離散対数に sqrt(q) かかるので、ここでは試さない
                let k = [rng(50), rng(1 << 40), 1 << rng(30)][rng(3)];
                let x = rng(p);
                let a = kth_root_pow(x, k, p);
                let y = mod_kth_root(k, a, p).unwrap();
                assert_eq!(kth_root_pow(y, k, p), a);
            }
        }
    }

    #[test]
    fn min_of_linear_naive() {
        for _ in 0..5000 {
            let m = 1 + rng(60) as i64;
            let (a, b) = (rng(200) as i64 - 100, rng(200) as i64 - 100);
            let l = rng(40) as i64 - 20;
            let r = l + 1 + rng(80) as i64;
            let (x, y) = min_of_linear(l, r, a, b, m);
            let want = (l..r).map(|x| ((a * x + b).rem_euclid(m), x)).min().unwrap();
            assert_eq!((y, x), want, "{} {} {} {} {}", l, r, a, b, m);
        }
    }

    #[test]
    fn floor_sum_naive() {
        for _ in 0..5000 {
            let m = 1 + rng(30) as i64;
            let (a, b) = (rng(200) as i64 - 100, rng(200) as i64 - 100);
            let l = rng(40) as i64 - 20;
            let r = l + rng(40) as i64;
            let want: i128 = (l..r).map(|x| (a * x + b).div_euclid(m) as i128).sum();
            assert_eq!(floor_sum_of_linear(l, r, a, b, m), want);
        }
    }

    struct Concat;
    impl Monoid for Concat {
        type S = Vec<u8>;
        fn identity() -> Vec<u8> {
            Vec::new()
        }
        fn binary_operation(a: &Vec<u8>, b: &Vec<u8>) -> Vec<u8> {
            [a.as_slice(), b.as_slice()].concat()
        }
    }

    #[test]
    fn floor_monoid() {
        for _ in 0..3000 {
            let (n, a, b, m) = (rng(12), rng(15), rng(15), 1 + rng(8));
            let mut want = Vec::new();
            let mut ys = 0;
            for k in 0..=n {
                let t = (a * k + b) / m;
                want.extend(std::iter::repeat(b'y').take(t - ys));
                ys = t;
                if k < n {
                    want.push(b'x');
                }
            }
            let got = floor_monoid_product::<Concat>(vec![b'x'], vec![b'y'], n, a, b, m);
            assert_eq!(
                String::from_utf8(got).unwrap(),
                String::from_utf8(want).unwrap(),
                "{} {} {} {}",
                n,
                a,
                b,
                m
            );
        }
    }
}
