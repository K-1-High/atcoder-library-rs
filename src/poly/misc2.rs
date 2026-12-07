//! 移植元: https://maspypy.github.io/library/poly/ の
//! convolution_leq, convolution_huge, convolution_u64, egf_convolution, convolution_mod_2, fps_sqrt,
//! from_log_differentiation, sparse_exp_of_div, poly_mod_pow, find_roots_of_polynomial, prefix_sum_of_polynomial,
//! product_of_f_rk_x, product_of_one_minus_xn, product_of_one_plus_xn, product_of_pow_of_linear,
//! sum_of_C_negative, sum_of_prefix_suffix_products

use crate::ds::bit_array::BitArray;
use crate::ds::sliding_window_aggregation::Swag;
use crate::modint::binomial::{Binomial, mod_sqrt};
use crate::nt::prime::factor;
use crate::poly::fps::{count_terms, fps_exp, fps_inv, fps_log, fps_pow_1, inv_table, poly_divmod};
use crate::poly::misc::sum_of_rationals_1;
use crate::poly::ntt::{convolution, convolution_ntt, ntt};
use crate::poly::poly_gcd::poly_gcd;
use crate::random::rng;
use crate::seq::famous::bernoulli_number;
use ac_library::modint::ButterflyCache;
use ac_library::{Modulus, Monoid, StaticModInt};
use std::cell::RefCell;
use std::marker::PhantomData;
use std::thread::LocalKey;

// region: ConvolutionVariants requires=Ntt,Factor
macro_rules! cv_modulus {
    ($($name:ident = $v:expr),*) => {$(
        #[derive(Copy, Clone, Eq, PartialEq)]
        enum $name {}
        impl Modulus for $name {
            const VALUE: u32 = $v;
            const HINT_VALUE_IS_PRIME: bool = true;
            fn butterfly_cache() -> &'static LocalKey<RefCell<Option<ButterflyCache<Self>>>> {
                thread_local! {
                    static CACHE: RefCell<Option<ButterflyCache<$name>>> = RefCell::default();
                }
                &CACHE
            }
        }
    )*};
}
cv_modulus!(
    Cv0 = 469762049,
    Cv1 = 754974721,
    Cv2 = 880803841,
    Cv3 = 943718401,
    Cv4 = 998244353,
    Cv5 = 1004535809,
    Cv6 = 1012924417
);

/// h[k] = Σ_{i + j = k, i <= j} f_i g_j(`strict` なら i < j)。添字の区間を半分に分けて畳み込む。$O(N \log^2 N)$。
pub fn convolution_leq<M: Modulus>(f: &[StaticModInt<M>], g: &[StaticModInt<M>], strict: bool) -> Vec<StaticModInt<M>> {
    if f.is_empty() || g.is_empty() {
        return Vec::new();
    }
    let mut h = vec![StaticModInt::<M>::raw(0); f.len() + g.len() - 1];
    const THRESH: usize = 60;
    let mut que = vec![(0usize, f.len().max(g.len()))];
    while let Some((l, r)) = que.pop() {
        if r - l <= THRESH {
            for i in l..r.min(f.len()) {
                for j in i + 1..r.min(g.len()) {
                    h[i + j] += f[i] * g[j];
                }
            }
            continue;
        }
        let m = (l + r) / 2;
        que.push((l, m));
        que.push((m, r));
        if f.len() <= l || g.len() <= m {
            continue;
        }
        let p = convolution(&f[l..m.min(f.len())], &g[m..r.min(g.len())]);
        for (i, &v) in p.iter().enumerate() {
            h[l + m + i] += v;
        }
    }
    if !strict {
        for i in 0..f.len().min(g.len()) {
            h[2 * i] += f[i] * g[i];
        }
    }
    h
}

// 長さ 2^{l+1} の変換を並べて、変換長の上限(2^23 など)を超える畳み込みを行う
fn cv_huge<M: Modulus>(a: &[StaticModInt<M>], b: &[StaticModInt<M>], l: usize) -> Vec<StaticModInt<M>> {
    let zero = StaticModInt::<M>::raw(0);
    let (blk, mask) = (2usize << l, (1usize << l) - 1);
    let split = |v: &[StaticModInt<M>]| -> Vec<Vec<StaticModInt<M>>> {
        let mut c = vec![vec![zero; blk]; 4];
        for (i, &x) in v.iter().enumerate() {
            c[i >> l][i & mask] = x;
        }
        c.iter_mut().for_each(|x| ntt(x, false));
        c
    };
    let (c, d) = (split(a), split(b));
    let mut ans = vec![zero; 8 << l];
    for i in 0..7 {
        let mut e = vec![zero; blk];
        for x in 0..4 {
            if x <= i && i - x < 4 {
                for k in 0..blk {
                    e[k] += c[x][k] * d[i - x][k];
                }
            }
        }
        ntt(&mut e, true);
        for k in 0..blk {
            ans[(i << l) + k] += e[k];
        }
    }
    ans.truncate(a.len() + b.len() - 1);
    ans
}

/// 結果の長さが 2^22 を超える畳み込み(法 998244353 の NTT は長さ 2^23 まで)。2^24 まで。
pub fn convolution_huge<M: Modulus>(a: &[StaticModInt<M>], b: &[StaticModInt<M>]) -> Vec<StaticModInt<M>> {
    if a.is_empty() || b.is_empty() || a.len() + b.len() - 1 <= 1 << 22 {
        return convolution(a, b);
    }
    cv_huge(a, b, 22)
}

fn cv_karatsuba_u64(f: &[u64], g: &[u64]) -> Vec<u64> {
    let (n, m) = (f.len(), g.len());
    if n.min(m) <= 30 {
        let mut h = vec![0u64; n + m - 1];
        for i in 0..n {
            for j in 0..m {
                h[i + j] = h[i + j].wrapping_add(f[i].wrapping_mul(g[j]));
            }
        }
        return h;
    }
    let k = n.max(m).div_ceil(2);
    let split = |v: &[u64]| (v[..k.min(v.len())].to_vec(), v[k.min(v.len())..].to_vec());
    let ((f1, f2), (g1, g2)) = (split(f), split(g));
    let add = |a: &[u64], b: &[u64]| {
        let mut c = a.to_vec();
        c.resize(a.len().max(b.len()), 0);
        b.iter().enumerate().for_each(|(i, &x)| c[i] = c[i].wrapping_add(x));
        c
    };
    let a = cv_karatsuba_u64(&f1, &g1);
    let b = if f2.is_empty() || g2.is_empty() {
        Vec::new()
    } else {
        cv_karatsuba_u64(&f2, &g2)
    };
    let c = cv_karatsuba_u64(&add(&f1, &f2), &add(&g1, &g2));
    let mut h = vec![0u64; n + m - 1];
    // 長さが不ぞろいだと、打ち消し合って 0 になる項が h の外にはみ出す。そこは足さない
    let len = h.len();
    let mut put = |i: usize, x: u64, neg: bool| {
        if i < len {
            h[i] = if neg {
                h[i].wrapping_sub(x)
            } else {
                h[i].wrapping_add(x)
            };
        }
    };
    for (i, &x) in a.iter().enumerate() {
        put(i, x, false);
        put(k + i, x, true);
    }
    for (i, &x) in b.iter().enumerate() {
        put(2 * k + i, x, false);
        put(k + i, x, true);
    }
    for (i, &x) in c.iter().enumerate() {
        put(k + i, x, false);
    }
    h
}

fn cv_pow(a: u64, mut n: u64, m: u64) -> u64 {
    let (mut a, mut r) = (a % m, 1u64);
    while n > 0 {
        if n & 1 == 1 {
            r = r * a % m;
        }
        a = a * a % m;
        n >>= 1;
    }
    r
}

fn cv_ntt_vals<P: Modulus>(a: &[u64], b: &[u64]) -> Vec<u32> {
    let f = |v: &[u64]| v.iter().map(|&x| StaticModInt::<P>::new(x)).collect::<Vec<_>>();
    convolution_ntt(&f(a), &f(b)).into_iter().map(|x| x.val()).collect()
}

// 5 つの素数での畳み込みから、2^64 を法とする値に戻す
fn cv_u64_ntt(a: &[u64], b: &[u64]) -> Vec<u64> {
    let ps: [u64; 5] = [
        Cv2::VALUE as u64,
        Cv3::VALUE as u64,
        Cv4::VALUE as u64,
        Cv5::VALUE as u64,
        Cv6::VALUE as u64,
    ];
    let rs = [
        cv_ntt_vals::<Cv2>(a, b),
        cv_ntt_vals::<Cv3>(a, b),
        cv_ntt_vals::<Cv4>(a, b),
        cv_ntt_vals::<Cv5>(a, b),
        cv_ntt_vals::<Cv6>(a, b),
    ];
    let [p0, p1, p2, p3, p4] = ps;
    let x1 = cv_pow(p0, p1 - 2, p1);
    let x2 = cv_pow(p0 * p1 % p2, p2 - 2, p2);
    let x3 = cv_pow(p0 * p1 % p3 * p2 % p3, p3 - 2, p3);
    let x4 = cv_pow(p0 * p1 % p4 * p2 % p4 * p3 % p4, p4 - 2, p4);
    let (p01, p23) = (p0 * p1, p2 * p3);
    (0..rs[0].len())
        .map(|i| {
            let [a0, a1, a2, a3, a4] = [
                rs[0][i] as u64,
                rs[1][i] as u64,
                rs[2][i] as u64,
                rs[3][i] as u64,
                rs[4][i] as u64,
            ];
            let c = (a1 + p1 - a0 % p1) * x1 % p1;
            let ans1 = a0 + c * p0;
            let c = (a2 + p2 - ans1 % p2) * x2 % p2;
            let ans2 = ans1 as u128 + c as u128 * p01 as u128;
            let c = (a3 + p3 - (ans2 % p3 as u128) as u64) * x3 % p3;
            let ans3 = ans2 + (c * p2) as u128 * p01 as u128;
            let c = (a4 + p4 - (ans3 % p4 as u128) as u64) * x4 % p4;
            (ans3 as u64).wrapping_add(c.wrapping_mul(p01).wrapping_mul(p23))
        })
        .collect()
}

/// 2^64 を法とする畳み込み(u64 の自然あふれ)。短ければ Karatsuba、長ければ NTT 5 回と中国剰余定理。
pub fn convolution_u64(a: &[u64], b: &[u64]) -> Vec<u64> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    if a.len().min(b.len()) <= 12500 {
        return cv_karatsuba_u64(a, b);
    }
    cv_u64_ntt(a, b)
}

/// 二項畳み込み c[k] = Σ_{i + j = k} C(k, i) a_i b_j を、任意の法 md <= 2^32 で。
/// 階乗から md の素因数を抜いた部分は法 md で逆元を取り、素因数の冪の部分は NTT 素数の体で処理して整数に戻す。
/// https://qoj.ac/problem/2205
pub fn egf_convolution(a: &[u64], b: &[u64], md: u64) -> Vec<u64> {
    assert!(md <= 1 << 32 && md >= 1 && !a.is_empty() && !b.is_empty());
    let ps: Vec<u64> = factor(md as usize).into_iter().map(|(p, _)| p as u64).collect();
    let (n, m) = (a.len() - 1, b.len() - 1);
    let len = n + m + 1;
    // f[i] = i! から md の素因数を全部抜いたもの
    let mut r = vec![1u64; len];
    for i in 1..len {
        let mut x = i as u64;
        for &p in &ps {
            while x % p == 0 {
                x /= p;
            }
        }
        r[i] = x % md;
    }
    let mut f = vec![1 % md; len];
    for i in 1..len {
        f[i] = f[i - 1] * r[i] % md;
    }
    let inv_mod = |a: u64| -> u64 {
        let x = num::Integer::extended_gcd(&(a as i128), &(md as i128)).x;
        x.rem_euclid(md as i128) as u64
    };
    let mut inv_f = vec![1 % md; len];
    inv_f[len - 1] = inv_mod(f[len - 1]);
    for i in (0..len - 1).rev() {
        inv_f[i] = inv_f[i + 1] * r[i + 1] % md;
    }
    let a: Vec<u64> = (0..=n).map(|i| a[i] % md * inv_f[i] % md).collect();
    let b: Vec<u64> = (0..=m).map(|i| b[i] % md * inv_f[i] % md).collect();
    fn calc<P: Modulus>(a: &[u64], b: &[u64], ps: &[u64], len: usize) -> Vec<u32> {
        let one = StaticModInt::<P>::raw(1);
        let mut x: Vec<StaticModInt<P>> = a.iter().map(|&v| StaticModInt::new(v)).collect();
        let mut y: Vec<StaticModInt<P>> = b.iter().map(|&v| StaticModInt::new(v)).collect();
        // i! の p 冪部分(と、その逆数)
        let ppart = |p: u64, c: StaticModInt<P>| -> Vec<StaticModInt<P>> {
            let mut t = vec![one; len];
            let mut q = p as usize;
            while q < len {
                for i in (q..len).step_by(q) {
                    t[i] *= c;
                }
                q *= p as usize;
            }
            for i in 0..len - 1 {
                let v = t[i];
                t[i + 1] *= v;
            }
            t
        };
        for &p in ps {
            let t = ppart(p, StaticModInt::<P>::new(p).inv());
            x.iter_mut().enumerate().for_each(|(i, v)| *v *= t[i]);
            y.iter_mut().enumerate().for_each(|(i, v)| *v *= t[i]);
        }
        let mut z = convolution(&x, &y);
        for &p in ps {
            let t = ppart(p, StaticModInt::<P>::new(p));
            z.iter_mut().enumerate().for_each(|(i, v)| *v *= t[i]);
        }
        z.into_iter().map(|v| v.val()).collect()
    }
    // md の素因数と重ならない NTT 素数を 4 つ選ぶ(元は 4 つ固定で、md がその倍数だと逆元が取れない)
    type Calc = fn(&[u64], &[u64], &[u64], usize) -> Vec<u32>;
    let cand: [(u64, Calc); 5] = [
        (Cv0::VALUE as u64, calc::<Cv0>),
        (Cv1::VALUE as u64, calc::<Cv1>),
        (Cv2::VALUE as u64, calc::<Cv2>),
        (Cv4::VALUE as u64, calc::<Cv4>),
        (Cv5::VALUE as u64, calc::<Cv5>),
    ];
    let used: Vec<(u64, Vec<u32>)> = cand
        .iter()
        .filter(|c| md % c.0 != 0)
        .take(4)
        .map(|&(q, func)| (q, func(&a, &b, &ps, len)))
        .collect();
    // Garner: 小さい素数から順に、整数値を md で割った余りとして組み立てる
    let qs: Vec<u64> = used.iter().map(|u| u.0).collect();
    (0..len)
        .map(|i| {
            // x = t_0 + t_1 q_0 + t_2 q_0 q_1 + t_3 q_0 q_1 q_2
            let mut ts: Vec<u64> = Vec::with_capacity(4);
            for (j, u) in used.iter().enumerate() {
                let q = qs[j];
                let (mut cur, mut coef) = (0u64, 1u64);
                for (l, &t) in ts.iter().enumerate() {
                    cur = (cur + t * coef) % q;
                    coef = coef * (qs[l] % q) % q;
                }
                ts.push((u.1[i] as u64 + q - cur) % q * cv_pow(coef, q - 2, q) % q);
            }
            let (mut v, mut coef) = (0u128, 1u128);
            for (l, &t) in ts.iter().enumerate() {
                v = (v + t as u128 * coef) % md as u128;
                coef = coef * qs[l] as u128 % md as u128;
            }
            (v * f[i] as u128 % md as u128) as u64
        })
        .collect()
}
// endregion

// region: ConvolutionMod2 requires=BitArray
// 64 bit どうしの繰り上がりなしの掛け算(下位, 上位)
#[inline]
fn cm2_clmul(a: u64, b: u64) -> (u64, u64) {
    let a = a as u128;
    let mut tab = [0u128; 16];
    for i in 1..16 {
        tab[i] = (tab[i >> 1] << 1) ^ if i & 1 == 1 { a } else { 0 };
    }
    let mut c = 0u128;
    for i in (0..16).rev() {
        c = (c << 4) ^ tab[(b >> (4 * i) & 15) as usize];
    }
    (c as u64, (c >> 64) as u64)
}

fn cm2_naive(a: &[u64], b: &[u64], c: &mut [u64]) {
    for (i, &x) in a.iter().enumerate() {
        for (j, &y) in b.iter().enumerate() {
            let (lo, hi) = cm2_clmul(x, y);
            c[i + j] ^= lo;
            c[i + j + 1] ^= hi;
        }
    }
}

// a, b は n 語(n は 2 冪)、c は 2n 語で 0 にしてあること
fn cm2_karatsuba(a: &[u64], b: &[u64], c: &mut [u64]) {
    let n = a.len();
    if n <= 32 {
        cm2_naive(a, b, c);
        return;
    }
    let m = n / 2;
    {
        let (lo, hi) = c.split_at_mut(2 * m);
        cm2_karatsuba(&a[..m], &b[..m], lo);
        cm2_karatsuba(&a[m..], &b[m..], hi);
    }
    let sa: Vec<u64> = (0..m).map(|i| a[i] ^ a[m + i]).collect();
    let sb: Vec<u64> = (0..m).map(|i| b[i] ^ b[m + i]).collect();
    let mut z1 = vec![0u64; 2 * m];
    cm2_karatsuba(&sa, &sb, &mut z1);
    for i in 0..2 * m {
        z1[i] ^= c[i] ^ c[2 * m + i];
    }
    for i in 0..2 * m {
        c[m + i] ^= z1[i];
    }
}

/// F_2 上の多項式の積(ビット列の xor 畳み込み)。64 bit ごとの繰り上がりなしの掛け算を Karatsuba で組む。
/// 元の実装は x86 の PCLMUL 命令を使う。ここは命令に依らない書き方(4 bit ずつの表引き)。
pub fn convolution_mod_2(a: &BitArray, b: &BitArray) -> BitArray {
    let (na, nb) = (a.len(), b.len());
    if na == 0 || nb == 0 {
        return BitArray::new(0, false);
    }
    let (wa, wb) = (a.dat.len(), b.dat.len());
    let mut res = BitArray::new(0, false);
    if wa.min(wb) <= 16 {
        res.dat = vec![0; wa + wb];
        cm2_naive(&a.dat, &b.dat, &mut res.dat);
    } else {
        let n = wa.max(wb).next_power_of_two();
        let (mut x, mut y) = (a.dat.clone(), b.dat.clone());
        x.resize(n, 0);
        y.resize(n, 0);
        res.dat = vec![0; 2 * n];
        cm2_karatsuba(&x, &y, &mut res.dat);
    }
    let words = res.dat.len();
    let mut out = BitArray::new(64 * words, false);
    out.dat = res.dat;
    out.resize(na + nb - 1);
    out
}
// endregion

// region: FpsSqrt requires=Fps,ModSqrt
/// f の平方根(f[0] = 1、f と同じ長さ)。項が少なければ漸化式、多ければニュートン法。
pub fn fps_sqrt<M: Modulus>(f: &[StaticModInt<M>]) -> Vec<StaticModInt<M>> {
    assert!(f[0].val() == 1);
    let inv2 = StaticModInt::<M>::new(2).inv();
    if count_terms(f) <= 200 {
        return fps_pow_1(f, inv2);
    }
    let n = f.len();
    let mut r = vec![StaticModInt::<M>::raw(1)];
    while r.len() < n {
        let m = (2 * r.len()).min(n);
        r.resize(m, StaticModInt::raw(0));
        let mut tmp = convolution(&f[..m], &fps_inv(&r));
        tmp.truncate(m);
        for i in 0..m {
            r[i] = (r[i] + tmp[i]) * inv2;
        }
    }
    r
}

/// f の平方根(先頭が 0 でも、定数項が 1 でなくてもよい)。存在しなければ `None`。
pub fn fps_sqrt_any<M: Modulus>(f: &[StaticModInt<M>]) -> Option<Vec<StaticModInt<M>>> {
    let n = f.len();
    let Some(d) = f.iter().position(|x| x.val() != 0) else {
        return Some(f.to_vec());
    };
    if d % 2 == 1 {
        return None;
    }
    let y = f[d];
    let x = StaticModInt::<M>::new(mod_sqrt(y.val() as usize, M::VALUE as usize)?);
    let c = y.inv();
    let g: Vec<StaticModInt<M>> = f[d..].iter().map(|&v| v * c).collect();
    let g = fps_sqrt(&g);
    let mut res = vec![StaticModInt::<M>::raw(0); n];
    for i in 0..(n - d / 2).min(g.len()) {
        res[i + d / 2] = g[i] * x;
    }
    Some(res)
}
// endregion

// region: FromLogDifferentiation requires=Fps
/// 対数微分 F'/F = a(x) / b(x)(b[0] = 1)と F[0] = 1 から F を 0..=n 次まで復元する。
/// a, b の 0 でない項が少なければ $O(N (K_a + K_b))$。
pub fn from_log_differentiation<M: Modulus>(
    n: usize,
    a: &[StaticModInt<M>],
    b: &[StaticModInt<M>],
) -> Vec<StaticModInt<M>> {
    assert!(b[0].val() == 1);
    let nz = |v: &[StaticModInt<M>], from: usize| -> Vec<(usize, StaticModInt<M>)> {
        (from..v.len())
            .filter(|&i| v[i].val() != 0)
            .map(|i| (i, v[i]))
            .collect()
    };
    let (dat_a, dat_b) = (nz(a, 0), nz(b, 1));
    let inv = inv_table::<M>(n);
    let mut f = vec![StaticModInt::<M>::raw(0); n + 1];
    let mut df = vec![StaticModInt::<M>::raw(0); n];
    f[0] = StaticModInt::raw(1);
    for k in 0..n {
        let mut v = StaticModInt::<M>::raw(0);
        for &(i, bi) in &dat_b {
            if i > k {
                break;
            }
            v -= bi * df[k - i];
        }
        for &(i, ai) in &dat_a {
            if i > k {
                break;
            }
            v += ai * f[k - i];
        }
        df[k] = v;
        f[k + 1] = v * inv[k + 1];
    }
    f
}

/// exp(f / g) を 0..=n 次まで(f[0] = 0、g[0] = 1)。f, g の項が少ないとき向け。
pub fn sparse_exp_of_div<M: Modulus>(n: usize, f: &[StaticModInt<M>], g: &[StaticModInt<M>]) -> Vec<StaticModInt<M>> {
    assert!(f[0].val() == 0 && g[0].val() == 1);
    let nz = |v: &[StaticModInt<M>]| -> Vec<(usize, StaticModInt<M>)> {
        (0..v.len()).filter(|&i| v[i].val() != 0).map(|i| (i, v[i])).collect()
    };
    let (df, dg) = (nz(f), nz(g));
    // (f / g)' = (f' g - f g') / g^2
    let mut a = vec![StaticModInt::<M>::raw(0); (f.len() + g.len()).saturating_sub(2).max(1)];
    let mut b = vec![StaticModInt::<M>::raw(0); 2 * g.len() - 1];
    for &(i, x) in &df {
        for &(j, y) in &dg {
            if i + j >= 1 {
                a[i + j - 1] += x * y * (StaticModInt::<M>::new(i) - StaticModInt::<M>::new(j));
            }
        }
    }
    for &(i, x) in &dg {
        for &(j, y) in &dg {
            b[i + j] += x * y;
        }
    }
    from_log_differentiation(n, &a, &b)
}
// endregion

// region: PolyModPow requires=Fps
/// f^n mod g。繰り返し二乗法。
pub fn poly_mod_pow<M: Modulus>(f: &[StaticModInt<M>], n: usize, g: &[StaticModInt<M>]) -> Vec<StaticModInt<M>> {
    let n = n as u64;
    let mut res = vec![StaticModInt::<M>::raw(1)];
    let base = poly_divmod(f, g).1;
    for i in (0..64 - n.leading_zeros()).rev() {
        res = poly_divmod(&convolution(&res, &res), g).1;
        if n & (1 << i) != 0 {
            res = poly_divmod(&convolution(&res, &base), g).1;
        }
    }
    poly_divmod(&res, g).1
}
// endregion

// region: FindRootsOfPolynomial requires=PolyModPow,PolyGcd,Rng
/// 多項式 f の、法 p(奇素数)での根を全部(昇順)。x^p - x との gcd で 1 次因子の積にしてから、
/// (x + r)^{(p-1)/2} - 1 との gcd で乱択的に分ける。
pub fn find_roots_of_polynomial<M: Modulus>(f: &[StaticModInt<M>]) -> Vec<StaticModInt<M>> {
    let p = M::VALUE as u64;
    assert!(p % 2 == 1);
    let (zero, one) = (StaticModInt::<M>::raw(0), StaticModInt::<M>::raw(1));
    let mut f = f.to_vec();
    while f.last().is_some_and(|x| x.val() == 0) {
        f.pop();
    }
    assert!(!f.is_empty());
    if f.len() == 1 {
        return Vec::new();
    }
    let mut g = poly_mod_pow(&[zero, one], p as usize, &f);
    g.resize(g.len().max(2), zero);
    g[1] -= one;
    let f = poly_gcd(&f, &g);
    // f は相異なる 1 次式の積
    let mut ans = Vec::new();
    let mut stack = vec![f];
    while let Some(f) = stack.pop() {
        if f.len() <= 1 {
            continue;
        }
        if f.len() == 2 {
            ans.push(-f[0] / f[1]);
            continue;
        }
        let mut h = poly_mod_pow(&[StaticModInt::new(rng(p)), one], ((p - 1) / 2) as usize, &f);
        if h.is_empty() {
            stack.push(f);
            continue;
        }
        h[0] -= one;
        let f1 = poly_gcd(&f, &h);
        let f2 = poly_divmod(&f, &f1).0;
        stack.push(f1);
        stack.push(f2);
    }
    ans.sort_unstable_by_key(|x| x.val());
    ans
}
// endregion

// region: PrefixSumOfPolynomial requires=Bernoulli
/// 多項式 f について Σ_{k=0}^{n-1} f(k) = g(n) となる多項式 g(`include_right_end` なら Σ_{k=0}^{n})。
pub fn prefix_sum_of_polynomial<M: Modulus>(f: &[StaticModInt<M>], include_right_end: bool) -> Vec<StaticModInt<M>> {
    if !include_right_end {
        let mut g = prefix_sum_of_polynomial(f, true);
        for (i, &x) in f.iter().enumerate() {
            g[i] -= x;
        }
        return g;
    }
    if f.is_empty() {
        return vec![StaticModInt::raw(0)];
    }
    if f.len() == 1 {
        return vec![f[0], f[0]];
    }
    let d = f.len() - 1;
    let mut binom = Binomial::<StaticModInt<M>>::new(d + 1);
    let mut bern = bernoulli_number::<M>(d);
    bern[1] = StaticModInt::<M>::new(2).inv();
    let ff: Vec<StaticModInt<M>> = (0..=d).map(|i| f[i] * binom.fact(i)).collect();
    let mut b = vec![StaticModInt::<M>::raw(0); d + 1];
    for i in 0..=d {
        b[d - i] = bern[i] * binom.ifact(i);
    }
    let conv = convolution(&ff, &b);
    let mut g: Vec<StaticModInt<M>> = conv[d - 1..].to_vec();
    g[0] = ff[0];
    for (i, x) in g.iter_mut().enumerate() {
        *x *= binom.ifact(i);
    }
    g
}
// endregion

// region: ProductFormulas requires=Fps,SumOfRationals
/// f(x) f(r x) f(r^2 x) ... f(r^{m-1} x)(f[0] = 1、f と同じ長さ)。log を取ると係数ごとの等比数列の和になる。
pub fn product_of_f_rk_x<M: Modulus>(f: &[StaticModInt<M>], r: StaticModInt<M>, m: usize) -> Vec<StaticModInt<M>> {
    let m = m as u64;
    assert!(f[0].val() == 1);
    let one = StaticModInt::<M>::raw(1);
    let rm = r.pow(m);
    let (mut pow_r, mut pow_rm) = (one, one);
    let mut g = fps_log(f);
    for x in g.iter_mut().skip(1) {
        pow_r *= r;
        pow_rm *= rm;
        *x *= if pow_r == one {
            StaticModInt::new(m)
        } else {
            (pow_rm - one) / (pow_r - one)
        };
    }
    fps_exp(&g)
}

/// ∏ (1 - x^{a_i}) を x^lim まで。$O(L \log L)$(調和級数)。
pub fn product_of_one_minus_xn<M: Modulus>(a: &[usize], lim: usize) -> Vec<StaticModInt<M>> {
    let mut cnt = vec![0usize; lim + 1];
    for &x in a {
        if x <= lim {
            cnt[x] += 1;
        }
    }
    if cnt[0] > 0 {
        return vec![StaticModInt::raw(0); lim + 1];
    }
    let inv = inv_table::<M>(lim);
    let mut logf = vec![StaticModInt::<M>::raw(0); lim + 1];
    for x in 1..=lim {
        if cnt[x] == 0 {
            continue;
        }
        for d in 1..=lim / x {
            logf[d * x] -= StaticModInt::<M>::new(cnt[x]) * inv[d];
        }
    }
    fps_exp(&logf)
}

/// ∏ (1 + x^{a_i}) を x^lim まで。
pub fn product_of_one_plus_xn<M: Modulus>(a: &[usize], lim: usize) -> Vec<StaticModInt<M>> {
    let mut cnt = vec![0usize; lim + 1];
    for &x in a {
        if x <= lim {
            cnt[x] += 1;
        }
    }
    let inv = inv_table::<M>(lim);
    let mut logf = vec![StaticModInt::<M>::raw(0); lim + 1];
    for x in 1..=lim {
        if cnt[x] == 0 {
            continue;
        }
        for d in 1..=lim / x {
            let v = StaticModInt::<M>::new(cnt[x]) * inv[d];
            if d & 1 == 1 {
                logf[d * x] += v;
            } else {
                logf[d * x] -= v;
            }
        }
    }
    let mut f = fps_exp(&logf);
    let c = StaticModInt::<M>::new(2).pow(cnt[0] as u64);
    f.iter_mut().for_each(|x| *x *= c);
    f
}

/// ∏ (a_i + b_i x)^{c_i} を x^n まで(a_i != 0、c_i は負でもよい)。$O(N \log N + M \log^2 M)$。
pub fn product_of_pow_of_linear<M: Modulus>(
    n: usize,
    a: &[StaticModInt<M>],
    b: &[StaticModInt<M>],
    c: &[i64],
) -> Vec<StaticModInt<M>> {
    let mut cf = StaticModInt::<M>::raw(1);
    let (mut wt, mut root) = (Vec::with_capacity(a.len()), Vec::with_capacity(a.len()));
    for i in 0..a.len() {
        assert!(a[i].val() != 0);
        cf *= if c[i] >= 0 {
            a[i].pow(c[i] as u64)
        } else {
            a[i].inv().pow(c[i].unsigned_abs())
        };
        let r = b[i] / a[i];
        wt.push(r * StaticModInt::<M>::new(c[i]));
        root.push(-r);
    }
    // log の微分 Σ c_i r_i / (1 + r_i x)
    let (mut f, mut g) = sum_of_rationals_1(&root, &wt);
    g.resize(n + 1, StaticModInt::raw(0));
    f.resize(n + 1, StaticModInt::raw(0));
    let mut f = convolution(&f, &fps_inv(&g));
    f.truncate(n + 1);
    let inv = inv_table::<M>(n);
    for i in (0..n).rev() {
        f[i + 1] = f[i] * inv[i + 1];
    }
    f[0] = StaticModInt::raw(0);
    let mut f = fps_exp(&f);
    f.iter_mut().for_each(|x| *x *= cf);
    f
}

/// 多項式の列 f_0..f_{N-1}, g_0..g_{N-1} について Σ_{k=0}^{N} f_0 ... f_{k-1} g_k ... g_{N-1}。
/// 分割統治 $O(N \log^2 N)$(N は次数の和)。https://atcoder.jp/contests/nadafes2022_day1/tasks/nadafes2022_day1_p
pub fn sum_of_prefix_suffix_products<M: Modulus>(
    f: &[Vec<StaticModInt<M>>],
    g: &[Vec<StaticModInt<M>>],
) -> Vec<StaticModInt<M>> {
    type P<M> = Vec<StaticModInt<M>>;
    fn add<M: Modulus>(a: &[StaticModInt<M>], b: &[StaticModInt<M>]) -> P<M> {
        let mut h = vec![StaticModInt::<M>::raw(0); a.len().max(b.len())];
        a.iter().enumerate().for_each(|(i, &x)| h[i] += x);
        b.iter().enumerate().for_each(|(i, &x)| h[i] += x);
        h
    }
    // (和, f の積, g の積)
    fn dfs<M: Modulus>(f: &[P<M>], g: &[P<M>], l: usize, r: usize) -> (P<M>, P<M>, P<M>) {
        if r == l + 1 {
            return (add(&f[l], &g[l]), f[l].clone(), g[l].clone());
        }
        let m = (l + r) / 2;
        let (pl, fl, gl) = dfs(f, g, l, m);
        let (mut pr, fr, gr) = dfs(f, g, m, r);
        let p = convolution(&pl, &gr);
        // 「左を全部 f にした」項は左右で 1 回ずつ数えているので、右から g だけの項を引く
        for (i, &x) in gr.iter().enumerate() {
            pr[i] -= x;
        }
        (
            add(&p, &convolution(&fl, &pr)),
            convolution(&fl, &fr),
            convolution(&gl, &gr),
        )
    }
    assert!(!f.is_empty() && f.len() == g.len());
    dfs(f, g, 0, f.len()).0
}
// endregion

// region: SumOfCNegative requires=Swag,Binomial
struct ScnMul<M>(PhantomData<fn() -> M>);
impl<M: Modulus> Monoid for ScnMul<M> {
    type S = StaticModInt<M>;
    fn identity() -> Self::S {
        StaticModInt::raw(1)
    }
    fn binary_operation(a: &Self::S, b: &Self::S) -> Self::S {
        *a * *b
    }
}

/// [x^n] f(x) (1 - x)^{-k} = Σ_i f_i C(n - i + k - 1, k - 1) を $O(\deg f + k)$ で(n が巨大でもよい)。
/// f の長さは n + 1 以下であること。
pub fn sum_of_c_negative<M: Modulus>(
    n: u64,
    k: usize,
    f: &[StaticModInt<M>],
    binom: &mut Binomial<StaticModInt<M>>,
) -> StaticModInt<M> {
    if k == 0 {
        return if (n as usize) < f.len() {
            f[n as usize]
        } else {
            StaticModInt::raw(0)
        };
    }
    assert!(f.len() as u64 <= n + 1);
    let k = k - 1;
    // (n - i + 1) ... (n - i + k) を、窓をずらしながら積で持つ
    let mut seg = Swag::<ScnMul<M>>::new();
    for i in 0..k as u64 {
        seg.push(StaticModInt::new(n + k as u64 - i));
    }
    let mut ans = StaticModInt::<M>::raw(0);
    for (i, &x) in f.iter().enumerate() {
        ans += x * seg.prod();
        if k > 0 {
            seg.push(StaticModInt::new(n - i as u64));
            seg.pop();
        }
    }
    ans * binom.ifact(k)
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::poly::ntt::convolution_naive;
    use crate::random::rng_64;
    use ac_library::{Mod998244353, Mod1000000007, ModInt998244353 as Mint};

    fn rv<M: Modulus>(n: usize) -> Vec<StaticModInt<M>> {
        (0..n).map(|_| StaticModInt::new(rng(M::VALUE as u64))).collect()
    }

    fn trunc<M: Modulus>(mut v: Vec<StaticModInt<M>>, n: usize) -> Vec<StaticModInt<M>> {
        v.resize(n, StaticModInt::raw(0));
        v
    }

    #[test]
    fn conv_leq_and_huge() {
        for _ in 0..200 {
            let (n, m) = (
                rng(if rng(4) == 0 { 300 } else { 10 }) as usize,
                rng(if rng(4) == 0 { 300 } else { 10 }) as usize,
            );
            let (f, g) = (rv::<Mod998244353>(n), rv::<Mod998244353>(m));
            for strict in [false, true] {
                let mut want = vec![Mint::new(0); (n + m).saturating_sub(1)];
                for i in 0..n {
                    for j in 0..m {
                        if i < j || (!strict && i == j) {
                            want[i + j] += f[i] * g[j];
                        }
                    }
                }
                let got = convolution_leq(&f, &g, strict);
                assert_eq!(got, if n == 0 || m == 0 { Vec::new() } else { want });
            }
            if n > 0 && m > 0 && n <= 30 && m <= 30 {
                assert_eq!(cv_huge(&f, &g, 3), convolution_naive(&f, &g));
            }
            assert_eq!(convolution_huge(&f, &g), convolution_naive(&f, &g));
        }
    }

    #[test]
    fn conv_u64() {
        let naive = |a: &[u64], b: &[u64]| {
            let mut h = vec![0u64; a.len() + b.len() - 1];
            for i in 0..a.len() {
                for j in 0..b.len() {
                    h[i + j] = h[i + j].wrapping_add(a[i].wrapping_mul(b[j]));
                }
            }
            h
        };
        for _ in 0..200 {
            let (n, m) = (
                1 + rng(if rng(4) == 0 { 200 } else { 10 }) as usize,
                1 + rng(if rng(4) == 0 { 200 } else { 10 }) as usize,
            );
            let a: Vec<u64> = (0..n).map(|_| rng_64()).collect();
            let b: Vec<u64> = (0..m).map(|_| rng_64()).collect();
            let want = naive(&a, &b);
            assert_eq!(convolution_u64(&a, &b), want);
            assert_eq!(cv_u64_ntt(&a, &b), want);
        }
        assert!(convolution_u64(&[], &[1]).is_empty());
    }

    #[test]
    fn egf() {
        for md in [
            1u64,
            2,
            3,
            4,
            12,
            30,
            1000,
            998244353,
            1 << 32,
            4294967291,
            2 * 3 * 5 * 7 * 11 * 13 * 17 * 19 * 23,
        ] {
            for _ in 0..20 {
                let (n, m) = (1 + rng(30) as usize, 1 + rng(30) as usize);
                let a: Vec<u64> = (0..n).map(|_| rng(md)).collect();
                let b: Vec<u64> = (0..m).map(|_| rng(md)).collect();
                // パスカルの三角形を mod md で
                let len = n + m - 1;
                let mut c = vec![vec![0u64; len]; len];
                for i in 0..len {
                    c[i][0] = 1 % md;
                    for j in 1..=i {
                        c[i][j] = (c[i - 1][j - 1] + c[i - 1][j]) % md;
                    }
                }
                let mut want = vec![0u64; len];
                for i in 0..n {
                    for j in 0..m {
                        let t = (c[i + j][i] as u128 * a[i] as u128 % md as u128 * b[j] as u128 % md as u128) as u64;
                        want[i + j] = (want[i + j] + t) % md;
                    }
                }
                assert_eq!(egf_convolution(&a, &b, md), want, "{md}");
            }
        }
    }

    #[test]
    fn conv_mod_2() {
        for _ in 0..300 {
            let big = rng(6) == 0;
            let (n, m) = (
                rng(if big { 5000 } else { 200 }) as usize,
                rng(if big { 5000 } else { 200 }) as usize,
            );
            let mut a = BitArray::new(n, false);
            let mut b = BitArray::new(m, false);
            for i in 0..n {
                a.set(i, rng(2) == 1);
            }
            for i in 0..m {
                b.set(i, rng(2) == 1);
            }
            let c = convolution_mod_2(&a, &b);
            if n == 0 || m == 0 {
                assert_eq!(c.len(), 0);
                continue;
            }
            let mut want = BitArray::new(n + m - 1, false);
            for i in a.ones(0, n) {
                want.xor_to_range(i, i + m, &b);
            }
            assert_eq!(c, want, "{n} {m}");
        }
    }

    #[test]
    fn sqrt_and_logdiff() {
        for _ in 0..200 {
            let n = 1 + rng(if rng(5) == 0 { 400 } else { 20 }) as usize;
            let mut g = rv::<Mod998244353>(n);
            g[0] = Mint::new(1);
            let f = trunc(convolution(&g, &g), n);
            assert_eq!(fps_sqrt(&f), g);
            // 先頭に 0 を偶数個、定数倍(平方数)
            let z = 2 * rng(3) as usize;
            let c = Mint::new(1 + rng(100));
            let mut h = vec![Mint::new(0); z];
            h.extend(f.iter().map(|&x| x * c * c));
            h.truncate(n);
            if let Some(s) = fps_sqrt_any(&h) {
                assert_eq!(trunc(convolution(&s, &s), h.len()), h);
            } else {
                panic!("平方根があるはず");
            }
        }
        assert_eq!(fps_sqrt_any(&[Mint::new(0), Mint::new(1)]), None);
        assert_eq!(fps_sqrt_any(&[Mint::new(3), Mint::new(1)]), None); // 3 は平方非剰余
        assert_eq!(fps_sqrt_any(&[Mint::new(0); 3]), Some(vec![Mint::new(0); 3]));

        for _ in 0..200 {
            let n = rng(30) as usize;
            let (ka, kb) = (1 + rng(4) as usize, 1 + rng(4) as usize);
            let a = rv::<Mod998244353>(ka);
            let mut b = rv::<Mod998244353>(kb);
            b[0] = Mint::new(1);
            // F = exp(∫ a / b)
            let mut q = trunc(
                convolution(&trunc(a.clone(), n + 1), &fps_inv(&trunc(b.clone(), n + 1))),
                n + 1,
            );
            for i in (0..n).rev() {
                q[i + 1] = q[i] / Mint::new(i + 1);
            }
            q[0] = Mint::new(0);
            assert_eq!(from_log_differentiation(n, &a, &b), fps_exp(&q));
            let mut f = rv::<Mod998244353>(ka);
            f[0] = Mint::new(0);
            let q = trunc(
                convolution(&trunc(f.clone(), n + 1), &fps_inv(&trunc(b.clone(), n + 1))),
                n + 1,
            );
            assert_eq!(sparse_exp_of_div(n, &f, &b), fps_exp(&q));
        }
    }

    fn run_roots<M: Modulus>() {
        for _ in 0..100 {
            // 根を決めて作る。重根と、根を持たない 2 次式も混ぜる
            let k = rng(8) as usize;
            let mut roots: Vec<StaticModInt<M>> = (0..k)
                .map(|_| StaticModInt::new(rng(if rng(2) == 0 { 10 } else { M::VALUE as u64 })))
                .collect();
            let mut f = vec![StaticModInt::<M>::new(1 + rng(100))];
            for &r in &roots {
                f = convolution_naive(&f, &[-r, StaticModInt::raw(1)]);
            }
            for &r in roots.iter().take(2) {
                f = convolution_naive(&f, &[-r, StaticModInt::raw(1)]);
            }
            // x^2 - c(c は平方非剰余)
            let c = (2..).find(|&c| mod_sqrt(c, (M::VALUE as u64) as usize).is_none()).unwrap();
            f = convolution_naive(
                &f,
                &[-StaticModInt::<M>::new(c), StaticModInt::raw(0), StaticModInt::raw(1)],
            );
            f.push(StaticModInt::raw(0));
            roots.sort_unstable_by_key(|x| x.val());
            roots.dedup();
            assert_eq!(find_roots_of_polynomial(&f), roots);
            // f^n mod g
            let g = {
                let mut g = rv::<M>(1 + rng(5) as usize);
                *g.last_mut().unwrap() = StaticModInt::raw(1);
                g
            };
            let h = rv::<M>(rng(7) as usize);
            let e = rng(20);
            let mut want = vec![StaticModInt::<M>::raw(1)];
            for _ in 0..e {
                want = poly_divmod(&convolution_naive(&want, &h), &g).1;
            }
            assert_eq!(poly_mod_pow(&h, e as usize, &g), poly_divmod(&want, &g).1);
        }
        assert!(find_roots_of_polynomial(&[StaticModInt::<M>::raw(5)]).is_empty());
    }

    #[test]
    fn roots_and_mod_pow() {
        run_roots::<Mod998244353>();
        run_roots::<Mod1000000007>();
    }

    #[test]
    fn prefix_sum_poly() {
        for _ in 0..200 {
            let d = rng(8) as usize;
            let f = rv::<Mod998244353>(d);
            let eval = |p: &[Mint], x: u64| p.iter().rev().fold(Mint::new(0), |acc, &c| acc * x + c);
            let (g_in, g_ex) = (prefix_sum_of_polynomial(&f, true), prefix_sum_of_polynomial(&f, false));
            let mut s = Mint::new(0);
            for n in 0..20u64 {
                assert_eq!(eval(&g_ex, n), s);
                s += eval(&f, n);
                assert_eq!(eval(&g_in, n), s);
            }
        }
    }

    #[test]
    fn products() {
        for _ in 0..100 {
            let n = 1 + rng(20) as usize;
            let mut f = rv::<Mod998244353>(n);
            f[0] = Mint::new(1);
            let r = Mint::new(if rng(3) == 0 { 1 } else { rng(998244353) });
            let m = rng(6);
            let mut want = trunc(vec![Mint::new(1)], n);
            let mut pr = Mint::new(1);
            for _ in 0..m {
                let mut pw = Mint::new(1);
                let g: Vec<Mint> = f
                    .iter()
                    .map(|&x| {
                        let v = x * pw;
                        pw *= pr;
                        v
                    })
                    .collect();
                want = trunc(convolution_naive(&want, &g), n);
                pr *= r;
            }
            assert_eq!(product_of_f_rk_x(&f, r, m as usize), want);

            let lim = rng(30) as usize;
            let a: Vec<usize> = (0..rng(8)).map(|_| rng(12) as usize).collect();
            let (mut w1, mut w2) = (trunc(vec![Mint::new(1)], lim + 1), trunc(vec![Mint::new(1)], lim + 1));
            for &x in &a {
                let mut p = vec![Mint::new(0); x + 1];
                p[0] += Mint::new(1);
                let mut q = p.clone();
                p[x] -= Mint::new(1);
                q[x] += Mint::new(1);
                w1 = trunc(convolution_naive(&w1, &p), lim + 1);
                w2 = trunc(convolution_naive(&w2, &q), lim + 1);
            }
            assert_eq!(product_of_one_minus_xn::<Mod998244353>(&a, lim), w1);
            assert_eq!(product_of_one_plus_xn::<Mod998244353>(&a, lim), w2);

            let k = rng(5) as usize;
            let (la, lb) = (
                (0..k).map(|_| Mint::new(1 + rng(10))).collect::<Vec<_>>(),
                rv::<Mod998244353>(k),
            );
            let lc: Vec<i64> = (0..k).map(|_| rng(7) as i64 - 3).collect();
            let mut want = trunc(vec![Mint::new(1)], lim + 1);
            for i in 0..k {
                let lin = trunc(vec![la[i], lb[i]], lim + 1);
                let lin = if lc[i] >= 0 { lin } else { fps_inv(&lin) };
                for _ in 0..lc[i].abs() {
                    want = trunc(convolution_naive(&want, &lin), lim + 1);
                }
            }
            assert_eq!(product_of_pow_of_linear(lim, &la, &lb, &lc), want);

            // 前半 f、後半 g の積の和
            let cnt = 1 + rng(6) as usize;
            let fs: Vec<Vec<Mint>> = (0..cnt).map(|_| rv::<Mod998244353>(1 + rng(3) as usize)).collect();
            let gs: Vec<Vec<Mint>> = (0..cnt).map(|_| rv::<Mod998244353>(1 + rng(3) as usize)).collect();
            let mut want: Vec<Mint> = Vec::new();
            for cut in 0..=cnt {
                let mut p = vec![Mint::new(1)];
                for i in 0..cnt {
                    p = convolution_naive(&p, if i < cut { &fs[i] } else { &gs[i] });
                }
                if want.len() < p.len() {
                    want.resize(p.len(), Mint::new(0));
                }
                p.iter().enumerate().for_each(|(i, &v)| want[i] += v);
            }
            let mut got = sum_of_prefix_suffix_products(&fs, &gs);
            got.resize(want.len().max(got.len()), Mint::new(0));
            want.resize(got.len(), Mint::new(0));
            assert_eq!(got, want);
        }
    }

    #[test]
    fn c_negative() {
        let mut binom = Binomial::<ac_library::ModInt998244353>::new(0);
        for _ in 0..500 {
            let (n, k) = (rng(30), rng(8) as usize);
            let f = rv::<Mod998244353>(rng(n + 2) as usize);
            // (1 - x)^{-k} の係数は C(i + k - 1, k - 1)
            let mut want = Mint::new(0);
            for (i, &x) in f.iter().enumerate() {
                let rest = n - i as u64;
                want += x * if k == 0 {
                    Mint::new((rest == 0) as u32)
                } else {
                    binom.c((rest + k as u64 - 1) as i64, k as i64 - 1)
                };
            }
            assert_eq!(sum_of_c_negative(n, k, &f, &mut binom), want, "{n} {k}");
        }
        // n が巨大
        let big = 1_000_000_000_000u64;
        assert_eq!(
            sum_of_c_negative(big, 2, &[Mint::new(1)], &mut binom),
            Mint::new(big + 1)
        );
    }
}
