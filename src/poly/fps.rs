//! 移植元: https://maspypy.github.io/library/poly/fps_inv.hpp ほか
//! (count_terms, differentiate, integrate, fps_log, fps_exp, fps_pow, fps_div, poly_divmod,
//!  coef_of_rational_fps, poly_taylor_shift, lagrange_interpolate_iota, multipoint)

use crate::poly::ntt::{
    convolution, middle_product, ntt, ntt_doubling, ntt_info, transposed_ntt, transposed_ntt_doubling,
};
use ac_library::{Modulus, StaticModInt};

// region: Fps requires=Ntt
type Fps<M> = Vec<StaticModInt<M>>;

fn can_ntt<M: Modulus>() -> bool {
    ntt_info(M::VALUE).is_some()
}

/// 1/1, ..., 1/n(添字 0 は使わない)。1/i = -(m / i) / (m % i) で O(n)。
pub(crate) fn inv_table<M: Modulus>(n: usize) -> Fps<M> {
    let m = M::VALUE as usize;
    let mut inv = vec![StaticModInt::<M>::raw(1); n + 1];
    for i in 2..=n {
        inv[i] = -inv[m % i] * StaticModInt::new(m / i);
    }
    inv
}

pub fn count_terms<M: Modulus>(f: &[StaticModInt<M>]) -> usize {
    f.iter().filter(|x| x.val() != 0).count()
}

/// 0 でない項 (次数, 係数) を次数 1 以上について集める
fn sparse_terms<M: Modulus>(f: &[StaticModInt<M>]) -> Vec<(usize, StaticModInt<M>)> {
    f.iter()
        .enumerate()
        .skip(1)
        .filter(|(_, x)| x.val() != 0)
        .map(|(i, &x)| (i, x))
        .collect()
}

fn fps_inv_sparse<M: Modulus>(f: &[StaticModInt<M>]) -> Fps<M> {
    let n = f.len();
    let dat = sparse_terms(f);
    let g0 = f[0].inv();
    let mut g = vec![StaticModInt::raw(0); n];
    g[0] = g0;
    for i in 1..n {
        let mut rhs = StaticModInt::raw(0);
        for &(k, fk) in &dat {
            if k > i {
                break;
            }
            rhs -= fk * g[i - k];
        }
        g[i] = rhs * g0;
    }
    g
}

fn fps_inv_dense_ntt<M: Modulus>(f: &[StaticModInt<M>]) -> Fps<M> {
    let nn = f.len();
    let mut g = vec![f[0].inv()];
    g.reserve(nn);
    let mut n = 1;
    while n < nn {
        // 長さ 2n の巡回畳み込みを2回。1回目で fg、2回目で (fg の上半分) * g
        let mut a = vec![StaticModInt::raw(0); 2 * n];
        let mut b = vec![StaticModInt::raw(0); 2 * n];
        let k = nn.min(2 * n);
        a[..k].copy_from_slice(&f[..k]);
        b[..n].copy_from_slice(&g);
        ntt(&mut a, false);
        ntt(&mut b, false);
        a.iter_mut().zip(&b).for_each(|(x, &y)| *x *= y);
        ntt(&mut a, true);
        a[..n].iter_mut().for_each(|x| *x = StaticModInt::raw(0));
        ntt(&mut a, false);
        a.iter_mut().zip(&b).for_each(|(x, &y)| *x *= y);
        ntt(&mut a, true);
        g.extend(a[n..k].iter().map(|&x| -x));
        n *= 2;
    }
    g
}

fn fps_inv_dense<M: Modulus>(f: &[StaticModInt<M>]) -> Fps<M> {
    if can_ntt::<M>() {
        return fps_inv_dense_ntt(f);
    }
    let n = f.len();
    let mut r = vec![f[0].inv()];
    let mut m = 1;
    while m < n {
        let mut p = convolution(&r, &r);
        p.resize(2 * m, StaticModInt::raw(0));
        p = convolution(&p, &f[..n.min(2 * m)]);
        r.resize(2 * m, StaticModInt::raw(0));
        for i in 0..2 * m {
            r[i] = r[i] + r[i] - p[i];
        }
        m *= 2;
    }
    r.truncate(n);
    r
}

/// 1/f(f と同じ長さ)。f[0] != 0。項が少なければ O(N K)、多ければ NTT で O(N log N)。
pub fn fps_inv<M: Modulus>(f: &[StaticModInt<M>]) -> Fps<M> {
    if f.is_empty() {
        return vec![];
    }
    assert!(f[0].val() != 0);
    let t = if can_ntt::<M>() { 160 } else { 820 };
    if count_terms(f) <= t {
        fps_inv_sparse(f)
    } else {
        fps_inv_dense(f)
    }
}

pub fn differentiate<M: Modulus>(f: &[StaticModInt<M>]) -> Fps<M> {
    f.iter()
        .enumerate()
        .skip(1)
        .map(|(i, &x)| x * StaticModInt::new(i))
        .collect()
}

/// 定数項 0 の不定積分(長さが 1 伸びる)。
pub fn integrate<M: Modulus>(f: &[StaticModInt<M>]) -> Fps<M> {
    let inv = inv_table::<M>(f.len());
    std::iter::once(StaticModInt::raw(0))
        .chain(f.iter().enumerate().map(|(i, &x)| x * inv[i + 1]))
        .collect()
}

fn fps_log_dense<M: Modulus>(f: &[StaticModInt<M>]) -> Fps<M> {
    let n = f.len();
    let df = differentiate(f);
    let mut g = convolution(&df, &fps_inv(f));
    g.truncate(n - 1);
    let inv = inv_table::<M>(n);
    std::iter::once(StaticModInt::raw(0))
        .chain(g.iter().enumerate().map(|(i, &x)| x * inv[i + 1]))
        .collect()
}

fn fps_log_sparse<M: Modulus>(f: &[StaticModInt<M>]) -> Fps<M> {
    let n = f.len();
    let dat = sparse_terms(f);
    let inv = inv_table::<M>(n);
    let mut res = vec![StaticModInt::raw(0); n];
    let mut g = vec![StaticModInt::raw(0); n.saturating_sub(1)];
    for i in 0..n.saturating_sub(1) {
        let mut rhs = StaticModInt::new(i + 1) * f[i + 1];
        for &(k, fk) in &dat {
            if k > i {
                break;
            }
            rhs -= fk * g[i - k];
        }
        g[i] = rhs;
        res[i + 1] = rhs * inv[i + 1];
    }
    res
}

/// log f(f と同じ長さ)。f[0] = 1。
pub fn fps_log<M: Modulus>(f: &[StaticModInt<M>]) -> Fps<M> {
    assert_eq!(f[0].val(), 1);
    let t = if can_ntt::<M>() { 200 } else { 1200 };
    if count_terms(f) <= t {
        fps_log_sparse(f)
    } else {
        fps_log_dense(f)
    }
}

fn fps_exp_sparse<M: Modulus>(f: &[StaticModInt<M>]) -> Fps<M> {
    let n = f.len();
    if n == 0 {
        return vec![StaticModInt::raw(1)];
    }
    // f' の 0 でない項
    let dat: Vec<(usize, StaticModInt<M>)> = sparse_terms(f)
        .into_iter()
        .map(|(i, x)| (i - 1, x * StaticModInt::new(i)))
        .collect();
    let inv = inv_table::<M>(n);
    let mut g = vec![StaticModInt::raw(0); n];
    g[0] = StaticModInt::raw(1);
    for i in 1..n {
        let mut rhs = StaticModInt::raw(0);
        for &(k, fk) in &dat {
            if k > i - 1 {
                break;
            }
            rhs += fk * g[i - 1 - k];
        }
        g[i] = rhs * inv[i];
    }
    g
}

fn fps_exp_dense<M: Modulus>(h: &[StaticModInt<M>]) -> Fps<M> {
    let n = h.len();
    let zero = StaticModInt::<M>::raw(0);
    let one = StaticModInt::<M>::raw(1);
    if can_ntt::<M>() {
        // b = exp f、c = 1/b を同時に倍々にする。NTT 済みの列を使い回して変換回数を減らす
        let f = h;
        let inv = inv_table::<M>(2 * n.next_power_of_two());
        let mut b = vec![one, if n > 1 { f[1] } else { zero }];
        let mut c = vec![one];
        let mut z2 = vec![one, one];
        while b.len() < n {
            let m = b.len();
            let mut y = b.clone();
            y.resize(2 * m, zero);
            ntt(&mut y, false);
            let z1 = z2;
            let mut z: Fps<M> = (0..m).map(|i| y[i] * z1[i]).collect();
            ntt(&mut z, true);
            z[..m / 2].iter_mut().for_each(|x| *x = zero);
            ntt(&mut z, false);
            z.iter_mut().zip(&z1).for_each(|(x, &w)| *x *= -w);
            ntt(&mut z, true);
            c.extend_from_slice(&z[m / 2..]);
            z2 = c.clone();
            z2.resize(2 * m, zero);
            ntt(&mut z2, false);

            let mut x: Fps<M> = (0..m).map(|i| if i < n { f[i] } else { zero }).collect();
            for i in 0..m - 1 {
                x[i] = x[i + 1] * StaticModInt::new(i + 1);
            }
            x[m - 1] = zero;
            ntt(&mut x, false);
            x.iter_mut().zip(&y).for_each(|(p, &q)| *p *= q);
            ntt(&mut x, true);
            for i in 0..m - 1 {
                x[i] -= b[i + 1] * StaticModInt::new(i + 1);
            }
            x.resize(2 * m, zero);
            for i in 0..m - 1 {
                x[m + i] = x[i];
                x[i] = zero;
            }
            ntt(&mut x, false);
            x.iter_mut().zip(&z2).for_each(|(p, &q)| *p *= q);
            ntt(&mut x, true);
            for i in (0..2 * m - 1).rev() {
                x[i + 1] = x[i] * inv[i + 1];
            }
            x[0] = zero;
            for i in m..n.min(2 * m) {
                x[i] += f[i];
            }
            x[..m].iter_mut().for_each(|p| *p = zero);
            ntt(&mut x, false);
            x.iter_mut().zip(&y).for_each(|(p, &q)| *p *= q);
            ntt(&mut x, true);
            b.extend_from_slice(&x[m..]);
        }
        b.truncate(n);
        return b;
    }
    let log = n.next_power_of_two().trailing_zeros();
    let mut hh = h.to_vec();
    hh.resize(1 << log, zero);
    let dh = differentiate(&hh);
    let (mut f, mut g) = (vec![one], vec![one]);
    let mut m = 1;
    for _ in 0..log {
        let mut p = convolution(&f, &g);
        p.truncate(m);
        p = convolution(&p, &g);
        p.truncate(m);
        g.resize(m, zero);
        for i in 0..m {
            g[i] = g[i] + g[i] - p[i];
        }
        p = convolution(&f, &dh[..m - 1]);
        p.resize(2 * m - 1, zero);
        p.iter_mut().for_each(|x| *x = -*x);
        for i in 0..m - 1 {
            p[i] += StaticModInt::new(i + 1) * f[i + 1];
        }
        p = convolution(&p, &g);
        p.resize(2 * m - 1, zero);
        for i in 0..m - 1 {
            p[i] += dh[i];
        }
        p = integrate(&p);
        for i in 0..2 * m {
            p[i] = hh[i] - p[i];
        }
        p[0] += one;
        f = convolution(&f, &p);
        f.truncate(2 * m);
        m *= 2;
    }
    f.truncate(n);
    f
}

/// exp f(f と同じ長さ)。f[0] = 0。
pub fn fps_exp<M: Modulus>(f: &[StaticModInt<M>]) -> Fps<M> {
    if f.is_empty() {
        return vec![];
    }
    assert_eq!(f[0].val(), 0);
    let t = if can_ntt::<M>() { 320 } else { 3000 };
    if count_terms(f) <= t {
        fps_exp_sparse(f)
    } else {
        fps_exp_dense(f)
    }
}

fn fps_pow_1_sparse<M: Modulus>(f: &[StaticModInt<M>], k: StaticModInt<M>) -> Fps<M> {
    let n = f.len();
    let dat = sparse_terms(f);
    let inv = inv_table::<M>(n);
    let mut g = vec![StaticModInt::raw(0); n];
    g[0] = StaticModInt::raw(1);
    for i in 0..n - 1 {
        let mut x = StaticModInt::raw(0);
        for &(d, cf) in &dat {
            if d > i + 1 {
                break;
            }
            let t = cf * g[i + 1 - d];
            x += t * (k * StaticModInt::new(d) - StaticModInt::new(i + 1 - d));
        }
        g[i + 1] = x * inv[i + 1];
    }
    g
}

/// f^k(f[0] = 1、k は mod の元でよい)。
pub fn fps_pow_1<M: Modulus>(f: &[StaticModInt<M>], k: StaticModInt<M>) -> Fps<M> {
    assert_eq!(f[0].val(), 1);
    let t = if can_ntt::<M>() { 100 } else { 1300 };
    if count_terms(f) <= t {
        return fps_pow_1_sparse(f, k);
    }
    let lg: Fps<M> = fps_log(f).into_iter().map(|x| x * k).collect();
    fps_exp_dense(&lg)
}

/// f^k(k >= 0、f と同じ長さ)。f の先頭が 0 でもよい。
pub fn fps_pow<M: Modulus>(f: &[StaticModInt<M>], k: usize) -> Fps<M> {
    let k = k as u64;
    let n = f.len();
    let zero = StaticModInt::raw(0);
    if k == 0 {
        let mut g = vec![zero; n];
        if n > 0 {
            g[0] = StaticModInt::raw(1);
        }
        return g;
    }
    let d = f.iter().position(|x| x.val() != 0).unwrap_or(n);
    if (d as u128) * (k as u128) >= n as u128 {
        return vec![zero; n];
    }
    let off = d * k as usize;
    let c = f[d];
    let ci = c.inv();
    let g: Fps<M> = (0..n - off).map(|i| f[d + i] * ci).collect();
    let g = fps_pow_1(&g, StaticModInt::new(k));
    let ck = c.pow(k);
    let mut h = vec![zero; n];
    g.iter().enumerate().for_each(|(i, &x)| h[off + i] = x * ck);
    h
}

fn fps_div_sparse<M: Modulus>(f: &[StaticModInt<M>], g: &[StaticModInt<M>]) -> Fps<M> {
    let cf = g[0].inv();
    let mut f: Fps<M> = f.iter().map(|&x| x * cf).collect();
    let dat: Vec<(usize, StaticModInt<M>)> = sparse_terms(g).into_iter().map(|(i, x)| (i, -x * cf)).collect();
    for i in 0..f.len() {
        for &(j, x) in &dat {
            if i >= j {
                let t = x * f[i - j];
                f[i] += t;
            }
        }
    }
    f
}

/// f / g(f と同じ長さ)。g[0] != 0。
pub fn fps_div<M: Modulus>(f: &[StaticModInt<M>], g: &[StaticModInt<M>]) -> Fps<M> {
    if count_terms(g) < 200 {
        return fps_div_sparse(f, g);
    }
    let n = f.len();
    let mut g = g.to_vec();
    g.resize(n, StaticModInt::raw(0));
    let mut res = convolution(f, &fps_inv(&g));
    res.truncate(n);
    res
}

/// 多項式の割り算 (商, 余り)。g の最高次の係数は 0 でないこと。
pub fn poly_divmod<M: Modulus>(f: &[StaticModInt<M>], g: &[StaticModInt<M>]) -> (Fps<M>, Fps<M>) {
    assert!(g.last().is_some_and(|x| x.val() != 0));
    if f.len() < g.len() {
        return (vec![], f.to_vec());
    }
    let deg = f.len() - g.len() + 1;
    let rf: Fps<M> = f.iter().rev().take(deg).copied().collect();
    let mut rg: Fps<M> = g.iter().rev().take(deg).copied().collect();
    rg.resize(deg, StaticModInt::raw(0));
    let mut q = convolution(&rf, &fps_inv(&rg));
    q.truncate(deg);
    q.reverse();
    let h = convolution(&q, g);
    let mut r: Fps<M> = f.iter().zip(&h).map(|(&x, &y)| x - y).collect();
    while r.last().is_some_and(|x| x.val() == 0) {
        r.pop();
    }
    (q, r)
}

/// 次数が小さいとき: x^n mod Q を繰り返し二乗で求める。|Q| <= 16。
fn coef_of_rational_fps_small<M: Modulus>(p: &[StaticModInt<M>], q: &[StaticModInt<M>], n: u64) -> StaticModInt<M> {
    let m = q.len() - 1;
    let md = M::VALUE as u64;
    let q32: Vec<u64> = q.iter().map(|&x| (-x).val() as u64).collect();
    // x^n mod G を上のビットから
    let mut f = vec![0u64; m];
    f[0] = 1;
    for b in (0..64 - n.leading_zeros()).rev() {
        let odd = (n >> b & 1) as usize;
        let mut g = vec![0u64; 2 * f.len() - 1 + odd];
        if md < 1 << 30 {
            // 積は 2^60 未満で、足すのは高々 16 個なので u64 に収まる。剰余はまとめて取る
            for i in 0..f.len() {
                for j in 0..f.len() {
                    g[i + j + odd] += f[i] * f[j];
                }
            }
            g.iter_mut().for_each(|x| *x %= md);
            for i in (m..g.len()).rev() {
                let gi = g[i] % md;
                for j in 1..=m {
                    g[i - j] += q32[j] * gi;
                }
            }
            g.iter_mut().for_each(|x| *x %= md);
        } else {
            for i in 0..f.len() {
                for j in 0..f.len() {
                    g[i + j + odd] = (g[i + j + odd] + f[i] * f[j]) % md;
                }
            }
            for i in (m..g.len()).rev() {
                let gi = g[i] % md;
                for j in 1..=m {
                    g[i - j] = (g[i - j] + q32[j] * gi) % md;
                }
            }
        }
        g.truncate(m);
        g.resize(m, 0);
        f = g;
    }
    let mut p = p.to_vec();
    for i in 0..m {
        for j in 1..=i {
            let t = q[j] * p[i - j];
            p[i] -= t;
        }
    }
    (0..m).map(|i| StaticModInt::<M>::new(f[i]) * p[i]).sum()
}

/// NTT 済みの列のまま Bostan-Mori を回す。1段あたり ntt_doubling 2回。
fn coef_of_rational_fps_ntt<M: Modulus>(p: &[StaticModInt<M>], q: &[StaticModInt<M>], mut nn: u64) -> StaticModInt<M> {
    let n = q.len().next_power_of_two();
    let (t, r) = ntt_info(M::VALUE).unwrap();
    let inv2 = StaticModInt::<M>::new(2).inv();
    // W[bit反転(i)] = (1/2) * ζ^{-i}(ζ は 1 の原始 2n 乗根)
    let mut w = vec![StaticModInt::<M>::raw(0); n];
    {
        let log = n.trailing_zeros();
        let mut btr = vec![0usize; n];
        for i in 0..n {
            btr[i] = (btr[i >> 1] >> 1) + if log > 0 { (i & 1) << (log - 1) } else { 0 };
        }
        let dw = StaticModInt::<M>::raw(r)
            .inv()
            .pow((1u64 << t) / (2 * n as u64));
        let mut cur = inv2;
        for &i in &btr {
            w[i] = cur;
            cur *= dw;
        }
    }
    let zero = StaticModInt::<M>::raw(0);
    let (mut p, mut q) = (p.to_vec(), q.to_vec());
    p.resize(2 * n, zero);
    q.resize(2 * n, zero);
    ntt(&mut p, false);
    ntt(&mut q, false);
    while nn >= n as u64 {
        if nn % 2 == 0 {
            for i in 0..n {
                p[i] = (p[2 * i] * q[2 * i + 1] + p[2 * i + 1] * q[2 * i]) * inv2;
            }
        } else {
            for i in 0..n {
                p[i] = (p[2 * i] * q[2 * i + 1] - p[2 * i + 1] * q[2 * i]) * w[i];
            }
        }
        for i in 0..n {
            q[i] = q[2 * i] * q[2 * i + 1];
        }
        p.truncate(n);
        q.truncate(n);
        nn /= 2;
        if nn < n as u64 {
            break;
        }
        ntt_doubling(&mut p);
        ntt_doubling(&mut q);
    }
    ntt(&mut p, true);
    ntt(&mut q, true);
    let qi = fps_inv(&q);
    let nn = nn as usize;
    (0..=nn).map(|i| p[i] * qi[nn - i]).sum()
}

fn coef_of_rational_fps_convolution<M: Modulus>(
    p: &[StaticModInt<M>],
    q: &[StaticModInt<M>],
    mut n: u64,
) -> StaticModInt<M> {
    let (mut p, mut q) = (p.to_vec(), q.to_vec());
    while n > 0 {
        if (n as usize) < p.len().saturating_sub(1) {
            p.truncate(n as usize + 1);
            q.truncate(n as usize + 2);
        }
        let q1: Fps<M> = q
            .iter()
            .enumerate()
            .map(|(i, &x)| if i & 1 == 1 { -x } else { x })
            .collect();
        let pp = convolution(&p, &q1);
        let qq = convolution(&q, &q1);
        q = (0..q1.len()).map(|i| qq[2 * i]).collect();
        p = (0..q1.len() - 1)
            .map(|i| pp.get(2 * i | (n & 1) as usize).copied().unwrap_or_default())
            .collect();
        n /= 2;
    }
    p[0]
}

/// [x^n] P(x) / Q(x)(Q[0] != 0)。線形漸化式の第 n 項。次数 d に対し O(d log d log n)。
pub fn coef_of_rational_fps<M: Modulus>(p: &[StaticModInt<M>], q: &[StaticModInt<M>], n: usize) -> StaticModInt<M> {
    let n = n as u64;
    if p.is_empty() {
        return StaticModInt::raw(0);
    }
    assert!(!q.is_empty() && q[0].val() != 0);
    let mut q = q.to_vec();
    while q.last().is_some_and(|x| x.val() == 0) {
        q.pop();
    }
    let c = q[0].inv();
    let mut p: Fps<M> = p.iter().map(|&x| x * c).collect();
    q.iter_mut().for_each(|x| *x *= c);
    let mut base = StaticModInt::raw(0);
    if p.len() >= q.len() {
        let (f, g) = poly_divmod(&p, &q);
        base = f
            .get(n as usize)
            .copied()
            .filter(|_| n < f.len() as u64)
            .unwrap_or_default();
        p = g;
    }
    p.resize(q.len() - 1, StaticModInt::raw(0));
    if p.is_empty() {
        return base;
    }
    let len = q.len();
    if can_ntt::<M>() {
        if len <= 10 {
            return base + coef_of_rational_fps_small(&p, &q, n);
        }
        return base + coef_of_rational_fps_ntt(&p, &q, n);
    }
    base + if len <= 16 {
        coef_of_rational_fps_small(&p, &q, n)
    } else {
        coef_of_rational_fps_convolution(&p, &q, n)
    }
}

/// 階乗と階乗の逆元(0..=n)
pub(crate) fn fact_table<M: Modulus>(n: usize) -> (Fps<M>, Fps<M>) {
    let mut f = vec![StaticModInt::raw(1); n + 1];
    for i in 1..=n {
        f[i] = f[i - 1] * StaticModInt::new(i);
    }
    let mut fi = vec![f[n].inv(); n + 1];
    for i in (1..=n).rev() {
        fi[i - 1] = fi[i] * StaticModInt::new(i);
    }
    (f, fi)
}

/// f(x + c)。O(n log n)。
pub fn poly_taylor_shift<M: Modulus>(f: &[StaticModInt<M>], c: StaticModInt<M>) -> Fps<M> {
    let n = f.len();
    if n == 0 || c.val() == 0 {
        return f.to_vec();
    }
    let (fa, fi) = fact_table::<M>(n);
    let a: Fps<M> = (0..n).rev().map(|i| f[i] * fa[i]).collect();
    let mut pw = StaticModInt::raw(1);
    let b: Fps<M> = (0..n)
        .map(|j| {
            let x = pw * fi[j];
            pw *= c;
            x
        })
        .collect();
    let conv = convolution(&a, &b);
    (0..n).map(|i| conv[n - 1 - i] * fi[i]).collect()
}

/// f(0), ..., f(n-1) が y の n-1 次以下の多項式の f(x)。O(n)。
pub fn lagrange_interpolate_iota<M: Modulus>(y: &[StaticModInt<M>], x: StaticModInt<M>) -> StaticModInt<M> {
    let n = y.len();
    if (x.val() as usize) < n {
        return y[x.val() as usize];
    }
    let (_, fi) = fact_table::<M>(n);
    let mut lp = vec![StaticModInt::raw(1); n + 1];
    let mut rp = vec![StaticModInt::raw(1); n + 1];
    for i in 0..n {
        lp[i + 1] = lp[i] * (x - StaticModInt::new(i));
    }
    for i in (0..n).rev() {
        rp[i] = rp[i + 1] * (x - StaticModInt::new(i));
    }
    (0..n).fold(StaticModInt::raw(0), |s, i| {
        let t = y[i] * fi[i] * fi[n - 1 - i] * lp[i] * rp[i + 1];
        if (n - 1 - i) & 1 == 1 { s - t } else { s + t }
    })
}

/// 部分積の木。T[i] は区間の ∏(1 - x_j t)(係数を逆順に持つ)。NTT が使えない法の多点評価と、補間に使う。
pub struct SubproductTree<M: Modulus> {
    m: usize,
    sz: usize,
    t: Vec<Fps<M>>,
}

impl<M: Modulus> SubproductTree<M> {
    pub fn new(x: &[StaticModInt<M>]) -> Self {
        let m = x.len();
        let sz = m.next_power_of_two();
        let one = StaticModInt::raw(1);
        let mut t: Vec<Fps<M>> = vec![vec![]; 2 * sz];
        for i in 0..sz {
            t[sz + i] = vec![one, if i < m { -x[i] } else { StaticModInt::raw(0) }];
        }
        for i in (1..sz).rev() {
            t[i] = convolution(&t[2 * i], &t[2 * i + 1]);
        }
        Self { m, sz, t }
    }

    /// ∏(1 - x_j t) の係数(低い次数から)。
    pub fn top(&self) -> &[StaticModInt<M>] {
        &self.t[1]
    }

    /// f(x_0), ..., f(x_{m-1})。割り算を使わず、middle product を木に沿って下ろす(転置原理)。
    pub fn evaluation(&self, f: &[StaticModInt<M>]) -> Fps<M> {
        let n = f.len();
        let zero = StaticModInt::raw(0);
        if n == 0 {
            return vec![zero; self.m];
        }
        let mut f = f.to_vec();
        f.resize(2 * n - 1, zero);
        let mut g: Vec<Fps<M>> = vec![vec![]; 2 * self.sz];
        let mut top = self.t[1].clone();
        top.resize(n, zero);
        g[1] = middle_product(&f, &fps_inv(&top));
        g[1].resize(self.sz, zero);
        for i in 1..self.sz {
            g[2 * i] = middle_product(&g[i], &self.t[2 * i + 1]);
            g[2 * i + 1] = middle_product(&g[i], &self.t[2 * i]);
        }
        (0..self.m).map(|i| g[self.sz + i][0]).collect()
    }

    /// f(x_i) = y_i となる m-1 次以下の多項式。x_i は相異なること。
    pub fn interpolation(&self, y: &[StaticModInt<M>]) -> Fps<M> {
        let m = self.m;
        assert_eq!(y.len(), m);
        // ∏(x - x_j) の微分を各 x_i で評価した値が、ラグランジュ基底の分母
        let a: Fps<M> = (0..m)
            .map(|i| self.t[1][m - i - 1] * StaticModInt::new(i + 1))
            .collect();
        let a = self.evaluation(&a);
        let zero = StaticModInt::raw(0);
        let mut t: Vec<Fps<M>> = vec![vec![]; 2 * self.sz];
        for i in 0..self.sz {
            t[self.sz + i] = vec![if i < m { y[i] / a[i] } else { zero }];
        }
        for i in (1..self.sz).rev() {
            t[i] = convolution(&t[2 * i], &self.t[2 * i + 1]);
            let tt = convolution(&t[2 * i + 1], &self.t[2 * i]);
            t[i].iter_mut().zip(&tt).for_each(|(x, &v)| *x += v);
        }
        t[1].truncate(m);
        t[1].reverse();
        std::mem::take(&mut t[1])
    }
}

/// NTT 済みの値のまま部分積の木を作り、転置した NTT で下ろす多点評価。
fn multipoint_evaluation_ntt<M: Modulus>(f: &[StaticModInt<M>], point: &[StaticModInt<M>]) -> Fps<M> {
    let zero = StaticModInt::<M>::raw(0);
    let one = StaticModInt::<M>::raw(1);
    let n = point.len().next_power_of_two();
    let k = n.trailing_zeros() as usize;
    let mut ff = vec![vec![zero; 2 * n]; k + 1];
    for (i, &p) in point.iter().enumerate() {
        ff[0][2 * i] = -p;
    }
    for d in 0..k {
        let b = 1 << d;
        let (lo, hi) = ff.split_at_mut(d + 1);
        let (cur, nxt) = (&mut lo[d], &mut hi[0]);
        let mut l = 0;
        while l < 2 * n {
            let mut f1 = cur[l..l + b].to_vec();
            let mut f2 = cur[l + 2 * b..l + 3 * b].to_vec();
            ntt_doubling(&mut f1);
            ntt_doubling(&mut f2);
            for i in 0..b {
                f1[i] += one;
                f2[i] += one;
            }
            for i in b..2 * b {
                f1[i] -= one;
                f2[i] -= one;
            }
            cur[l..l + 2 * b].copy_from_slice(&f1);
            cur[l + 2 * b..l + 4 * b].copy_from_slice(&f2);
            for i in 0..2 * b {
                nxt[l + i] = f1[i] * f2[i] - one;
            }
            l += 4 * b;
        }
    }
    let mut p = ff[k][..n].to_vec();
    ntt(&mut p, true);
    p.push(one);
    p.reverse();
    p.resize(f.len(), zero);
    let p = fps_inv(&p);
    let mut g = f.to_vec();
    g.resize(n + p.len() - 1, zero);
    let mut g = middle_product(&g, &p);
    g.reverse();
    transposed_ntt(&mut g, true);
    for d in (0..k).rev() {
        let b = 1 << d;
        let mut nxt = vec![zero; n];
        let mut l = 0;
        while l < n {
            let mut g1: Fps<M> = (0..2 * b).map(|i| g[l + i] * ff[d][2 * l + 2 * b + i]).collect();
            let mut g2: Fps<M> = (0..2 * b).map(|i| g[l + i] * ff[d][2 * l + i]).collect();
            transposed_ntt_doubling(&mut g1);
            transposed_ntt_doubling(&mut g2);
            nxt[l..l + b].copy_from_slice(&g1);
            nxt[l + b..l + 2 * b].copy_from_slice(&g2);
            l += 2 * b;
        }
        g = nxt;
    }
    g.truncate(point.len());
    g
}

/// f(x_0), ..., f(x_{m-1})。O(n log^2 n)。
pub fn multipoint_eval<M: Modulus>(f: &[StaticModInt<M>], x: &[StaticModInt<M>]) -> Fps<M> {
    if x.is_empty() {
        return vec![];
    }
    if f.is_empty() {
        return vec![StaticModInt::raw(0); x.len()];
    }
    if can_ntt::<M>() {
        return multipoint_evaluation_ntt(f, x);
    }
    SubproductTree::new(x).evaluation(f)
}

/// f(x_i) = y_i となる多項式。x_i は相異なること。O(n log^2 n)。
pub fn multipoint_interpolate<M: Modulus>(x: &[StaticModInt<M>], y: &[StaticModInt<M>]) -> Fps<M> {
    if x.is_empty() {
        return vec![];
    }
    SubproductTree::new(x).interpolation(y)
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;
    use ac_library::{Mod998244353, Mod1000000007};

    type Mi<M> = StaticModInt<M>;

    fn rand_poly<M: Modulus>(n: usize, dense: bool) -> Vec<Mi<M>> {
        (0..n)
            .map(|_| {
                if dense || rng(8) == 0 {
                    Mi::<M>::new(rng(M::VALUE as u64))
                } else {
                    Mi::<M>::raw(0)
                }
            })
            .collect()
    }

    fn mul_trunc<M: Modulus>(a: &[Mi<M>], b: &[Mi<M>], n: usize) -> Vec<Mi<M>> {
        let mut c = vec![Mi::<M>::raw(0); n];
        for i in 0..a.len().min(n) {
            if a[i].val() == 0 {
                continue;
            }
            for j in 0..b.len().min(n - i) {
                c[i + j] += a[i] * b[j];
            }
        }
        c
    }

    fn eval<M: Modulus>(f: &[Mi<M>], x: Mi<M>) -> Mi<M> {
        f.iter().rev().fold(Mi::<M>::raw(0), |s, &c| s * x + c)
    }

    fn run<M: Modulus>(n: usize, dense: bool) {
        let one = Mi::<M>::raw(1);
        let zero = Mi::<M>::raw(0);
        let mut f = rand_poly::<M>(n, dense);
        f[0] = Mi::<M>::new(1 + rng(10));
        let mut unit = vec![zero; n];
        unit[0] = one;
        assert_eq!(mul_trunc(&f, &fps_inv(&f), n), unit);
        // exp(log f) = f、log の微分 * f = f'
        f[0] = one;
        let lf = fps_log(&f);
        assert_eq!(fps_exp(&lf), f);
        let d = mul_trunc(&differentiate(&lf), &f, n - 1);
        assert_eq!(d, differentiate(&f));
        // exp の微分 = f' exp
        let mut h = rand_poly::<M>(n, dense);
        h[0] = zero;
        let e = fps_exp(&h);
        assert_eq!(differentiate(&e), mul_trunc(&differentiate(&h), &e, n - 1));
        // pow
        for k in [0u64, 1, 2, 3, 5] {
            let mut want = unit.clone();
            for _ in 0..k {
                want = mul_trunc(&want, &h, n);
            }
            assert_eq!(fps_pow(&h, k as usize), want);
            let mut want = unit.clone();
            for _ in 0..k {
                want = mul_trunc(&want, &f, n);
            }
            assert_eq!(fps_pow(&f, k as usize), want);
        }
        // div
        let g = rand_poly::<M>(n, dense);
        let mut den = rand_poly::<M>(n, dense);
        den[0] = Mi::<M>::new(1 + rng(10));
        assert_eq!(mul_trunc(&fps_div(&g, &den), &den, n), g);
    }

    fn run_poly<M: Modulus>(n: usize, m: usize) {
        let a = rand_poly::<M>(n, true);
        let mut b = rand_poly::<M>(m, true);
        *b.last_mut().unwrap() = Mi::<M>::new(1 + rng(5));
        let (q, r) = poly_divmod(&a, &b);
        assert!(r.len() < b.len());
        let mut back = if q.is_empty() {
            vec![]
        } else {
            mul_trunc(&q, &b, n.max(m))
        };
        back.resize(n.max(m), Mi::<M>::raw(0));
        r.iter().enumerate().for_each(|(i, &x)| back[i] += x);
        back.truncate(n);
        assert_eq!(back, a);
        let x = Mi::<M>::new(rng(1000));
        let c = Mi::<M>::new(rng(100));
        assert_eq!(eval(&poly_taylor_shift(&a, c), x), eval(&a, x + c));
        let ys: Vec<Mi<M>> = (0..m).map(|i| eval(&b, Mi::<M>::new(i))).collect();
        assert_eq!(
            lagrange_interpolate_iota(&ys, x + Mi::<M>::new(m)),
            eval(&b, x + Mi::<M>::new(m))
        );
        // 多点評価と補間
        let xs: Vec<Mi<M>> = (0..m).map(|i| Mi::<M>::new(i as u64 * 7 + rng(7))).collect();
        let vals = multipoint_eval(&a, &xs);
        assert_eq!(vals, xs.iter().map(|&x| eval(&a, x)).collect::<Vec<_>>());
        assert_eq!(SubproductTree::new(&xs).evaluation(&a), vals);
        let bv = multipoint_eval(&b, &xs);
        assert_eq!(multipoint_interpolate(&xs, &bv), b);
    }

    fn run_rational<M: Modulus>(dp: usize, dq: usize) {
        let p = rand_poly::<M>(dp, true);
        let mut q = rand_poly::<M>(dq, true);
        q[0] = Mi::<M>::new(1 + rng(5));
        let len = 300;
        let mut qq = q.clone();
        qq.resize(len, Mi::<M>::raw(0));
        let series = mul_trunc(&p, &fps_inv(&qq), len);
        for k in [0u64, 1, 2, 7, 50, 123, 299] {
            assert_eq!(
                coef_of_rational_fps(&p, &q, k as usize),
                series[k as usize],
                "{} {} {}",
                dp,
                dq,
                k
            );
        }
    }

    #[test]
    fn naive() {
        for n in [1, 2, 3, 17, 64, 100, 700] {
            run::<Mod998244353>(n, true);
            run::<Mod998244353>(n, false);
            run::<Mod1000000007>(n, n < 300);
        }
        run::<Mod1000000007>(4200, true);
        for (n, m) in [(1, 1), (5, 3), (3, 5), (40, 9), (300, 130), (200, 200)] {
            run_poly::<Mod998244353>(n, m);
            run_poly::<Mod1000000007>(n, m);
        }
        for (dp, dq) in [(0, 1), (1, 2), (3, 4), (9, 3), (5, 12), (30, 31), (20, 40)] {
            run_rational::<Mod998244353>(dp, dq);
            run_rational::<Mod1000000007>(dp, dq);
        }
    }
}
