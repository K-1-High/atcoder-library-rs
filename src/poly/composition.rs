//! 移植元: https://maspypy.github.io/library/poly/ の
//! power_projection, composition, compositional_inverse, schroder

use crate::modint::misc::crt3;
use crate::poly::fps::{fact_table, fps_div, fps_pow_1, poly_taylor_shift};
use crate::poly::ntt::{G0, G1, G2, convolution, ntt, ntt_info, transposed_ntt};
use ac_library::{Modulus, StaticModInt};

type Mi<M> = StaticModInt<M>;

// region: PowerProjection requires=Fps,Crt3
/// 1 の原始 2n 乗根の逆元 w について、w の冪をビット反転順に並べた表(長さ n)。
pub(crate) fn bitrev_weights<M: Modulus>(n: usize) -> Vec<Mi<M>> {
    let log = n.trailing_zeros();
    let (t, r) = ntt_info(M::VALUE).expect("NTT が使えない法");
    let dw = Mi::<M>::raw(r).inv().pow((1u64 << t) / (2 * n as u64));
    let mut w = vec![Mi::<M>::raw(1); n];
    let mut btr = vec![0usize; n];
    let mut cur = Mi::<M>::raw(1);
    for i in 0..n {
        if i > 0 {
            btr[i] = (btr[i >> 1] >> 1) + ((i & 1) << (log - 1));
        }
        w[btr[i]] = cur;
        cur *= dw;
    }
    w
}

fn garner3<M: Modulus>(a0: u32, a1: u32, a2: u32) -> Mi<M> {
    let x = crt3::<167772161, 469762049, 754974721>(a0 as u64, a1 as u64, a2 as u64);
    Mi::<M>::new((x % M::VALUE as u128) as u32)
}

// 絶対値が小さいほうの代表元で戻す(負の値が混ざる積に使う)
fn garner3_signed<M: Modulus>(a0: u32, a1: u32, a2: u32) -> Mi<M> {
    const K: u128 = 167772161 * 469762049 * 754974721;
    let x = crt3::<167772161, 469762049, 754974721>(a0 as u64, a1 as u64, a2 as u64);
    let y = K - x;
    let md = M::VALUE as u128;
    if x < y {
        Mi::<M>::new((x % md) as u32)
    } else {
        -Mi::<M>::new((y % md) as u32)
    }
}

// y 方向(幅 k)の NTT 済みの列を倍の長さに伸ばす。行 j の列 i は a[2nj + i]
fn pp_doubling_y<M: Modulus>(a: &mut [Mi<M>], n: usize, k: usize, z: Mi<M>, l: usize, r: usize, transposed: bool) {
    let mut f = vec![Mi::<M>::raw(0); k];
    for i in l..r {
        if !transposed {
            for j in 0..k {
                f[j] = a[2 * n * j + i];
            }
            ntt(&mut f, true);
            let mut c = Mi::<M>::raw(1);
            for x in f.iter_mut().skip(1) {
                c *= z;
                *x *= c;
            }
            ntt(&mut f, false);
            for j in 0..k {
                a[2 * n * (k + j) + i] = f[j];
            }
        } else {
            for j in 0..k {
                f[j] = a[2 * n * (k + j) + i];
            }
            transposed_ntt(&mut f, false);
            let mut c = Mi::<M>::raw(1);
            for x in f.iter_mut().skip(1) {
                c *= z;
                *x *= c;
            }
            transposed_ntt(&mut f, true);
            for j in 0..k {
                a[2 * n * j + i] += f[j];
            }
        }
    }
}

fn pp_fft_x<M: Modulus>(a: &mut [Mi<M>], n: usize, l: usize, r: usize, transposed: bool) {
    for j in l..r {
        let row = &mut a[2 * n * j..2 * n * (j + 1)];
        if !transposed {
            ntt(row, false);
        } else {
            transposed_ntt(row, false);
        }
    }
}

// f(0) = 0 の power projection。wt と f を 2 変数 (x, y) の分子・分母 P(x, y) / (1 - y f(x)) とみなし、
// Bostan-Mori を x について回す。段ごとに x の長さ n が半分になる代わりに y の幅 k が倍になるので、
// 配列全体の大きさは変わらず、全体で O(n log^2 n) で済む。
fn power_projection_0_ntt<M: Modulus>(wt: &[Mi<M>], f: &[Mi<M>], m: usize) -> Vec<Mi<M>> {
    let zero = Mi::<M>::raw(0);
    let one = Mi::<M>::raw(1);
    let mut n = f.len().next_power_of_two();
    let mut q: Vec<Mi<M>> = f.iter().map(|&x| -x).collect();
    let mut p = wt.to_vec();
    p.resize(n, zero);
    p.reverse();
    p.resize(4 * n, zero);
    q.resize(4 * n, zero);
    let w = bitrev_weights::<M>(n);
    let mut k = 1;
    while n > 1 {
        let z = w[k / 2].inv();
        if n <= k {
            pp_doubling_y(&mut p, n, k, z, 0, n, false);
            pp_doubling_y(&mut q, n, k, z, 1, n, false);
            pp_fft_x(&mut p, n, 0, 2 * k, false);
            pp_fft_x(&mut q, n, 0, 2 * k, false);
        } else {
            pp_fft_x(&mut p, n, 0, k, false);
            pp_fft_x(&mut q, n, 0, k, false);
            pp_doubling_y(&mut p, n, k, z, 0, 2 * n, false);
            pp_doubling_y(&mut q, n, k, z, 0, 2 * n, false);
        }
        q[..2 * n * k].iter_mut().for_each(|x| *x += one);
        q[2 * n * k..4 * n * k].iter_mut().for_each(|x| *x -= one);
        let (mut ff, mut gg) = (vec![zero; n], vec![zero; n]);
        for j in 0..2 * k {
            {
                let (pr, qr) = (&p[2 * n * j..2 * n * (j + 1)], &q[2 * n * j..2 * n * (j + 1)]);
                for i in 0..n {
                    ff[i] = w[i] * (pr[2 * i] * qr[2 * i + 1] - pr[2 * i + 1] * qr[2 * i]);
                    gg[i] = qr[2 * i] * qr[2 * i + 1];
                }
            }
            ntt(&mut ff, true);
            ntt(&mut gg, true);
            ff[n / 2..].fill(zero);
            gg[n / 2..].fill(zero);
            p[n * j..n * (j + 1)].copy_from_slice(&ff);
            q[n * j..n * (j + 1)].copy_from_slice(&gg);
        }
        p[2 * n * k..].fill(zero);
        q[2 * n * k..].fill(zero);
        for j in 0..4 * k {
            q[n * j] = zero;
        }
        n /= 2;
        k *= 2;
    }
    for i in 0..k {
        p[i] = p[2 * i];
    }
    p.truncate(k);
    let c = Mi::<M>::new(k).inv();
    p.iter_mut().for_each(|x| *x *= c);
    ntt(&mut p, true);
    p.reverse();
    p.resize(m + 1, zero);
    p
}

// 1 つの NTT 素数での 1 段ぶん
fn pp_garner_step<P: Modulus, M: Modulus>(p: &[Mi<M>], q: &[Mi<M>], w: &[Mi<P>]) -> (Vec<Mi<P>>, Vec<Mi<P>>) {
    let h = p.len();
    let zero = Mi::<P>::raw(0);
    let mut p0: Vec<Mi<P>> = p.iter().map(|x| Mi::<P>::new(x.val())).collect();
    let mut q0: Vec<Mi<P>> = q.iter().map(|x| Mi::<P>::new(x.val())).collect();
    p0.resize(2 * h, zero);
    q0.resize(2 * h, zero);
    q0[h] = Mi::<P>::raw(1);
    ntt(&mut p0, false);
    ntt(&mut q0, false);
    let inv2 = Mi::<P>::raw(2).inv();
    for i in 0..h {
        p0[i] = inv2 * w[i] * (p0[2 * i] * q0[2 * i + 1] - p0[2 * i + 1] * q0[2 * i]);
        q0[i] = q0[2 * i] * q0[2 * i + 1];
    }
    p0.truncate(h);
    q0.truncate(h);
    ntt(&mut p0, true);
    ntt(&mut q0, true);
    (p0, q0)
}

fn power_projection_0_garner<M: Modulus>(wt: &[Mi<M>], f: &[Mi<M>], m: usize) -> Vec<Mi<M>> {
    let zero = Mi::<M>::raw(0);
    let mut n = f.len().next_power_of_two();
    let mut p = wt.to_vec();
    p.resize(n, zero);
    p.reverse();
    p.resize(2 * n, zero);
    let mut q: Vec<Mi<M>> = f.iter().map(|&x| -x).collect();
    q.resize(2 * n, zero);
    let (w0, w1, w2) = (
        bitrev_weights::<G0>(2 * n),
        bitrev_weights::<G1>(2 * n),
        bitrev_weights::<G2>(2 * n),
    );
    let mut k = 1;
    while n > 1 {
        let (p0, q0) = pp_garner_step(&p, &q, &w0);
        let (p1, q1) = pp_garner_step(&p, &q, &w1);
        let (p2, q2) = pp_garner_step(&p, &q, &w2);
        p.fill(zero);
        q.fill(zero);
        for j in 0..2 * k {
            for i in 0..n / 2 {
                let t = n * j + i;
                p[t] = garner3_signed(p0[t].val(), p1[t].val(), p2[t].val());
                q[t] = garner3_signed(q0[t].val(), q1[t].val(), q2[t].val());
            }
        }
        q[0] = zero;
        n /= 2;
        k *= 2;
    }
    let mut res: Vec<Mi<M>> = (0..k).map(|i| p[2 * i]).collect();
    res.reverse();
    res.resize(m + 1, zero);
    res
}

/// Σ_j wt[j] [x^j] f(x)^i を i = 0, 1, ..., m について。wt と f は同じ長さ n。$O(n \log^2 n)$。
/// f[0] != 0 のときは m が法より小さいこと(階乗の逆元を使う)。
pub fn power_projection<M: Modulus>(wt: &[Mi<M>], f: &[Mi<M>], m: usize) -> Vec<Mi<M>> {
    assert_eq!(wt.len(), f.len());
    let zero = Mi::<M>::raw(0);
    if f.is_empty() {
        return vec![zero; m + 1];
    }
    if f[0] != zero {
        let c = f[0];
        let mut f = f.to_vec();
        f[0] = zero;
        let mut a = power_projection(wt, &f, m);
        let (fact, ifact) = fact_table::<M>(m);
        let mut b = vec![zero; m + 1];
        let mut pw = Mi::<M>::raw(1);
        for i in 0..=m {
            a[i] *= ifact[i];
            b[i] = pw * ifact[i];
            pw *= c;
        }
        let mut a = convolution(&a, &b);
        a.truncate(m + 1);
        a.iter_mut().zip(&fact).for_each(|(x, &y)| *x *= y);
        return a;
    }
    if ntt_info(M::VALUE).is_some() {
        power_projection_0_ntt(wt, f, m)
    } else {
        power_projection_0_garner(wt, f, m)
    }
}
// endregion

// region: Composition requires=PowerProjection
fn composition_ntt_rec<M: Modulus>(n: usize, k: usize, q: &mut [Mi<M>], f: &mut [Mi<M>], w: &[Mi<M>]) -> Vec<Mi<M>> {
    let zero = Mi::<M>::raw(0);
    let one = Mi::<M>::raw(1);
    if n == 1 {
        f.reverse();
        transposed_ntt(f, true);
        let c = Mi::<M>::new(k).inv();
        let mut p = vec![zero; 4 * k];
        for i in 0..k {
            p[2 * i] = f[i] * c;
        }
        return p;
    }
    let z = w[k / 2].inv();
    if n <= k {
        pp_doubling_y(q, n, k, z, 1, n, false);
        pp_fft_x(q, n, 0, 2 * k, false);
    } else {
        pp_fft_x(q, n, 0, k, false);
        pp_doubling_y(q, n, k, z, 0, 2 * n, false);
    }
    q[..2 * n * k].iter_mut().for_each(|x| *x += one);
    q[2 * n * k..4 * n * k].iter_mut().for_each(|x| *x -= one);
    let mut nxt_q = vec![zero; 4 * n * k];
    let mut g = vec![zero; n];
    for j in 0..2 * k {
        let row = &q[2 * n * j..2 * n * (j + 1)];
        for i in 0..n {
            g[i] = row[2 * i] * row[2 * i + 1];
        }
        ntt(&mut g, true);
        nxt_q[n * j..n * j + n / 2].copy_from_slice(&g[..n / 2]);
    }
    for j in 0..4 * k {
        nxt_q[n * j] = zero;
    }
    let mut p = composition_ntt_rec(n / 2, k * 2, &mut nxt_q, f, w);
    let mut t = vec![zero; n];
    for j in (0..2 * k).rev() {
        t[..n / 2].copy_from_slice(&p[n * j..n * j + n / 2]);
        t[n / 2..].fill(zero);
        transposed_ntt(&mut t, true);
        let row = &q[2 * n * j..2 * n * (j + 1)];
        for i in 0..n {
            let x = t[i] * w[i];
            p[2 * n * j + 2 * i] = row[2 * i + 1] * x;
            p[2 * n * j + 2 * i + 1] = -row[2 * i] * x;
        }
    }
    if n <= k {
        pp_fft_x(&mut p, n, 0, 2 * k, true);
        pp_doubling_y(&mut p, n, k, z, 0, n, true);
    } else {
        pp_doubling_y(&mut p, n, k, z, 0, 2 * n, true);
        pp_fft_x(&mut p, n, 0, k, true);
    }
    p
}

fn composition_0_ntt<M: Modulus>(f: &[Mi<M>], g: &[Mi<M>]) -> Vec<Mi<M>> {
    let zero = Mi::<M>::raw(0);
    let n0 = f.len();
    let n = n0.next_power_of_two();
    let mut f = f.to_vec();
    f.resize(n, zero);
    let w = bitrev_weights::<M>(n);
    let mut q = vec![zero; 4 * n];
    for i in 0..n0 {
        q[i] = -g[i];
    }
    let mut p = composition_ntt_rec(n, 1, &mut q, &mut f, &w);
    p.truncate(n);
    p.reverse();
    p.truncate(n0);
    p
}

// Q(x, y) Q(-x, y) を 1 つの素数で。R = Q(-x, y) の NTT も返す(戻りの転置積で使う)
fn cg_forward<P: Modulus, M: Modulus>(q: &[Mi<M>]) -> (Vec<Mi<P>>, Vec<Mi<P>>) {
    let h = q.len();
    let zero = Mi::<P>::raw(0);
    let mut q0 = vec![zero; 2 * h];
    let mut r0 = vec![zero; 2 * h];
    // 奇数次の符号は元の法で反転する(整数として非負のまま畳み込む)
    for i in 0..h {
        q0[i] = Mi::<P>::new(q[i].val());
        r0[i] = if i % 2 == 0 { q0[i] } else { Mi::<P>::new((-q[i]).val()) };
    }
    ntt(&mut q0, false);
    ntt(&mut r0, false);
    q0.iter_mut().zip(&r0).for_each(|(x, &y)| *x *= y);
    ntt(&mut q0, true);
    (q0, r0)
}

fn cg_backward<P: Modulus, M: Modulus>(pq: &[Mi<M>], r0: &[Mi<P>]) -> Vec<Mi<P>> {
    let mut p0: Vec<Mi<P>> = pq.iter().map(|x| Mi::<P>::new(x.val())).collect();
    transposed_ntt(&mut p0, true);
    p0.iter_mut().zip(r0).for_each(|(x, &y)| *x *= y);
    transposed_ntt(&mut p0, false);
    p0
}

fn composition_garner_rec<M: Modulus>(n: usize, k: usize, q: Vec<Mi<M>>, f: &mut [Mi<M>]) -> Vec<Mi<M>> {
    let zero = Mi::<M>::raw(0);
    if n == 1 {
        let mut p = vec![zero; 2 * k];
        f.reverse();
        for i in 0..k {
            p[2 * i] = f[i];
        }
        return p;
    }
    let h = 2 * n * k;
    let (a0, r0) = cg_forward::<G0, M>(&q);
    let (a1, r1) = cg_forward::<G1, M>(&q);
    let (a2, r2) = cg_forward::<G2, M>(&q);
    let mut qq: Vec<Mi<M>> = (0..2 * h)
        .map(|i| garner3(a0[i].val(), a1[i].val(), a2[i].val()))
        .collect();
    drop((a0, a1, a2));
    for i in (0..h).step_by(2) {
        qq[h + i] += q[i] + q[i];
    }
    let mut nxt_q = vec![zero; h];
    for j in 0..2 * k {
        for i in 0..n / 2 {
            nxt_q[n * j + i] = qq[2 * n * j + 2 * i];
        }
    }
    drop((qq, q));
    let nxt_p = composition_garner_rec(n / 2, k * 2, nxt_q, f);
    let mut pq = vec![zero; 2 * h];
    for j in 0..2 * k {
        for i in 0..n / 2 {
            pq[2 * n * j + 2 * i + 1] += nxt_p[n * j + i];
        }
    }
    let mut p = pq[h..].to_vec();
    let (b0, b1, b2) = (cg_backward(&pq, &r0), cg_backward(&pq, &r1), cg_backward(&pq, &r2));
    for i in 0..h {
        p[i] += garner3::<M>(b0[i].val(), b1[i].val(), b2[i].val());
    }
    p
}

fn composition_0_garner<M: Modulus>(f: &[Mi<M>], g: &[Mi<M>]) -> Vec<Mi<M>> {
    let zero = Mi::<M>::raw(0);
    let n0 = f.len();
    let n = n0.next_power_of_two();
    let mut f = f.to_vec();
    f.resize(n, zero);
    let mut q = vec![zero; 2 * n];
    for i in 0..n0 {
        q[i] = -g[i];
    }
    let mut p = composition_garner_rec(n, 1, q, &mut f);
    p.truncate(n);
    p.reverse();
    p.truncate(n0);
    p
}

/// 合成 f(g(x)) mod x^n(f, g は同じ長さ n)。$O(n \log^2 n)$(Kinoshita–Li)。
pub fn composition<M: Modulus>(f: &[Mi<M>], g: &[Mi<M>]) -> Vec<Mi<M>> {
    assert_eq!(f.len(), g.len());
    if f.is_empty() {
        return vec![];
    }
    let zero = Mi::<M>::raw(0);
    let (mut f, mut g) = (f.to_vec(), g.to_vec());
    // [x^0] g = 0 に帰着する
    if g[0] != zero {
        f = poly_taylor_shift(&f, g[0]);
        g[0] = zero;
    }
    if ntt_info(M::VALUE).is_some() {
        composition_0_ntt(&f, &g)
    } else {
        composition_0_garner(&f, &g)
    }
}
// endregion

// region: CompositionalInverse requires=PowerProjection
/// 合成逆 g(f(g(x)) = x)を f と同じ長さで。f[0] = 0、f[1] != 0。$O(n \log^2 n)$。
/// 長さ - 1 が法の倍数でないこと。
pub fn compositional_inverse<M: Modulus>(f: &[Mi<M>]) -> Vec<Mi<M>> {
    if f.is_empty() {
        return vec![];
    }
    let zero = Mi::<M>::raw(0);
    assert!(f[0] == zero);
    let n = f.len() - 1;
    if n == 0 {
        return f.to_vec();
    }
    assert!(f[1] != zero);
    let ic = f[1].inv();
    let f: Vec<Mi<M>> = f.iter().map(|&x| x * ic).collect();
    let mut wt = vec![zero; n + 1];
    wt[n] = Mi::<M>::raw(1);
    let a = power_projection(&wt, &f, n);
    let mn = Mi::<M>::new(n);
    let mut g = vec![zero; n];
    for i in 1..=n {
        g[n - i] = mn * a[i] / Mi::<M>::new(i);
    }
    let mut g = fps_pow_1(&g, -mn.inv());
    g.insert(0, zero);
    let mut pw = Mi::<M>::raw(1);
    for x in g.iter_mut() {
        *x *= pw;
        pw *= ic;
    }
    g
}

/// 合成逆をニュートン法で。`comp_f(g)` = F(g(x))、`comp_df(g)` = F'(g(x)) を(g と同じ長さで)返す関数を渡す。
/// F の形から合成が速く計算できるときに使う。計算量は合成とほぼ同じ。
pub fn compositional_inverse_by<M: Modulus>(
    f: &[Mi<M>],
    mut comp_f: impl FnMut(&[Mi<M>]) -> Vec<Mi<M>>,
    mut comp_df: impl FnMut(&[Mi<M>]) -> Vec<Mi<M>>,
) -> Vec<Mi<M>> {
    let n_all = f.len();
    let zero = Mi::<M>::raw(0);
    assert!(n_all == 0 || f[0] == zero);
    assert!(n_all <= 1 || f[1] != zero);
    if n_all <= 1 {
        return f.to_vec();
    }
    let mut g = vec![zero, f[1].inv()];
    while g.len() < n_all {
        let n = g.len();
        // G := G - (F(G) - x) / F'(G)
        let g2 = comp_df(&g);
        g.resize(2 * n, zero);
        let g1 = comp_f(&g);
        let g1 = fps_div(&g1[n..], &g2);
        for i in 0..n {
            g[n + i] -= g1[i];
        }
    }
    g.truncate(n_all);
    g
}
// endregion

// region: Schroder requires=Composition,CompositionalInverse
/// シュレーダーの関数方程式。F(0) = 0、a = [x^1] F、a^i != a(2 <= i < N)のとき、
/// 互いに合成逆な G, H で G(F(x)) = a G(x)、F(H(x)) = H(a x) となるものを作る。
/// F の K 回合成が H(a^K G(x)) で求まる。https://yukicoder.me/problems/no/3621
pub struct Schroder<M: Modulus> {
    pub g: Vec<Mi<M>>,
    pub h: Vec<Mi<M>>,
    pub a: Mi<M>,
}

impl<M: Modulus> Schroder<M> {
    pub fn new(f: &[Mi<M>]) -> Self {
        let n = f.len();
        let zero = Mi::<M>::raw(0);
        let one = Mi::<M>::raw(1);
        let a = if n <= 1 { one } else { f[1] };
        let mut pw = vec![one; n + 1];
        for i in 0..n {
            pw[i + 1] = pw[i] * a;
        }
        let mut h = vec![zero, one];
        while h.len() < n {
            let m = h.len();
            let mm = (2 * m - 1).min(n);
            h.resize(mm, zero);
            let e = composition(&f[..mm], &h);
            let den: Vec<Mi<M>> = (0..mm - m).map(|i| h[i + 1] * pw[i] * Mi::<M>::new(i + 1)).collect();
            let mut e = fps_div(&e[m..mm], &den);
            for i in 0..mm - m {
                e[i] /= pw[m + i] - a;
            }
            let dh: Vec<Mi<M>> = (0..mm - m).map(|i| h[i + 1] * Mi::<M>::new(i + 1)).collect();
            let e = convolution(&e, &dh);
            h[m..mm].copy_from_slice(&e[..mm - m]);
        }
        h.truncate(n);
        let g = compositional_inverse(&h);
        Self { g, h, a }
    }

    /// F の K 回合成。
    pub fn iterated_composition(&self, k: usize) -> Vec<Mi<M>> {
        let k = k as u64;
        let c = self.a.pow(k);
        let g: Vec<Mi<M>> = self.g.iter().map(|&x| x * c).collect();
        composition(&self.h, &g)
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::poly::ntt::convolution_naive;
    use crate::random::rng;
    use ac_library::{Mod998244353, Mod1000000007};

    fn rv<M: Modulus>(n: usize) -> Vec<Mi<M>> {
        (0..n).map(|_| Mi::<M>::new(rng(M::VALUE as u64))).collect()
    }

    // f(g(x)) mod x^n を素朴に
    fn compose<M: Modulus>(f: &[Mi<M>], g: &[Mi<M>]) -> Vec<Mi<M>> {
        let n = f.len();
        let mut res = vec![Mi::<M>::raw(0); n];
        if n == 0 {
            return res;
        }
        let mut pw = vec![Mi::<M>::raw(0); n];
        pw[0] = Mi::<M>::raw(1);
        for &c in f {
            for i in 0..n {
                res[i] += c * pw[i];
            }
            pw = convolution_naive(&pw, g);
            pw.truncate(n);
        }
        res
    }

    fn check<M: Modulus>() {
        for n in (0..20).chain([31, 32, 33, 70]) {
            for zero_const in [true, false] {
                let (wt, f) = (rv::<M>(n), rv::<M>(n));
                let mut g = rv::<M>(n);
                if zero_const && n > 0 {
                    g[0] = Mi::<M>::raw(0);
                }
                assert_eq!(composition(&f, &g), compose(&f, &g), "n = {n} zc = {zero_const}");
                let m = rng(40) as usize;
                let got = power_projection(&wt, &g, m);
                let mut pw = vec![Mi::<M>::raw(0); n];
                if n > 0 {
                    pw[0] = Mi::<M>::raw(1);
                }
                for i in 0..=m {
                    let want = (0..n).fold(Mi::<M>::raw(0), |s, j| s + wt[j] * pw[j]);
                    assert_eq!(got[i], want, "n = {n}, i = {i}");
                    if n > 0 {
                        pw = convolution_naive(&pw, &g);
                        pw.truncate(n);
                    }
                }
            }
            let mut f = rv::<M>(n);
            if n > 0 {
                f[0] = Mi::<M>::raw(0);
            }
            if n > 1 && f[1].val() == 0 {
                f[1] = Mi::<M>::raw(1);
            }
            let g = compositional_inverse(&f);
            let mut id = vec![Mi::<M>::raw(0); n];
            if n > 1 {
                id[1] = Mi::<M>::raw(1);
            }
            assert_eq!(compose(&f, &g), id, "n = {n}");
            let df: Vec<Mi<M>> = (0..n)
                .map(|i| {
                    if i + 1 < n {
                        f[i + 1] * Mi::<M>::new(i + 1)
                    } else {
                        Mi::<M>::raw(0)
                    }
                })
                .collect();
            let g2 = compositional_inverse_by(
                &f,
                |g| {
                    let mut ff = f.clone();
                    ff.resize(g.len(), Mi::<M>::raw(0));
                    ff.truncate(g.len());
                    compose(&ff, g)
                },
                |g| {
                    let mut d = df.clone();
                    d.resize(g.len(), Mi::<M>::raw(0));
                    d.truncate(g.len());
                    compose(&d, g)
                },
            );
            assert_eq!(g2, g, "n = {n}");
        }
    }

    #[test]
    fn composition_and_power_projection() {
        check::<Mod998244353>();
        check::<Mod1000000007>();
    }

    fn check_schroder<M: Modulus>() {
        for n in 0..30 {
            let mut f = rv::<M>(n);
            if n > 0 {
                f[0] = Mi::<M>::raw(0);
            }
            if n > 1 {
                f[1] = Mi::<M>::new(2 + rng(1000));
            }
            let s = Schroder::new(&f);
            let mut cur = vec![Mi::<M>::raw(0); n];
            if n > 1 {
                cur[1] = Mi::<M>::raw(1);
            }
            for k in 0..5 {
                assert_eq!(s.iterated_composition(k), cur, "n = {n}, k = {k}");
                cur = compose(&f, &cur);
            }
        }
    }

    #[test]
    fn schroder() {
        check_schroder::<Mod998244353>();
        check_schroder::<Mod1000000007>();
    }
}
