//! 移植元: https://maspypy.github.io/library/poly/ntt.hpp
//! https://maspypy.github.io/library/poly/convolution.hpp
//! (convolution_naive, convolution_karatsuba)

use ac_library::modint::ButterflyCache;
use ac_library::{Modulus, StaticModInt};
use std::cell::RefCell;
use std::thread::LocalKey;

// region: Ntt
type Mi<M> = StaticModInt<M>;

/// (n, r): r は 1 の原始 2^n 乗根。NTT が使えない法は `None`。
pub fn ntt_info(m: u32) -> Option<(usize, u32)> {
    Some(match m {
        120586241 => (20, 74066978),
        167772161 => (25, 17),
        469762049 => (26, 30),
        754974721 => (24, 362),
        880803841 => (23, 211),
        943718401 => (22, 663003469),
        998244353 => (23, 31),
        1004535809 => (21, 582313106),
        1012924417 => (21, 368093570),
        1224736769 => (24, 1191450770),
        2013265921 => (27, 244035102),
        _ => return None,
    })
}

/// 法ごとの回転因子の表(生の値)。[root, iroot, rate2, irate2, rate3, irate3]
#[derive(Clone, Copy)]
struct NttTable {
    m: u32,
    t: [[u32; 30]; 6],
}

thread_local! {
    // 法ごとの表。garner で 3 つの法を交互に使っても作り直さないよう、法の数だけ持つ
    static NTT_TABLE: RefCell<Vec<NttTable>> = const { RefCell::new(Vec::new()) };
}

fn ntt_table<M: Modulus>() -> NttTable {
    NTT_TABLE.with(|c| {
        let mut c = c.borrow_mut();
        if let Some(&t) = c.iter().find(|t| t.m == M::VALUE) {
            return t;
        }
        let (rank2, r) = ntt_info(M::VALUE).expect("NTT が使えない法");
        let one = Mi::<M>::raw(1);
        let (mut root, mut iroot) = ([one; 30], [one; 30]);
        root[rank2] = Mi::<M>::raw(r);
        iroot[rank2] = root[rank2].inv();
        for i in (0..rank2).rev() {
            root[i] = root[i + 1] * root[i + 1];
            iroot[i] = iroot[i + 1] * iroot[i + 1];
        }
        let (mut rate2, mut irate2, mut rate3, mut irate3) = ([one; 30], [one; 30], [one; 30], [one; 30]);
        let (mut prod, mut iprod) = (one, one);
        for i in 0..=rank2 - 2 {
            rate2[i] = root[i + 2] * prod;
            irate2[i] = iroot[i + 2] * iprod;
            prod *= iroot[i + 2];
            iprod *= root[i + 2];
        }
        let (mut prod, mut iprod) = (one, one);
        for i in 0..=rank2 - 3 {
            rate3[i] = root[i + 3] * prod;
            irate3[i] = iroot[i + 3] * iprod;
            prod *= iroot[i + 3];
            iprod *= root[i + 3];
        }
        let raw = |a: [Mi<M>; 30]| a.map(|x| x.val());
        let t = NttTable {
            m: M::VALUE,
            t: [raw(root), raw(iroot), raw(rate2), raw(irate2), raw(rate3), raw(irate3)],
        };
        c.push(t);
        t
    })
}

/// 上位から下位へ分ける向きの butterfly(4 基数)。途中の値は u64 のまま足し引きし、剰余の回数を減らす。
fn butterfly_down<M: Modulus>(a: &mut [Mi<M>], imag: u32, rate2: &[u32; 30], rate3: &[u32; 30]) {
    let h = a.len().trailing_zeros() as usize;
    let md = M::VALUE as u64;
    let rw = |x: u64| Mi::<M>::raw((x % md) as u32);
    // s の次の回転因子の添字 = s の下位に並ぶ 1 の個数
    let idx = |s: usize| (!s).trailing_zeros() as usize;
    let mut len = 0;
    while len < h {
        if h - len == 1 {
            let p = 1 << (h - len - 1);
            let mut rot = 1u64;
            for s in 0..1usize << len {
                let off = s << (h - len);
                for i in 0..p {
                    let l = a[i + off].val() as u64;
                    let r = a[i + off + p].val() as u64 * rot % md;
                    a[i + off] = rw(l + r);
                    a[i + off + p] = rw(l + md - r);
                }
                rot = rot * rate2[idx(s)] as u64 % md;
            }
            len += 1;
        } else {
            let p = 1 << (h - len - 2);
            let (mut rot, imag) = (1u64, imag as u64);
            let mod2 = md * md;
            for s in 0..1usize << len {
                let rot2 = rot * rot % md;
                let rot3 = rot2 * rot % md;
                let off = s << (h - len);
                for i in 0..p {
                    let a0 = a[i + off].val() as u64;
                    let a1 = a[i + off + p].val() as u64 * rot;
                    let a2 = a[i + off + 2 * p].val() as u64 * rot2;
                    let a3 = a[i + off + 3 * p].val() as u64 * rot3;
                    let a1na3imag = (a1 + mod2 - a3) % md * imag;
                    let na2 = mod2 - a2;
                    a[i + off] = rw(a0 + a2 + a1 + a3);
                    a[i + off + p] = rw(a0 + a2 + (2 * mod2 - (a1 + a3)));
                    a[i + off + 2 * p] = rw(a0 + na2 + a1na3imag);
                    a[i + off + 3 * p] = rw(a0 + na2 + (mod2 - a1na3imag));
                }
                rot = rot * rate3[idx(s)] as u64 % md;
            }
            len += 2;
        }
    }
}

/// 下位から上位へまとめる向きの butterfly(4 基数)。
fn butterfly_up<M: Modulus>(a: &mut [Mi<M>], iimag: u32, irate2: &[u32; 30], irate3: &[u32; 30]) {
    let h = a.len().trailing_zeros() as usize;
    let md = M::VALUE as u64;
    let rw = |x: u64| Mi::<M>::raw((x % md) as u32);
    let idx = |s: usize| (!s).trailing_zeros() as usize;
    let mut len = h;
    while len > 0 {
        if len == 1 {
            let p = 1 << (h - len);
            let mut irot = 1u64;
            for s in 0..1usize << (len - 1) {
                let off = s << (h - len + 1);
                for i in 0..p {
                    let l = a[i + off].val() as u64;
                    let r = a[i + off + p].val() as u64;
                    a[i + off] = rw(l + r);
                    a[i + off + p] = rw((md + l - r) * irot);
                }
                irot = irot * irate2[idx(s)] as u64 % md;
            }
            len -= 1;
        } else {
            let p = 1 << (h - len);
            let (mut irot, iimag) = (1u64, iimag as u64);
            for s in 0..1usize << (len - 2) {
                let irot2 = irot * irot % md;
                let irot3 = irot2 * irot % md;
                let off = s << (h - len + 2);
                for i in 0..p {
                    let a0 = a[i + off].val() as u64;
                    let a1 = a[i + off + p].val() as u64;
                    let a2 = a[i + off + 2 * p].val() as u64;
                    let a3 = a[i + off + 3 * p].val() as u64;
                    let x = (md + a2 - a3) * iimag % md;
                    a[i + off] = rw(a0 + a1 + a2 + a3);
                    a[i + off + p] = rw((a0 + md - a1 + x) * irot);
                    a[i + off + 2 * p] = rw((a0 + a1 + 2 * md - a2 - a3) * irot2);
                    a[i + off + 3 * p] = rw((a0 + 2 * md - a1 - x) * irot3);
                }
                irot = irot * irate3[idx(s)] as u64 % md;
            }
            len -= 2;
        }
    }
}

fn scale_inv_len<M: Modulus>(a: &mut [Mi<M>]) {
    let coef = Mi::<M>::new(a.len()).inv();
    a.iter_mut().for_each(|x| *x *= coef);
}

/// 長さ 2^h の列をその場で NTT する(`inverse` なら逆変換で、1/n も掛ける)。
/// 変換後の並びはビット反転順(畳み込みには並べ替え不要)。
pub fn ntt<M: Modulus>(a: &mut [Mi<M>], inverse: bool) {
    if a.len() <= 1 {
        return;
    }
    assert!(a.len().is_power_of_two());
    let [root, iroot, rate2, irate2, rate3, irate3] = ntt_table::<M>().t;
    if !inverse {
        butterfly_down(a, root[2], &rate2, &rate3);
    } else {
        scale_inv_len(a);
        butterfly_up(a, iroot[2], &irate2, &irate3);
    }
}

/// NTT の転置(行列として転置した線形変換)。middle product や多点評価で使う。
pub fn transposed_ntt<M: Modulus>(a: &mut [Mi<M>], inverse: bool) {
    if a.len() <= 1 {
        return;
    }
    assert!(a.len().is_power_of_two());
    let [root, iroot, rate2, irate2, rate3, irate3] = ntt_table::<M>().t;
    if !inverse {
        butterfly_up(a, root[2], &rate2, &rate3);
    } else {
        scale_inv_len(a);
        butterfly_down(a, iroot[2], &irate2, &irate3);
    }
}

/// 長さ 2^k の NTT 済みの列を、長さ 2^{k+1} の NTT 済みの列に伸ばす(変換1回分で済む)。
pub fn ntt_doubling<M: Modulus>(a: &mut Vec<Mi<M>>) {
    let m = a.len();
    let root = ntt_table::<M>().t[0];
    let mut b = a.clone();
    ntt(&mut b, true);
    let zeta = Mi::<M>::raw(root[(2 * m).trailing_zeros() as usize]);
    let mut r = Mi::<M>::raw(1);
    for x in b.iter_mut() {
        *x *= r;
        r *= zeta;
    }
    ntt(&mut b, false);
    a.extend(b);
}

/// `ntt_doubling` の転置。長さ 2^{k+1} を 2^k に縮める。
pub fn transposed_ntt_doubling<M: Modulus>(a: &mut Vec<Mi<M>>) {
    let m = a.len() / 2;
    let root = ntt_table::<M>().t[0];
    let mut hi = a.split_off(m);
    transposed_ntt(&mut hi, false);
    let zeta = Mi::<M>::raw(root[(2 * m).trailing_zeros() as usize]);
    let mut r = Mi::<M>::raw(1);
    for x in hi.iter_mut() {
        *x *= r;
        r *= zeta;
    }
    transposed_ntt(&mut hi, true);
    a.iter_mut().zip(&hi).for_each(|(x, &y)| *x += y);
}

pub fn convolution_naive<M: Modulus>(a: &[Mi<M>], b: &[Mi<M>]) -> Vec<Mi<M>> {
    let (a, b) = if a.len() > b.len() { (b, a) } else { (a, b) };
    let (n, m) = (a.len(), b.len());
    if n == 0 {
        return vec![];
    }
    let md = M::VALUE as u64;
    let small = n <= 16 && M::VALUE < 1 << 30;
    (0..n + m - 1)
        .map(|k| {
            let (s, t) = (k.saturating_sub(m - 1), n.min(k + 1));
            if small {
                // 積 < 2^60 が 16 個までなら u64 に収まる
                Mi::<M>::raw(((s..t).map(|i| a[i].val() as u64 * b[k - i].val() as u64).sum::<u64>() % md) as u32)
            } else {
                Mi::<M>::raw(
                    ((s..t)
                        .map(|i| a[i].val() as u128 * b[k - i].val() as u128)
                        .sum::<u128>()
                        % md as u128) as u32,
                )
            }
        })
        .collect()
}

pub fn convolution_karatsuba<M: Modulus>(f: &[Mi<M>], g: &[Mi<M>]) -> Vec<Mi<M>> {
    if f.len().min(g.len()) <= 30 {
        return convolution_naive(f, g);
    }
    let n = f.len().max(g.len());
    let m = n.div_ceil(2);
    let split = |v: &[Mi<M>]| {
        if v.len() < m {
            (v.to_vec(), vec![])
        } else {
            (v[..m].to_vec(), v[m..].to_vec())
        }
    };
    let ((mut f1, f2), (mut g1, g2)) = (split(f), split(g));
    let a = convolution_karatsuba(&f1, &g1);
    let b = convolution_karatsuba(&f2, &g2);
    f2.iter().enumerate().for_each(|(i, &x)| f1[i] += x);
    g2.iter().enumerate().for_each(|(i, &x)| g1[i] += x);
    let mut c = convolution_karatsuba(&f1, &g1);
    let mut res = vec![Mi::<M>::raw(0); f.len() + g.len() - 1];
    for (i, &x) in a.iter().enumerate() {
        res[i] += x;
        c[i] -= x;
    }
    for (i, &x) in b.iter().enumerate() {
        res[2 * m + i] += x;
        c[i] -= x;
    }
    for (i, &x) in c.iter().enumerate() {
        if x.val() != 0 {
            res[m + i] += x;
        }
    }
    res
}

pub fn convolution_ntt<M: Modulus>(a: &[Mi<M>], b: &[Mi<M>]) -> Vec<Mi<M>> {
    let (n, m) = (a.len(), b.len());
    if n == 0 || m == 0 {
        return vec![];
    }
    let sz = (n + m - 1).next_power_of_two();
    // 長さがちょうど 2^k + 1 のとき、最後の1項だけ手で足して変換長を半分にする
    if n + m >= 3 && n + m - 3 <= sz / 2 {
        let (al, bl) = (a[n - 1], b[m - 1]);
        let (a, b) = (&a[..n - 1], &b[..m - 1]);
        let mut c = convolution(a, b);
        c.resize(n + m - 1, Mi::<M>::raw(0));
        c[n + m - 2] = al * bl;
        for (i, &x) in a.iter().enumerate() {
            c[i + b.len()] += x * bl;
        }
        for (i, &x) in b.iter().enumerate() {
            c[i + a.len()] += x * al;
        }
        return c;
    }
    let mut fa = a.to_vec();
    fa.resize(sz, Mi::<M>::raw(0));
    ntt(&mut fa, false);
    if a == b {
        fa.iter_mut().for_each(|x| *x *= *x);
    } else {
        let mut fb = b.to_vec();
        fb.resize(sz, Mi::<M>::raw(0));
        ntt(&mut fb, false);
        fa.iter_mut().zip(&fb).for_each(|(x, &y)| *x *= y);
    }
    ntt(&mut fa, true);
    fa.truncate(n + m - 1);
    fa
}

macro_rules! garner_modulus {
    ($($name:ident = $v:expr),*) => {$(
        #[derive(Copy, Clone, Eq, PartialEq)]
        pub(crate) enum $name {}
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
garner_modulus!(G0 = 167772161, G1 = 469762049, G2 = 754974721);

/// NTT が使えない法(1e9+7 など)の畳み込み。3つの NTT 素数で計算して CRT で戻す。
pub fn convolution_garner<M: Modulus>(a: &[Mi<M>], b: &[Mi<M>]) -> Vec<Mi<M>> {
    if a.is_empty() || b.is_empty() {
        return vec![];
    }
    fn conv<P: Modulus, M: Modulus>(a: &[Mi<M>], b: &[Mi<M>]) -> Vec<Mi<P>> {
        // 法ごとに変換をまとめて行う
        let f = |v: &[Mi<M>]| v.iter().map(|x| Mi::<P>::new(x.val())).collect::<Vec<_>>();
        convolution_ntt(&f(a), &f(b))
    }
    garner_crt3(&conv::<G0, M>(a, b), &conv::<G1, M>(a, b), &conv::<G2, M>(a, b))
}

/// middle product: c[i] = Σ_j b[j] a[i + j](i = 0..=|a| - |b|)。|a| >= |b|。
/// 畳み込みの「真ん中」だけを、長さ約 |a| の変換1組で求める。
pub fn middle_product<M: Modulus>(a: &[Mi<M>], b: &[Mi<M>]) -> Vec<Mi<M>> {
    assert!(a.len() >= b.len());
    let k = a.len() - b.len() + 1;
    if b.is_empty() {
        return vec![Mi::<M>::raw(0); k];
    }
    if b.len().min(k) <= 60 {
        return (0..k)
            .map(|i| b.iter().zip(&a[i..]).map(|(&x, &y)| x * y).sum())
            .collect();
    }
    if ntt_info(M::VALUE).is_none() {
        return middle_product_garner(a, b);
    }
    let n = 1usize << (2 * a.len() - 1).ilog2();
    let mut fa = vec![Mi::<M>::raw(0); n];
    let mut fb = vec![Mi::<M>::raw(0); n];
    fa[..a.len()].copy_from_slice(a);
    b.iter().rev().enumerate().for_each(|(i, &x)| fb[i] = x);
    ntt(&mut fa, false);
    ntt(&mut fb, false);
    fa.iter_mut().zip(&fb).for_each(|(x, &y)| *x *= y);
    ntt(&mut fa, true);
    fa[b.len() - 1..a.len()].to_vec()
}

fn garner_crt3<M: Modulus>(c0: &[Mi<G0>], c1: &[Mi<G1>], c2: &[Mi<G2>]) -> Vec<Mi<M>> {
    let (p0, p1, p2) = (G0::VALUE as u64, G1::VALUE as u64, G2::VALUE as u64);
    let inv01 = Mi::<G1>::new(p0).inv();
    let inv012 = (Mi::<G2>::new(p0) * Mi::<G2>::new(p1)).inv();
    let md = M::VALUE as u64;
    let p01_mod = p0 * p1 % md;
    (0..c0.len())
        .map(|i| {
            let x0 = c0[i].val() as u64;
            // x = x0 + p0 * k1 + p0 * p1 * k2
            let k1 = ((c1[i] - Mi::<G1>::new(x0)) * inv01).val() as u64;
            let x01 = x0 + p0 * k1;
            let k2 = ((c2[i] - Mi::<G2>::new(x01 % p2)) * inv012).val() as u64;
            Mi::<M>::new((x01 % md + p01_mod * k2 % md) % md)
        })
        .collect()
}

fn middle_product_garner<M: Modulus>(a: &[Mi<M>], b: &[Mi<M>]) -> Vec<Mi<M>> {
    fn mp<P: Modulus, M: Modulus>(a: &[Mi<M>], b: &[Mi<M>]) -> Vec<Mi<P>> {
        let f = |v: &[Mi<M>]| v.iter().map(|x| Mi::<P>::new(x.val())).collect::<Vec<_>>();
        middle_product(&f(a), &f(b))
    }
    garner_crt3(&mp::<G0, M>(a, b), &mp::<G1, M>(a, b), &mp::<G2, M>(a, b))
}

/// 畳み込み。小さければ素朴 / Karatsuba、NTT 素数なら NTT、そうでなければ 3 素数 + CRT。
pub fn convolution<M: Modulus>(a: &[Mi<M>], b: &[Mi<M>]) -> Vec<Mi<M>> {
    let (n, m) = (a.len(), b.len());
    if n == 0 || m == 0 {
        return vec![];
    }
    if ntt_info(M::VALUE).is_some() {
        if n.min(m) <= 50 {
            return convolution_karatsuba(a, b);
        }
        return convolution_ntt(a, b);
    }
    if n.min(m) <= 200 {
        return convolution_karatsuba(a, b);
    }
    convolution_garner(a, b)
}

/// 畳み込みの先頭 n 項(`convolution` して `truncate(n)` と同じ結果)。入力も先に n 項へ切るので、
/// 長さ n しか要らない場面(fps の積など)で全長の畳み込みを作らずに済む。$O(n \log n)$。
pub fn convolution_trunc<M: Modulus>(a: &[Mi<M>], b: &[Mi<M>], n: usize) -> Vec<Mi<M>> {
    let mut c = convolution(&a[..a.len().min(n)], &b[..b.len().min(n)]);
    c.truncate(n);
    c
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;
    use ac_library::{Mod998244353, Mod1000000007};

    fn check<M: Modulus>(n: usize, m: usize) {
        let a: Vec<Mi<M>> = (0..n).map(|_| Mi::<M>::new(rng(M::VALUE as u64))).collect();
        let b: Vec<Mi<M>> = (0..m).map(|_| Mi::<M>::new(rng(M::VALUE as u64))).collect();
        let mut want = vec![Mi::<M>::raw(0); (n + m).saturating_sub(1)];
        if n > 0 && m > 0 {
            for i in 0..n {
                for j in 0..m {
                    want[i + j] += a[i] * b[j];
                }
            }
        } else {
            want.clear();
        }
        assert_eq!(convolution(&a, &b), want);
        for t in [0, 1, n, m, n + m, n + m + 3] {
            assert_eq!(convolution_trunc(&a, &b, t), want[..t.min(want.len())], "t = {t}");
        }
        assert_eq!(convolution_karatsuba(&a, &b), want);
        if ntt_info(M::VALUE).is_some() {
            assert_eq!(convolution_ntt(&a, &b), want);
            assert_eq!(convolution(&a, &a).len(), (2 * n).saturating_sub(1));
        } else {
            assert_eq!(convolution_garner(&a, &b), want);
        }
    }

    #[test]
    fn naive() {
        for (n, m) in [
            (0, 3),
            (1, 1),
            (2, 3),
            (17, 16),
            (33, 32),
            (64, 65),
            (100, 300),
            (257, 257),
            (513, 200),
        ] {
            check::<Mod998244353>(n, m);
            check::<Mod1000000007>(n, m);
        }
        for _ in 0..30 {
            check::<Mod998244353>(rng(80) as usize, rng(80) as usize);
        }
        // middle product と ntt_doubling
        for (n, m) in [(5, 3), (200, 70), (300, 100), (129, 64)] {
            for which in 0..2 {
                fn run<M: Modulus>(n: usize, m: usize) {
                    let a: Vec<Mi<M>> = (0..n).map(|_| Mi::<M>::new(rng(1 << 30))).collect();
                    let b: Vec<Mi<M>> = (0..m).map(|_| Mi::<M>::new(rng(1 << 30))).collect();
                    let want: Vec<Mi<M>> = (0..=n - m).map(|i| (0..m).map(|j| b[j] * a[i + j]).sum()).collect();
                    assert_eq!(middle_product(&a, &b), want);
                }
                if which == 0 {
                    run::<Mod998244353>(n, m)
                } else {
                    run::<Mod1000000007>(n, m)
                }
            }
        }
        for h in 0..8 {
            let a: Vec<Mi<Mod998244353>> = (0..1 << h).map(|_| Mi::new(rng(998244353))).collect();
            let mut f = a.clone();
            ntt(&mut f, false);
            ntt_doubling(&mut f);
            let mut g = a.clone();
            g.resize(2 << h, Mi::raw(0));
            ntt(&mut g, false);
            assert_eq!(f, g);
            // 転置: <T x, y> = <x, T^t y>
            let x: Vec<Mi<Mod998244353>> = (0..1 << h).map(|_| Mi::new(rng(998244353))).collect();
            let y: Vec<Mi<Mod998244353>> = (0..1 << h).map(|_| Mi::new(rng(998244353))).collect();
            for inv in [false, true] {
                let (mut tx, mut ty) = (x.clone(), y.clone());
                ntt(&mut tx, inv);
                transposed_ntt(&mut ty, inv);
                let l: Mi<Mod998244353> = tx.iter().zip(&y).map(|(&p, &q)| p * q).sum();
                let r: Mi<Mod998244353> = x.iter().zip(&ty).map(|(&p, &q)| p * q).sum();
                assert_eq!(l, r);
            }
            let y2: Vec<Mi<Mod998244353>> = (0..2 << h).map(|_| Mi::new(rng(998244353))).collect();
            let mut dx = x.clone();
            ntt_doubling(&mut dx);
            let mut ty = y2.clone();
            transposed_ntt_doubling(&mut ty);
            let l: Mi<Mod998244353> = dx.iter().zip(&y2).map(|(&p, &q)| p * q).sum();
            let r: Mi<Mod998244353> = x.iter().zip(&ty).map(|(&p, &q)| p * q).sum();
            assert_eq!(l, r);
        }
        // 変換して戻すと元に戻る
        for h in 0..10 {
            let a: Vec<Mi<Mod998244353>> = (0..1 << h).map(|_| Mi::new(rng(998244353))).collect();
            let mut b = a.clone();
            ntt(&mut b, false);
            ntt(&mut b, true);
            assert_eq!(a, b);
        }
    }
}
