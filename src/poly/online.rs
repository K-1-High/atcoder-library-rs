//! 移植元: https://maspypy.github.io/library/poly/online/ の
//! online_convolution, online_convolution_garner, online_square, online_division, online_inv,
//! online_exp, online_exp_garner, online_log, online_pow

use crate::modint::misc::crt3;
use crate::poly::ntt::{G0, G1, G2, ntt};
use ac_library::{Modulus, StaticModInt};
use std::marker::PhantomData;

// region: OnlineConvolution requires=Ntt,Crt3
/// オンライン畳み込み。`query(f_i, g_i)` を i = 0, 1, ... の順に呼ぶと (fg)[i] を返す。
/// f_i, g_i を、それまでに返した値から決めてよい。全体で $O(N \log^2 N)$。NTT が使える法のみ。
pub struct OnlineConvolution<M: Modulus> {
    f: Vec<StaticModInt<M>>,
    g: Vec<StaticModInt<M>>,
    h: Vec<StaticModInt<M>>,
    fm: Vec<Vec<StaticModInt<M>>>,
    gm: Vec<Vec<StaticModInt<M>>>,
}

impl<M: Modulus> Default for OnlineConvolution<M> {
    fn default() -> Self {
        Self::new()
    }
}

impl<M: Modulus> OnlineConvolution<M> {
    pub fn new() -> Self {
        Self {
            f: vec![],
            g: vec![],
            h: vec![],
            fm: vec![],
            gm: vec![],
        }
    }

    /// これまでに与えた項の数。
    pub fn len(&self) -> usize {
        self.f.len()
    }

    pub fn is_empty(&self) -> bool {
        self.f.is_empty()
    }

    pub fn query(&mut self, f_i: StaticModInt<M>, g_i: StaticModInt<M>) -> StaticModInt<M> {
        let zero = StaticModInt::<M>::raw(0);
        let p = self.f.len();
        self.f.push(f_i);
        self.g.push(g_i);
        // p + 2 を割り切る最大の 2 冪 w ごとに、幅 w の最新の塊と、先頭 w 項の変換済みの値(fm, gm)の積を
        // 先の項 h[p..] へ足しておく。変換を使い回すので、1 項あたり償却 O(log^2 N) で済む
        let z = (p + 2).trailing_zeros() as usize;
        let w = 1usize << z;
        let (mut b0, s);
        if p + 2 == w {
            b0 = self.f.clone();
            b0.resize(2 * w, zero);
            ntt(&mut b0, false);
            self.fm.push(b0[..w].to_vec());
            let mut b1 = self.g.clone();
            b1.resize(2 * w, zero);
            ntt(&mut b1, false);
            self.gm.push(b1[..w].to_vec());
            b0.iter_mut().zip(&b1).for_each(|(x, &y)| *x *= y);
            s = w - 2;
            self.h.resize(2 * s + 2, zero);
        } else {
            b0 = self.f[p + 1 - w..].to_vec();
            b0.resize(2 * w, zero);
            ntt(&mut b0, false);
            b0.iter_mut().zip(&self.gm[z]).for_each(|(x, &y)| *x *= y);
            let mut b1 = self.g[p + 1 - w..].to_vec();
            b1.resize(2 * w, zero);
            ntt(&mut b1, false);
            for i in 0..2 * w {
                b0[i] += b1[i] * self.fm[z][i];
            }
            s = w - 1;
        }
        ntt(&mut b0, true);
        for i in 0..=s {
            self.h[p + i] += b0[s + i];
        }
        self.h[p]
    }
}

/// 任意の法のオンライン畳み込み。3 つの NTT 素数で計算して復元する。
pub struct OnlineConvolutionGarner<M: Modulus> {
    oc0: OnlineConvolution<G0>,
    oc1: OnlineConvolution<G1>,
    oc2: OnlineConvolution<G2>,
    _m: PhantomData<fn() -> M>,
}

impl<M: Modulus> Default for OnlineConvolutionGarner<M> {
    fn default() -> Self {
        Self::new()
    }
}

impl<M: Modulus> OnlineConvolutionGarner<M> {
    pub fn new() -> Self {
        Self {
            oc0: OnlineConvolution::new(),
            oc1: OnlineConvolution::new(),
            oc2: OnlineConvolution::new(),
            _m: PhantomData,
        }
    }

    pub fn query(&mut self, f_i: StaticModInt<M>, g_i: StaticModInt<M>) -> StaticModInt<M> {
        let (a, b) = (f_i.val(), g_i.val());
        let x0 = self.oc0.query(StaticModInt::new(a), StaticModInt::new(b)).val() as u64;
        let x1 = self.oc1.query(StaticModInt::new(a), StaticModInt::new(b)).val() as u64;
        let x2 = self.oc2.query(StaticModInt::new(a), StaticModInt::new(b)).val() as u64;
        let x = crt3::<167772161, 469762049, 754974721>(x0, x1, x2);
        StaticModInt::new((x % M::VALUE as u128) as u32)
    }
}

/// オンラインの二乗。`query(f_i)` で (f^2)[i]。畳み込み版の約半分の変換で済む。
pub struct OnlineSquare<M: Modulus> {
    f: Vec<StaticModInt<M>>,
    h: Vec<StaticModInt<M>>,
    fm: Vec<Vec<StaticModInt<M>>>,
}

impl<M: Modulus> Default for OnlineSquare<M> {
    fn default() -> Self {
        Self::new()
    }
}

impl<M: Modulus> OnlineSquare<M> {
    pub fn new() -> Self {
        Self {
            f: vec![],
            h: vec![],
            fm: vec![],
        }
    }

    pub fn query(&mut self, f_i: StaticModInt<M>) -> StaticModInt<M> {
        let zero = StaticModInt::<M>::raw(0);
        let p = self.f.len();
        self.f.push(f_i);
        let z = (p + 2).trailing_zeros() as usize;
        let w = 1usize << z;
        let (mut b0, s);
        if p + 2 == w {
            b0 = self.f.clone();
            b0.resize(2 * w, zero);
            ntt(&mut b0, false);
            self.fm.push(b0[..w].to_vec());
            b0.iter_mut().for_each(|x| *x *= *x);
            s = w - 2;
            self.h.resize(2 * s + 2, zero);
        } else {
            b0 = self.f[p + 1 - w..].to_vec();
            b0.resize(2 * w, zero);
            ntt(&mut b0, false);
            let two = StaticModInt::<M>::raw(2);
            b0.iter_mut().zip(&self.fm[z]).for_each(|(x, &y)| *x *= two * y);
            s = w - 1;
        }
        ntt(&mut b0, true);
        for i in 0..=s {
            self.h[p + i] += b0[s + i];
        }
        self.h[p]
    }
}
// endregion

// region: OnlineFps requires=OnlineConvolution
// 1, 2, ..., n の逆元を 1 つずつ伸ばす
fn online_inv_table<M: Modulus>(inv: &mut Vec<StaticModInt<M>>, n: usize) {
    if inv.is_empty() {
        inv.extend([StaticModInt::raw(0), StaticModInt::raw(1)]);
    }
    let p = M::VALUE as usize;
    while inv.len() <= n {
        let i = inv.len();
        let x = -inv[p % i] * StaticModInt::<M>::new(p / i);
        inv.push(x);
    }
}

/// オンラインの割り算。`query(f_i, g_i)` で (f/g)[i]。g[0] = 1 であること。
pub struct OnlineDivision<M: Modulus> {
    q: Vec<StaticModInt<M>>,
    x: OnlineConvolution<M>,
}

impl<M: Modulus> Default for OnlineDivision<M> {
    fn default() -> Self {
        Self::new()
    }
}

impl<M: Modulus> OnlineDivision<M> {
    pub fn new() -> Self {
        Self {
            q: vec![],
            x: OnlineConvolution::new(),
        }
    }

    pub fn query(&mut self, f_i: StaticModInt<M>, g_i: StaticModInt<M>) -> StaticModInt<M> {
        let i = self.q.len();
        let res = if i == 0 {
            assert!(g_i.val() == 1 % M::VALUE);
            f_i
        } else {
            f_i - self.x.query(self.q[i - 1], g_i)
        };
        self.q.push(res);
        res
    }
}

/// オンラインの逆元。`query(f_i)` で (1/f)[i]。f[0] = 1 であること。
pub struct OnlineInv<M: Modulus> {
    x: OnlineDivision<M>,
}

impl<M: Modulus> Default for OnlineInv<M> {
    fn default() -> Self {
        Self::new()
    }
}

impl<M: Modulus> OnlineInv<M> {
    pub fn new() -> Self {
        Self {
            x: OnlineDivision::new(),
        }
    }

    pub fn query(&mut self, f_i: StaticModInt<M>) -> StaticModInt<M> {
        let one = StaticModInt::<M>::raw(if self.x.q.is_empty() { 1 } else { 0 });
        self.x.query(one, f_i)
    }
}

/// オンラインの exp。`query(f_i)` で (exp f)[i]。f[0] = 0 であること。
pub struct OnlineExp<M: Modulus> {
    e: Vec<StaticModInt<M>>,
    inv: Vec<StaticModInt<M>>,
    x: OnlineConvolution<M>,
}

impl<M: Modulus> Default for OnlineExp<M> {
    fn default() -> Self {
        Self::new()
    }
}

impl<M: Modulus> OnlineExp<M> {
    pub fn new() -> Self {
        Self {
            e: vec![],
            inv: vec![],
            x: OnlineConvolution::new(),
        }
    }

    pub fn query(&mut self, f_i: StaticModInt<M>) -> StaticModInt<M> {
        let i = self.e.len();
        let res = if i == 0 {
            assert!(f_i.val() == 0);
            StaticModInt::raw(1)
        } else {
            online_inv_table(&mut self.inv, i);
            self.inv[i] * self.x.query(self.e[i - 1], f_i * StaticModInt::<M>::new(i))
        };
        self.e.push(res);
        res
    }
}

/// 任意の法のオンラインの exp。
pub struct OnlineExpGarner<M: Modulus> {
    e: Vec<StaticModInt<M>>,
    inv: Vec<StaticModInt<M>>,
    x: OnlineConvolutionGarner<M>,
}

impl<M: Modulus> Default for OnlineExpGarner<M> {
    fn default() -> Self {
        Self::new()
    }
}

impl<M: Modulus> OnlineExpGarner<M> {
    pub fn new() -> Self {
        Self {
            e: vec![],
            inv: vec![],
            x: OnlineConvolutionGarner::new(),
        }
    }

    pub fn query(&mut self, f_i: StaticModInt<M>) -> StaticModInt<M> {
        let i = self.e.len();
        let res = if i == 0 {
            assert!(f_i.val() == 0);
            StaticModInt::raw(1)
        } else {
            online_inv_table(&mut self.inv, i);
            self.inv[i] * self.x.query(self.e[i - 1], f_i * StaticModInt::<M>::new(i))
        };
        self.e.push(res);
        res
    }
}

/// オンラインの log。`query(f_i)` で (log f)[i]。f[0] = 1 であること。
pub struct OnlineLog<M: Modulus> {
    f: Vec<StaticModInt<M>>,
    inv: Vec<StaticModInt<M>>,
    x: OnlineDivision<M>,
}

impl<M: Modulus> Default for OnlineLog<M> {
    fn default() -> Self {
        Self::new()
    }
}

impl<M: Modulus> OnlineLog<M> {
    pub fn new() -> Self {
        Self {
            f: vec![],
            inv: vec![],
            x: OnlineDivision::new(),
        }
    }

    pub fn query(&mut self, f_i: StaticModInt<M>) -> StaticModInt<M> {
        let i = self.f.len();
        self.f.push(f_i);
        if i == 0 {
            assert!(f_i.val() == 1 % M::VALUE);
            return StaticModInt::raw(0);
        }
        online_inv_table(&mut self.inv, i);
        self.inv[i] * self.x.query(StaticModInt::<M>::new(i) * f_i, self.f[i - 1])
    }
}

/// オンラインの冪。`query(f_i)` で (f^K)[i]。f[0] = 1 であること(K は法の元)。
pub struct OnlinePow<M: Modulus> {
    f: Vec<StaticModInt<M>>,
    pw: Vec<StaticModInt<M>>,
    inv: Vec<StaticModInt<M>>,
    k: StaticModInt<M>,
    x: OnlineDivision<M>,
    y: OnlineConvolution<M>,
}

impl<M: Modulus> OnlinePow<M> {
    pub fn new(k: StaticModInt<M>) -> Self {
        Self {
            f: vec![],
            pw: vec![],
            inv: vec![],
            k,
            x: OnlineDivision::new(),
            y: OnlineConvolution::new(),
        }
    }

    pub fn query(&mut self, f_i: StaticModInt<M>) -> StaticModInt<M> {
        let i = self.f.len();
        self.f.push(f_i);
        let res = if i == 0 {
            assert!(f_i.val() == 1 % M::VALUE);
            f_i
        } else {
            online_inv_table(&mut self.inv, i);
            // g = f'/f、F' = K g F
            let g = self.x.query(f_i * StaticModInt::<M>::new(i), self.f[i - 1]);
            self.y.query(g, self.pw[i - 1]) * self.k * self.inv[i]
        };
        self.pw.push(res);
        res
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::poly::fps::{fps_exp, fps_inv, fps_log, fps_pow_1};
    use crate::poly::ntt::convolution_naive;
    use crate::random::rng;
    use ac_library::{Mod998244353, Mod1000000007};

    type Mint = StaticModInt<Mod998244353>;
    type Md = StaticModInt<Mod1000000007>;

    fn rv<M: Modulus>(n: usize) -> Vec<StaticModInt<M>> {
        (0..n).map(|_| StaticModInt::new(rng(M::VALUE as u64))).collect()
    }

    #[test]
    fn convolution_and_square() {
        for n in [1, 2, 3, 7, 8, 100, 300] {
            let (f, g) = (rv::<Mod998244353>(n), rv::<Mod998244353>(n));
            let h = convolution_naive(&f, &g);
            let h2 = convolution_naive(&f, &f);
            let (mut x, mut y) = (OnlineConvolution::new(), OnlineSquare::new());
            for i in 0..n {
                assert_eq!(x.query(f[i], g[i]), h[i]);
                assert_eq!(y.query(f[i]), h2[i]);
            }
            let (f, g) = (rv::<Mod1000000007>(n), rv::<Mod1000000007>(n));
            let h = convolution_naive(&f, &g);
            let mut x = OnlineConvolutionGarner::new();
            for i in 0..n {
                assert_eq!(x.query(f[i], g[i]), h[i]);
            }
        }
    }

    #[test]
    fn fps_operations() {
        for n in [1, 2, 5, 64, 200] {
            let mut f = rv::<Mod998244353>(n);
            f[0] = Mint::new(1);
            let g = rv::<Mod998244353>(n);
            let k = Mint::new(rng(998244353));
            let inv = fps_inv(&f);
            let mut div = convolution_naive(&g, &inv);
            div.truncate(n);
            let (lg, pw) = (fps_log(&f), fps_pow_1(&f, k));
            let (mut a, mut b, mut c, mut d) = (
                OnlineInv::new(),
                OnlineDivision::new(),
                OnlineLog::new(),
                OnlinePow::new(k),
            );
            for i in 0..n {
                assert_eq!(a.query(f[i]), inv[i]);
                assert_eq!(b.query(g[i], f[i]), div[i]);
                assert_eq!(c.query(f[i]), lg[i]);
                assert_eq!(d.query(f[i]), pw[i]);
            }
            let mut f = rv::<Mod998244353>(n);
            f[0] = Mint::new(0);
            let ex = fps_exp(&f);
            let mut e = OnlineExp::new();
            for i in 0..n {
                assert_eq!(e.query(f[i]), ex[i]);
            }
            let mut f = rv::<Mod1000000007>(n);
            f[0] = Md::new(0);
            let ex = fps_exp(&f);
            let mut e = OnlineExpGarner::new();
            for i in 0..n {
                assert_eq!(e.query(f[i]), ex[i]);
            }
        }
    }

    // 返ってきた値から次の入力を決める: f = 1 + x f^2(カタラン数)
    #[test]
    fn catalan_by_feedback() {
        let mut x = OnlineSquare::<Mod998244353>::new();
        let mut f = vec![Mint::new(1)];
        for i in 0..10 {
            let sq = x.query(f[i]);
            f.push(sq);
        }
        let want = [1u32, 1, 2, 5, 14, 42, 132, 429, 1430, 4862, 16796];
        assert_eq!(f.iter().map(|x| x.val()).collect::<Vec<_>>(), want);
    }
}
