//! 移植元: https://maspypy.github.io/library/poly/ の
//! lagrange_interpolate_iota(複数点), prefix_product_of_poly, typical_divide_conquer,
//! multipoint_evaluation_for_prefix_product, multipoint(等比数列上の評価・補間), coef_of_rational_fps_2d,
//! fft, convolution_fft, multivar_convolution, multivar_convolution_cyclic, slice_rational_fps

use crate::ds::sliding_window_aggregation::Swag;
use crate::linalg::matrix::matrix_mul;
use crate::modint::binomial::primitive_root;
use crate::modint::linear::all_inverse;
use crate::poly::composition::bitrev_weights;
use crate::poly::fps::{fact_table, fps_div, fps_inv, lagrange_interpolate_iota, poly_divmod};
use crate::poly::misc::convolution_all;
use crate::poly::ntt::{convolution, middle_product, ntt, ntt_info, transposed_ntt};
use ac_library::{Modulus, Monoid, StaticModInt};
use std::cell::RefCell;
use std::marker::PhantomData;
use std::ops::{Add, Mul, Sub};

type Mi<M> = StaticModInt<M>;

// region: LagrangeInterpolateIotaMulti requires=Fps,Swag
struct IotaMul<M>(PhantomData<fn() -> M>);
impl<M: Modulus> Monoid for IotaMul<M> {
    type S = StaticModInt<M>;
    fn identity() -> Self::S {
        StaticModInt::raw(1)
    }
    fn binary_operation(a: &Self::S, b: &Self::S) -> Self::S {
        *a * *b
    }
}

/// f(0), ..., f(n-1) から f(c), f(c+1), ..., f(c+m-1) を求める(f は n-1 次以下)。畳み込み 1 回、$O((n + m) \log (n + m))$。
pub fn lagrange_interpolate_iota_multi<M: Modulus>(f: &[Mi<M>], c: Mi<M>, m: usize) -> Vec<Mi<M>> {
    if m <= 60 {
        return (0..m)
            .map(|i| lagrange_interpolate_iota(f, c + Mi::<M>::new(i)))
            .collect();
    }
    let n = f.len();
    let zero = Mi::<M>::raw(0);
    if n == 0 {
        return vec![zero; m];
    }
    let (_, fi) = fact_table::<M>(n);
    let a: Vec<Mi<M>> = (0..n)
        .map(|i| {
            let x = f[i] * fi[i] * fi[n - 1 - i];
            if (n - 1 - i) & 1 == 1 { -x } else { x }
        })
        .collect();
    // x = c, c+1, ... に対する a_0/x + a_1/(x-1) + ... を畳み込みで求める。0 の逆元は 0 としておく(その窓は下で別に扱う)
    let xs: Vec<Mi<M>> = (0..n + m - 1)
        .map(|i| c + Mi::<M>::new(i) - Mi::<M>::new(n - 1))
        .collect();
    let mut b = vec![zero; n + m - 1];
    let mut acc = Mi::<M>::raw(1);
    for i in 0..n + m - 1 {
        b[i] = acc;
        if xs[i] != zero {
            acc *= xs[i];
        }
    }
    let mut acc = acc.inv();
    for i in (0..n + m - 1).rev() {
        if xs[i] != zero {
            b[i] *= acc;
            acc *= xs[i];
        } else {
            b[i] = zero;
        }
    }
    let a = convolution(&a, &b);
    let mut swag = Swag::<IotaMul<M>>::new();
    for &x in &xs[..n - 1] {
        swag.push(x);
    }
    (0..m)
        .map(|i| {
            if i > 0 {
                swag.pop();
            }
            swag.push(xs[i + n - 1]);
            let coef = swag.prod();
            if coef == zero {
                f[(c + Mi::<M>::new(i)).val() as usize]
            } else {
                a[i + n - 1] * coef
            }
        })
        .collect()
}
// endregion

// region: PrefixProductOfPoly requires=LagrangeInterpolateIotaMulti,Matrix
/// 多項式を成分とする n×n 行列 A(x) について A(k-1) ⋯ A(1) A(0) を求める。`a[i][j]` が成分の係数列。
/// d を次数の最大として $O(n^3 \sqrt{kd} + n^2 \sqrt{kd} \log (kd))$。法は k d より十分大きい素数。
pub fn prefix_product_of_poly_matrix<M: Modulus>(a: &[Vec<Vec<Mi<M>>>], k: usize) -> Vec<Vec<Mi<M>>> {
    let k = k as u64;
    let n = a.len();
    let zero = Mi::<M>::raw(0);
    let shift = |g: &[Vec<Vec<Mi<M>>>], x: Mi<M>| -> Vec<Vec<Vec<Mi<M>>>> {
        let d = g.len();
        let mut h = vec![vec![vec![zero; n]; n]; d];
        for i in 0..n {
            for j in 0..n {
                let col: Vec<Mi<M>> = (0..d).map(|l| g[l][i][j]).collect();
                let res = lagrange_interpolate_iota_multi(&col, x, d);
                for l in 0..d {
                    h[l][i][j] = res[l];
                }
            }
        }
        h
    };
    let evaluate = |f: &[Mi<M>], x: Mi<M>| f.iter().rev().fold(zero, |s, &c| s * x + c);
    let eval_mat = |x: Mi<M>| -> Vec<Vec<Mi<M>>> {
        (0..n)
            .map(|i| (0..n).map(|j| evaluate(&a[i][j], x)).collect())
            .collect()
    };
    let mut deg = 1u64;
    for row in a {
        for f in row {
            deg = deg.max(f.len().saturating_sub(1) as u64);
        }
    }
    // 区間を v 個ずつの塊に分ける。g[i] = A(i v + w - 1) ⋯ A(i v) の値を i = 0..=deg·w について持ち、
    // w を倍にするたびに、補間で i をずらした値どうしを掛けて幅 2w の積にする(w が v になるまで繰り返す)
    let mut v = 1u64;
    while deg * v * v < k {
        v *= 2;
    }
    let mv = Mi::<M>::new(v);
    let iv = mv.inv();
    let md = Mi::<M>::new(deg);
    let mut g: Vec<Vec<Vec<Mi<M>>>> = (0..=deg).map(|i| eval_mat(mv * Mi::<M>::new(i))).collect();
    let mut w = 1u64;
    while w != v {
        let mw = Mi::<M>::new(w);
        let g1 = shift(&g, mw * iv);
        let mut g2 = shift(&g, (mw * md * mv + mv) * iv);
        let g3 = shift(&g, (mw * md * mv + mv + mw) * iv);
        for i in 0..g.len() {
            g[i] = matrix_mul(&g1[i], &g[i]);
            g2[i] = matrix_mul(&g3[i], &g2[i]);
        }
        g2.pop();
        g.extend(g2);
        w *= 2;
    }
    let mut res: Vec<Vec<Mi<M>>> = (0..n)
        .map(|i| (0..n).map(|j| Mi::<M>::raw((i == j) as u32)).collect())
        .collect();
    let mut i = 0;
    while i + v <= k {
        res = matrix_mul(&g[(i / v) as usize], &res);
        i += v;
    }
    while i < k {
        res = matrix_mul(&eval_mat(Mi::<M>::new(i)), &res);
        i += 1;
    }
    res
}

/// f(k-1) ⋯ f(1) f(0)。$O(\sqrt{kd} \log (kd))$。k! などが求まる。
pub fn prefix_product_of_poly<M: Modulus>(f: &[Mi<M>], k: usize) -> Mi<M> {
    prefix_product_of_poly_matrix(&[vec![f.to_vec()]], k)[0][0]
}
// endregion

// region: TypicalDivideConquer requires=Fps,ConvolutionAll
/// 多項式 L_i, R_i と f について、各 i の [x^K] f(x) ∏_{j<i} L_j(x) ∏_{j>i} R_j(x) を求める。
/// 設定しなかった L_i, R_i は 1。積の木を降りながら middle product で必要な部分だけ持つ。$O(D \log^2 D)$。
pub struct TypicalDivideConquer<M: Modulus> {
    n: usize,
    a: Vec<Vec<Mi<M>>>,
    b: Vec<Vec<Mi<M>>>,
}

impl<M: Modulus> TypicalDivideConquer<M> {
    pub fn new(n: usize) -> Self {
        Self {
            n,
            a: vec![vec![]; n],
            b: vec![vec![]; n],
        }
    }

    pub fn set_l(&mut self, i: usize, f: Vec<Mi<M>>) {
        assert!(i + 1 < self.n);
        self.a[i] = f;
    }

    pub fn set_r(&mut self, i: usize, f: Vec<Mi<M>>) {
        assert!(1 <= i && i < self.n);
        self.b[i] = f;
    }

    pub fn calc(mut self, k: usize, mut f: Vec<Mi<M>>) -> Vec<Mi<M>> {
        let n = self.n;
        if n == 0 {
            return vec![];
        }
        let zero = Mi::<M>::raw(0);
        f.resize(k + 1, zero);
        let (a, b) = (&mut self.a, &mut self.b);
        let (mut lch, mut rch) = (vec![usize::MAX; n], vec![usize::MAX; n]);
        let mut deg = vec![0; n];
        for i in 0..n {
            if a[i].is_empty() {
                a[i] = vec![Mi::<M>::raw(1)];
            }
            if b[i].is_empty() {
                b[i] = vec![Mi::<M>::raw(1)];
            }
            deg[i] = a[i].len().max(b[i].len()) - 1;
            a[i].resize(deg[i] + 1, zero);
            b[i].resize(deg[i] + 1, zero);
        }
        // 区間を半分ずつに割る木を、帰りがけ順に作る
        let mut st = vec![(0usize, n, false)];
        let mut ids: Vec<usize> = vec![];
        while let Some((l, r, done)) = st.pop() {
            if r == l + 1 {
                ids.push(l);
            } else if !done {
                let m = (l + r) / 2;
                st.push((l, r, true));
                st.push((m, r, false));
                st.push((l, m, false));
            } else {
                let y = ids.pop().unwrap();
                let x = ids.pop().unwrap();
                ids.push(lch.len());
                lch.push(x);
                rch.push(y);
                let (pa, pb) = (convolution(&a[x], &a[y]), convolution(&b[x], &b[y]));
                deg.push(pa.len() - 1);
                a.push(pa);
                b.push(pb);
            }
        }
        let root = lch.len() - 1;
        let d = deg[root];
        if k < d {
            let mut g = vec![zero; d - k];
            g.extend(f);
            f = g;
        } else if k > d {
            f.drain(..k - d);
        }
        f.reverse();
        let mut ans = vec![zero; n];
        let mut st = vec![(root, f)];
        while let Some((v, g)) = st.pop() {
            debug_assert_eq!(g.len() - 1, deg[v]);
            if v < n {
                ans[v] = g[0];
                continue;
            }
            let g1 = middle_product(&g, &b[rch[v]]);
            let g2 = middle_product(&g, &a[lch[v]]);
            st.push((lch[v], g1));
            st.push((rch[v], g2));
        }
        ans
    }
}

/// 多項式の列 F と点について、各 i の F_0(x_i) F_1(x_i) ⋯ F_{cnt_i - 1}(x_i) を求める。
/// 点ごとに掛ける個数が違う積(Σ_i ∏_{j < c_i} の形)をまとめて評価できる。
pub fn multipoint_evaluation_for_prefix_product<M: Modulus>(
    f: &[Vec<Mi<M>>],
    point: &[Mi<M>],
    cnt: &[usize],
) -> Vec<Mi<M>> {
    let n = point.len();
    if n == 0 {
        return vec![];
    }
    let one = Mi::<M>::raw(1);
    let mut ord: Vec<usize> = (0..n).collect();
    ord.sort_by_key(|&i| cnt[i]);
    let pt: Vec<Mi<M>> = ord.iter().map(|&i| point[i]).collect();
    let ct: Vec<usize> = ord.iter().map(|&i| cnt[i]).collect();
    let rev: Vec<Vec<Mi<M>>> = f.iter().map(|g| g.iter().rev().copied().collect()).collect();
    let mut l: Vec<Vec<Vec<Mi<M>>>> = vec![vec![]; n];
    let mut r = l.clone();
    let mut g2 = vec![];
    for i in 0..n {
        let lin = vec![one, -pt[i]];
        l[i].push(lin.clone());
        r[i].push(lin.clone());
        g2.push(lin);
    }
    let mut k = 0;
    let mut g1 = vec![];
    for g in &rev[..ct[0]] {
        g1.push(g.clone());
        k += g.len() - 1;
    }
    for j in 0..n - 1 {
        for t in ct[j]..ct[j + 1] {
            let mut g = vec![Mi::<M>::raw(0); rev[t].len()];
            *g.last_mut().unwrap() = one;
            k += g.len() - 1;
            l[j].push(rev[t].clone());
            r[j + 1].push(g);
        }
    }
    let mut tdc = TypicalDivideConquer::new(n);
    for (i, polys) in l.into_iter().enumerate().take(n - 1) {
        tdc.set_l(i, convolution_all(polys));
    }
    for (i, polys) in r.into_iter().enumerate().skip(1) {
        tdc.set_r(i, convolution_all(polys));
    }
    let (mut g1, mut g2) = (convolution_all(g1), convolution_all(g2));
    g1.resize(k + 1, Mi::<M>::raw(0));
    g2.resize(k + 1, Mi::<M>::raw(0));
    let res = tdc.calc(k, fps_div(&g1, &g2));
    let mut ans = vec![Mi::<M>::raw(0); n];
    for (i, &o) in ord.iter().enumerate() {
        ans[o] = res[i];
    }
    ans
}
// endregion

// region: MultipointGeomSeq requires=Fps,AllInverse
/// f(a r^i) を i = 0..m について。chirp z 変換(middle product 1 回)、$O((n + m) \log (n + m))$。
pub fn multipoint_eval_on_geom_seq<M: Modulus>(f: &[Mi<M>], a: Mi<M>, r: Mi<M>, m: usize) -> Vec<Mi<M>> {
    let n = f.len();
    let zero = Mi::<M>::raw(0);
    if m == 0 {
        return vec![];
    }
    let eval = |x: Mi<M>| f.iter().rev().fold(zero, |s, &c| s * x + c);
    if r == zero {
        let mut res = vec![f.first().copied().unwrap_or(zero); m];
        res[0] = eval(a);
        return res;
    }
    if n < 60 || m < 60 {
        let mut x = a;
        return (0..m)
            .map(|_| {
                let y = eval(x);
                x *= r;
                y
            })
            .collect();
    }
    // a = 1 に帰着する
    let mut f = f.to_vec();
    let mut pw = Mi::<M>::raw(1);
    for x in f.iter_mut() {
        *x *= pw;
        pw *= a;
    }
    // r^{i(i-1)/2}
    let calc = |r: Mi<M>, m: usize| {
        let mut res = vec![Mi::<M>::raw(1); m];
        let mut pw = Mi::<M>::raw(1);
        for i in 0..m - 1 {
            res[i + 1] = res[i] * pw;
            pw *= r;
        }
        res
    };
    let (ta, tb) = (calc(r, n + m - 1), calc(r.inv(), n.max(m)));
    for i in 0..n {
        f[i] *= tb[i];
    }
    let mut f = middle_product(&ta, &f);
    for i in 0..m {
        f[i] *= tb[i];
    }
    f
}

/// y_i = f(a r^i)(i = 0..n)となる n-1 次以下の f。a, r は 0 でなく、r^i(0 <= i < n)は相異なること。$O(n \log n)$。
pub fn multipoint_interpolate_on_geom_seq<M: Modulus>(y: &[Mi<M>], a: Mi<M>, r: Mi<M>) -> Vec<Mi<M>> {
    let n = y.len();
    if n <= 1 {
        return y.to_vec();
    }
    let one = Mi::<M>::raw(1);
    let ir = r.inv();
    let (mut pw, mut tpw) = (vec![one; 2 * n - 1], vec![one; 2 * n - 1]);
    for i in 0..2 * n - 2 {
        pw[i + 1] = pw[i] * r;
        tpw[i + 1] = tpw[i] * pw[i];
    }
    let (mut ipw, mut itpw) = (vec![one; 2 * n - 1], vec![one; 2 * n - 1]);
    for i in 0..n {
        ipw[i + 1] = ipw[i] * ir;
        itpw[i + 1] = itpw[i] * ipw[i];
    }
    // s[i] = ∏_{k=1..=i} (1 - r^k)
    let mut s = vec![one; n];
    for i in 1..n {
        s[i] = s[i - 1] * (one - pw[i]);
    }
    let is = all_inverse(&s);
    let sn = s[n - 1] * (one - pw[n]);
    let mut y = y.to_vec();
    for i in 0..n {
        y[i] = y[i] * tpw[n - 1 - i] * itpw[n - 1] * is[i] * is[n - 1 - i];
        if i % 2 == 1 {
            y[i] = -y[i];
        }
    }
    // Σ_i y_i / (1 - r^i x)
    for i in 0..n {
        y[i] *= itpw[i];
    }
    let mut f = middle_product(&tpw, &y);
    for i in 0..n {
        f[i] *= itpw[i];
    }
    // ∏ (1 - r^i x)
    let mut g = vec![one; n];
    for i in 1..n {
        g[i] = tpw[i] * sn * is[i] * is[n - i];
        if i % 2 == 1 {
            g[i] = -g[i];
        }
    }
    let mut f = convolution(&f, &g);
    f.truncate(n);
    f.reverse();
    let ia = a.inv();
    let mut c = one;
    for x in f.iter_mut() {
        *x *= c;
        c *= ia;
    }
    f
}
// endregion

// region: CoefOfRationalFps2d requires=Fps
/// 2 変数の有理式 P(x, y) / Q(x, y) の [y^N] を、x の多項式として M 次まで求める。
/// `p[i][j]` が x^i y^j の係数。y についての次数が小さいときに速い(Bostan–Mori を y に対して行う)。NTT が使える法のみ。
/// https://atcoder.jp/contests/nadafes2022_day2/tasks/nadafes2022_day2_p
pub fn coef_of_rational_fps_2d<M: Modulus>(p: &[Vec<Mi<M>>], q: &[Vec<Mi<M>>], n: usize, m: usize) -> Vec<Mi<M>> {
    let mut n = n as u64;
    let zero = Mi::<M>::raw(0);
    let (mut p, mut q) = (p.to_vec(), q.to_vec());
    let wy = p.iter().chain(q.iter()).map(|r| r.len()).max().unwrap_or(1).max(1);
    let wy = (wy as u64 - 1).min(n) as usize + 1;
    p.truncate(m + 1);
    q.truncate(m + 1);
    let h = p.len().max(q.len());
    p.resize(h, vec![]);
    q.resize(h, vec![]);
    p.iter_mut().chain(q.iter_mut()).for_each(|r| r.resize(wy, zero));
    // P(y) Q(-y) の決まった偶奇の次数と、Q(y) Q(-y) の偶数次を取り出す
    while n > 0 {
        if (p[0].len() as u64) > n + 1 {
            p.iter_mut()
                .chain(q.iter_mut())
                .for_each(|r| r.truncate(n as usize + 1));
        }
        p.truncate(m + 1);
        q.truncate(m + 1);
        let (h, w) = (p.len(), p[0].len());
        // (i, j) を 2W i + j に埋める
        let len = (4 * h * w).next_power_of_two();
        let (mut f, mut g) = (vec![zero; len], vec![zero; len]);
        for i in 0..h {
            f[2 * w * i..2 * w * i + w].copy_from_slice(&p[i]);
            g[2 * w * i..2 * w * i + w].copy_from_slice(&q[i]);
        }
        let parity = (n & 1) as usize;
        ntt(&mut f, false);
        ntt(&mut g, false);
        for i in 0..len / 2 {
            f[2 * i] *= g[2 * i + 1];
            f[2 * i + 1] *= g[2 * i];
            g[i] = g[2 * i] * g[2 * i + 1];
        }
        g.truncate(len / 2);
        ntt(&mut f, true);
        ntt(&mut g, true);
        p = (0..2 * h - 1)
            .map(|i| (0..w).map(|j| f[2 * w * i + 2 * j + parity]).collect())
            .collect();
        q = (0..2 * h - 1).map(|i| (0..w).map(|j| g[w * i + j]).collect()).collect();
        n /= 2;
    }
    let (mut f, mut g) = (vec![zero; m + 1], vec![zero; m + 1]);
    for i in 0..(m + 1).min(p.len()) {
        f[i] = p[i][0];
        g[i] = q[i][0];
    }
    fps_div(&f, &g)
}
// endregion

// region: ConvolutionFft
/// 複素数(f64 の組)。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Cpx {
    pub x: f64,
    pub y: f64,
}

impl Cpx {
    pub fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }
    pub fn conj(self) -> Self {
        Self::new(self.x, -self.y)
    }
}
impl Add for Cpx {
    type Output = Self;
    fn add(self, c: Self) -> Self {
        Self::new(self.x + c.x, self.y + c.y)
    }
}
impl Sub for Cpx {
    type Output = Self;
    fn sub(self, c: Self) -> Self {
        Self::new(self.x - c.x, self.y - c.y)
    }
}
impl Mul for Cpx {
    type Output = Self;
    fn mul(self, c: Self) -> Self {
        Self::new(self.x * c.x - self.y * c.y, self.x * c.y + self.y * c.x)
    }
}

struct FftTable {
    base: u32,
    rts: Vec<Cpx>,
    rev: Vec<usize>,
}

thread_local! {
    static FFT_TABLE: RefCell<FftTable> = RefCell::new(FftTable { base: 1, rts: vec![Cpx::new(0.0, 0.0), Cpx::new(1.0, 0.0)], rev: vec![0, 1] });
}

fn fft_ensure_base(t: &mut FftTable, nbase: u32) {
    if nbase <= t.base {
        return;
    }
    t.rev.resize(1 << nbase, 0);
    t.rts.resize(1 << nbase, Cpx::default());
    for i in 0..1usize << nbase {
        t.rev[i] = (t.rev[i >> 1] >> 1) + ((i & 1) << (nbase - 1));
    }
    while t.base < nbase {
        let angle = std::f64::consts::PI * 2.0 / (1u64 << (t.base + 1)) as f64;
        for i in 1usize << (t.base - 1)..1 << t.base {
            t.rts[i << 1] = t.rts[i];
            let angle_i = angle * (2 * i + 1 - (1 << t.base)) as f64;
            t.rts[(i << 1) + 1] = Cpx::new(angle_i.cos(), angle_i.sin());
        }
        t.base += 1;
    }
}

fn fft_core(t: &FftTable, a: &mut [Cpx]) {
    let n = a.len();
    let shift = t.base - n.trailing_zeros();
    for i in 0..n {
        let j = t.rev[i] >> shift;
        if i < j {
            a.swap(i, j);
        }
    }
    let mut k = 1;
    while k < n {
        for i in (0..n).step_by(2 * k) {
            for j in 0..k {
                let z = a[i + j + k] * t.rts[j + k];
                a[i + j + k] = a[i + j] - z;
                a[i + j] = a[i + j] + z;
            }
        }
        k <<= 1;
    }
}

/// 複素数の FFT(長さは 2 の冪、その場で変換)。
pub fn fft(a: &mut [Cpx]) {
    assert!(a.len().is_power_of_two());
    FFT_TABLE.with_borrow_mut(|t| {
        fft_ensure_base(t, a.len().trailing_zeros());
        fft_core(t, a);
    });
}

/// 実数の畳み込み。a を実部、b を虚部に載せ、変換 2 回(うち 1 回は半分の長さ)で済ませる。
pub fn convolution_fft(a: &[f64], b: &[f64]) -> Vec<f64> {
    if a.is_empty() || b.is_empty() {
        return vec![];
    }
    let need = a.len() + b.len() - 1;
    let mut nbase = 1;
    while (1 << nbase) < need {
        nbase += 1;
    }
    let sz = 1usize << nbase;
    let hf = sz >> 1;
    FFT_TABLE.with_borrow_mut(|t| {
        fft_ensure_base(t, nbase);
        let mut fa: Vec<Cpx> = (0..sz)
            .map(|i| Cpx::new(a.get(i).copied().unwrap_or(0.0), b.get(i).copied().unwrap_or(0.0)))
            .collect();
        fft_core(t, &mut fa);
        let (r, s, h) = (Cpx::new(0.0, -0.25 / hf as f64), Cpx::new(0.0, 1.0), Cpx::new(0.5, 0.0));
        for i in 0..=hf {
            let j = (sz - i) & (sz - 1);
            let z = (fa[j] * fa[j] - (fa[i] * fa[i]).conj()) * r;
            fa[j] = (fa[i] * fa[i] - (fa[j] * fa[j]).conj()) * r;
            fa[i] = z;
        }
        for i in 0..hf {
            let a0 = (fa[i] + fa[i + hf]) * h;
            let a1 = (fa[i] - fa[i + hf]) * h * t.rts[hf + i];
            fa[i] = a0 + a1 * s;
        }
        fft_core(t, &mut fa[..hf]);
        (0..need)
            .map(|i| if i & 1 == 1 { fa[i >> 1].y } else { fa[i >> 1].x })
            .collect()
    })
}
// endregion

// region: MultivarConvolution requires=Ntt
/// (n_0, n_1, ...) 進法の繰り上がりのない足し算についての畳み込み(各変数 x_k について次数 n_k 未満で打ち切った積)。
/// 添字は 1 の位から n_0, n_1, ... 進。ns がすべて 2 なら subset convolution。K を変数の数として $O(K N \log N + K^2 N)$。NTT が使える法のみ。
pub fn multivar_convolution<M: Modulus>(ns: &[usize], f: &[Mi<M>], g: &[Mi<M>]) -> Vec<Mi<M>> {
    let k = ns.len();
    let n: usize = ns.iter().product();
    assert!(f.len() == n && g.len() == n);
    if n == 1 {
        return vec![f[0] * g[0]];
    }
    let chi = |mut i: usize| {
        let mut x = 0;
        for &b in ns {
            i /= b;
            x += i;
        }
        x % k
    };
    let zero = Mi::<M>::raw(0);
    let sz = (2 * n).next_power_of_two();
    let (mut ff, mut gg) = (vec![vec![zero; sz]; k], vec![vec![zero; sz]; k]);
    for i in 0..n {
        let c = chi(i);
        ff[c][i] = f[i];
        gg[c][i] = g[i];
    }
    for c in 0..k {
        ntt(&mut ff[c], false);
        ntt(&mut gg[c], false);
    }
    let mut hh = vec![vec![zero; sz]; k];
    for a in 0..k {
        for b in 0..k {
            let h = &mut hh[(a + b) % k];
            for i in 0..sz {
                h[i] += ff[a][i] * gg[b][i];
            }
        }
    }
    hh.iter_mut().for_each(|h| ntt(h, true));
    (0..n).map(|i| hh[chi(i)][i]).collect()
}

/// 2 変数版。`f[x][y]`(H×W)どうしの積を、x は H 次未満、y は W 次未満で打ち切る。
pub fn multivar_convolution_2d<M: Modulus>(f: &[Vec<Mi<M>>], g: &[Vec<Mi<M>>]) -> Vec<Vec<Mi<M>>> {
    let (h, w) = (f.len(), f[0].len());
    assert!(g.len() == h && g[0].len() == w);
    let flat = |a: &[Vec<Mi<M>>]| -> Vec<Mi<M>> { (0..h * w).map(|i| a[i % h][i / h]).collect() };
    let res = multivar_convolution(&[h, w], &flat(f), &flat(g));
    (0..h).map(|x| (0..w).map(|y| res[x + h * y]).collect()).collect()
}
// endregion

// region: MultivarConvolutionCyclic requires=MultipointGeomSeq,PrimitiveRoot
/// 各変数について巡回する畳み込み(x_k^{n_k} = 1)。どの n_k も p - 1 の約数であること。
/// 変数ごとに 1 の n_k 乗根での評価(chirp z 変換)を行う。$O(N \log N)$。
pub fn multivar_convolution_cyclic<M: Modulus>(ns: &[usize], f: &[Mi<M>], g: &[Mi<M>]) -> Vec<Mi<M>> {
    let p = M::VALUE as u64;
    assert!(ns.iter().all(|&n| (p - 1) % n as u64 == 0));
    let r = Mi::<M>::new(primitive_root(p as usize));
    let ir = r.inv();
    let n: usize = ns.iter().product();
    assert!(f.len() == n && g.len() == n);
    let one = Mi::<M>::raw(1);
    let transform = |a: &mut [Mi<M>], inverse: bool| {
        let mut step = 1;
        for &m in ns {
            let w = (if inverse { ir } else { r }).pow((p - 1) / m as u64);
            for i in (0..n).filter(|i| i % (step * m) < step) {
                let col: Vec<Mi<M>> = (0..m).map(|j| a[i + step * j]).collect();
                let col = multipoint_eval_on_geom_seq(&col, one, w, m);
                for j in 0..m {
                    a[i + step * j] = col[j];
                }
            }
            step *= m;
        }
    };
    let (mut f, mut g) = (f.to_vec(), g.to_vec());
    transform(&mut f, false);
    transform(&mut g, false);
    f.iter_mut().zip(&g).for_each(|(x, &y)| *x *= y);
    transform(&mut f, true);
    let cf = Mi::<M>::new(n).inv();
    f.iter_mut().for_each(|x| *x *= cf);
    f
}

/// 2 変数版。`f[x][y]`(H×W)の、両方向に巡回する畳み込み。
pub fn multivar_convolution_cyclic_2d<M: Modulus>(f: &[Vec<Mi<M>>], g: &[Vec<Mi<M>>]) -> Vec<Vec<Mi<M>>> {
    let (h, w) = (f.len(), f[0].len());
    assert!(g.len() == h && g[0].len() == w);
    let flat = |a: &[Vec<Mi<M>>]| -> Vec<Mi<M>> { (0..h * w).map(|i| a[i % h][i / h]).collect() };
    let res = multivar_convolution_cyclic(&[h, w], &flat(f), &flat(g));
    (0..h).map(|x| (0..w).map(|y| res[x + h * y]).collect()).collect()
}
// endregion

// region: SliceRationalFps requires=PowerProjection
// 長さ n の NTT 済みの列を 2n に伸ばす / その転置
fn srf_doubling<M: Modulus>(mut f: Vec<Mi<M>>, n: usize, z: Mi<M>, transposed: bool) -> Vec<Mi<M>> {
    let mut r = Mi::<M>::raw(1);
    if !transposed {
        let mut g = f.clone();
        ntt(&mut f, true);
        for x in f.iter_mut().skip(1) {
            r *= z;
            *x *= r;
        }
        ntt(&mut f, false);
        g.extend(f);
        g
    } else {
        let mut hi = f.split_off(n);
        transposed_ntt(&mut hi, false);
        for x in hi.iter_mut().skip(1) {
            r *= z;
            *x *= r;
        }
        transposed_ntt(&mut hi, true);
        f.iter_mut().zip(&hi).for_each(|(x, &y)| *x += y);
        f
    }
}

fn srf_rec<M: Modulus>(q: &[Mi<M>], big: u64, n: usize, z: Mi<M>, w: &[Mi<M>]) -> Vec<Mi<M>> {
    let zero = Mi::<M>::raw(0);
    let mut nxt_q: Vec<Mi<M>> = (0..n).map(|i| q[2 * i] * q[2 * i + 1]).collect();
    let mut p;
    if big / 2 >= n as u64 {
        nxt_q = srf_doubling(nxt_q, n, z, false);
        p = srf_rec(&nxt_q, big / 2, n, z, w);
        p = srf_doubling(p, n, z, true);
    } else {
        ntt(&mut nxt_q, true);
        let inv = fps_inv(&nxt_q);
        let half = (big / 2) as usize;
        p = vec![zero; n];
        for i in 0..=half {
            p[i] += inv[half - i];
        }
        transposed_ntt(&mut p, true);
    }
    p.resize(2 * n, zero);
    let inv2 = Mi::<M>::raw(2).inv();
    for i in (0..n).rev() {
        let t = p[i] * inv2;
        if big % 2 == 0 {
            p[2 * i + 1] = q[2 * i] * t;
            p[2 * i] = q[2 * i + 1] * t;
        } else {
            let t = t * w[i];
            p[2 * i + 1] = -q[2 * i] * t;
            p[2 * i] = q[2 * i + 1] * t;
        }
    }
    p
}

// Q は末尾の 0 を除いてあり、Q[0] = 1、次数 1 以上
fn slice_rational_fps_ntt<M: Modulus>(p: &[Mi<M>], q: &[Mi<M>], l: u64, r: u64) -> Vec<Mi<M>> {
    let zero = Mi::<M>::raw(0);
    let n = q.len().next_power_of_two();
    let mut qq = q.to_vec();
    qq.resize(2 * n, zero);
    ntt(&mut qq, false);
    let w = bitrev_weights::<M>(n);
    let z = w[n / 2].inv();
    let mut a = srf_rec(&qq, l + n as u64 - 1, n, z, &w);
    transposed_ntt(&mut a, false);
    a.truncate(n);
    a.reverse();
    a.truncate(q.len() - 1);
    // 1/Q の L 次以降が a で始まる
    let len = (r - l) as usize;
    let (f, g) = poly_divmod(p, q);
    let mut a = convolution(&a, q);
    a.truncate(q.len() - 1);
    let mut a = convolution(&a, &g);
    a.resize(a.len().max(q.len()), zero);
    let mut a = poly_divmod(&a, q).1;
    a.resize(len, zero);
    let mut res = fps_div(&a, &q[..q.len().min(len)]);
    for i in l..(f.len() as u64).min(r) {
        res[(i - l) as usize] += f[i as usize];
    }
    res
}

// deg P < deg Q = d
fn slice_rational_fps_convolution<M: Modulus>(p: &[Mi<M>], q: &[Mi<M>], l: u64, r: u64) -> Vec<Mi<M>> {
    let zero = Mi::<M>::raw(0);
    let d = q.len() - 1;
    let len = (r - l) as usize;
    // 1/Q の [N-d+1, N] 次
    fn rec<M: Modulus>(n: u64, q: &[Mi<M>], d: usize) -> Vec<Mi<M>> {
        let zero = Mi::<M>::raw(0);
        if n == 0 {
            let mut f = vec![zero; d];
            f[d - 1] = Mi::<M>::raw(1);
            return f;
        }
        let mut rq: Vec<Mi<M>> = q
            .iter()
            .enumerate()
            .map(|(i, &x)| if i & 1 == 1 { -x } else { x })
            .collect();
        let v = convolution(q, &rq);
        let v: Vec<Mi<M>> = (0..=d).map(|i| v[2 * i]).collect();
        let w = rec(n / 2, &v, d);
        let mut s = vec![zero; 2 * d];
        for i in 0..d {
            s[2 * i + (n % 2 == 0) as usize] = w[i];
        }
        rq.reverse();
        middle_product(&s, &rq)
    }
    let mut a = rec(l, q, d);
    let f = convolution(&a, q);
    if d > 1 {
        let f = fps_div(&f[d..2 * d - 1], &q[..d - 1]);
        a.extend(f.iter().map(|&x| -x));
    }
    let mut pr = p.to_vec();
    pr.resize(d, zero);
    pr.reverse();
    let f = middle_product(&a, &pr);
    let mut f = convolution(&f, q);
    f.truncate(d);
    f.resize(len, zero);
    fps_div(&f, &q[..q.len().min(len)])
}

/// 有理式 P/Q の冪級数展開の [L, R) 次の係数。Q[0] = 1。L が巨大でもよい。
/// d = deg Q として $O(d \log d \log L + (R - L) \log (R - L))$。負の次数の係数は 0。
pub fn slice_rational_fps<M: Modulus>(p: &[Mi<M>], q: &[Mi<M>], l: i64, r: i64) -> Vec<Mi<M>> {
    assert!(l <= r);
    let zero = Mi::<M>::raw(0);
    let len = (r - l) as usize;
    if r <= 0 {
        return vec![zero; len];
    }
    if l < 0 {
        let f = slice_rational_fps(p, q, 0, r);
        let mut res = vec![zero; (-l) as usize];
        res.extend(f);
        return res;
    }
    if l == r {
        return vec![];
    }
    let mut q = q.to_vec();
    while q.last().is_some_and(|x| x.val() == 0) {
        q.pop();
    }
    assert!(q[0].val() == 1);
    let (l, r) = (l as u64, r as u64);
    if q.len() == 1 {
        return (l..r).map(|i| p.get(i as usize).copied().unwrap_or(zero)).collect();
    }
    if ntt_info(M::VALUE).is_some() {
        return slice_rational_fps_ntt(p, &q, l, r);
    }
    // 多項式の部分を先に外して deg P < deg Q にする
    let (f, g) = poly_divmod(p, &q);
    let mut res = slice_rational_fps_convolution(&g, &q, l, r);
    for i in l..(f.len() as u64).min(r) {
        res[(i - l) as usize] += f[i as usize];
    }
    res
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::poly::ntt::convolution_naive;
    use crate::random::rng;
    use ac_library::{Mod998244353, Mod1000000007};

    type Mint = Mi<Mod998244353>;

    fn rv<M: Modulus>(n: usize) -> Vec<Mi<M>> {
        (0..n).map(|_| Mi::<M>::new(rng(M::VALUE as u64))).collect()
    }

    fn eval<M: Modulus>(f: &[Mi<M>], x: Mi<M>) -> Mi<M> {
        f.iter().rev().fold(Mi::<M>::raw(0), |s, &c| s * x + c)
    }

    fn check_iota<M: Modulus>() {
        for (n, m) in [(1, 61), (5, 70), (80, 100), (100, 61), (30, 200)] {
            let f = rv::<M>(n);
            let ys: Vec<Mi<M>> = (0..n).map(|i| eval(&f, Mi::<M>::new(i))).collect();
            // c が 0..n や法の手前に掛かる場合も含める
            for c in [
                0u64,
                3,
                n as u64 - 1,
                n as u64 + 5,
                M::VALUE as u64 - 20,
                rng(M::VALUE as u64),
            ] {
                let c = Mi::<M>::new(c);
                let got = lagrange_interpolate_iota_multi(&ys, c, m);
                let want: Vec<Mi<M>> = (0..m).map(|i| eval(&f, c + Mi::<M>::new(i))).collect();
                assert_eq!(got, want);
            }
        }
    }

    #[test]
    fn iota_multi() {
        check_iota::<Mod998244353>();
        check_iota::<Mod1000000007>();
    }

    fn check_prefix_product<M: Modulus>() {
        for _ in 0..30 {
            let n = 1 + rng(3) as usize;
            let k = rng(3000);
            let a: Vec<Vec<Vec<Mi<M>>>> = (0..n)
                .map(|_| (0..n).map(|_| rv::<M>(rng(4) as usize)).collect())
                .collect();
            let mut want: Vec<Vec<Mi<M>>> = (0..n)
                .map(|i| (0..n).map(|j| Mi::<M>::raw((i == j) as u32)).collect())
                .collect();
            for x in 0..k {
                let mat: Vec<Vec<Mi<M>>> = (0..n)
                    .map(|i| (0..n).map(|j| eval(&a[i][j], Mi::<M>::new(x))).collect())
                    .collect();
                want = matrix_mul(&mat, &want);
            }
            assert_eq!(prefix_product_of_poly_matrix(&a, k as usize), want);
        }
        // k! = ∏_{x<k} (x + 1)
        let f = [Mi::<M>::raw(1), Mi::<M>::raw(1)];
        for k in [0u64, 1, 10, 1000, 123456] {
            let want = (1..=k).fold(Mi::<M>::raw(1), |s, x| s * Mi::<M>::new(x));
            assert_eq!(prefix_product_of_poly(&f, k as usize), want);
        }
    }

    #[test]
    fn prefix_product() {
        check_prefix_product::<Mod998244353>();
        check_prefix_product::<Mod1000000007>();
        // 10^9! mod 998244353 は Wilson の定理で確かめる: (p-1)! = -1
        assert_eq!(
            prefix_product_of_poly(&[Mint::new(1), Mint::new(1)], 998244352),
            -Mint::new(1)
        );
    }

    fn check_tdc<M: Modulus>() {
        for _ in 0..100 {
            let n = rng(8) as usize;
            let mut tdc = TypicalDivideConquer::<M>::new(n);
            let one = vec![Mi::<M>::raw(1)];
            let (mut ls, mut rs) = (vec![one.clone(); n], vec![one.clone(); n]);
            for i in 0..n {
                if i + 1 < n && rng(4) != 0 {
                    ls[i] = rv::<M>(1 + rng(4) as usize);
                    tdc.set_l(i, ls[i].clone());
                }
                if i >= 1 && rng(4) != 0 {
                    rs[i] = rv::<M>(1 + rng(4) as usize);
                    tdc.set_r(i, rs[i].clone());
                }
            }
            let k = rng(30) as usize;
            let f = rv::<M>(rng(12) as usize);
            let got = tdc.calc(k, f.clone());
            for i in 0..n {
                let mut prod = if f.is_empty() { vec![Mi::<M>::raw(0)] } else { f.clone() };
                for l in &ls[..i] {
                    prod = convolution_naive(&prod, l);
                }
                for r in &rs[i + 1..] {
                    prod = convolution_naive(&prod, r);
                }
                assert_eq!(got[i], prod.get(k).copied().unwrap_or(Mi::<M>::raw(0)));
            }
        }
        for _ in 0..100 {
            let n = rng(8) as usize;
            let cnt_max = rng(8) as usize;
            let f: Vec<Vec<Mi<M>>> = (0..cnt_max).map(|_| rv::<M>(1 + rng(4) as usize)).collect();
            let point = rv::<M>(n);
            let cnt: Vec<usize> = (0..n).map(|_| rng(cnt_max as u64 + 1) as usize).collect();
            let got = multipoint_evaluation_for_prefix_product(&f, &point, &cnt);
            for i in 0..n {
                let want = f[..cnt[i]].iter().fold(Mi::<M>::raw(1), |s, g| s * eval(g, point[i]));
                assert_eq!(got[i], want);
            }
        }
    }

    #[test]
    fn typical_divide_conquer() {
        check_tdc::<Mod998244353>();
        check_tdc::<Mod1000000007>();
    }

    fn check_geom<M: Modulus>() {
        for (n, m) in [(0, 3), (1, 1), (5, 80), (70, 5), (70, 90), (100, 61)] {
            for r in [0u64, 1, 2, rng(M::VALUE as u64)] {
                let f = rv::<M>(n);
                let (a, r) = (Mi::<M>::new(rng(M::VALUE as u64)), Mi::<M>::new(r));
                let got = multipoint_eval_on_geom_seq(&f, a, r, m);
                let want: Vec<Mi<M>> = (0..m as u64).map(|i| eval(&f, a * r.pow(i))).collect();
                assert_eq!(got, want);
            }
        }
        for n in [0, 1, 2, 3, 10, 100] {
            let f = rv::<M>(n);
            let (a, r) = (Mi::<M>::new(1 + rng(M::VALUE as u64 - 1)), Mi::<M>::new(2 + rng(100)));
            let y: Vec<Mi<M>> = (0..n as u64).map(|i| eval(&f, a * r.pow(i))).collect();
            assert_eq!(multipoint_interpolate_on_geom_seq(&y, a, r), f);
        }
    }

    #[test]
    fn geom_seq() {
        check_geom::<Mod998244353>();
        check_geom::<Mod1000000007>();
    }

    #[test]
    fn rational_2d() {
        for _ in 0..200 {
            let (n, m) = (rng(12), rng(6) as usize);
            let mk = |h: usize, w: usize| -> Vec<Vec<Mint>> { (0..h).map(|_| rv::<Mod998244353>(w)).collect() };
            let p = mk(1 + rng(3) as usize, 1 + rng(3) as usize);
            let mut q = mk(1 + rng(3) as usize, 1 + rng(3) as usize);
            q[0][0] = Mint::new(1);
            // 素朴: (x, y) の 2 変数の級数として割る。a[i][j] は x^i y^j
            let (hx, hy) = (m + 1, n as usize + 1);
            let mut a = vec![vec![Mint::new(0); hy]; hx];
            for i in 0..hx {
                for j in 0..hy {
                    let mut v = p.get(i).and_then(|r| r.get(j)).copied().unwrap_or(Mint::new(0));
                    for (s, row) in q.iter().enumerate().take(i + 1) {
                        for (t, &c) in row.iter().enumerate().take(j + 1) {
                            if (s, t) != (0, 0) {
                                v -= c * a[i - s][j - t];
                            }
                        }
                    }
                    a[i][j] = v;
                }
            }
            let want: Vec<Mint> = (0..hx).map(|i| a[i][n as usize]).collect();
            assert_eq!(coef_of_rational_fps_2d(&p, &q, n as usize, m), want);
        }
    }

    #[test]
    fn fft_convolution() {
        for _ in 0..200 {
            let (n, m) = (rng(40) as usize, rng(40) as usize);
            let a: Vec<f64> = (0..n).map(|_| rng(2001) as f64 - 1000.0).collect();
            let b: Vec<f64> = (0..m).map(|_| rng(2001) as f64 - 1000.0).collect();
            let got = convolution_fft(&a, &b);
            if n == 0 || m == 0 {
                assert!(got.is_empty());
                continue;
            }
            let mut want = vec![0.0; n + m - 1];
            for i in 0..n {
                for j in 0..m {
                    want[i + j] += a[i] * b[j];
                }
            }
            assert_eq!(got.len(), want.len());
            assert!(got.iter().zip(&want).all(|(x, y)| (x - y).abs() < 1e-3));
        }
        let mut a = vec![
            Cpx::new(1.0, 0.0),
            Cpx::new(2.0, 0.0),
            Cpx::new(3.0, 0.0),
            Cpx::new(4.0, 0.0),
        ];
        fft(&mut a);
        assert!((a[0].x - 10.0).abs() < 1e-9 && (a[2].x + 2.0).abs() < 1e-9);
    }

    #[test]
    fn multivar() {
        for _ in 0..200 {
            let k = rng(4) as usize;
            let ns: Vec<usize> = (0..k).map(|_| 1 + rng(4) as usize).collect();
            let n: usize = ns.iter().product();
            let (f, g) = (rv::<Mod998244353>(n), rv::<Mod998244353>(n));
            let digits = |mut i: usize| -> Vec<usize> {
                ns.iter()
                    .map(|&b| {
                        let d = i % b;
                        i /= b;
                        d
                    })
                    .collect()
            };
            let mut want = vec![Mint::new(0); n];
            let mut want_cyc = vec![Mint::new(0); n];
            for i in 0..n {
                for j in 0..n {
                    let (di, dj) = (digits(i), digits(j));
                    let (mut t, mut tc, mut step, mut ok) = (0, 0, 1, true);
                    for c in 0..k {
                        let s = di[c] + dj[c];
                        ok &= s < ns[c];
                        t += step * s.min(ns[c] - 1);
                        tc += step * (s % ns[c]);
                        step *= ns[c];
                    }
                    if ok {
                        want[t] += f[i] * g[j];
                    }
                    want_cyc[tc] += f[i] * g[j];
                }
            }
            assert_eq!(multivar_convolution(&ns, &f, &g), want);
            // 998244353 - 1 = 2^23 * 7 * 17 なので 3 は使えない
            if ns.iter().all(|&b| b != 3) {
                assert_eq!(multivar_convolution_cyclic(&ns, &f, &g), want_cyc);
            }
        }
        let v = |a: [[u32; 2]; 2]| -> Vec<Vec<Mint>> {
            a.iter().map(|r| r.iter().map(|&x| Mint::new(x)).collect()).collect()
        };
        // (1 + 2y + 3x + 4xy)^2 を x^2 = y^2 = 0 / x^2 = y^2 = 1 で
        let f = v([[1, 2], [3, 4]]);
        assert_eq!(multivar_convolution_2d(&f, &f), v([[1, 4], [6, 20]]));
        assert_eq!(multivar_convolution_cyclic_2d(&f, &f), v([[30, 28], [22, 20]]));
    }

    fn check_slice<M: Modulus>() {
        for it in 0..300 {
            let big = it % 3 == 0;
            let d = if big { 20 + rng(60) as usize } else { rng(6) as usize };
            let mut q = rv::<M>(d + 1);
            q[0] = Mi::<M>::raw(1);
            if rng(3) == 0 {
                q.push(Mi::<M>::raw(0));
            }
            let p = rv::<M>(rng(if big { 150 } else { 10 }) as usize);
            let l = rng(if big { 500 } else { 60 }) as i64 - 5;
            let r = l + rng(if big { 150 } else { 12 }) as i64;
            let n = r.max(1) as usize;
            let mut pp = p.clone();
            pp.resize(n, Mi::<M>::raw(0));
            let mut qq = q.clone();
            qq.resize(n, Mi::<M>::raw(0));
            let full = fps_div(&pp, &qq);
            let want: Vec<Mi<M>> = (l..r)
                .map(|i| if i < 0 { Mi::<M>::raw(0) } else { full[i as usize] })
                .collect();
            assert_eq!(
                slice_rational_fps(&p, &q, l, r),
                want,
                "l = {l}, r = {r}, d = {d}, |p| = {}",
                p.len()
            );
        }
        // フィボナッチ数 F_{10^18} 付近を行列累乗と比べる
        let (p, q) = (
            [Mi::<M>::raw(0), Mi::<M>::raw(1)],
            [Mi::<M>::raw(1), -Mi::<M>::raw(1), -Mi::<M>::raw(1)],
        );
        let l = 1_000_000_000_000_000_000i64;
        let got = slice_rational_fps(&p, &q, l, l + 3);
        assert_eq!(got[0] + got[1], got[2]);
        let (mut a, mut b) = (Mi::<M>::raw(0), Mi::<M>::raw(1));
        // fast doubling
        for i in (0..60).rev() {
            let c = a * (b + b - a);
            let d = a * a + b * b;
            (a, b) = if l & (1 << i) != 0 { (d, c + d) } else { (c, d) };
        }
        assert_eq!((got[0], got[1]), (a, b));
    }

    #[test]
    fn slice_rational() {
        check_slice::<Mod998244353>();
        check_slice::<Mod1000000007>();
    }
}
