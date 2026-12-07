//! 移植元: https://maspypy.github.io/library/poly/ の
//! convolution_all, sum_of_rationals, sum_of_power_of_roots, composed_product, composed_sum, sum_of_exp_bx,
//! composition_f_ex, composition_f_ex_minus_1, composition_f_1_minus_ex, composition_f_a_plus_bx,
//! composition_f_a_plus_bx_div_c_plus_dx, composition_f_x_plus_1x, composition_f_log_1_minus_x,
//! partial_frac_decomposition_1 と、seq/sum_of_powers

use crate::modint::binomial::Binomial;
use crate::poly::fps::{SubproductTree, fps_div, fps_exp, fps_inv, fps_log, fps_pow_1, poly_taylor_shift};
use crate::poly::ntt::{convolution, ntt, ntt_doubling, ntt_info};
use crate::seq::counting::stirling_number_1_n;
use ac_library::{Modulus, StaticModInt};

// region: ConvolutionAll requires=Fps
/// 多項式の全部の積。隣どうしを掛けていく。$O(N \log^2 N)$(N は次数の和)。
pub fn convolution_all<M: Modulus>(mut polys: Vec<Vec<StaticModInt<M>>>) -> Vec<StaticModInt<M>> {
    if polys.is_empty() {
        return vec![StaticModInt::raw(1)];
    }
    while polys.len() > 1 {
        let n = polys.len();
        let m = n.div_ceil(2);
        for i in 0..m {
            polys[i] = if 2 * i + 1 == n {
                std::mem::take(&mut polys[2 * i])
            } else {
                convolution(&polys[2 * i], &polys[2 * i + 1])
            };
        }
        polys.truncate(m);
    }
    polys.pop().unwrap()
}

/// ∏ (1 - a_i x)。NTT が使える法では、変換した値のまま倍の長さへ伸ばしながら掛けていく(変換の回数が約 1/3 で済む)。
pub fn convolution_all_1<M: Modulus>(a: &[StaticModInt<M>]) -> Vec<StaticModInt<M>> {
    let one = StaticModInt::<M>::raw(1);
    let zero = StaticModInt::<M>::raw(0);
    if ntt_info(M::VALUE).is_none() {
        return convolution_all(a.iter().map(|&x| vec![one, -x]).collect());
    }
    const D: usize = 6;
    let n = a.len().next_power_of_two();
    let k = n.trailing_zeros() as usize;
    // 各ブロックは「最高次の 1 を除いた」長さ b の多項式(逆順)。d > D では NTT した値で持つ
    let mut f = vec![zero; n];
    for (i, &x) in a.iter().enumerate() {
        f[i] = -x;
    }
    let mut nxt = vec![zero; n];
    for d in 0..k {
        let b = 1 << d;
        if d < D {
            nxt.fill(zero);
            for l in (0..n).step_by(2 * b) {
                for i in 0..b {
                    for j in 0..b {
                        let v = f[l + i] * f[l + b + j];
                        nxt[l + i + j] += v;
                    }
                }
                for i in 0..b {
                    let v = f[l + i] + f[l + b + i];
                    nxt[l + b + i] += v;
                }
            }
        } else {
            for l in (0..n).step_by(2 * b) {
                let mut f1 = f[l..l + b].to_vec();
                let mut f2 = f[l + b..l + 2 * b].to_vec();
                if d == D {
                    f1.resize(2 * b, zero);
                    f2.resize(2 * b, zero);
                    ntt(&mut f1, false);
                    ntt(&mut f2, false);
                } else {
                    ntt_doubling(&mut f1);
                    ntt_doubling(&mut f2);
                }
                // 長さ 2b の変換では x^b が前半 +1、後半 -1 に写る
                for i in 0..b {
                    nxt[l + i] = f1[i] * f2[i] + f1[i] + f2[i];
                }
                for i in b..2 * b {
                    nxt[l + i] = f1[i] * f2[i] - f1[i] - f2[i];
                }
            }
        }
        std::mem::swap(&mut f, &mut nxt);
    }
    if k > D {
        ntt(&mut f, true);
    }
    f.push(one);
    f.reverse();
    f.truncate(a.len() + 1);
    f
}
// endregion

// region: SumOfRationals requires=Fps
/// (分子, 分母)
type Frac<M> = (Vec<StaticModInt<M>>, Vec<StaticModInt<M>>);

/// 有理式 (分子, 分母) たちの和を、通分した (分子, 分母) で返す。分割統治 $O(N \log^2 N)$。
pub fn sum_of_rationals<M: Modulus>(mut dat: Vec<Frac<M>>) -> Frac<M> {
    if dat.is_empty() {
        return (vec![StaticModInt::raw(0)], vec![StaticModInt::raw(1)]);
    }
    while dat.len() > 1 {
        let n = dat.len();
        let mut nxt = Vec::with_capacity(n.div_ceil(2));
        let mut it = dat.into_iter();
        while let Some(a) = it.next() {
            let Some(b) = it.next() else {
                nxt.push(a);
                break;
            };
            let (x, y) = (convolution(&a.0, &b.1), convolution(&a.1, &b.0));
            let mut num = vec![StaticModInt::<M>::raw(0); x.len().max(y.len())];
            x.iter().enumerate().for_each(|(i, &v)| num[i] += v);
            y.iter().enumerate().for_each(|(i, &v)| num[i] += v);
            nxt.push((num, convolution(&a.1, &b.1)));
        }
        dat = nxt;
    }
    dat.pop().unwrap()
}

/// Σ wt_i / (1 - a_i x) を通分した (分子, 分母)。分子は長さ N、分母は長さ N + 1。
pub fn sum_of_rationals_1<M: Modulus>(
    a: &[StaticModInt<M>],
    wt: &[StaticModInt<M>],
) -> (Vec<StaticModInt<M>>, Vec<StaticModInt<M>>) {
    assert_eq!(a.len(), wt.len());
    let one = StaticModInt::<M>::raw(1);
    let zero = StaticModInt::<M>::raw(0);
    if ntt_info(M::VALUE).is_none() {
        let (mut num, mut den) = sum_of_rationals(a.iter().zip(wt).map(|(&x, &w)| (vec![w], vec![one, -x])).collect());
        num.resize(a.len(), zero);
        den.resize(a.len() + 1, zero);
        return (num, den);
    }
    const D: usize = 6;
    let n = a.len().next_power_of_two();
    let k = n.trailing_zeros() as usize;
    let (mut f, mut g) = (vec![zero; n], vec![zero; n]);
    for i in 0..a.len() {
        f[i] = -a[i];
        g[i] = wt[i];
    }
    let (mut nf, mut ng) = (vec![zero; n], vec![zero; n]);
    for d in 0..k {
        let b = 1 << d;
        if d < D {
            nf.fill(zero);
            ng.fill(zero);
            for l in (0..n).step_by(2 * b) {
                for i in 0..b {
                    for j in 0..b {
                        let v = f[l + i] * f[l + b + j];
                        nf[l + i + j] += v;
                        let v = f[l + i] * g[l + b + j] + f[l + b + i] * g[l + j];
                        ng[l + i + j] += v;
                    }
                }
                for i in 0..b {
                    let v = f[l + i] + f[l + b + i];
                    nf[l + b + i] += v;
                    let v = g[l + i] + g[l + b + i];
                    ng[l + b + i] += v;
                }
            }
        } else {
            for l in (0..n).step_by(2 * b) {
                let mut parts = [
                    f[l..l + b].to_vec(),
                    f[l + b..l + 2 * b].to_vec(),
                    g[l..l + b].to_vec(),
                    g[l + b..l + 2 * b].to_vec(),
                ];
                for p in parts.iter_mut() {
                    if d == D {
                        p.resize(2 * b, zero);
                        ntt(p, false);
                    } else {
                        ntt_doubling(p);
                    }
                }
                let [mut f1, mut f2, g1, g2] = parts;
                for i in 0..b {
                    f1[i] += one;
                    f2[i] += one;
                }
                for i in b..2 * b {
                    f1[i] -= one;
                    f2[i] -= one;
                }
                for i in 0..2 * b {
                    nf[l + i] = f1[i] * f2[i] - one;
                    ng[l + i] = g1[i] * f2[i] + g2[i] * f1[i];
                }
            }
        }
        std::mem::swap(&mut f, &mut nf);
        std::mem::swap(&mut g, &mut ng);
    }
    if k > D {
        ntt(&mut f, true);
        ntt(&mut g, true);
    }
    f.push(one);
    f.reverse();
    g.reverse();
    f.truncate(a.len() + 1);
    g.truncate(a.len());
    (g, f)
}
// endregion

// region: SumOfPowers requires=ConvolutionAll,SumOfRationals,Binomial
/// f = ∏ (1 - a_i x) のとき、p[k] = Σ_i a_i^k(k = 0..=lim)。n - x f'/f の係数。
pub fn sum_of_power_of_roots<M: Modulus>(f: &[StaticModInt<M>], lim: usize) -> Vec<StaticModInt<M>> {
    if f.is_empty() {
        return Vec::new();
    }
    let n = f.len() - 1;
    let mut g: Vec<StaticModInt<M>> = (0..=n).map(|i| f[i] * (n - i)).collect();
    g.resize(lim + 1, StaticModInt::raw(0));
    let mut f = f.to_vec();
    f.resize(lim + 1, StaticModInt::raw(0));
    fps_div(&g, &f)
}

// 冪和 p[0..=len] から ∏ (1 - c x) を復元する(exp(-Σ p_k x^k / k))
fn sop_from_power_sums<M: Modulus>(mut a: Vec<StaticModInt<M>>) -> Vec<StaticModInt<M>> {
    if a.is_empty() {
        return a;
    }
    let len = a.len() - 1;
    let mut binom = Binomial::<StaticModInt<M>>::new(len.max(1));
    a[0] = StaticModInt::raw(0);
    for i in 1..=len {
        a[i] = -a[i] * binom.inv(i);
    }
    fps_exp(&a)
}

/// f = ∏ (1 - a_i x)、g = ∏ (1 - b_j x) のとき ∏_{i,j} (1 - a_i b_j x)。
/// https://codeforces.com/blog/entry/103136
pub fn composed_product<M: Modulus>(f: &[StaticModInt<M>], g: &[StaticModInt<M>]) -> Vec<StaticModInt<M>> {
    // 空は零多項式。根が定まらないので空を返す
    if f.is_empty() || g.is_empty() {
        return Vec::new();
    }
    let nm = (f.len() - 1) * (g.len() - 1);
    let (a, b) = (sum_of_power_of_roots(f, nm), sum_of_power_of_roots(g, nm));
    sop_from_power_sums((0..=nm).map(|i| a[i] * b[i]).collect())
}

/// f = ∏ (1 - a_i x)、g = ∏ (1 - b_j x) のとき ∏_{i,j} (1 - (a_i + b_j) x)。
pub fn composed_sum<M: Modulus>(f: &[StaticModInt<M>], g: &[StaticModInt<M>]) -> Vec<StaticModInt<M>> {
    if f.is_empty() || g.is_empty() {
        return Vec::new();
    }
    let nm = (f.len() - 1) * (g.len() - 1);
    let mut binom = Binomial::<StaticModInt<M>>::new(nm.max(1));
    let mut a = sum_of_power_of_roots(f, nm);
    let mut b = sum_of_power_of_roots(g, nm);
    for i in 0..=nm {
        a[i] *= binom.ifact(i);
        b[i] *= binom.ifact(i);
    }
    let mut c = convolution(&a, &b);
    c.truncate(nm + 1);
    for (i, x) in c.iter_mut().enumerate() {
        *x *= binom.fact(i);
    }
    sop_from_power_sums(c)
}

/// p[k] = Σ_{x ∈ a} x^k(k = 0..=n)。
pub fn sum_of_powers<M: Modulus>(a: &[StaticModInt<M>], n: usize) -> Vec<StaticModInt<M>> {
    let mut f = convolution_all_1(a);
    f.resize(n + 1, StaticModInt::raw(0));
    let mut f = fps_log(&f);
    for (i, x) in f.iter_mut().enumerate() {
        *x = -*x * i;
    }
    f[0] = StaticModInt::new(a.len());
    f
}

/// p[k] = Σ_{l <= i < r} i^k(k = 0..=n)。
pub fn sum_of_powers_iota<M: Modulus>(l: i64, r: i64, n: usize) -> Vec<StaticModInt<M>> {
    let mut binom = Binomial::<StaticModInt<M>>::new(n + 1);
    let (ml, mr) = (StaticModInt::<M>::new(l), StaticModInt::<M>::new(r));
    let (mut pl, mut pr) = (StaticModInt::<M>::raw(1), StaticModInt::<M>::raw(1));
    let (mut f, mut g) = (Vec::with_capacity(n + 1), Vec::with_capacity(n + 1));
    for i in 1..=n + 1 {
        pl *= ml;
        pr *= mr;
        f.push((pr - pl) * binom.ifact(i));
        g.push(binom.ifact(i));
    }
    let mut f = fps_div(&f, &g);
    for (i, x) in f.iter_mut().enumerate() {
        *x *= binom.fact(i);
    }
    f
}

/// p[k] = Σ_i c_i a_i^k(k = 0..=n)。
pub fn sum_of_powers_with_coef<M: Modulus>(
    a: &[StaticModInt<M>],
    c: &[StaticModInt<M>],
    n: usize,
) -> Vec<StaticModInt<M>> {
    let (mut num, mut den) = sum_of_rationals_1(a, c);
    num.resize(n + 1, StaticModInt::raw(0));
    den.resize(n + 1, StaticModInt::raw(0));
    let mut f = convolution(&fps_inv(&den), &num);
    f.truncate(n + 1);
    f
}

/// Σ_i a_i e^{b_i x} の 0..=n 次の係数。$O(M \log^2 M + N \log N)$。
pub fn sum_of_exp_bx<M: Modulus>(n: usize, a: &[StaticModInt<M>], b: &[StaticModInt<M>]) -> Vec<StaticModInt<M>> {
    let mut binom = Binomial::<StaticModInt<M>>::new(n);
    let mut f = sum_of_powers_with_coef(b, a, n);
    for (i, x) in f.iter_mut().enumerate() {
        *x *= binom.ifact(i);
    }
    f
}
// endregion

// region: PartialFracDecomposition1 requires=Fps
/// f(x) / ∏ (1 - a_i x) = Σ b_i / (1 - a_i x) となる b(a_i は相異なる、deg f < N)。
pub fn partial_frac_decomposition_1<M: Modulus>(f: &[StaticModInt<M>], a: &[StaticModInt<M>]) -> Vec<StaticModInt<M>> {
    let n = a.len();
    assert!(f.len() <= n);
    let zero = StaticModInt::<M>::raw(0);
    let tree = SubproductTree::new(a);
    let mut f = f.to_vec();
    f.resize(n, zero);
    f.reverse();
    // ∏ (x - a_i) の微分
    let mut g = tree.top().to_vec();
    g.resize(n + 1, zero);
    g.reverse();
    let dg: Vec<StaticModInt<M>> = (0..n).map(|i| g[i + 1] * (i + 1)).collect();
    let (num, den) = (tree.evaluation(&f), tree.evaluation(&dg));
    (0..n).map(|i| num[i] / den[i]).collect()
}
// endregion

// region: CompositionBasic requires=SumOfPowers,PartialFracDecomposition1,StirlingNumber1
/// f(a + b x)。
pub fn composition_f_a_plus_bx<M: Modulus>(
    f: &[StaticModInt<M>],
    a: StaticModInt<M>,
    b: StaticModInt<M>,
) -> Vec<StaticModInt<M>> {
    let mut f = poly_taylor_shift(f, a);
    let mut pw = StaticModInt::<M>::raw(1);
    for x in f.iter_mut() {
        *x *= pw;
        pw *= b;
    }
    f
}

/// f((a + b x) / (c + d x)) を N 次(N = deg f)まで。
/// `ONLY_NUMERATOR = true` なら分母を払った (c + d x)^N f(...) = Σ f_i (a + b x)^i (c + d x)^{N-i}。
pub fn composition_f_a_plus_bx_div_c_plus_dx<M: Modulus, const ONLY_NUMERATOR: bool>(
    f: &[StaticModInt<M>],
    a: StaticModInt<M>,
    b: StaticModInt<M>,
    c: StaticModInt<M>,
    d: StaticModInt<M>,
) -> Vec<StaticModInt<M>> {
    if f.is_empty() {
        return Vec::new();
    }
    let n = f.len() - 1;
    let num = {
        let mut f = f.to_vec();
        if d.val() == 0 {
            let mut pw = StaticModInt::<M>::raw(1);
            for x in f.iter_mut().rev() {
                *x *= pw;
                pw *= c;
            }
            composition_f_a_plus_bx(&f, a, b)
        } else {
            // t = c + d x と置くと a + b x = a' + b' t
            let (a2, b2) = ((a * d - b * c) / d, b / d);
            let mut g = composition_f_a_plus_bx(&f, b2, a2);
            g.reverse();
            composition_f_a_plus_bx(&g, c, d)
        }
    };
    if ONLY_NUMERATOR {
        return num;
    }
    assert!(c.val() != 0);
    // c^{-N} (1 + (d / c) x)^{-N} を掛ける
    let mut g = vec![StaticModInt::<M>::raw(0); n + 1];
    g[0] = StaticModInt::raw(1);
    if n >= 1 {
        g[1] = d / c;
    }
    let g = fps_pow_1(&g, -StaticModInt::<M>::new(n));
    let mut res = convolution(&num, &g);
    res.truncate(n + 1);
    let cf = c.inv().pow(n as u64);
    res.iter_mut().for_each(|x| *x *= cf);
    res
}

/// N 次多項式 f について f(e^x) を 0..=N 次まで。$O(N \log^2 N)$。
/// f を途中で切ると答えが変わるので、欲しい次数より f が長いときも切らずに渡す。
pub fn composition_f_ex<M: Modulus>(f: &[StaticModInt<M>]) -> Vec<StaticModInt<M>> {
    if f.is_empty() {
        return Vec::new();
    }
    let b: Vec<StaticModInt<M>> = (0..f.len()).map(StaticModInt::new).collect();
    sum_of_exp_bx(f.len() - 1, f, &b)
}

/// f(e^x - 1)。
pub fn composition_f_ex_minus_1<M: Modulus>(f: &[StaticModInt<M>]) -> Vec<StaticModInt<M>> {
    composition_f_ex(&poly_taylor_shift(f, -StaticModInt::<M>::raw(1)))
}

/// f(1 - e^x)。
pub fn composition_f_1_minus_ex<M: Modulus>(f: &[StaticModInt<M>]) -> Vec<StaticModInt<M>> {
    let mut f = poly_taylor_shift(f, StaticModInt::raw(1));
    for x in f.iter_mut().skip(1).step_by(2) {
        *x = -*x;
    }
    composition_f_ex(&f)
}

/// x^n f(x + 1/x)(n = deg f)。長さ 2n + 1。平行移動と x → x^2 の置き換えで求める。$O(N \log N)$。
pub fn composition_f_x_plus_1x<M: Modulus>(f: &[StaticModInt<M>]) -> Vec<StaticModInt<M>> {
    if f.is_empty() {
        return Vec::new();
    }
    let n = f.len() - 1;
    let (two, zero) = (StaticModInt::<M>::raw(2), StaticModInt::<M>::raw(0));
    let mut f = poly_taylor_shift(f, two);
    f.reverse();
    let mut f = poly_taylor_shift(&f, -StaticModInt::<M>::new(4).inv());
    f.resize(2 * n + 1, zero);
    for i in (0..=n).rev() {
        f[2 * i] = f[i];
    }
    for i in 0..n {
        f[2 * i + 1] = zero;
    }
    let mut f = poly_taylor_shift(&f, two.inv());
    f.reverse();
    poly_taylor_shift(&f, -StaticModInt::<M>::raw(1))
}

/// f(log(1 - x)) を N 次(N = deg f)まで。下降冪への変換と部分分数分解で求める。$O(N \log^2 N)$。
pub fn composition_f_log_1_minus_x<M: Modulus>(f: &[StaticModInt<M>]) -> Vec<StaticModInt<M>> {
    if f.is_empty() {
        return Vec::new();
    }
    let n = f.len() - 1;
    let mut binom = Binomial::<StaticModInt<M>>::new(n);
    let f: Vec<StaticModInt<M>> = f.iter().enumerate().map(|(i, &x)| x * binom.fact(i)).collect();
    let mut s = stirling_number_1_n::<M>(n + 1, true);
    s.reverse();
    let mut f = convolution(&f, &s);
    f.truncate(n + 1);
    let a: Vec<StaticModInt<M>> = (0..=n).map(StaticModInt::new).collect();
    let mut f = partial_frac_decomposition_1(&f, &a);
    for x in f.iter_mut().skip(1).step_by(2) {
        *x = -*x;
    }
    poly_taylor_shift(&f, -StaticModInt::<M>::raw(1))
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_polynomial_gives_empty() {
        type M = Mod998244353;
        let e: Vec<StaticModInt<M>> = Vec::new();
        let f = vec![StaticModInt::<M>::new(1), StaticModInt::new(3)];
        assert!(sum_of_power_of_roots(&e, 3).is_empty());
        assert!(composed_product(&e, &f).is_empty());
        assert!(composed_product(&f, &e).is_empty());
        assert!(composed_sum(&e, &f).is_empty());
        assert!(composed_sum(&f, &e).is_empty());
        assert!(composition_f_a_plus_bx_div_c_plus_dx::<M, false>(&e, f[0], f[1], f[0], f[1]).is_empty());
        assert!(composition_f_ex(&e).is_empty());
        assert!(composition_f_ex_minus_1(&e).is_empty());
        assert!(composition_f_1_minus_ex(&e).is_empty());
        assert!(composition_f_x_plus_1x(&e).is_empty());
        assert!(composition_f_log_1_minus_x(&e).is_empty());
    }

    use crate::poly::ntt::convolution_naive;
    use crate::random::rng;
    use ac_library::{Mod998244353, Mod1000000007, ModInt998244353 as Mint};

    type Md = StaticModInt<Mod1000000007>;

    fn rv<M: Modulus>(n: usize) -> Vec<StaticModInt<M>> {
        (0..n).map(|_| StaticModInt::new(rng(M::VALUE as u64))).collect()
    }

    // f(g(x)) を n 次まで(素朴に)
    fn compose<M: Modulus>(f: &[StaticModInt<M>], g: &[StaticModInt<M>], n: usize) -> Vec<StaticModInt<M>> {
        let mut res = vec![StaticModInt::<M>::raw(0); n + 1];
        let mut pw = vec![StaticModInt::<M>::raw(0); n + 1];
        pw[0] = StaticModInt::raw(1);
        for &c in f {
            for i in 0..=n {
                res[i] += c * pw[i];
            }
            let mut nx = convolution_naive(&pw, g);
            nx.truncate(n + 1);
            nx.resize(n + 1, StaticModInt::raw(0));
            pw = nx;
        }
        res
    }

    fn exp_series<M: Modulus>(n: usize, minus_one: bool) -> Vec<StaticModInt<M>> {
        let mut e = vec![StaticModInt::<M>::raw(1); n + 1];
        for i in 1..=n {
            e[i] = e[i - 1] / StaticModInt::<M>::new(i);
        }
        if minus_one {
            e[0] = StaticModInt::raw(0);
        }
        e
    }

    fn run_products<M: Modulus>() {
        for n in (0..40).chain([64, 65, 127, 128, 129, 200, 300]) {
            let a = rv::<M>(n);
            let mut want = vec![StaticModInt::<M>::raw(1)];
            for &x in &a {
                want = convolution_naive(&want, &[StaticModInt::raw(1), -x]);
            }
            assert_eq!(convolution_all_1(&a), want, "{n}");
            assert_eq!(
                convolution_all(a.iter().map(|&x| vec![StaticModInt::raw(1), -x]).collect()),
                want
            );
            // Σ w / (1 - a x)
            let w = rv::<M>(n);
            let (num, den) = sum_of_rationals_1(&a, &w);
            assert_eq!(den, want, "{n}");
            let mut wn = vec![StaticModInt::<M>::raw(0); n];
            for i in 0..n {
                let mut p = vec![w[i]];
                for (j, &x) in a.iter().enumerate() {
                    if i != j {
                        p = convolution_naive(&p, &[StaticModInt::raw(1), -x]);
                    }
                }
                p.iter().enumerate().for_each(|(k, &v)| wn[k] += v);
            }
            assert_eq!(num, wn, "{n}");
            // 冪和
            let lim = 20;
            let ps: Vec<StaticModInt<M>> = (0..=lim).map(|k| a.iter().map(|x| x.pow(k)).sum()).collect();
            assert_eq!(sum_of_powers(&a, lim as usize), ps);
            assert_eq!(sum_of_power_of_roots(&want, lim as usize), ps);
            let pc: Vec<StaticModInt<M>> = (0..=lim).map(|k| (0..n).map(|i| w[i] * a[i].pow(k)).sum()).collect();
            assert_eq!(sum_of_powers_with_coef(&a, &w, lim as usize), pc);
        }
    }

    #[test]
    fn products_and_power_sums() {
        run_products::<Mod998244353>();
        run_products::<Mod1000000007>();
        for _ in 0..50 {
            let (l, r) = (rng(40) as i64 - 20, rng(40) as i64 - 20);
            let (l, r) = (l.min(r), l.max(r));
            let want: Vec<Mint> = (0..=8u64)
                .map(|k| {
                    (l..r)
                        .map(|i| if k == 0 { Mint::new(1) } else { Mint::new(i).pow(k) })
                        .sum()
                })
                .collect();
            assert_eq!(sum_of_powers_iota::<Mod998244353>(l, r, 8), want);
        }
        let g = sum_of_rationals::<Mod998244353>(Vec::new());
        assert_eq!(g, (vec![Mint::new(0)], vec![Mint::new(1)]));
    }

    #[test]
    fn composed() {
        for _ in 0..100 {
            let (n, m) = (rng(5) as usize, rng(5) as usize);
            let (a, b) = (rv::<Mod998244353>(n), rv::<Mod998244353>(m));
            let (f, g) = (convolution_all_1(&a), convolution_all_1(&b));
            let prod: Vec<Mint> = a.iter().flat_map(|&x| b.iter().map(move |&y| x * y)).collect();
            let sum: Vec<Mint> = a.iter().flat_map(|&x| b.iter().map(move |&y| x + y)).collect();
            assert_eq!(composed_product(&f, &g), convolution_all_1(&prod));
            assert_eq!(composed_sum(&f, &g), convolution_all_1(&sum));
        }
    }

    #[test]
    fn partial_frac() {
        for _ in 0..200 {
            let n = 1 + rng(12) as usize;
            // 相異なる a
            let a: Vec<Md> = (0..n).map(|i| Md::new(i as u64 * 1000 + rng(1000))).collect();
            let b = rv::<Mod1000000007>(n);
            let (num, _) = sum_of_rationals_1(&a, &b);
            assert_eq!(partial_frac_decomposition_1(&num, &a), b);
        }
    }

    #[test]
    fn compositions() {
        for _ in 0..200 {
            let n = rng(9) as usize;
            let f = rv::<Mod998244353>(n + 1);
            let (a, b, c, d) = (
                Mint::new(rng(5)),
                Mint::new(rng(5)),
                Mint::new(1 + rng(5)),
                Mint::new(rng(5)),
            );
            assert_eq!(composition_f_a_plus_bx(&f, a, b), compose(&f, &[a, b], n));
            // 分母を払った版
            let mut want = vec![Mint::new(0); n + 1];
            for i in 0..=n {
                let mut p = vec![f[i]];
                for _ in 0..i {
                    p = convolution_naive(&p, &[a, b]);
                }
                for _ in i..n {
                    p = convolution_naive(&p, &[c, d]);
                }
                p.iter().enumerate().for_each(|(k, &v)| want[k] += v);
            }
            assert_eq!(composition_f_a_plus_bx_div_c_plus_dx::<_, true>(&f, a, b, c, d), want);
            // (a + b x) / (c + d x) の級数に代入
            let mut den = vec![Mint::new(0); n + 1];
            den[0] = c;
            if n >= 1 {
                den[1] = d;
            }
            let mut g = convolution_naive(&[a, b], &fps_inv(&den));
            g.truncate(n + 1);
            assert_eq!(
                composition_f_a_plus_bx_div_c_plus_dx::<_, false>(&f, a, b, c, d),
                compose(&f, &g, n)
            );

            let e = exp_series::<Mod998244353>(n, false);
            let e1 = exp_series::<Mod998244353>(n, true);
            assert_eq!(composition_f_ex(&f), compose(&f, &e, n));
            assert_eq!(composition_f_ex_minus_1(&f), compose(&f, &e1, n));
            let neg: Vec<Mint> = e1.iter().map(|&x| -x).collect();
            assert_eq!(composition_f_1_minus_ex(&f), compose(&f, &neg, n));
            // log(1 - x) = -Σ x^k / k
            let lg: Vec<Mint> = (0..=n)
                .map(|k| if k == 0 { Mint::new(0) } else { -Mint::new(k).inv() })
                .collect();
            assert_eq!(composition_f_log_1_minus_x(&f), compose(&f, &lg, n));
            // x^n f(x + 1/x) = Σ f_i (x^2 + 1)^i x^{n-i}
            let mut want = vec![Mint::new(0); 2 * n + 1];
            for i in 0..=n {
                let mut p = vec![Mint::new(0); n - i + 1];
                p[n - i] = f[i];
                for _ in 0..i {
                    p = convolution_naive(&p, &[Mint::new(1), Mint::new(0), Mint::new(1)]);
                }
                p.iter().enumerate().for_each(|(k, &v)| want[k] += v);
            }
            assert_eq!(composition_f_x_plus_1x(&f), want);
            // Σ a e^{bx}
            let (ca, cb) = (rv::<Mod998244353>(4), rv::<Mod998244353>(4));
            let mut want = vec![Mint::new(0); n + 1];
            for i in 0..4 {
                let mut pw = Mint::new(1);
                for k in 0..=n {
                    want[k] += ca[i] * pw * e[k];
                    pw *= cb[i];
                }
            }
            assert_eq!(sum_of_exp_bx(n, &ca, &cb), want);
        }
    }
}
