//! 移植元: https://maspypy.github.io/library/seq/p_recursive.hpp,
//! poly/from_log_differentiation.hpp(kth), seq/famous/simple_permutations.hpp

use crate::linalg::matrix::solve_linear;
use crate::modint::linear::all_inverse;
use crate::poly::misc2::from_log_differentiation;
use crate::poly::misc3::{prefix_product_of_poly, prefix_product_of_poly_matrix};
use crate::poly::online::OnlineConvolution;
use ac_library::{Modulus, StaticModInt};

type Mi<M> = StaticModInt<M>;

// region: PRecursive requires=PrefixProductOfPoly,AllInverse
fn pr_eval<M: Modulus>(f: &[Mi<M>], x: Mi<M>) -> Mi<M> {
    f.iter().rev().fold(Mi::<M>::raw(0), |s, &c| s * x + c)
}

/// 数列 A が満たす多項式係数の漸化式 F_0(n) A[n+m] + F_1(n) A[n+m-1] + ... + F_m(n) A[n] = 0 を探す。
/// 階数 `max_m` 以下、係数の次数 `max_deg` 以下。A は (max_m + 1)(max_deg + 1) + max_m 項以上。見つからなければ `None`。
pub fn find_p_recursive<M: Modulus>(a: &[Mi<M>], max_m: usize, max_deg: usize) -> Option<Vec<Vec<Mi<M>>>> {
    let n = (1 + max_m) * (1 + max_deg);
    assert!(a.len() >= n + max_m);
    let zero = Mi::<M>::raw(0);
    let mut mat = vec![vec![zero; n]; n];
    for row in 0..n {
        for i in 0..=max_m {
            let mut pw = Mi::<M>::raw(1);
            for j in 0..=max_deg {
                mat[row][(1 + max_deg) * i + j] = a[row + max_m - i] * pw;
                pw *= Mi::<M>::new(row);
            }
        }
    }
    let (_, basis) = solve_linear(&mat, &vec![zero; n])?;
    let x = basis.first()?;
    let mut f: Vec<Vec<Mi<M>>> = (0..=max_m)
        .map(|i| {
            let mut g = x[(1 + max_deg) * i..(1 + max_deg) * (i + 1)].to_vec();
            while g.last().is_some_and(|c| *c == zero) {
                g.pop();
            }
            g
        })
        .collect();
    let lead = f.iter().position(|g| !g.is_empty())?;
    f.drain(..lead);
    let m = f.len() - 1;
    for i in 0..a.len() - m {
        let s = (0..=m).fold(zero, |s, j| s + pr_eval(&f[j], Mi::<M>::new(i)) * a[i + m - j]);
        if s != zero {
            return None;
        }
    }
    Some(f)
}

/// 階数 m ≥ 1 と次数 d を (m+1)(d+1) の小さい順に試し、最初に見つかった漸化式を返す。
/// `max_m` と `max_deg` を人が決めて何度も呼ぶ代わりになる。A は (m+1)(d+1) + m 項以上のものだけ試す
/// (項数が足りないと偶然の一致を拾うので、実際の階数・次数の 2 倍ほど欲しい)。
pub fn find_p_recursive_auto<M: Modulus>(a: &[Mi<M>]) -> Option<Vec<Vec<Mi<M>>>> {
    let mut cand: Vec<(usize, usize)> = (1..a.len())
        .flat_map(|m| (0..a.len()).map(move |d| (m, d)))
        .filter(|&(m, d)| (m + 1) * (d + 1) + m <= a.len())
        .collect();
    cand.sort_by_key(|&(m, d)| ((m + 1) * (d + 1), m));
    cand.into_iter().find_map(|(m, d)| find_p_recursive(a, m, d))
}

/// 漸化式 F で数列を A[0..=n] まで伸ばす。$O(n \cdot (\text{階数}) \cdot (\text{次数}))$。F_0(i) が 0 にならないこと。
pub fn extend_p_recursive<M: Modulus>(a: &[Mi<M>], f: &[Vec<Mi<M>>], n: usize) -> Vec<Mi<M>> {
    let m = f.len() - 1;
    if a.len() > n {
        return a[..=n].to_vec();
    }
    let zero = Mi::<M>::raw(0);
    let mut a = a.to_vec();
    a.resize(n + 1, zero);
    if n < m {
        return a;
    }
    let s: Vec<Mi<M>> = (0..=n - m).map(|i| pr_eval(&f[0], Mi::<M>::new(i))).collect();
    let s = all_inverse(&s);
    for i in 0..=n - m {
        let x = Mi::<M>::new(i);
        let v = (1..=m).fold(zero, |v, j| v + a[i + m - j] * pr_eval(&f[j], x));
        a[i + m] = -v * s[i];
    }
    a
}

/// 多項式係数の漸化式を満たす数列の第 k 項。a は最初の r 項以上(r は階数)、
/// fs は a[r+n] f_0(n) + a[r+n-1] f_1(n) + ... + a[n] f_r(n) = 0 の係数。$O(r^3 \sqrt{kd} + r^2 \sqrt{kd} \log (kd))$。
pub fn kth_term_of_p_recursive<M: Modulus>(a: &[Mi<M>], fs: &[Vec<Mi<M>>], k: usize) -> Mi<M> {
    if k < a.len() {
        return a[k];
    }
    let r = fs.len() - 1;
    assert!(a.len() >= r);
    if r == 0 {
        return Mi::<M>::raw(0);
    }
    // 状態 (A[n+r-1], ..., A[n]) を 1 つ進める行列。各段で両辺に F_0(n) を掛けているので、最後に F_0 の積で割る
    let mut mat = vec![vec![vec![]; r]; r];
    for i in 0..r {
        mat[0][i] = fs[i + 1].iter().map(|&x| -x).collect();
    }
    for i in 1..r {
        mat[i][i - 1] = fs[0].clone();
    }
    let cnt = k - r + 1;
    let res = prefix_product_of_poly_matrix(&mat, cnt);
    let ans = (0..r).fold(Mi::<M>::raw(0), |s, j| s + res[0][j] * a[r - 1 - j]);
    ans / prefix_product_of_poly(&fs[0], cnt)
}

/// 漸化式を探して第 k 項を求める。見つからなければ `None`。
pub fn interpolate_p_recursive<M: Modulus>(a: &[Mi<M>], max_m: usize, max_deg: usize, k: usize) -> Option<Mi<M>> {
    let fs = find_p_recursive(a, max_m, max_deg)?;
    Some(kth_term_of_p_recursive(a, &fs, k))
}
// endregion

// region: FromLogDifferentiationKth requires=PRecursive,FromLogDifferentiation
/// F'/F = a/b(F[0] = 1、b[0] = 1、a, b は低次)の解の [x^K] F。K が巨大でもよい。
pub fn from_log_differentiation_kth<M: Modulus>(k: usize, a: &[Mi<M>], b: &[Mi<M>]) -> Mi<M> {
    assert!(b[0].val() == 1 % M::VALUE);
    let r = a.len().max(b.len() - 1);
    if r == 0 {
        return Mi::<M>::raw((k == 0) as u32);
    }
    // b F' = a F の x^{n+r-1} の係数: Σ_i (b_i (n + r - i) - a_{i-1}) F_{n+r-i} = 0
    let c: Vec<Vec<Mi<M>>> = (0..=r)
        .map(|i| {
            let (mut c0, mut c1) = (Mi::<M>::raw(0), Mi::<M>::raw(0));
            if i < b.len() {
                c0 += Mi::<M>::new(r - i) * b[i];
                c1 += b[i];
            }
            if i >= 1 && i - 1 < a.len() {
                c0 -= a[i - 1];
            }
            vec![c0, c1]
        })
        .collect();
    let f = from_log_differentiation(r - 1, a, b);
    kth_term_of_p_recursive(&f, &c, k)
}
// endregion

// region: SimplePermutations requires=OnlineConvolution
/// Σ_{n>0} n! x^n の合成逆の係数(0..=n)。https://oeis.org/A059372
pub fn revert_transform_of_factorials<M: Modulus>(n: usize) -> Vec<Mi<M>> {
    // x Q' = Q^2 + (1 + x) Q' Q。R = Q^2 とおくと n Q_n = R_n + (n + 1) R_{n+1} / 2 + n R_n / 2。
    // Q = x + x^2 F とすると R = x^2 + 2 x^3 F + x^4 F^2 で、F^2 をオンライン畳み込みで作る
    let zero = Mi::<M>::raw(0);
    let mut q = vec![zero; n + 1];
    if n == 0 {
        return q;
    }
    let mut r = vec![zero; n + 2];
    q[1] = Mi::<M>::raw(1);
    r[2] = Mi::<M>::raw(1);
    let mut ff = vec![zero; n - 1];
    let inv2 = Mi::<M>::raw(2).inv();
    let mut x = OnlineConvolution::<M>::new();
    for i in 2..=n {
        let mut v = r[i] + Mi::<M>::new(i) * inv2 * r[i];
        if i >= 3 {
            v += Mi::<M>::new(i + 1) * ff[i - 3] * inv2;
        }
        q[i] = -v;
        ff[i - 2] = x.query(v, v);
        if i >= 3 {
            let t = ff[i - 3];
            r[i + 1] += t;
        }
        r[i + 1] -= v + v;
    }
    q
}

/// 単純順列(長さ 2 以上 n 未満の連続区間で、値も連続になるものがない順列)の個数を長さ 0..=n について。
/// $O(n \log^2 n)$。https://oeis.org/A111111 (長さ 3 以下は 0 を返す)
pub fn simple_permutations<M: Modulus>(n: usize) -> Vec<Mi<M>> {
    let mut s: Vec<Mi<M>> = revert_transform_of_factorials::<M>(n).iter().map(|&x| -x).collect();
    let two = Mi::<M>::raw(2);
    for i in 1..=n {
        if i == 1 {
            s[1] += Mi::<M>::raw(1);
        } else if i % 2 == 0 {
            s[i] -= two;
        } else {
            s[i] += two;
        }
    }
    s
}

/// 長さ n(4 以上)の単純順列を 1 つ作る。
pub fn find_one_simple(n: usize) -> Vec<usize> {
    assert!(n >= 4);
    let mut a = Vec::with_capacity(n);
    for i in 0..n / 2 {
        a.push(n / 2 + i);
        a.push(i);
    }
    if n % 2 == 1 {
        a.insert(1, n - 1);
    }
    a
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;
    use ac_library::{Mod998244353, Mod1000000007};

    fn check<M: Modulus>() {
        let v = |a: &[i64]| -> Vec<Mi<M>> { a.iter().map(|&x| Mi::<M>::new(x)).collect() };
        for _ in 0..100 {
            // (n + c0) a[n+2] = (p n + q) a[n+1] + (s n + t) a[n] の形を乱数で作る
            let m = 1 + rng(3) as usize;
            let d = rng(3) as usize;
            let mut fs: Vec<Vec<Mi<M>>> = (0..=m)
                .map(|_| (0..=d).map(|_| Mi::<M>::new(rng(M::VALUE as u64))).collect())
                .collect();
            fs[0] = v(&[1 + rng(5) as i64, 1]);
            let init: Vec<Mi<M>> = (0..m).map(|_| Mi::<M>::new(rng(M::VALUE as u64))).collect();
            let n = 300;
            let a = extend_p_recursive(&init, &fs, n);
            for i in 0..=n - m {
                let s = (0..=m).fold(Mi::<M>::raw(0), |s, j| {
                    s + pr_eval(&fs[j], Mi::<M>::new(i)) * a[i + m - j]
                });
                assert_eq!(s.val(), 0);
            }
            for k in [0, 1, m, m + 1, 17, 200, 300] {
                assert_eq!(kth_term_of_p_recursive(&init, &fs, k), a[k]);
            }
            let need = (1 + m) * (2 + d) + m + 5;
            let found = find_p_recursive(&a[..need], m, d.max(1)).unwrap();
            assert_eq!(extend_p_recursive(&a[..need], &found, n), a);
            assert_eq!(interpolate_p_recursive(&a[..need], m, d.max(1), 250), Some(a[250]));
        }
        // 中央二項係数 C(2n, n): (n + 1) a[n+1] = (4n + 2) a[n]
        let c: Vec<Mi<M>> = v(&[1, 2, 6, 20, 70, 252, 924, 3432]);
        let fs = find_p_recursive(&c, 1, 1).unwrap();
        assert_eq!(fs.len(), 2);
        let ratio = fs[0][1].inv();
        let normalized: Vec<Vec<Mi<M>>> = fs.iter().map(|f| f.iter().map(|&x| x * ratio).collect()).collect();
        assert_eq!(normalized, vec![v(&[1, 1]), v(&[-2, -4])]);
        // 階数・次数を指定せずに、C(2n, n) の (m, d) = (1, 1) の式が見つかる
        let auto = find_p_recursive_auto(&c).unwrap();
        assert_eq!(auto.len(), 2);
        assert_eq!(extend_p_recursive(&c[..3], &auto, 7), c);
        // 乱数列には低階の漸化式がない
        let rnd: Vec<Mi<M>> = (0..30).map(|_| Mi::<M>::new(rng(M::VALUE as u64))).collect();
        assert!(find_p_recursive(&rnd, 2, 2).is_none());

        for _ in 0..100 {
            let a: Vec<Mi<M>> = (0..rng(4)).map(|_| Mi::<M>::new(rng(M::VALUE as u64))).collect();
            let mut b: Vec<Mi<M>> = (0..1 + rng(4)).map(|_| Mi::<M>::new(rng(M::VALUE as u64))).collect();
            b[0] = Mi::<M>::raw(1);
            let f = from_log_differentiation(200, &a, &b);
            for k in [0, 1, 2, 3, 5, 50, 200] {
                assert_eq!(from_log_differentiation_kth(k, &a, &b), f[k], "k = {k}");
            }
        }
    }

    #[test]
    fn p_recursive() {
        check::<Mod998244353>();
        check::<Mod1000000007>();
    }

    fn is_simple(p: &[usize]) -> bool {
        let n = p.len();
        for l in 0..n {
            let (mut lo, mut hi) = (p[l], p[l]);
            for r in l + 1..n {
                lo = lo.min(p[r]);
                hi = hi.max(p[r]);
                if hi - lo == r - l && r - l + 1 < n {
                    return false;
                }
            }
        }
        true
    }

    #[test]
    fn simple() {
        let mut want = vec![0u32; 9];
        for n in 0..=8usize {
            let mut p: Vec<usize> = (0..n).collect();
            let mut c = vec![0; n];
            let mut cnt = is_simple(&p) as u32;
            let mut i = 0;
            // Heap のアルゴリズムで全順列
            while i < n {
                if c[i] < i {
                    if i % 2 == 0 {
                        p.swap(0, i);
                    } else {
                        p.swap(c[i], i);
                    }
                    cnt += is_simple(&p) as u32;
                    c[i] += 1;
                    i = 0;
                } else {
                    c[i] = 0;
                    i += 1;
                }
            }
            want[n] = cnt;
        }
        for n in 0..=8 {
            let got = simple_permutations::<Mod998244353>(n);
            for i in 4..=n {
                assert_eq!(got[i].val(), want[i], "n = {n}, i = {i}");
            }
        }
        let q = revert_transform_of_factorials::<Mod998244353>(6);
        let m = 998244353i64;
        assert_eq!(
            q.iter()
                .map(|x| (x.val() as i64 + m / 2) % m - m / 2)
                .collect::<Vec<_>>(),
            [0, 1, -2, 2, -4, -4, -48]
        );
        for n in 4..=40 {
            let p = find_one_simple(n);
            let mut s = p.clone();
            s.sort();
            assert_eq!(s, (0..n).collect::<Vec<_>>());
            assert!(is_simple(&p));
        }
    }
}
