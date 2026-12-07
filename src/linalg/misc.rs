//! 移植元: https://maspypy.github.io/library/linalg/ の
//! basis, frobenius, adjugate_matrix, characteristic_poly, det_A_plus_xB, diagonalize_triangular_matrix,
//! hafnian, matrix_lowrank_update, maximum_weighted_basis, rank_for_all_column_subset, rot90, transpose,
//! solve_linear_lower, solve_linear_real, ecottea_matrix_dp

use crate::linalg::matrix::{matrix_inv, matrix_mul, matrix_rank};
use crate::poly::fps::poly_taylor_shift;
use crate::poly::misc::convolution_all;
use crate::poly::ntt::convolution_naive;
use crate::random::rng;
use crate::setfunc::sps::sps_exp;
use ac_library::{Modulus, StaticModInt};
use std::collections::{BTreeMap, VecDeque};
use std::ops::{Add, Sub};

// region: LinearBasis
/// ベクトルの基底を、元のベクトルの線形結合としての表し方つきで持つ。
/// `basis[i]` は i 番目に追加に成功したベクトル。`solve` の答えは basis の係数。
#[derive(Clone)]
pub struct Basis<M: Modulus> {
    n: usize,
    pub rank: usize,
    pub basis: Vec<Vec<StaticModInt<M>>>,
    // 上三角にした基底([i][i] = 1)と、それを basis で表す係数
    rbasis: Vec<Vec<StaticModInt<M>>>,
    way: Vec<Vec<StaticModInt<M>>>,
}

impl<M: Modulus> Basis<M> {
    pub fn new(max_dim: usize) -> Self {
        let zero = StaticModInt::<M>::raw(0);
        Self {
            n: max_dim,
            rank: 0,
            basis: vec![],
            rbasis: vec![vec![zero; max_dim]; max_dim],
            way: vec![vec![zero; max_dim]; max_dim],
        }
    }

    fn reduce(&self, x: &mut [StaticModInt<M>]) -> Vec<StaticModInt<M>> {
        let n = self.n;
        let mut cf = vec![StaticModInt::<M>::raw(0); n];
        for i in 0..n {
            if self.rbasis[i][i].val() == 1 % M::VALUE {
                cf[i] = x[i];
                let c = cf[i];
                for j in i..n {
                    x[j] -= c * self.rbasis[i][j];
                }
            }
        }
        cf
    }

    fn combine(&self, cf: &[StaticModInt<M>]) -> Vec<StaticModInt<M>> {
        let mut ans = vec![StaticModInt::<M>::raw(0); self.rank];
        for i in 0..self.n {
            if cf[i].val() != 0 {
                for j in 0..self.rank {
                    ans[j] += cf[i] * self.way[i][j];
                }
            }
        }
        ans
    }

    /// x = Σ c_j basis[j] となる c。張られていなければ `None`。$O(n^2)$。
    pub fn solve(&self, x: &[StaticModInt<M>]) -> Option<Vec<StaticModInt<M>>> {
        let mut x = x.to_vec();
        let cf = self.reduce(&mut x);
        if x.iter().any(|v| v.val() != 0) {
            return None;
        }
        Some(self.combine(&cf))
    }

    /// 張られていれば係数を返す。張られていなければ基底に加えて `None`。
    pub fn solve_or_add(&mut self, x: &[StaticModInt<M>]) -> Option<Vec<StaticModInt<M>>> {
        let y = x.to_vec();
        let mut x = x.to_vec();
        let mut cf = self.reduce(&mut x);
        let Some(p) = x.iter().position(|v| v.val() != 0) else {
            return Some(self.combine(&cf));
        };
        let n = self.n;
        let c = x[p].inv();
        x[p..].iter_mut().for_each(|v| *v *= c);
        cf.iter_mut().for_each(|v| *v *= c);
        self.basis.push(y);
        self.rbasis[p] = x;
        let mut row = std::mem::take(&mut self.way[p]);
        row[self.rank] = c;
        for i in 0..n {
            if cf[i].val() != 0 {
                for j in 0..self.rank {
                    row[j] -= cf[i] * self.way[i][j];
                }
            }
        }
        self.way[p] = row;
        self.rank += 1;
        None
    }

    /// rank が r だった時点まで戻す。
    pub fn rollback(&mut self, r: usize) {
        let zero = StaticModInt::<M>::raw(0);
        while self.rank > r {
            self.rank -= 1;
            self.basis.pop();
            for i in 0..self.n {
                if self.way[i][self.rank] != zero {
                    self.rbasis[i].fill(zero);
                    self.way[i].fill(zero);
                }
            }
        }
    }
}
// endregion

// region: FrobeniusForm requires=LinearBasis,Matrix,ConvolutionAll,Rng
/// フロベニウス標準形(有理標準形)。P^{-1} A P = diag(companion(f_0), companion(f_1), ...)。
/// 行列の冪、行列を多項式に代入した値、固有多項式が求まる。構築 $O(N^3)$(乱択、失敗確率 O(N / mod) でやり直す)。
/// https://codeforces.com/blog/entry/124815
pub struct FrobeniusForm<M: Modulus> {
    n: usize,
    a: Vec<Vec<StaticModInt<M>>>,
    pub p: Vec<Vec<StaticModInt<M>>>,
    pub ip: Vec<Vec<StaticModInt<M>>>,
    /// 各ブロックの多項式を x^k ≡ f[0] + f[1] x + ... + f[k-1] x^{k-1} の形で持つ
    pub f: Vec<Vec<StaticModInt<M>>>,
}

// f を x^d - g(x) で割った余りにして、商を返す
fn frob_divmod<M: Modulus>(f: &mut Vec<StaticModInt<M>>, g: &[StaticModInt<M>]) -> Vec<StaticModInt<M>> {
    let zero = StaticModInt::<M>::raw(0);
    while f.last().is_some_and(|x| *x == zero) {
        f.pop();
    }
    let d = g.len();
    let mut q = vec![];
    for i in (d..f.len()).rev() {
        let c = f[i];
        q.push(c);
        for j in 0..d {
            f[i - d + j] += c * g[j];
        }
        f[i] = zero;
    }
    while f.last().is_some_and(|x| *x == zero) {
        f.pop();
    }
    q.reverse();
    q
}

// x^e mod (x^d - g(x))
fn frob_powmod<M: Modulus>(g: &[StaticModInt<M>], e: u64) -> Vec<StaticModInt<M>> {
    if e < g.len() as u64 {
        let mut f = vec![StaticModInt::<M>::raw(0); e as usize + 1];
        f[e as usize] = StaticModInt::raw(1);
        return f;
    }
    let f = frob_powmod(g, e / 2);
    let mut f = convolution_naive(&f, &f);
    if e & 1 == 1 {
        f.insert(0, StaticModInt::raw(0));
    }
    frob_divmod(&mut f, g);
    f
}

impl<M: Modulus> FrobeniusForm<M> {
    pub fn new(a: &[Vec<StaticModInt<M>>]) -> Self {
        let n = a.len();
        let mut res = Self {
            n,
            a: a.to_vec(),
            p: vec![],
            ip: vec![],
            f: vec![],
        };
        while !res.trial() {}
        res
    }

    fn apply(&self, v: &[StaticModInt<M>]) -> Vec<StaticModInt<M>> {
        self.a
            .iter()
            .map(|row| {
                row.iter()
                    .zip(v)
                    .fold(StaticModInt::<M>::raw(0), |s, (&x, &y)| s + x * y)
            })
            .collect()
    }

    fn trial(&mut self) -> bool {
        let n = self.n;
        let mut vs: Vec<Vec<StaticModInt<M>>> = vec![];
        self.f.clear();
        let mut s = Basis::<M>::new(n);
        while s.rank < n {
            let r = s.rank;
            let mut v: Vec<StaticModInt<M>> = (0..n).map(|_| StaticModInt::new(rng(M::VALUE as u64))).collect();
            vs.push(v.clone());
            let cf = loop {
                match s.solve_or_add(&v) {
                    None => v = self.apply(&v),
                    Some(cf) => break cf,
                }
            };
            let f = cf[r..].to_vec();
            if f.is_empty() {
                return false;
            }
            self.f.push(f.clone());
            if vs.len() == 1 {
                continue;
            }
            // これまでのブロックへの射影を引いて、新しいブロックが独立な巡回部分空間になるよう取り直す
            let mut v = vs.last().unwrap().clone();
            let mut st = 0;
            for k in 0..vs.len() - 1 {
                let d = self.f[k].len();
                let mut rem = cf[st..st + d].to_vec();
                let q = frob_divmod(&mut rem, &f);
                if !rem.is_empty() {
                    return false;
                }
                for (i, &qi) in q.iter().enumerate() {
                    for j in 0..n {
                        v[j] -= qi * s.basis[st + i][j];
                    }
                }
                st += d;
            }
            s.rollback(r);
            *vs.last_mut().unwrap() = v.clone();
            for i in 0..f.len() {
                s.solve_or_add(&v);
                if i + 1 < f.len() {
                    v = self.apply(&v);
                }
            }
        }
        if s.rank != n {
            return false;
        }
        self.p = (0..n).map(|i| (0..n).map(|j| s.basis[j][i]).collect()).collect();
        if n == 0 {
            self.ip = vec![];
            return true;
        }
        match matrix_inv(&self.p) {
            Some((_, ip)) => {
                self.ip = ip;
                true
            }
            None => false,
        }
    }

    // ブロックごとに、多項式 f を companion 行列に代入したものを並べて P, P^{-1} で挟む
    fn assemble(&self, polys: Vec<Vec<StaticModInt<M>>>) -> Vec<Vec<StaticModInt<M>>> {
        let n = self.n;
        let mut x = vec![vec![StaticModInt::<M>::raw(0); n]; n];
        let mut s = 0;
        for (k, mut f) in polys.into_iter().enumerate() {
            let d = self.f[k].len();
            for j in 0..d {
                for (i, &c) in f.iter().enumerate() {
                    x[s + i][s + j] = c;
                }
                if j == d - 1 {
                    break;
                }
                f.insert(0, StaticModInt::raw(0));
                frob_divmod(&mut f, &self.f[k]);
            }
            s += d;
        }
        if n == 0 {
            return x;
        }
        matrix_mul(&matrix_mul(&self.p, &x), &self.ip)
    }

    /// A^e。$O(N^3 + N^2 \log e)$。
    pub fn pow(&self, e: usize) -> Vec<Vec<StaticModInt<M>>> {
        let e = e as u64;
        self.assemble(self.f.iter().map(|g| frob_powmod(g, e)).collect())
    }

    /// 多項式 p に A を代入した行列 p(A)。$O(N^3 + N \deg p)$。
    pub fn poly_eval(&self, p: &[StaticModInt<M>]) -> Vec<Vec<StaticModInt<M>>> {
        self.assemble(
            self.f
                .iter()
                .map(|g| {
                    let mut f = p.to_vec();
                    frob_divmod(&mut f, g);
                    f
                })
                .collect(),
        )
    }

    /// 固有多項式 det(xI - A)(低い次数から、長さ N + 1)。
    pub fn characteristic_poly(&self) -> Vec<StaticModInt<M>> {
        let polys = self
            .f
            .iter()
            .map(|f| {
                let mut g: Vec<StaticModInt<M>> = f.iter().map(|&x| -x).collect();
                g.push(StaticModInt::raw(1));
                g
            })
            .collect();
        convolution_all(polys)
    }
}

/// 余因子行列 adj(A)(A adj(A) = det(A) I)。A が正則でなくても求まる。$O(N^3)$。
pub fn adjugate_matrix<M: Modulus>(a: &[Vec<StaticModInt<M>>]) -> Vec<Vec<StaticModInt<M>>> {
    let n = a.len();
    let x = FrobeniusForm::new(a);
    let mut f = x.characteristic_poly();
    if n % 2 == 0 {
        f.iter_mut().for_each(|c| *c = -*c);
    }
    f.remove(0);
    x.poly_eval(&f)
}
// endregion

// region: CharacteristicPoly requires=Matrix,Fps,Rng
/// P^{-1} A P の形の変換でヘッセンベルグ行列(対角の 1 つ下より下が 0)にする。
pub fn to_hessenberg_matrix<M: Modulus>(a: &mut [Vec<StaticModInt<M>>]) {
    let n = a.len();
    let zero = StaticModInt::<M>::raw(0);
    for k in 0..n.saturating_sub(2) {
        if let Some(i) = (k + 1..n).find(|&i| a[i][k] != zero) {
            if i != k + 1 {
                a.swap(i, k + 1);
                for row in a.iter_mut() {
                    row.swap(i, k + 1);
                }
            }
        }
        if a[k + 1][k] == zero {
            continue;
        }
        let inv = a[k + 1][k].inv();
        for i in k + 2..n {
            let c = a[i][k] * inv;
            if c == zero {
                continue;
            }
            // i 行目 -= (k+1) 行目 * c、(k+1) 列目 += i 列目 * c
            let (up, lo) = a.split_at_mut(i);
            for j in 0..n {
                let t = up[k + 1][j] * c;
                lo[0][j] -= t;
            }
            for row in a.iter_mut() {
                let t = row[i] * c;
                row[k + 1] += t;
            }
        }
    }
}

/// 固有多項式 det(xI - A)(低い次数から、長さ N + 1)。ヘッセンベルグ行列にして最後の列で場合分けする DP。$O(N^3)$。
pub fn characteristic_poly<M: Modulus>(a: &[Vec<StaticModInt<M>>]) -> Vec<StaticModInt<M>> {
    let n = a.len();
    let mut a = a.to_vec();
    to_hessenberg_matrix(&mut a);
    let zero = StaticModInt::<M>::raw(0);
    let mut dp: Vec<Vec<StaticModInt<M>>> = vec![vec![StaticModInt::raw(1)]];
    for k in 0..n {
        let mut cur = vec![zero; k + 2];
        // (k, k) 成分を使う場合
        for i in 0..=k {
            cur[i + 1] += dp[k][i];
            cur[i] -= dp[k][i] * a[k][k];
        }
        // 下側の対角の積を持ちながら、(i, k) 成分を使う場合
        let mut prod = StaticModInt::<M>::raw(1);
        for i in (0..k).rev() {
            prod *= a[i + 1][i];
            let c = prod * a[i][k];
            for j in 0..dp[i].len() {
                cur[j] -= dp[i][j] * c;
            }
        }
        dp.push(cur);
    }
    dp.pop().unwrap()
}

/// det(A + xB) を x の N 次多項式として返す。$O(N^3)$。乱択で、確率 N / mod で誤る(全部 0 を返す)。
pub fn det_a_plus_xb<M: Modulus>(a: &[Vec<StaticModInt<M>>], b: &[Vec<StaticModInt<M>>]) -> Vec<StaticModInt<M>> {
    let n = a.len();
    let zero = StaticModInt::<M>::raw(0);
    if n == 0 {
        return vec![StaticModInt::raw(1)];
    }
    // x を x + s にずらして A + sB を正則にし、det(A') det(I + x B A'^{-1}) を固有多項式から求める
    let s = StaticModInt::<M>::new(rng(M::VALUE as u64));
    let a: Vec<Vec<StaticModInt<M>>> = (0..n)
        .map(|i| (0..n).map(|j| a[i][j] + s * b[i][j]).collect())
        .collect();
    let Some((det_a, inv_a)) = matrix_inv(&a) else {
        return vec![zero; n + 1];
    };
    let mut b = matrix_mul(b, &inv_a);
    b.iter_mut().for_each(|r| r.iter_mut().for_each(|x| *x = -*x));
    let mut f = characteristic_poly(&b);
    f.reverse();
    f.iter_mut().for_each(|x| *x *= det_a);
    poly_taylor_shift(&f, -s)
}
// endregion

// region: MatrixUtil requires=Matrix
type ModMat<M> = Vec<Vec<StaticModInt<M>>>;

/// 転置。
pub fn transpose<T: Clone>(a: &[Vec<T>]) -> Vec<Vec<T>> {
    let (h, w) = (a.len(), a.first().map_or(0, |r| r.len()));
    (0..w).map(|j| (0..h).map(|i| a[i][j].clone()).collect()).collect()
}

/// 90 度回転(`counter_clockwise` なら反時計回り)。
pub fn rot90<T: Clone>(a: &[Vec<T>], counter_clockwise: bool) -> Vec<Vec<T>> {
    let (h, w) = (a.len(), a.first().map_or(0, |r| r.len()));
    if counter_clockwise {
        (0..w)
            .map(|i| (0..h).map(|j| a[j][w - 1 - i].clone()).collect())
            .collect()
    } else {
        (0..w)
            .map(|i| (0..h).map(|j| a[h - 1 - j][i].clone()).collect())
            .collect()
    }
}

/// 対角成分が相異なる三角行列の対角化。P^{-1} A P = diag(D) となる (D, P, P^{-1})。$O(N^3)$。
/// https://codeforces.com/contest/1540/problem/E
pub fn diagonalize_triangular_matrix<M: Modulus>(
    a: &[Vec<StaticModInt<M>>],
) -> (Vec<StaticModInt<M>>, ModMat<M>, ModMat<M>) {
    let n = a.len();
    let zero = StaticModInt::<M>::raw(0);
    let lower = (0..n).all(|i| (i + 1..n).all(|j| a[i][j] == zero));
    let upper = (0..n).all(|i| (0..i).all(|j| a[i][j] == zero));
    assert!(lower || upper);
    if !upper {
        let (d, p, q) = diagonalize_triangular_matrix(&transpose(a));
        return (d, transpose(&q), transpose(&p));
    }
    let d: Vec<StaticModInt<M>> = (0..n).map(|k| a[k][k]).collect();
    assert!((0..n).all(|j| (0..j).all(|i| d[i] != d[j])));
    let mut p = vec![vec![zero; n]; n];
    for k in 0..n {
        // 固有値 d[k] の固有ベクトルを後退代入で求める
        let mut x = vec![zero; n];
        x[k] = StaticModInt::raw(1);
        for i in (0..k).rev() {
            let s = (i + 1..=k).fold(zero, |s, j| s + a[i][j] * x[j]);
            x[i] = s / (d[k] - d[i]);
        }
        for i in 0..n {
            p[i][k] = x[i];
        }
    }
    let q = if n == 0 { vec![] } else { matrix_inv(&p).unwrap().1 };
    (d, p, q)
}

/// 下三角で正則な行列についての連立一次方程式 A x = b。前進代入、$O(N^2)$。
pub fn solve_linear_lower<M: Modulus>(a: &[Vec<StaticModInt<M>>], b: &[StaticModInt<M>]) -> Vec<StaticModInt<M>> {
    let n = a.len();
    let zero = StaticModInt::<M>::raw(0);
    assert!((0..n).all(|i| a[i][i] != zero && a[i][i + 1..].iter().all(|x| *x == zero)));
    let mut b = b.to_vec();
    for i in 0..n {
        let s = (0..i).fold(zero, |s, j| s + a[i][j] * b[j]);
        b[i] = (b[i] - s) / a[i][i];
    }
    b
}

/// 実数の連立一次方程式 A x = b(正方で正則)。部分ピボット選択つきの掃き出し法、$O(N^3)$。
/// https://codeforces.com/contest/267/problem/C
pub fn solve_linear_real(a: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let n = a.len();
    assert!(b.len() == n && a.iter().all(|r| r.len() == n));
    let (mut a, mut b) = (a.to_vec(), b.to_vec());
    for i in 0..n {
        let k = (i..n).max_by(|&x, &y| a[x][i].abs().total_cmp(&a[y][i].abs())).unwrap();
        a.swap(i, k);
        b.swap(i, k);
        let c = 1.0 / a[i][i];
        a[i].iter_mut().for_each(|x| *x *= c);
        b[i] *= c;
        let (row, bi) = (a[i].clone(), b[i]);
        for k in 0..n {
            if k != i {
                let c = a[k][i];
                for j in i..n {
                    a[k][j] -= c * row[j];
                }
                b[k] -= c * bi;
            }
        }
    }
    b
}

/// 行列 A(N×M)の列の部分集合 2^M 通りすべてについて、その列だけ取り出した行列の階数。$O((N + M)^3 + 2^M)$。
pub fn rank_for_all_column_subset<M: Modulus>(a: &[Vec<StaticModInt<M>>], m: usize) -> Vec<usize> {
    let n = a.len();
    let zero = StaticModInt::<M>::raw(0);
    let one = StaticModInt::<M>::raw(1);
    assert!(a.iter().all(|r| r.len() == m));
    let mut a = a.to_vec();
    let mut rk = 0;
    for j in 0..m {
        if rk == n {
            break;
        }
        if let Some(i) = (rk..n).find(|&i| a[i][j] != zero) {
            a.swap(rk, i);
        }
        if a[rk][j] == zero {
            continue;
        }
        let c = a[rk][j].inv();
        a[rk].iter_mut().for_each(|x| *x *= c);
        let row = a[rk].clone();
        for i in 0..n {
            if i != rk {
                let c = a[i][j];
                for k in j..m {
                    a[i][k] -= row[k] * c;
                }
            }
        }
        rk += 1;
    }
    a.truncate(rk);
    // 各行を、先頭の非零の位置を対角に置いた M×M 行列にする。先頭の列から「使う / 使わない」で分岐する
    struct St<M: Modulus> {
        n: usize,
        work: Vec<Vec<StaticModInt<M>>>,
        memo: Vec<Vec<Vec<StaticModInt<M>>>>,
        ans: Vec<usize>,
    }
    fn dfs<M: Modulus>(st: &mut St<M>, s: usize, k: usize, r: usize) {
        let n = st.n;
        let zero = StaticModInt::<M>::raw(0);
        if k == n {
            st.ans[s] = r;
            return;
        }
        if st.work[k][k] == zero {
            // 使っても使わなくても階数は変わらない
            dfs(st, s, k + 1, r);
            dfs(st, s | 1 << k, k + 1, r);
            return;
        }
        // 使う場合: そのまま残りの小行列を解く
        dfs(st, s | 1 << k, k + 1, r + 1);
        // 使わない場合: この行の次の非零の位置へ行を移す
        let Some(p) = (k + 1..n).find(|&i| st.work[k][i] != zero) else {
            return dfs(st, s, k + 1, r);
        };
        for i in k + 1..n {
            for j in k + 1..n {
                st.memo[k][i][j] = st.work[i][j];
            }
        }
        let c = st.work[k][p].inv();
        for j in p..n {
            st.work[p][j] = st.work[k][j] * c;
        }
        for i in k + 1..p {
            let c = st.work[i][p];
            for j in p..n {
                let t = c * st.work[p][j];
                st.work[i][j] -= t;
            }
        }
        dfs(st, s, k + 1, r);
        for i in k + 1..n {
            for j in k + 1..n {
                st.work[i][j] = st.memo[k][i][j];
            }
        }
    }
    let mut st = St {
        n: m,
        work: vec![vec![zero; m]; m],
        memo: vec![vec![vec![zero; m]; m]; m],
        ans: vec![0; 1 << m],
    };
    for row in a {
        let p = row.iter().position(|x| *x != zero).unwrap();
        debug_assert!(row[p] == one);
        st.work[p] = row;
    }
    dfs(&mut st, 0, 0, 0);
    st.ans
}
// endregion

// region: Hafnian requires=Sps
/// ハフニアン。対称行列を重みつき隣接行列とみたときの、完全マッチングの重みの和。
/// 頂点数 N = 2n として $O(n^2 2^n)$。`LIM` は n の上限(sps_exp の作業領域)。
pub fn hafnian<M: Modulus, const LIM: usize>(mat: &[Vec<StaticModInt<M>>]) -> StaticModInt<M> {
    let nn = mat.len();
    let n = nn / 2;
    assert!(nn % 2 == 0 && n <= LIM);
    let zero = StaticModInt::<M>::raw(0);
    // cyc[s]: ペア (2i, 2i+1) の集合 s を、ペアの辺とそれ以外の辺が交互に並ぶ 1 つの閉路でつなぐ重み
    let mut cyc = vec![zero; 1 << n];
    for i in 0..n {
        let (a, b) = (2 * i, 2 * i + 1);
        let k = 2 * i;
        cyc[1 << i] += mat[a][b];
        let mut dp = vec![zero; k << i];
        for j in 0..i {
            let (j0, j1) = (2 * j, 2 * j + 1);
            dp[(k << j) + j0] += mat[a][j1];
            dp[(k << j) + j1] += mat[a][j0];
        }
        for s in 0..1usize << i {
            for j in 0..i {
                let (j0, j1) = (2 * j, 2 * j + 1);
                let (x0, x1) = (dp[k * s + j0], dp[k * s + j1]);
                if x0 == zero && x1 == zero {
                    continue;
                }
                cyc[s | 1 << i] += x0 * mat[b][j0] + x1 * mat[b][j1];
                let mut rest = (1usize << i) - 1 - s;
                while rest != 0 {
                    let t = rest.trailing_zeros() as usize;
                    rest &= rest - 1;
                    let (k0, k1) = (2 * t, 2 * t + 1);
                    let u = s | 1 << t;
                    dp[k * u + k0] += x0 * mat[j0][k1] + x1 * mat[j1][k1];
                    dp[k * u + k1] += x0 * mat[j0][k0] + x1 * mat[j1][k0];
                }
            }
        }
    }
    *sps_exp::<StaticModInt<M>, LIM>(&cyc, StaticModInt::raw(1))
        .last()
        .unwrap()
}
// endregion

// region: LowrankUpdate requires=Matrix,Rng
/// 逆行列を持ちながら、行列に低ランクの更新を加える(Sherman–Morrison–Woodbury の公式)。
pub struct LowrankUpdate<M: Modulus> {
    n: usize,
    pub a: Vec<Vec<StaticModInt<M>>>,
    pub ia: Vec<Vec<StaticModInt<M>>>,
}

impl<M: Modulus> LowrankUpdate<M> {
    /// A は正則であること(そうでなければ `None`)。
    pub fn new(a: &[Vec<StaticModInt<M>>]) -> Option<Self> {
        let n = a.len();
        let ia = if n == 0 { vec![] } else { matrix_inv(a)?.1 };
        Some(Self { n, a: a.to_vec(), ia })
    }

    /// A + c u v^T が正則なら足して true。そうでなければ何もせず false。$O(n^2)$。
    /// `update_a` が false なら A は更新せず、逆行列だけ更新する。
    pub fn rank_one_update(
        &mut self,
        c: StaticModInt<M>,
        u: &[StaticModInt<M>],
        v: &[StaticModInt<M>],
        update_a: bool,
    ) -> bool {
        let n = self.n;
        let zero = StaticModInt::<M>::raw(0);
        let is: Vec<usize> = (0..n).filter(|&i| u[i] != zero).collect();
        let js: Vec<usize> = (0..n).filter(|&j| v[j] != zero).collect();
        let mut x = zero;
        for &j in &js {
            for &i in &is {
                x += v[j] * self.ia[j][i] * u[i];
            }
        }
        let x = StaticModInt::<M>::raw(1) + c * x;
        if x == zero {
            return false;
        }
        if update_a {
            for &i in &is {
                let t = c * u[i];
                for &j in &js {
                    self.a[i][j] += t * v[j];
                }
            }
        }
        let x = c / x;
        let (mut l, mut r) = (vec![zero; n], vec![zero; n]);
        for &i in &is {
            let t = u[i] * x;
            for j in 0..n {
                l[j] += self.ia[j][i] * t;
            }
        }
        for &j in &js {
            for i in 0..n {
                r[i] += v[j] * self.ia[j][i];
            }
        }
        for i in 0..n {
            if l[i] == zero {
                continue;
            }
            for j in 0..n {
                self.ia[i][j] -= l[i] * r[j];
            }
        }
        true
    }

    /// A + U V(U は n×r、V は r×n)が正則なら足して true。そうでなければ何もせず false。$O(n^2 r + r^3)$。
    pub fn update(&mut self, u: &[Vec<StaticModInt<M>>], v: &[Vec<StaticModInt<M>>], update_a: bool) -> bool {
        let n = self.n;
        let r = v.len();
        if r == 0 {
            return true;
        }
        assert!(u.len() == n && u[0].len() == r && v[0].len() == n);
        // (A + UV)^{-1} = A^{-1} - A^{-1} U (I + V A^{-1} U)^{-1} V A^{-1}
        let iau = matrix_mul(&self.ia, u);
        let via = matrix_mul(v, &self.ia);
        let mut c = matrix_mul(v, &iau);
        for (i, row) in c.iter_mut().enumerate() {
            row[i] += StaticModInt::<M>::raw(1);
        }
        let Some((_, ic)) = matrix_inv(&c) else {
            return false;
        };
        let d = matrix_mul(&matrix_mul(&iau, &ic), &via);
        for i in 0..n {
            for j in 0..n {
                self.ia[i][j] -= d[i][j];
            }
        }
        if update_a {
            let uv = matrix_mul(u, v);
            for i in 0..n {
                for j in 0..n {
                    self.a[i][j] += uv[i][j];
                }
            }
        }
        true
    }
}

type LowrankPair<M> = (Vec<StaticModInt<M>>, Vec<StaticModInt<M>>);

/// ランク 1 の更新を受けながら行列の階数を答える。乱択(ランダムなランク 1 行列を足して正則にしておき、足した個数を数える)。
pub struct MatrixRankLowrankUpdate<M: Modulus> {
    n: usize,
    is_prepared: bool,
    x: LowrankUpdate<M>,
    dat: Vec<LowrankPair<M>>,
}

impl<M: Modulus> MatrixRankLowrankUpdate<M> {
    /// n×n の零行列から始める。
    pub fn new(n: usize) -> Self {
        Self::build(vec![vec![StaticModInt::raw(0); n]; n], 0)
    }

    pub fn from_matrix(a: &[Vec<StaticModInt<M>>]) -> Self {
        Self::build(a.to_vec(), if a.is_empty() { 0 } else { matrix_rank(a) })
    }

    fn random_vector(n: usize) -> Vec<StaticModInt<M>> {
        (0..n).map(|_| StaticModInt::new(rng(M::VALUE as u64))).collect()
    }

    fn build(a: Vec<Vec<StaticModInt<M>>>, r: usize) -> Self {
        let n = a.len();
        loop {
            let mut b = a.clone();
            let mut dat = vec![];
            for _ in 0..n - r {
                let (x, y) = (Self::random_vector(n), Self::random_vector(n));
                for i in 0..n {
                    for j in 0..n {
                        b[i][j] += x[i] * y[j];
                    }
                }
                dat.push((x, y));
            }
            if let Some(x) = LowrankUpdate::new(&b) {
                return Self {
                    n,
                    is_prepared: true,
                    x,
                    dat,
                };
            }
        }
    }

    /// 現在の階数。足してあるランダムな行列を、正則なまま外せるだけ外す。
    pub fn rank(&mut self) -> usize {
        let m1 = -StaticModInt::<M>::raw(1);
        while !self.is_prepared {
            let Some((x, y)) = self.dat.last() else {
                break;
            };
            if !self.x.rank_one_update(m1, x, y, false) {
                break;
            }
            self.dat.pop();
        }
        self.is_prepared = true;
        self.n - self.dat.len()
    }

    /// A += c u v^T。
    pub fn rank_one_update(&mut self, c: StaticModInt<M>, u: &[StaticModInt<M>], v: &[StaticModInt<M>]) {
        self.is_prepared = false;
        while !self.x.rank_one_update(c, u, v, false) {
            let (x, y) = (Self::random_vector(self.n), Self::random_vector(self.n));
            if self.x.rank_one_update(StaticModInt::raw(1), &x, &y, false) {
                self.dat.push((x, y));
            }
        }
    }
}
// endregion

// region: MaximumWeightedBasis
/// 重みつきのベクトルを順に追加し、重みの和が最大の基底(線形マトロイドの最大重み基底)を持ち続ける。
pub struct MaximumWeightedBasis<M: Modulus, W> {
    n: usize,
    /// `idx[k]`: 先頭の非零が k 番目である基底ベクトルの追加番号
    pub idx: Vec<Option<usize>>,
    basis: Vec<Vec<StaticModInt<M>>>,
    wt: Vec<W>,
    pub wt_sum: W,
    pub dim: usize,
    nxt_idx: usize,
}

impl<M: Modulus, W: Copy + Default + PartialOrd + Add<Output = W> + Sub<Output = W>> MaximumWeightedBasis<M, W> {
    pub fn new(n: usize) -> Self {
        Self {
            n,
            idx: vec![None; n],
            basis: vec![vec![StaticModInt::raw(0); n]; n],
            wt: vec![W::default(); n],
            wt_sum: W::default(),
            dim: 0,
            nxt_idx: 0,
        }
    }

    /// ベクトル x(重み w)を追加する。基底から外れたものの追加番号(x 自身のこともある)を返す。外れなければ `None`。$O(n^2)$。
    pub fn add(&mut self, x: &[StaticModInt<M>], mut w: W) -> Option<usize> {
        let n = self.n;
        assert_eq!(x.len(), n);
        let zero = StaticModInt::<M>::raw(0);
        let mut x = x.to_vec();
        let mut p = self.nxt_idx;
        self.nxt_idx += 1;
        for k in 0..n {
            if x[k] == zero {
                continue;
            }
            let Some(cur) = self.idx[k].as_mut() else {
                let c = x[k].inv();
                x[k..].iter_mut().for_each(|v| *v *= c);
                self.idx[k] = Some(p);
                self.wt[k] = w;
                self.basis[k] = x;
                self.wt_sum = self.wt_sum + w;
                self.dim += 1;
                return None;
            };
            if self.wt[k] < w {
                self.wt_sum = self.wt_sum - self.wt[k] + w;
                std::mem::swap(cur, &mut p);
                std::mem::swap(&mut self.wt[k], &mut w);
                std::mem::swap(&mut self.basis[k], &mut x);
                let c = self.basis[k][k].inv();
                self.basis[k][k..].iter_mut().for_each(|v| *v *= c);
            }
            let c = x[k];
            for j in k..n {
                x[j] -= c * self.basis[k][j];
            }
        }
        Some(p)
    }
}
// endregion

// region: EcotteaMatrixDp
/// (pivot, その行, その行を基底の行で表す係数)
type EcotteaRow<M> = (usize, Vec<StaticModInt<M>>, Vec<StaticModInt<M>>);

/// 文字列を受け取る関数 naive が「左から 1 文字ずつ行列を掛ける DP」で書けると仮定して、その行列を実験から推定する。
/// 小さい入力の全探索しか書けていない問題で、長い入力の答えを得るのに使う。
/// https://maspypy.com/ecottea_dp_estimate_method
pub struct EcotteaMatrixDp<M: Modulus> {
    d: usize,
    pub alphabet: Vec<u8>,
    pub matrix: BTreeMap<u8, Vec<Vec<StaticModInt<M>>>>,
    pub x: Vec<StaticModInt<M>>,
    pub rank: usize,
}

impl<M: Modulus> EcotteaMatrixDp<M> {
    /// d は状態数(行列の大きさ)の上限。
    pub fn new(d: usize) -> Self {
        Self {
            d,
            alphabet: vec![],
            matrix: BTreeMap::new(),
            x: vec![StaticModInt::raw(0); d],
            rank: 0,
        }
    }

    /// `naive(s)` は文字列 s に対する答え。`max_append`(既定 d - 1)+ 1 文字までの接頭辞をつけた値で、接尾辞どうしを区別する。
    /// 状態数が d を超えたら panic。
    pub fn build(
        &mut self,
        alphabet: &[u8],
        mut naive: impl FnMut(&[u8]) -> StaticModInt<M>,
        max_append: Option<usize>,
    ) {
        let d = self.d;
        let zero = StaticModInt::<M>::raw(0);
        self.alphabet = alphabet.to_vec();
        let max_append = max_append.unwrap_or(d.saturating_sub(1));
        let mut lst: Vec<Vec<u8>> = vec![vec![]];
        let mut p = 0;
        while p < lst.len() {
            let s = lst[p].clone();
            if max_append < s.len() {
                break;
            }
            for &a in alphabet {
                let mut t = s.clone();
                t.push(a);
                lst.push(t);
            }
            p += 1;
        }
        let n = lst.len();
        let mut get = |s: &[u8]| -> Vec<StaticModInt<M>> {
            lst.iter()
                .map(|pre| {
                    let mut t = pre.clone();
                    t.extend_from_slice(s);
                    naive(&t)
                })
                .collect()
        };
        // 行を先頭の非零の位置(pivot)の昇順に並べて持つ。way[i][j]: その行を basis[j] の行で表す係数
        let mut rows: Vec<EcotteaRow<M>> = vec![];
        let mut basis: Vec<Vec<u8>> = vec![];
        let reduce = |rows: &[EcotteaRow<M>], a: &mut [StaticModInt<M>]| -> Vec<StaticModInt<M>> {
            let mut cf = vec![zero; d];
            for (pivot, mat, way) in rows {
                let x = a[*pivot];
                if x == zero {
                    continue;
                }
                for j in *pivot..n {
                    a[j] -= x * mat[j];
                }
                for j in 0..rows.len() {
                    cf[j] -= x * way[j];
                }
            }
            cf
        };
        let mut que: VecDeque<Vec<u8>> = VecDeque::from([vec![]]);
        while let Some(s) = que.pop_front() {
            let p = basis.len();
            let mut row = get(&s);
            let mut cf = reduce(&rows, &mut row);
            let Some(k) = row.iter().position(|x| *x != zero) else {
                continue;
            };
            assert!(p < d, "dim > d");
            cf[p] += StaticModInt::<M>::raw(1);
            let c = row[k].inv();
            row.iter_mut().for_each(|x| *x *= c);
            cf.iter_mut().for_each(|x| *x *= c);
            basis.push(s.clone());
            let at = rows.partition_point(|r| r.0 < k);
            rows.insert(at, (k, row, cf));
            for &ch in alphabet {
                let mut t = vec![ch];
                t.extend_from_slice(&s);
                que.push_back(t);
            }
        }
        self.rank = basis.len();
        self.matrix.clear();
        for &ch in alphabet {
            let mut ans = vec![vec![zero; d]; d];
            for (i, b) in basis.iter().enumerate() {
                let mut t = vec![ch];
                t.extend_from_slice(b);
                let mut row = get(&t);
                let cf = reduce(&rows, &mut row);
                assert!(row.iter().all(|x| *x == zero));
                for j in 0..d {
                    ans[i][j] = -cf[j];
                }
            }
            self.matrix.insert(ch, ans);
        }
        self.x = vec![zero; d];
        for (i, b) in basis.iter().enumerate() {
            self.x[i] = naive(b);
        }
    }

    /// 推定した行列を 1 行の文字列にする(提出するコードに埋め込む用)。値は絶対値が小さいほうの代表元で書く。
    pub fn dump(&self) -> String {
        let md = M::VALUE as i64;
        let sv = |x: StaticModInt<M>| {
            let a = x.val() as i64;
            (if a <= md - a { a } else { a - md }).to_string()
        };
        let mut out = vec![String::from_utf8(self.alphabet.clone()).unwrap()];
        out.extend(self.x.iter().map(|&x| sv(x)));
        for ch in &self.alphabet {
            for row in &self.matrix[ch] {
                out.extend(row.iter().map(|&x| sv(x)));
            }
        }
        out.join(".")
    }

    /// `dump` の文字列から復元する。
    pub fn build_from_string(&mut self, s: &str) {
        let d = self.d;
        let mut it = s.split('.');
        self.alphabet = it.next().unwrap().as_bytes().to_vec();
        let mut next = || StaticModInt::<M>::new(it.next().unwrap().parse::<i64>().unwrap());
        self.x = (0..d).map(|_| next()).collect();
        self.matrix.clear();
        for &ch in &self.alphabet.clone() {
            let mat = (0..d).map(|_| (0..d).map(|_| next()).collect()).collect();
            self.matrix.insert(ch, mat);
        }
        self.rank = d;
    }

    /// 文字列 s に対する答え。`?` は alphabet の全部の文字の重ね合わせ(和)として扱う。$O(|s| d^2)$。
    pub fn solve(&self, s: &[u8]) -> StaticModInt<M> {
        let d = self.d;
        let zero = StaticModInt::<M>::raw(0);
        let mut ques = vec![vec![zero; d]; d];
        for a in self.matrix.values() {
            for i in 0..d {
                for j in 0..d {
                    ques[i][j] += a[i][j];
                }
            }
        }
        let mut dp = self.x.clone();
        for &ch in s {
            let mat = if ch == b'?' && !self.matrix.contains_key(&ch) {
                &ques
            } else {
                &self.matrix[&ch]
            };
            dp = (0..d)
                .map(|i| (0..d).fold(zero, |s, j| s + mat[i][j] * dp[j]))
                .collect();
        }
        dp.first().copied().unwrap_or(zero)
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::matrix::{det, matrix_pow};
    use ac_library::{Mod998244353, Mod1000000007};

    type Mi<M> = StaticModInt<M>;
    type Mint = Mi<Mod998244353>;
    type Mat<M> = Vec<Vec<Mi<M>>>;

    fn rm<M: Modulus>(h: usize, w: usize, lim: u64) -> Mat<M> {
        (0..h)
            .map(|_| (0..w).map(|_| Mi::<M>::new(rng(lim))).collect())
            .collect()
    }

    // ランクの低い行列・ブロック構造のある行列も混ぜる
    fn rand_square<M: Modulus>(n: usize) -> Mat<M> {
        let md = M::VALUE as u64;
        match rng(4) {
            0 => rm(n, n, md),
            1 => rm(n, n, 2),
            2 => {
                let r = rng(n as u64 + 1) as usize;
                if r == 0 || n == 0 {
                    vec![vec![Mi::<M>::raw(0); n]; n]
                } else {
                    matrix_mul(&rm::<M>(n, r, md), &rm::<M>(r, n, md))
                }
            }
            _ => {
                let mut a = vec![vec![Mi::<M>::raw(0); n]; n];
                for i in 0..n {
                    a[i][i] = Mi::<M>::new(rng(3));
                    if i + 1 < n && rng(2) == 0 {
                        a[i][i + 1] = Mi::<M>::raw(1);
                    }
                }
                a
            }
        }
    }

    fn ident<M: Modulus>(n: usize) -> Mat<M> {
        (0..n)
            .map(|i| (0..n).map(|j| Mi::<M>::raw((i == j) as u32)).collect())
            .collect()
    }

    fn check_basis<M: Modulus>() {
        for _ in 0..200 {
            let n = 1 + rng(6) as usize;
            let mut b = Basis::<M>::new(n);
            for _ in 0..12 {
                if rng(5) == 0 {
                    let r = rng(b.rank as u64 + 1) as usize;
                    b.rollback(r);
                }
                let v: Vec<Mi<M>> = if b.rank > 0 && rng(2) == 0 {
                    // 張られているベクトル
                    let mut v = vec![Mi::<M>::raw(0); n];
                    for bs in &b.basis {
                        let c = Mi::<M>::new(rng(5));
                        for j in 0..n {
                            v[j] += c * bs[j];
                        }
                    }
                    v
                } else {
                    (0..n).map(|_| Mi::<M>::new(rng(3))).collect()
                };
                let mut mat = b.basis.clone();
                mat.push(v.clone());
                let dependent = matrix_rank(&mat) == b.rank;
                let res = if rng(2) == 0 { b.solve(&v) } else { b.solve_or_add(&v) };
                if let Some(c) = &res {
                    assert!(dependent);
                    let mut s = vec![Mi::<M>::raw(0); n];
                    for (ci, bs) in c.iter().zip(&b.basis) {
                        for j in 0..n {
                            s[j] += *ci * bs[j];
                        }
                    }
                    assert_eq!(s, v);
                } else {
                    assert!(!dependent);
                }
                assert_eq!(b.rank, b.basis.len());
            }
        }
    }

    #[test]
    fn basis() {
        check_basis::<Mod998244353>();
        check_basis::<Mod1000000007>();
    }

    fn char_poly_naive<M: Modulus>(a: &Mat<M>) -> Vec<Mi<M>> {
        // det(xI - A) を x = 0..=n で求めて補間する
        let n = a.len();
        let ys: Vec<Mi<M>> = (0..=n)
            .map(|x| {
                let b: Mat<M> = (0..n)
                    .map(|i| (0..n).map(|j| Mi::<M>::new((i == j) as usize * x) - a[i][j]).collect())
                    .collect();
                if n == 0 { Mi::<M>::raw(1) } else { det(&b) }
            })
            .collect();
        let mut res = vec![Mi::<M>::raw(0); n + 1];
        for i in 0..=n {
            let mut num = vec![Mi::<M>::raw(1)];
            let mut den = Mi::<M>::raw(1);
            for j in 0..=n {
                if i != j {
                    let mut nx = vec![Mi::<M>::raw(0); num.len() + 1];
                    for (k, &c) in num.iter().enumerate() {
                        nx[k + 1] += c;
                        nx[k] -= c * Mi::<M>::new(j);
                    }
                    num = nx;
                    den *= Mi::<M>::new(i) - Mi::<M>::new(j);
                }
            }
            let c = ys[i] / den;
            for k in 0..=n {
                res[k] += num[k] * c;
            }
        }
        res
    }

    fn check_frobenius<M: Modulus>() {
        for it in 0..150 {
            let n = it % 8;
            let a = rand_square::<M>(n);
            let fr = FrobeniusForm::new(&a);
            let cp = char_poly_naive(&a);
            assert_eq!(fr.characteristic_poly(), cp);
            assert_eq!(characteristic_poly(&a), cp);
            for e in [0u64, 1, 2, 5, 1 << 40] {
                let want = if n == 0 { vec![] } else { matrix_pow(&a, e as usize) };
                assert_eq!(fr.pow(e as usize), want);
            }
            let p: Vec<Mi<M>> = (0..rng(6)).map(|_| Mi::<M>::new(rng(M::VALUE as u64))).collect();
            let mut want = vec![vec![Mi::<M>::raw(0); n]; n];
            let mut pw = ident::<M>(n);
            for &c in &p {
                for i in 0..n {
                    for j in 0..n {
                        want[i][j] += c * pw[i][j];
                    }
                }
                if n > 0 {
                    pw = matrix_mul(&pw, &a);
                }
            }
            assert_eq!(fr.poly_eval(&p), want);
            // A adj(A) = det(A) I
            let adj = adjugate_matrix(&a);
            if n > 0 {
                let d = det(&a);
                let prod = matrix_mul(&a, &adj);
                let want: Mat<M> = (0..n)
                    .map(|i| (0..n).map(|j| if i == j { d } else { Mi::<M>::raw(0) }).collect())
                    .collect();
                assert_eq!(prod, want);
                // 余因子の定義どおりに 1 成分を確かめる
                let (r, c) = (rng(n as u64) as usize, rng(n as u64) as usize);
                let minor: Mat<M> = (0..n)
                    .filter(|&i| i != c)
                    .map(|i| (0..n).filter(|&j| j != r).map(|j| a[i][j]).collect())
                    .collect();
                let m = if n == 1 { Mi::<M>::raw(1) } else { det(&minor) };
                assert_eq!(adj[r][c], if (r + c) % 2 == 0 { m } else { -m });
            }
            let b = rand_square::<M>(n);
            let f = det_a_plus_xb(&a, &b);
            assert_eq!(f.len(), n + 1);
            for x in 0..=n {
                let x = Mi::<M>::new(x);
                let c: Mat<M> = (0..n)
                    .map(|i| (0..n).map(|j| a[i][j] + x * b[i][j]).collect())
                    .collect();
                let want = if n == 0 { Mi::<M>::raw(1) } else { det(&c) };
                assert_eq!(f.iter().rev().fold(Mi::<M>::raw(0), |s, &c| s * x + c), want);
            }
        }
    }

    #[test]
    fn frobenius_and_char_poly() {
        check_frobenius::<Mod998244353>();
        check_frobenius::<Mod1000000007>();
    }

    #[test]
    fn matrix_util() {
        let a = vec![vec![1, 2, 3], vec![4, 5, 6]];
        assert_eq!(transpose(&a), vec![vec![1, 4], vec![2, 5], vec![3, 6]]);
        assert_eq!(rot90(&a, true), vec![vec![3, 6], vec![2, 5], vec![1, 4]]);
        assert_eq!(rot90(&a, false), vec![vec![4, 1], vec![5, 2], vec![6, 3]]);
        assert_eq!(rot90(&rot90(&a, true), false), a);
        for it in 0..100 {
            let n = it % 7;
            let mut a = rm::<Mod998244353>(n, n, 998244353);
            let upper = rng(2) == 0;
            for i in 0..n {
                for j in 0..n {
                    if (upper && i > j) || (!upper && i < j) {
                        a[i][j] = Mint::new(0);
                    }
                }
                a[i][i] = Mint::new(i + 1);
            }
            let (d, p, q) = diagonalize_triangular_matrix(&a);
            if n > 0 {
                assert_eq!(matrix_mul(&p, &q), ident(n));
                let diag: Mat<Mod998244353> = (0..n)
                    .map(|i| (0..n).map(|j| if i == j { d[i] } else { Mint::new(0) }).collect())
                    .collect();
                assert_eq!(matrix_mul(&matrix_mul(&q, &a), &p), diag);
            }
            let mut l = rm::<Mod998244353>(n, n, 998244353);
            for i in 0..n {
                l[i][i + 1..].fill(Mint::new(0));
                l[i][i] = Mint::new(1 + rng(100));
            }
            let x: Vec<Mint> = (0..n).map(|_| Mint::new(rng(998244353))).collect();
            let b: Vec<Mint> = (0..n)
                .map(|i| (0..n).fold(Mint::new(0), |s, j| s + l[i][j] * x[j]))
                .collect();
            assert_eq!(solve_linear_lower(&l, &b), x);
            let ar: Vec<Vec<f64>> = (0..n)
                .map(|i| {
                    (0..n)
                        .map(|j| rng(21) as f64 - 10.0 + if i == j { 50.0 } else { 0.0 })
                        .collect()
                })
                .collect();
            let xr: Vec<f64> = (0..n).map(|_| rng(21) as f64 - 10.0).collect();
            let br: Vec<f64> = (0..n).map(|i| (0..n).map(|j| ar[i][j] * xr[j]).sum()).collect();
            let got = solve_linear_real(&ar, &br);
            assert!(got.iter().zip(&xr).all(|(a, b)| (a - b).abs() < 1e-9));
        }
        // 対角が 0 から始まる行列(ピボット選択が要る)
        let got = solve_linear_real(&[vec![0.0, 1.0], vec![2.0, 0.0]], &[3.0, 4.0]);
        assert!((got[0] - 2.0).abs() < 1e-12 && (got[1] - 3.0).abs() < 1e-12);
    }

    #[test]
    fn rank_all_subsets() {
        for _ in 0..200 {
            let (n, m) = (rng(6) as usize, rng(7) as usize);
            let a = if rng(2) == 0 || n == 0 || m == 0 {
                rm::<Mod998244353>(n, m, 2)
            } else {
                let r = 1 + rng(3) as usize;
                matrix_mul(&rm::<Mod998244353>(n, r, 5), &rm::<Mod998244353>(r, m, 5))
            };
            let got = rank_for_all_column_subset(&a, m);
            for s in 0..1usize << m {
                let cols: Vec<usize> = (0..m).filter(|j| s & (1 << j) != 0).collect();
                let sub: Mat<Mod998244353> = a.iter().map(|r| cols.iter().map(|&j| r[j]).collect()).collect();
                let want = if n == 0 || cols.is_empty() {
                    0
                } else {
                    matrix_rank(&sub)
                };
                assert_eq!(got[s], want, "s = {s}");
            }
        }
    }

    #[test]
    fn hafnian_small() {
        for it in 0..200 {
            let n = it % 6;
            let mut a = rm::<Mod998244353>(2 * n, 2 * n, if it % 2 == 0 { 2 } else { 998244353 });
            for i in 0..2 * n {
                for j in 0..i {
                    a[i][j] = a[j][i];
                }
                a[i][i] = Mint::new(0);
            }
            // 素朴: 最小の未使用頂点の相手を全探索
            fn rec(a: &[Vec<Mint>], used: usize) -> Mint {
                let n = a.len();
                let Some(i) = (0..n).find(|i| used & (1 << i) == 0) else {
                    return Mint::new(1);
                };
                let mut res = Mint::new(0);
                for j in i + 1..n {
                    if used & (1 << j) == 0 {
                        res += a[i][j] * rec(a, used | 1 << i | 1 << j);
                    }
                }
                res
            }
            assert_eq!(hafnian::<_, 5>(&a), rec(&a, 0), "n = {n}");
        }
    }

    fn check_lowrank<M: Modulus>() {
        let md = M::VALUE as u64;
        for it in 0..100 {
            let n = 1 + it % 6;
            let a = loop {
                let a = rm::<M>(n, n, md);
                if det(&a).val() != 0 {
                    break a;
                }
            };
            let mut x = LowrankUpdate::new(&a).unwrap();
            let mut cur = a.clone();
            for _ in 0..10 {
                let sparse = |v: Vec<Mi<M>>| -> Vec<Mi<M>> {
                    v.into_iter()
                        .map(|x| if rng(2) == 0 { x } else { Mi::<M>::raw(0) })
                        .collect()
                };
                if rng(2) == 0 {
                    let (u, v) = (sparse(rm::<M>(1, n, 3).remove(0)), sparse(rm::<M>(1, n, 3).remove(0)));
                    let c = Mi::<M>::new(rng(3));
                    let nx: Mat<M> = (0..n)
                        .map(|i| (0..n).map(|j| cur[i][j] + c * u[i] * v[j]).collect())
                        .collect();
                    let ok = x.rank_one_update(c, &u, &v, true);
                    assert_eq!(ok, det(&nx).val() != 0);
                    if ok {
                        cur = nx;
                    }
                } else {
                    let r = 1 + rng(3) as usize;
                    let (u, v) = (rm::<M>(n, r, 3), rm::<M>(r, n, 3));
                    let uv = matrix_mul(&u, &v);
                    let nx: Mat<M> = (0..n).map(|i| (0..n).map(|j| cur[i][j] + uv[i][j]).collect()).collect();
                    let ok = x.update(&u, &v, true);
                    assert_eq!(ok, det(&nx).val() != 0);
                    if ok {
                        cur = nx;
                    }
                }
                assert_eq!(x.a, cur);
                assert_eq!(matrix_mul(&x.a, &x.ia), ident(n));
            }
        }
        for it in 0..100 {
            let n = 1 + it % 6;
            let mut cur = if rng(2) == 0 {
                vec![vec![Mi::<M>::raw(0); n]; n]
            } else {
                rand_square::<M>(n)
            };
            let mut x = if cur.iter().flatten().all(|v| v.val() == 0) && rng(2) == 0 {
                MatrixRankLowrankUpdate::new(n)
            } else {
                MatrixRankLowrankUpdate::from_matrix(&cur)
            };
            assert_eq!(x.rank(), matrix_rank(&cur));
            for _ in 0..15 {
                let (u, v) = (rm::<M>(1, n, 2).remove(0), rm::<M>(1, n, 2).remove(0));
                // 直前に足したものを打ち消す更新も混ぜる(階数が下がる)
                let c = Mi::<M>::new(1 + rng(2));
                for i in 0..n {
                    for j in 0..n {
                        cur[i][j] += c * u[i] * v[j];
                    }
                }
                x.rank_one_update(c, &u, &v);
                if rng(2) == 0 {
                    assert_eq!(x.rank(), matrix_rank(&cur));
                }
                if rng(3) == 0 {
                    for i in 0..n {
                        for j in 0..n {
                            cur[i][j] -= c * u[i] * v[j];
                        }
                    }
                    x.rank_one_update(-c, &u, &v);
                    assert_eq!(x.rank(), matrix_rank(&cur));
                }
            }
        }
    }

    #[test]
    fn lowrank_update() {
        check_lowrank::<Mod998244353>();
        check_lowrank::<Mod1000000007>();
    }

    #[test]
    fn max_weighted_basis() {
        for _ in 0..200 {
            let n = 1 + rng(4) as usize;
            let q = rng(9) as usize;
            let mut x = MaximumWeightedBasis::<Mod998244353, i64>::new(n);
            let mut vs: Vec<(Vec<Mint>, i64)> = vec![];
            let mut alive: Vec<bool> = vec![];
            for _ in 0..q {
                let v: Vec<Mint> = (0..n).map(|_| Mint::new(rng(2))).collect();
                let w = rng(20) as i64;
                let out = x.add(&v, w);
                vs.push((v, w));
                alive.push(true);
                if let Some(p) = out {
                    assert!(alive[p]);
                    alive[p] = false;
                }
                // 素朴: 独立な部分集合の重みの最大
                let m = vs.len();
                let (mut best, mut best_dim) = (0, 0);
                for s in 0..1usize << m {
                    let sub: Mat<Mod998244353> =
                        (0..m).filter(|i| s & (1 << i) != 0).map(|i| vs[i].0.clone()).collect();
                    let k = sub.len();
                    if k == 0 || matrix_rank(&sub) == k {
                        let w: i64 = (0..m).filter(|i| s & (1 << i) != 0).map(|i| vs[i].1).sum();
                        best = best.max(w);
                        best_dim = best_dim.max(k);
                    }
                }
                assert_eq!(x.wt_sum, best);
                assert_eq!(x.dim, best_dim);
                // 残っているものが独立で、重みの和が一致する
                let keep: Vec<usize> = (0..m).filter(|&i| alive[i]).collect();
                assert_eq!(keep.len(), x.dim);
                assert_eq!(keep.iter().map(|&i| vs[i].1).sum::<i64>(), best);
                let mut ids: Vec<usize> = x.idx.iter().flatten().copied().collect();
                ids.sort();
                assert_eq!(ids, keep);
            }
        }
    }

    #[test]
    fn ecottea() {
        // 文字列を 2 進数として読んだ値を 7 で割った余りが r になるものだけ数える…のではなく、線形な量の例:
        // naive(s) = 「s を 10 進数として読んだ値」は状態 (値, 1) の 2 次元で書ける
        let naive = |s: &[u8]| {
            s.iter()
                .fold(Mint::new(0), |v, &c| v * Mint::new(10) + Mint::new((c - b'0') as u32))
        };
        let mut x = EcotteaMatrixDp::<Mod998244353>::new(3);
        x.build(b"0123456789", naive, Some(1));
        assert_eq!(x.rank, 2);
        assert_eq!(x.solve(b"1234567890123"), Mint::new(1234567890123u64));
        // ? は全部の文字の和: "1?" = 10 + ... + 19 = 145
        assert_eq!(x.solve(b"1?"), Mint::new(145));
        let mut y = EcotteaMatrixDp::<Mod998244353>::new(3);
        y.build_from_string(&x.dump());
        assert_eq!(y.solve(b"987"), Mint::new(987));
        assert_eq!(y.solve(b"??"), Mint::new(4950));

        // 非線形に見える例: "ab" を部分列として含む回数(状態は 3 つ: 1, a の個数, 答え)
        let naive = |s: &[u8]| {
            let (mut a, mut res) = (0u32, 0u32);
            for &c in s {
                if c == b'a' {
                    a += 1;
                } else {
                    res += a;
                }
            }
            Mint::new(res)
        };
        let mut x = EcotteaMatrixDp::<Mod998244353>::new(4);
        x.build(b"ab", naive, None);
        assert_eq!(x.rank, 3);
        for _ in 0..100 {
            let s: Vec<u8> = (0..rng(30)).map(|_| b"ab"[rng(2) as usize]).collect();
            assert_eq!(x.solve(&s), naive(&s));
        }
        // "??" = aa, ab, ba, bb の和 = 1
        assert_eq!(x.solve(b"??"), Mint::new(1));
    }
}
