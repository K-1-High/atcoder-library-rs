//! 移植元: https://maspypy.github.io/library/linalg/matrix_mul.hpp ほか
//! (matrix_pow, det, matrix_inv, matrix_rank, solve_linear)

use ac_library::modint::ModIntBase;

// region: Matrix
/// 型引数は modint の型そのもの(`ModInt998244353` など。動的な `ModInt` も可)。
type Mat<T> = Vec<Vec<T>>;

/// 行列積 A (n1×n2) · B (n2×n3)。B を転置して連続したメモリで内積を取り、
/// 積の和は u64 / u128 のまま溜めて、剰余は要素ごとに1回だけ取る。
pub fn matrix_mul<T: ModIntBase>(a: &[Vec<T>], b: &[Vec<T>]) -> Mat<T> {
    let (n1, n2) = (a.len(), b.len());
    let n3 = if n2 == 0 { 0 } else { b[0].len() };
    let bt: Vec<Vec<u32>> = (0..n3).map(|j| (0..n2).map(|i| b[i][j].val()).collect()).collect();
    let md = T::modulus() as u64;
    let small = T::modulus() < 1 << 30 && n2 <= 16;
    (0..n1)
        .map(|i| {
            let row: Vec<u32> = a[i].iter().map(|x| x.val()).collect();
            (0..n3)
                .map(|j| {
                    let v = if small {
                        row.iter().zip(&bt[j]).map(|(&x, &y)| x as u64 * y as u64).sum::<u64>() % md
                    } else {
                        (row.iter()
                            .zip(&bt[j])
                            .map(|(&x, &y)| (x as u64 * y as u64) as u128)
                            .sum::<u128>()
                            % md as u128) as u64
                    };
                    T::raw(v as u32)
                })
                .collect()
        })
        .collect()
}

/// 正方行列の n 乗。
pub fn matrix_pow<T: ModIntBase>(a: &[Vec<T>], n: usize) -> Mat<T> {
    let n = n as u64;
    let k = a.len();
    let mut base = a.to_vec(); // a^(2^i)
    let mut ret: Mat<T> = (0..k)
        .map(|i| (0..k).map(|j| T::raw((i == j) as u32)).collect())
        .collect();
    // n の i ビット目が立っていれば a^(2^i) を掛ける
    for i in 0..64 - n.leading_zeros() {
        if n & (1 << i) != 0 {
            ret = matrix_mul(&ret, &base);
        }
        base = matrix_mul(&base, &base);
    }
    ret
}

/// 行列式。割り算を使わず、ユークリッドの互除法の要領で行を引き合うので、法が素数でなくてもよい。
pub fn det<T: ModIntBase>(a: &[Vec<T>]) -> T {
    let n = a.len();
    let md = T::modulus() as u64;
    let mut a: Vec<Vec<u64>> = a.iter().map(|r| r.iter().map(|x| x.val() as u64).collect()).collect();
    let mut neg = false;
    for i in 0..n {
        if let Some(j) = (i..n).find(|&j| a[j][i] != 0) {
            if i != j {
                a.swap(i, j);
                neg = !neg;
            }
        }
        for j in i + 1..n {
            while a[i][i] != 0 {
                let c = md - a[j][i] / a[i][i];
                for k in (i..n).rev() {
                    a[j][k] = (a[j][k] + a[i][k] * c) % md;
                }
                a.swap(i, j);
                neg = !neg;
            }
            a.swap(i, j);
            neg = !neg;
        }
    }
    let d = (0..n).fold(1 % md, |d, i| d * a[i][i] % md);
    let d = T::raw(d as u32);
    if neg { -d } else { d }
}

/// (行列式, 逆行列)。正則でなければ `None`。法は素数。
pub fn matrix_inv<T: ModIntBase>(a: &[Vec<T>]) -> Option<(T, Mat<T>)> {
    let n = a.len();
    let mut a = a.to_vec();
    let zero = T::raw(0);
    let mut b: Mat<T> = (0..n)
        .map(|i| (0..n).map(|j| T::raw((i == j) as u32)).collect())
        .collect();
    let mut det = T::raw(1);
    for i in 0..n {
        let k = (i..n).find(|&k| a[k][i] != zero)?;
        if k != i {
            a.swap(i, k);
            b.swap(i, k);
            det = -det;
        }
        let c = a[i][i].inv();
        det *= a[i][i];
        for j in i..n {
            a[i][j] *= c;
        }
        for j in 0..n {
            b[i][j] *= c;
        }
        let (ai, bi) = (a[i].clone(), b[i].clone());
        for k in 0..n {
            if k == i {
                continue;
            }
            let c = a[k][i];
            if c == zero {
                continue;
            }
            for j in i..n {
                a[k][j] -= ai[j] * c;
            }
            for j in 0..n {
                b[k][j] -= bi[j] * c;
            }
        }
    }
    Some((det, b))
}

/// 階数。法は素数。
pub fn matrix_rank<T: ModIntBase>(a: &[Vec<T>]) -> usize {
    let n = a.len();
    if n == 0 {
        return 0;
    }
    let m = a[0].len();
    let mut a = a.to_vec();
    let zero = T::raw(0);
    let mut rk = 0;
    for j in 0..m {
        if rk == n {
            break;
        }
        if a[rk][j] == zero {
            if let Some(i) = (rk + 1..n).find(|&i| a[i][j] != zero) {
                a.swap(rk, i);
            }
        }
        if a[rk][j] == zero {
            continue;
        }
        let c = a[rk][j].inv();
        for k in j..m {
            a[rk][k] *= c;
        }
        let pivot = a[rk].clone();
        for i in rk + 1..n {
            let c = a[i][j];
            for k in j..m {
                a[i][k] -= pivot[k] * c;
            }
        }
        rk += 1;
    }
    rk
}

/// 連立一次方程式 A x = b。解がなければ `None`。
/// あれば (解の1つ, 解空間の基底)。一般解は 解 + 基底の線形結合。法は素数。
pub fn solve_linear<T: ModIntBase>(a: &[Vec<T>], b: &[T]) -> Option<(Vec<T>, Mat<T>)> {
    let n = a.len();
    assert!(n > 0 && n == b.len());
    let m = a[0].len();
    let (mut a, mut b) = (a.to_vec(), b.to_vec());
    let zero = T::raw(0);
    let mut rk = 0;
    for j in 0..m {
        if rk == n {
            break;
        }
        if let Some(i) = (rk..n).find(|&i| a[i][j] != zero) {
            a.swap(rk, i);
            b.swap(rk, i);
        }
        if a[rk][j] == zero {
            continue;
        }
        let c = a[rk][j].inv();
        a[rk].iter_mut().for_each(|x| *x *= c);
        b[rk] *= c;
        let (pivot, bp) = (a[rk].clone(), b[rk]);
        for i in 0..n {
            if i == rk {
                continue;
            }
            let c = a[i][j];
            if c == zero {
                continue;
            }
            b[i] -= bp * c;
            for k in j..m {
                a[i][k] -= pivot[k] * c;
            }
        }
        rk += 1;
    }
    if (rk..n).any(|i| b[i] != zero) {
        return None;
    }
    let mut x = vec![zero; m];
    let mut pivot: Vec<Option<usize>> = vec![None; m];
    let mut p = 0;
    for i in 0..rk {
        while a[i][p] == zero {
            p += 1;
        }
        x[p] = b[i];
        pivot[p] = Some(i);
    }
    let mut basis = vec![];
    for j in 0..m {
        if pivot[j].is_some() {
            continue;
        }
        let mut v = vec![zero; m];
        v[j] = -T::raw(1);
        for k in 0..j {
            if let Some(i) = pivot[k] {
                v[k] = a[i][j];
            }
        }
        basis.push(v);
    }
    Some((x, basis))
}
// endregion

// region: MinPlusMatrix
/// min-plus で「通れない」を表す値。
pub const MIN_PLUS_INF: i64 = i64::MAX;

/// min-plus の行列積。c[i][j] = min_k (a[i][k] + b[k][j])。足し算を min、掛け算を + に替えた積。
pub fn min_plus_mul(a: &[Vec<i64>], b: &[Vec<i64>]) -> Vec<Vec<i64>> {
    let m = b.first().map_or(0, |r| r.len());
    let mut c = vec![vec![MIN_PLUS_INF; m]; a.len()];
    for (ci, ai) in c.iter_mut().zip(a) {
        for (&x, bk) in ai.iter().zip(b) {
            if x == MIN_PLUS_INF {
                continue;
            }
            for (cij, &y) in ci.iter_mut().zip(bk) {
                if y != MIN_PLUS_INF {
                    *cij = (*cij).min(x + y);
                }
            }
        }
    }
    c
}

/// min-plus の行列の n 乗。a[i][j] を辺 i → j の長さ(辺がなければ MIN_PLUS_INF)とすると、
/// 結果の (i, j) 成分は i から j へちょうど n 本の辺を通る最短の長さ(行けなければ MIN_PLUS_INF)。
pub fn min_plus_pow(a: &[Vec<i64>], n: usize) -> Vec<Vec<i64>> {
    let n = n as u64;
    let k = a.len();
    let mut base = a.to_vec(); // a^(2^i)
    // 単位行列: 対角が 0(0 本で自分にいる)、それ以外は行けない
    let mut ret: Vec<Vec<i64>> = (0..k)
        .map(|i| (0..k).map(|j| if i == j { 0 } else { MIN_PLUS_INF }).collect())
        .collect();
    // n の i ビット目が立っていれば a^(2^i) を掛ける
    for i in 0..64 - n.leading_zeros() {
        if n & (1 << i) != 0 {
            ret = min_plus_mul(&ret, &base);
        }
        base = min_plus_mul(&base, &base);
    }
    ret
}

/// max-plus で「通れない」を表す値。
pub const MAX_PLUS_NEG_INF: i64 = i64::MIN;

/// max-plus の行列の n 乗(ちょうど n 本の辺を通る最長の長さ)。符号を反転して min-plus に帰着する。
pub fn max_plus_pow(a: &[Vec<i64>], n: usize) -> Vec<Vec<i64>> {
    let flip = |a: &[Vec<i64>], from: i64, to: i64| -> Vec<Vec<i64>> {
        a.iter()
            .map(|r| r.iter().map(|&x| if x == from { to } else { -x }).collect())
            .collect()
    };
    flip(
        &min_plus_pow(&flip(a, MAX_PLUS_NEG_INF, MIN_PLUS_INF), n),
        MIN_PLUS_INF,
        MAX_PLUS_NEG_INF,
    )
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;
    use ac_library::{Mod998244353, Mod1000000007, Modulus, StaticModInt};

    type Mi<M> = StaticModInt<M>;
    type MatM<M> = Vec<Vec<Mi<M>>>;

    fn rand_mat<M: Modulus>(n: usize, m: usize, lim: u64) -> MatM<M> {
        (0..n)
            .map(|_| (0..m).map(|_| Mi::<M>::new(rng(lim))).collect())
            .collect()
    }

    fn mul_naive<M: Modulus>(a: &MatM<M>, b: &MatM<M>) -> MatM<M> {
        let (n, k, m) = (a.len(), b.len(), b[0].len());
        (0..n)
            .map(|i| (0..m).map(|j| (0..k).map(|t| a[i][t] * b[t][j]).sum()).collect())
            .collect()
    }

    /// 余因子展開
    fn det_naive<M: Modulus>(a: &MatM<M>) -> Mi<M> {
        let n = a.len();
        if n == 0 {
            return Mi::<M>::raw(1);
        }
        (0..n)
            .map(|j| {
                let minor: MatM<M> = (1..n)
                    .map(|i| (0..n).filter(|&k| k != j).map(|k| a[i][k]).collect())
                    .collect();
                let t = a[0][j] * det_naive(&minor);
                if j % 2 == 1 { -t } else { t }
            })
            .sum()
    }

    fn run<M: Modulus>() {
        for _ in 0..200 {
            let (n, k, m) = (1 + rng(5) as usize, 1 + rng(20) as usize, 1 + rng(5) as usize);
            let (a, b) = (
                rand_mat::<M>(n, k, M::VALUE as u64),
                rand_mat::<M>(k, m, M::VALUE as u64),
            );
            assert_eq!(matrix_mul(&a, &b), mul_naive(&a, &b));
            // 小さい値にして階数落ちも出す
            let n = 1 + rng(5) as usize;
            let s = rand_mat::<M>(n, n, 3);
            let d = det_naive(&s);
            assert_eq!(det(&s), d);
            let e = rng(6);
            let mut p = rand_mat::<M>(n, n, 1);
            (0..n).for_each(|i| p[i][i] = Mi::<M>::raw(1));
            (0..e).for_each(|_| p = mul_naive(&p, &s));
            assert_eq!(matrix_pow(&s, e as usize), p);
            match matrix_inv(&s) {
                None => assert_eq!(d, Mi::<M>::raw(0)),
                Some((dd, inv)) => {
                    assert_eq!(dd, d);
                    let id = mul_naive(&s, &inv);
                    assert!((0..n).all(|i| (0..n).all(|j| id[i][j] == Mi::<M>::raw((i == j) as u32))));
                }
            }
            // 階数: 解空間の次元 = 列数 - 階数、解は A x = b を満たす
            let (r, c) = (1 + rng(5) as usize, 1 + rng(5) as usize);
            let a = rand_mat::<M>(r, c, 2);
            let rk = matrix_rank(&a);
            let x0: Vec<Mi<M>> = (0..c).map(|_| Mi::<M>::new(rng(5))).collect();
            let b: Vec<Mi<M>> = (0..r).map(|i| (0..c).map(|j| a[i][j] * x0[j]).sum()).collect();
            let (x, basis) = solve_linear(&a, &b).unwrap();
            assert_eq!(basis.len(), c - rk);
            let apply = |v: &[Mi<M>]| {
                (0..r)
                    .map(|i| (0..c).map(|j| a[i][j] * v[j]).sum::<Mi<M>>())
                    .collect::<Vec<_>>()
            };
            assert_eq!(apply(&x), b);
            assert!(basis.iter().all(|v| apply(v).iter().all(|y| *y == Mi::<M>::raw(0))));
            // 基底は一次独立
            assert_eq!(if basis.is_empty() { 0 } else { matrix_rank(&basis) }, basis.len());
            // 解なし: 階数が行数より小さいとき、b をずらすと解けなくなることがある
            let b2: Vec<Mi<M>> = (0..r).map(|_| Mi::<M>::new(rng(3))).collect();
            let mut aug = a.clone();
            aug.iter_mut().zip(&b2).for_each(|(row, &v)| row.push(v));
            assert_eq!(solve_linear(&a, &b2).is_some(), matrix_rank(&aug) == rk);
        }
    }

    #[test]
    fn min_max_plus() {
        // ちょうど k 本の辺を通る最短・最長を、1 本ずつ伸ばす DP と比べる
        for _ in 0..200 {
            let n = 1 + rng(5) as usize;
            let a: Vec<Vec<i64>> = (0..n)
                .map(|_| {
                    (0..n)
                        .map(|_| if rng(3) == 0 { MIN_PLUS_INF } else { rng(21) as i64 - 10 })
                        .collect()
                })
                .collect();
            let am: Vec<Vec<i64>> = a
                .iter()
                .map(|r| {
                    r.iter()
                        .map(|&x| if x == MIN_PLUS_INF { MAX_PLUS_NEG_INF } else { x })
                        .collect()
                })
                .collect();
            let k = rng(7);
            for s in 0..n {
                let (mut lo, mut hi) = (vec![None; n], vec![None; n]);
                lo[s] = Some(0i64);
                hi[s] = Some(0i64);
                for _ in 0..k {
                    let (mut nlo, mut nhi) = (vec![None; n], vec![None; n]);
                    for u in 0..n {
                        for v in 0..n {
                            if a[u][v] == MIN_PLUS_INF {
                                continue;
                            }
                            if let Some(d) = lo[u] {
                                nlo[v] = Some(nlo[v].map_or(d + a[u][v], |x: i64| x.min(d + a[u][v])));
                            }
                            if let Some(d) = hi[u] {
                                nhi[v] = Some(nhi[v].map_or(d + a[u][v], |x: i64| x.max(d + a[u][v])));
                            }
                        }
                    }
                    (lo, hi) = (nlo, nhi);
                }
                let (pmin, pmax) = (min_plus_pow(&a, k as usize), max_plus_pow(&am, k as usize));
                for t in 0..n {
                    assert_eq!(pmin[s][t], lo[t].unwrap_or(MIN_PLUS_INF));
                    assert_eq!(pmax[s][t], hi[t].unwrap_or(MAX_PLUS_NEG_INF));
                }
            }
        }
    }

    #[test]
    fn modint_type_and_int_args() {
        use ac_library::{ModInt, ModInt1000000007 as Mint};
        // フィボナッチ: [[1,1],[1,0]]^n の (0,1) 成分が F_n
        let a = vec![vec![Mint::new(1), Mint::new(1)], vec![Mint::new(1), Mint::new(0)]];
        assert_eq!(matrix_pow(&a, 0usize)[0][0], Mint::new(1));
        assert_eq!(matrix_pow(&a, 10)[0][1], Mint::new(55));
        assert_eq!(
            matrix_pow(&a, 90)[0][1],
            Mint::new(2880067194370816120u64 % 1_000_000_007)
        );
        // 動的な ModInt でも使える
        ModInt::set_modulus(7);
        let b = vec![
            vec![ModInt::new(1), ModInt::new(1)],
            vec![ModInt::new(1), ModInt::new(0)],
        ];
        assert_eq!(matrix_pow(&b, 10)[0][1], ModInt::new(55 % 7));
    }

    #[test]
    fn naive() {
        run::<Mod998244353>();
        run::<Mod1000000007>();
    }
}
