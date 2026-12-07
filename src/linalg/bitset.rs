//! 移植元: https://maspypy.github.io/library/linalg/bitset/ の
//! det, mat_inv, matrix_mul_and_or, matrix_mul_mod_2, matrix_pow, solve_linear

use crate::ds::bit_array::BitArray;

// region: BitsetMatrix requires=BitArray
/// F_2 上の行列(行が `BitArray`)の行列式。$O(N^3 / 64)$。
pub fn det_mod_2(a: &[BitArray]) -> bool {
    let n = a.len();
    let mut a = a.to_vec();
    for i in 0..n {
        let Some(k) = (i..n).find(|&k| a[k].get(i)) else {
            return false;
        };
        a.swap(i, k);
        let (up, lo) = a.split_at_mut(i + 1);
        for row in lo.iter_mut().filter(|r| r.get(i)) {
            row.xor_with(&up[i]);
        }
    }
    true
}

/// F_2 上の行列(長方形でもよい)の階数。$O(N^2 M / 64)$。
pub fn rank_mod_2(a: &[BitArray]) -> usize {
    let mut a = a.to_vec();
    let m = a.first().map_or(0, |r| r.len());
    let mut rank = 0;
    for j in 0..m {
        let Some(k) = (rank..a.len()).find(|&k| a[k].get(j)) else {
            continue;
        };
        a.swap(rank, k);
        let (up, lo) = a.split_at_mut(rank + 1);
        for row in lo.iter_mut().filter(|r| r.get(j)) {
            row.xor_with(&up[rank]);
        }
        rank += 1;
    }
    rank
}

/// F_2 上の逆行列。正則でなければ `None`。$O(N^3 / 64)$。
pub fn mat_inv_mod_2(a: &[BitArray]) -> Option<Vec<BitArray>> {
    let n = a.len();
    let mut a = a.to_vec();
    let mut b: Vec<BitArray> = (0..n)
        .map(|i| {
            let mut r = BitArray::new(n, false);
            r.set(i, true);
            r
        })
        .collect();
    for i in 0..n {
        let k = (i..n).find(|&k| a[k].get(i))?;
        a.swap(i, k);
        b.swap(i, k);
        let (ai, bi) = (a[i].clone(), b[i].clone());
        for k in 0..n {
            if k != i && a[k].get(i) {
                a[k].xor_suffix(i, &ai);
                b[k].xor_with(&bi);
            }
        }
    }
    Some(b)
}

// Method of Four Russians: B の K 行ごとに、部分集合の和(or / xor)を 2^K 通り前計算する。
// 前計算は行数 n1 に関係なく 2^K 回かかるので、n1 が小さいうちは素朴に掛けるほうが速い(閾値 50)。
// K を大きくするほど前計算が重くなるので、n1 が大きいときだけ 8 にする(閾値 1200)
fn bitset_mul(a: &[BitArray], b: &[BitArray], n3: usize, xor: bool) -> Vec<BitArray> {
    let (n1, n2) = (a.len(), b.len());
    let op = |x: &mut BitArray, y: &BitArray| if xor { x.xor_with(y) } else { x.or_with(y) };
    let mut c = vec![BitArray::new(n3, false); n1];
    if n1 < 50 {
        for i in 0..n1 {
            for j in a[i].ones(0, n2) {
                op(&mut c[i], &b[j]);
            }
        }
        return c;
    }
    let k = if n1 < 1200 { 4 } else { 8 };
    let mut tmp = vec![BitArray::new(n3, false); 1 << k];
    for l in (0..n2).step_by(k) {
        let n = k.min(n2 - l);
        for i in 0..n {
            for s in 0..1usize << i {
                let mut t = tmp[s].clone();
                op(&mut t, &b[l + i]);
                tmp[s | 1 << i] = t;
            }
        }
        // K は 64 の約数なので、K bit の窓がワードをまたぐことはない
        for i in 0..n1 {
            let s = (a[i].dat[l / 64] >> (l & 63)) as usize & ((1 << k) - 1);
            op(&mut c[i], &tmp[s]);
        }
    }
    c
}

/// 論理行列の積 C[i][k] = OR_j (A[i][j] AND B[j][k])。`n3` は B の列数。$O(N^3 / (64 \log N))$。
/// https://codeforces.com/contest/1338/problem/E
pub fn matrix_mul_and_or(a: &[BitArray], b: &[BitArray], n3: usize) -> Vec<BitArray> {
    bitset_mul(a, b, n3, false)
}

/// F_2 上の行列積。`n3` は B の列数。$O(N^3 / (64 \log N))$。
pub fn matrix_mul_mod_2(a: &[BitArray], b: &[BitArray], n3: usize) -> Vec<BitArray> {
    bitset_mul(a, b, n3, true)
}

/// F_2 上の正方行列の冪。
pub fn matrix_pow_mod_2(a: &[BitArray], e: usize) -> Vec<BitArray> {
    let mut e = e as u64;
    let n = a.len();
    let mut a = a.to_vec();
    let mut res: Vec<BitArray> = (0..n)
        .map(|i| {
            let mut r = BitArray::new(n, false);
            r.set(i, true);
            r
        })
        .collect();
    while e > 0 {
        if e & 1 == 1 {
            res = matrix_mul_mod_2(&res, &a, n);
        }
        e /= 2;
        if e > 0 {
            a = matrix_mul_mod_2(&a, &a, n);
        }
    }
    res
}

/// F_2 上の連立一次方程式 A x = b(A は n 行 m 列、行が `BitArray`)。解がなければ `None`。
/// あれば [解の 1 つ, 解空間の基底...]。(2000, 8000) で 300 ms 程度。
pub fn solve_linear_mod_2(m: usize, a: &[BitArray], b: &BitArray) -> Option<Vec<BitArray>> {
    let n = a.len();
    assert_eq!(b.len(), n);
    let mut a = a.to_vec();
    let mut b: Vec<bool> = (0..n).map(|i| b.get(i)).collect();
    let mut rk = 0;
    for j in 0..m {
        if rk == n {
            break;
        }
        let Some(i) = (rk..n).find(|&i| a[i].get(j)) else {
            continue;
        };
        a.swap(rk, i);
        b.swap(rk, i);
        let (row, br) = (a[rk].clone(), b[rk]);
        for i in 0..n {
            if i != rk && a[i].get(j) {
                b[i] ^= br;
                a[i].xor_with(&row);
            }
        }
        rk += 1;
    }
    if b[rk..].iter().any(|&x| x) {
        return None;
    }
    let mut res = vec![BitArray::new(m, false)];
    let mut pivot = vec![usize::MAX; m];
    let mut p = 0;
    for i in 0..rk {
        while !a[i].get(p) {
            p += 1;
        }
        res[0].set(p, b[i]);
        pivot[p] = i;
    }
    for j in 0..m {
        if pivot[j] == usize::MAX {
            let mut x = BitArray::new(m, false);
            x.set(j, true);
            for k in 0..j {
                if pivot[k] != usize::MAX && a[pivot[k]].get(j) {
                    x.set(k, true);
                }
            }
            res.push(x);
        }
    }
    Some(res)
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    fn rmat(n: usize, m: usize, dense: u64) -> Vec<BitArray> {
        (0..n)
            .map(|_| {
                let mut r = BitArray::new(m, false);
                for j in 0..m {
                    r.set(j, rng(dense) == 0);
                }
                r
            })
            .collect()
    }

    fn naive_mul(a: &[BitArray], b: &[BitArray], n3: usize, xor: bool) -> Vec<BitArray> {
        a.iter()
            .map(|ai| {
                let mut r = BitArray::new(n3, false);
                for k in 0..n3 {
                    let cnt = (0..b.len()).filter(|&j| ai.get(j) && b[j].get(k)).count();
                    r.set(k, if xor { cnt % 2 == 1 } else { cnt > 0 });
                }
                r
            })
            .collect()
    }

    fn ident(n: usize) -> Vec<BitArray> {
        (0..n)
            .map(|i| {
                let mut r = BitArray::new(n, false);
                r.set(i, true);
                r
            })
            .collect()
    }

    #[test]
    fn mul_and_pow() {
        for (n1, n2, n3) in [
            (0, 0, 0),
            (1, 1, 1),
            (5, 70, 3),
            (40, 30, 100),
            (60, 70, 65),
            (70, 129, 10),
            (1250, 20, 30),
        ] {
            for dense in [2, 8] {
                let (a, b) = (rmat(n1, n2, dense), rmat(n2, n3, dense));
                assert_eq!(matrix_mul_mod_2(&a, &b, n3), naive_mul(&a, &b, n3, true));
                assert_eq!(matrix_mul_and_or(&a, &b, n3), naive_mul(&a, &b, n3, false));
            }
        }
        for n in [1, 3, 55] {
            let a = rmat(n, n, 2);
            let mut want = ident(n);
            for e in 0..6 {
                assert_eq!(matrix_pow_mod_2(&a, e), want);
                want = naive_mul(&want, &a, n, true);
            }
        }
    }

    #[test]
    fn rank() {
        for _ in 0..500 {
            let (n, m) = (rng(7) as usize, 1 + rng(7) as usize);
            let a = rmat(n, m, 2);
            // 行の部分集合の和として作れる行ベクトルは 2^rank 個
            let span: std::collections::HashSet<u32> = (0..1u32 << n)
                .map(|s| {
                    (0..n).filter(|&i| s >> i & 1 == 1).fold(0, |x, i| {
                        x ^ (0..m).filter(|&j| a[i].get(j)).fold(0, |y, j| y | 1 << j)
                    })
                })
                .collect();
            assert_eq!(1usize << rank_mod_2(&a), span.len());
        }
        assert_eq!(rank_mod_2(&[]), 0);
    }

    #[test]
    fn det_inv_solve() {
        for it in 0..300 {
            let n = it % 9 + if it % 50 == 0 { 70 } else { 0 };
            let a = rmat(n, n, 2);
            // 素朴な行列式: u128 で掃き出す
            let mut rows: Vec<u128> = a
                .iter()
                .map(|r| (0..n.min(128)).filter(|&j| r.get(j)).fold(0, |s, j| s | 1u128 << j))
                .collect();
            let mut full = true;
            for i in 0..n {
                let Some(k) = (i..n).find(|&k| rows[k] & (1 << i) != 0) else {
                    full = false;
                    break;
                };
                rows.swap(i, k);
                for k in i + 1..n {
                    if rows[k] & (1 << i) != 0 {
                        rows[k] ^= rows[i];
                    }
                }
            }
            assert_eq!(det_mod_2(&a), full);
            match mat_inv_mod_2(&a) {
                Some(b) => {
                    assert!(full);
                    assert_eq!(naive_mul(&a, &b, n, true), ident(n));
                }
                None => assert!(!full),
            }
        }
        for _ in 0..500 {
            let (n, m) = (rng(7) as usize, rng(7) as usize);
            let a = rmat(n, m, 2);
            let mut b = BitArray::new(n, false);
            for i in 0..n {
                b.set(i, rng(2) == 0);
            }
            let apply = |x: &BitArray| -> Vec<bool> {
                a.iter()
                    .map(|r| (0..m).filter(|&j| r.get(j) && x.get(j)).count() % 2 == 1)
                    .collect()
            };
            let bv: Vec<bool> = (0..n).map(|i| b.get(i)).collect();
            // 全探索した解の個数と比べる
            let cnt = (0..1usize << m)
                .filter(|&s| {
                    let mut x = BitArray::new(m, false);
                    for j in 0..m {
                        x.set(j, s & (1 << j) != 0);
                    }
                    apply(&x) == bv
                })
                .count();
            match solve_linear_mod_2(m, &a, &b) {
                None => assert_eq!(cnt, 0),
                Some(res) => {
                    assert_eq!(apply(&res[0]), bv);
                    assert!(res[1..].iter().all(|x| apply(x).iter().all(|&v| !v) && x.any()));
                    assert_eq!(cnt, 1 << (res.len() - 1));
                }
            }
        }
    }
}
