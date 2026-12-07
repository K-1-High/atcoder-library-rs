//! 移植元: https://maspypy.github.io/library/mod/floor_sum_of_linear_polynomial.hpp
//!         https://maspypy.github.io/library/mod/floor_sum_of_linear_polynomial_pq.hpp

use super::linear::floor_monoid_product;
use ac_library::{Modulus, Monoid, StaticModInt};
use std::marker::PhantomData;

// region: FloorSumOfLinearPolynomial requires=FloorMonoidProduct
/// 次数を実行時に決める `FloorSum` / `FloorSumPq`。格子路に沿って x 方向へ進むたびに
/// p^x q^y x^i y^j を足した和 `dp[i][j]`、進んだ量 `(dx, dy)`、重みの積 `prod` を持つ。
#[derive(Clone, Debug)]
pub struct FloorPolyData<M: Modulus> {
    pub dp: Vec<Vec<StaticModInt<M>>>,
    pub dx: StaticModInt<M>,
    pub dy: StaticModInt<M>,
    pub prod: StaticModInt<M>,
}

/// 単位元は `None`(次数を持たないので、相手の次数に合わせる)。
pub struct FloorPolyMonoid<M>(PhantomData<fn() -> M>);

impl<M: Modulus> Monoid for FloorPolyMonoid<M> {
    type S = Option<FloorPolyData<M>>;

    fn identity() -> Self::S {
        None
    }

    fn binary_operation(a: &Self::S, b: &Self::S) -> Self::S {
        let (Some(a), Some(b)) = (a, b) else {
            return a.clone().or_else(|| b.clone());
        };
        let (k1, k2) = (a.dp.len() - 1, a.dp[0].len() - 1);
        let n = k1.max(k2);
        let zero = StaticModInt::<M>::raw(0);
        let mut comb = vec![vec![zero; n + 1]; n + 1];
        comb[0][0] = StaticModInt::raw(1);
        for i in 0..n {
            for j in 0..=i {
                let c = comb[i][j];
                comb[i + 1][j] += c;
                comb[i + 1][j + 1] += c;
            }
        }
        let (mut pow_x, mut pow_y) = (
            vec![StaticModInt::<M>::raw(1); k1 + 1],
            vec![StaticModInt::<M>::raw(1); k2 + 1],
        );
        for i in 0..k1 {
            pow_x[i + 1] = pow_x[i] * a.dx;
        }
        for i in 0..k2 {
            pow_y[i + 1] = pow_y[i] * a.dy;
        }
        let (mut a, mut b) = (a.clone(), b.clone());
        for v in b.dp.iter_mut().flatten() {
            *v *= a.prod;
        }
        // b の y を a.dy だけずらす
        for i in 0..=k1 {
            for j in (0..=k2).rev() {
                let x = b.dp[i][j];
                for k in j + 1..=k2 {
                    b.dp[i][k] += comb[k][j] * pow_y[k - j] * x;
                }
            }
        }
        // b の x を a.dx だけずらして a に足す
        for j in 0..=k2 {
            for i in (0..=k1).rev() {
                for k in i..=k1 {
                    a.dp[k][j] += comb[k][i] * pow_x[k - i] * b.dp[i][j];
                }
            }
        }
        a.dx += b.dx;
        a.dy += b.dy;
        a.prod *= b.prod;
        Some(a)
    }
}

fn fp_zero<M: Modulus>(k1: usize, k2: usize) -> FloorPolyData<M> {
    let zero = StaticModInt::<M>::raw(0);
    FloorPolyData {
        dp: vec![vec![zero; k2 + 1]; k1 + 1],
        dx: zero,
        dy: zero,
        prod: StaticModInt::raw(1),
    }
}

fn fp_pow<M: Modulus>(x: StaticModInt<M>, e: i64) -> StaticModInt<M> {
    if e >= 0 {
        x.pow(e as u64)
    } else {
        x.inv().pow(e.unsigned_abs())
    }
}

/// res[i][j] = Σ_{l <= x < r} p^x q^y x^i y^j(y = floor((a x + b) / m)、i <= k1、j <= k2)。
/// p, q は 0 でないこと。範囲内で a x + b が i64 に収まること。
#[allow(clippy::too_many_arguments)]
pub fn floor_sum_of_linear_polynomial_pq<M: Modulus>(
    k1: usize,
    k2: usize,
    p: StaticModInt<M>,
    q: StaticModInt<M>,
    l: i64,
    r: i64,
    a: i64,
    b: i64,
    m: i64,
) -> Vec<Vec<StaticModInt<M>>> {
    assert!(l <= r && m > 0);
    if a < 0 {
        // x を -x に置き換える
        let mut ans = floor_sum_of_linear_polynomial_pq(k1, k2, p.inv(), q, -r + 1, -l + 1, -a, b, m);
        for row in ans.iter_mut().skip(1).step_by(2) {
            for v in row.iter_mut() {
                *v = -*v;
            }
        }
        return ans;
    }
    let (add_x, n) = (l, r - l);
    let b = b + a * l;
    let add_y = b.div_euclid(m);
    let b = b - add_y * m;
    let mut x = fp_zero::<M>(k1, k2);
    x.dp[0][0] = StaticModInt::raw(1);
    x.dx = StaticModInt::raw(1);
    x.prod = p;
    let mut y = fp_zero::<M>(k1, k2);
    y.dy = StaticModInt::raw(1);
    y.prod = q;
    let path = floor_monoid_product::<FloorPolyMonoid<M>>(Some(x), Some(y), n as usize, a as usize, b as usize, m as usize);
    let mut offset = fp_zero::<M>(k1, k2);
    offset.dx = StaticModInt::new(add_x);
    offset.dy = StaticModInt::new(add_y);
    let mut res = FloorPolyMonoid::<M>::binary_operation(&Some(offset), &path.or_else(|| Some(fp_zero(k1, k2))))
        .unwrap()
        .dp;
    let mul = fp_pow(p, add_x) * fp_pow(q, add_y);
    for v in res.iter_mut().flatten() {
        *v *= mul;
    }
    res
}

/// res[i][j] = Σ_{l <= x < r} x^i floor((a x + b) / m)^j(i <= k1、j <= k2)。
pub fn floor_sum_of_linear_polynomial<M: Modulus>(
    k1: usize,
    k2: usize,
    l: i64,
    r: i64,
    a: i64,
    b: i64,
    m: i64,
) -> Vec<Vec<StaticModInt<M>>> {
    let one = StaticModInt::<M>::raw(1);
    floor_sum_of_linear_polynomial_pq(k1, k2, one, one, l, r, a, b, m)
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;
    use ac_library::{Mod998244353 as M, ModInt998244353 as Mint};

    fn rnd(lo: i64, hi: i64) -> i64 {
        lo + rng((hi - lo) as u64) as i64
    }

    #[test]
    fn brute() {
        for _ in 0..3000 {
            let (k1, k2) = (rng(4) as usize, rng(4) as usize);
            let (l, r) = (rnd(-15, 16), rnd(-15, 16));
            let (l, r) = (l.min(r), l.max(r));
            let (a, b, m) = (rnd(-20, 21), rnd(-40, 41), rnd(1, 15));
            let (p, q) = if rng(3) == 0 {
                (Mint::new(1), Mint::new(1))
            } else {
                (Mint::new(1 + rng(10)), Mint::new(1 + rng(10)))
            };
            let mut want = vec![vec![Mint::new(0); k2 + 1]; k1 + 1];
            for x in l..r {
                let y = (a * x + b).div_euclid(m);
                let w = fp_pow(p, x) * fp_pow(q, y);
                for i in 0..=k1 {
                    for j in 0..=k2 {
                        want[i][j] += w * Mint::new(x).pow(i as u64) * Mint::new(y).pow(j as u64);
                    }
                }
            }
            assert_eq!(
                floor_sum_of_linear_polynomial_pq::<M>(k1, k2, p, q, l, r, a, b, m),
                want
            );
            if p.val() == 1 && q.val() == 1 {
                assert_eq!(floor_sum_of_linear_polynomial::<M>(k1, k2, l, r, a, b, m), want);
            }
        }
    }
}
