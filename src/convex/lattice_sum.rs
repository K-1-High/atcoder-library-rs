//! 移植元: https://maspypy.github.io/library/convex/lattice_point_sum_polynomial.hpp
//!         https://maspypy.github.io/library/convex/lattice_point_sum_polynomial_pq.hpp

use crate::convex::misc::{line_max_function_rational, line_min_function_rational, lmf_ceil, lmf_floor, merge_58};
use crate::modint::floor_poly::{floor_sum_of_linear_polynomial, floor_sum_of_linear_polynomial_pq};
use crate::seq::famous::{faulhaber_formula_2d, geometric_sequence_sum_formula};
use ac_library::{Modulus, StaticModInt};

// region: LatticePointSumPolynomial requires=LineMinFunction,FloorSumOfLinearPolynomial,Faulhaber,GeometricSequenceSumFormula
type Lines5 = Vec<(i64, i64, i64, i64, i64)>;

// 半平面たちを x の範囲 [l, r) と、下側・上側の境界に分ける。有界でないなら None
fn lps_split(line: &[(i64, i64, i64)]) -> Option<(Lines5, Lines5)> {
    let (mut l, mut r) = (i64::MIN as i128, i64::MAX as i128);
    let (mut line1, mut line2) = (Vec::new(), Vec::new());
    for &(a, b, c) in line {
        if b == 0 {
            assert!(a != 0);
            if a > 0 {
                r = r.min(lmf_floor(c as i128, a as i128) + 1);
            } else {
                l = l.max(lmf_ceil(-(c as i128), -(a as i128)));
            }
        } else if b > 0 {
            line2.push((-a, c, b));
        } else {
            line1.push((a, -c, -b));
        }
    }
    if l >= r || line1.is_empty() || line2.is_empty() {
        return None;
    }
    let (l, r) = (l as i64, r as i64);
    Some((
        line_max_function_rational(&line1, l, r),
        line_min_function_rational(&line2, l, r),
    ))
}

// 下側 <= 上側 となる x の範囲に狭める。空なら None、有界でなければ bad を立てる
#[allow(clippy::too_many_arguments)]
fn lps_clip(
    l: i64,
    r: i64,
    a1: i64,
    b1: i64,
    c1: i64,
    a2: i64,
    b2: i64,
    c2: i64,
    bad: &mut bool,
) -> Option<(i64, i64)> {
    let (mut l, mut r) = (l as i128, r as i128);
    let s = a2 as i128 * c1 as i128 - a1 as i128 * c2 as i128;
    let t = b1 as i128 * c2 as i128 - b2 as i128 * c1 as i128;
    if s == 0 && t > 0 {
        return None;
    }
    if s > 0 {
        l = l.max(lmf_ceil(t, s));
    }
    if s < 0 {
        r = r.min(lmf_floor(-t, -s) + 1);
    }
    if l >= r {
        return None;
    }
    if l == i64::MIN as i128 || r == i64::MAX as i128 {
        *bad = true;
        return None;
    }
    Some((l as i64, r as i64))
}

/// 半平面 a x + b y <= c すべてに入る格子点 (x, y) について、res[i][j] = Σ x^i y^j(i <= k1、j <= k2)。
/// 領域が有界でなければ全部 0。
pub fn lattice_point_sum_polynomial<M: Modulus>(
    k1: usize,
    k2: usize,
    line: &[(i64, i64, i64)],
) -> Vec<Vec<StaticModInt<M>>> {
    let zero = StaticModInt::<M>::raw(0);
    let mut ans = vec![vec![zero; k2 + 1]; k1 + 1];
    let Some((lower, upper)) = lps_split(line) else {
        return ans;
    };
    // s[i][j] = Σ_x x^i (Y_hi^j - Y_lo^j)。Y_hi = floor(上), Y_lo = ceil(下) - 1
    let mut s = vec![vec![zero; k2 + 2]; k1 + 1];
    let mut bad = false;
    merge_58(&lower, &upper, |l, r, a1, b1, c1, a2, b2, c2| {
        let Some((l, r)) = lps_clip(l, r, a1, b1, c1, a2, b2, c2, &mut bad) else {
            return;
        };
        let add = floor_sum_of_linear_polynomial::<M>(k1, k2 + 1, l, r, a2, b2, c2);
        let sub = floor_sum_of_linear_polynomial::<M>(k1, k2 + 1, l, r, a1, b1 - 1, c1);
        for i in 0..=k1 {
            for j in 0..k2 + 2 {
                s[i][j] += add[i][j] - sub[i][j];
            }
        }
    });
    if bad {
        return ans;
    }
    // Σ_{y=1}^{Y} y^j を Y の多項式に直す
    let cf = faulhaber_formula_2d::<M>(k2);
    for i in 0..=k1 {
        for j in 0..=k2 {
            ans[i][j] = (0..j + 2).map(|k| cf[j][k] * s[i][k]).sum();
        }
    }
    ans
}

/// 格子点 (x, y) について、res[i][j] = Σ p^x q^y x^i y^j。p, q は 0 でないこと。有界でなければ全部 0。
pub fn lattice_point_sum_polynomial_pq<M: Modulus>(
    k1: usize,
    k2: usize,
    p: StaticModInt<M>,
    q: StaticModInt<M>,
    line: &[(i64, i64, i64)],
) -> Vec<Vec<StaticModInt<M>>> {
    assert!(p.val() != 0 && q.val() != 0);
    if p.val() == 1 && q.val() == 1 {
        return lattice_point_sum_polynomial(k1, k2, line);
    }
    let zero = StaticModInt::<M>::raw(0);
    let mut ans = vec![vec![zero; k2 + 1]; k1 + 1];
    if q.val() == 1 {
        // 等比の和の公式は公比 1 で使えないので、x と y を入れ替える
        let swapped: Vec<(i64, i64, i64)> = line.iter().map(|&(a, b, c)| (b, a, c)).collect();
        let tmp = lattice_point_sum_polynomial_pq(k2, k1, q, p, &swapped);
        for i in 0..=k1 {
            for j in 0..=k2 {
                ans[i][j] = tmp[j][i];
            }
        }
        return ans;
    }
    let Some((lower, upper)) = lps_split(line) else {
        return ans;
    };
    // Σ_{y=lo}^{hi} q^y y^k = G(hi + 1) - G(lo)、G(n) = c + q^n f(n)。定数 c は打ち消し合う
    let mut s = vec![vec![zero; k2 + 1]; k1 + 1];
    let mut bad = false;
    merge_58(&lower, &upper, |l, r, a1, b1, c1, a2, b2, c2| {
        let Some((l, r)) = lps_clip(l, r, a1, b1, c1, a2, b2, c2, &mut bad) else {
            return;
        };
        let add = floor_sum_of_linear_polynomial_pq::<M>(k1, k2, p, q, l, r, a2, b2 + c2, c2);
        let sub = floor_sum_of_linear_polynomial_pq::<M>(k1, k2, p, q, l, r, a1, b1 - 1 + c1, c1);
        for i in 0..=k1 {
            for j in 0..=k2 {
                s[i][j] += add[i][j] - sub[i][j];
            }
        }
    });
    if bad {
        return ans;
    }
    for k in 0..=k2 {
        let (_, f) = geometric_sequence_sum_formula(q, k);
        for i in 0..=k1 {
            ans[i][k] = (0..=k).map(|j| f[j] * s[i][j]).sum();
        }
    }
    ans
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
        for _ in 0..2000 {
            let (bx, by) = (rnd(1, 8), rnd(1, 8));
            let mut lines = vec![(1, 0, bx), (-1, 0, bx), (0, 1, by), (0, -1, by)];
            for _ in 0..rng(4) {
                let (a, b) = (rnd(-5, 6), rnd(-5, 6));
                if (a, b) != (0, 0) {
                    lines.push((a, b, rnd(-20, 21)));
                }
            }
            let (k1, k2) = (rng(4) as usize, rng(4) as usize);
            let (p, q) = match rng(4) {
                0 => (Mint::new(1), Mint::new(1)),
                1 => (Mint::new(2 + rng(10)), Mint::new(1)),
                2 => (Mint::new(1), Mint::new(2 + rng(10))),
                _ => (Mint::new(2 + rng(10)), Mint::new(2 + rng(10))),
            };
            let pw = |x: Mint, e: i64| {
                if e >= 0 {
                    x.pow(e as u64)
                } else {
                    x.inv().pow((-e) as u64)
                }
            };
            let mut want = vec![vec![Mint::new(0); k2 + 1]; k1 + 1];
            for x in -bx..=bx {
                for y in -by..=by {
                    if lines.iter().all(|&(a, b, c)| a * x + b * y <= c) {
                        let w = pw(p, x) * pw(q, y);
                        for i in 0..=k1 {
                            for j in 0..=k2 {
                                want[i][j] += w * Mint::new(x).pow(i as u64) * Mint::new(y).pow(j as u64);
                            }
                        }
                    }
                }
            }
            assert_eq!(lattice_point_sum_polynomial_pq::<M>(k1, k2, p, q, &lines), want);
            if p.val() == 1 && q.val() == 1 {
                assert_eq!(lattice_point_sum_polynomial::<M>(k1, k2, &lines), want);
            }
        }
        // 有界でない
        let z = lattice_point_sum_polynomial::<M>(1, 1, &[(1, 1, 5)]);
        assert!(z.iter().flatten().all(|v| v.val() == 0));
    }
}
