//! 移植元: https://maspypy.github.io/library/nt/zeta.hpp
//!         https://maspypy.github.io/library/nt/gcd_convolution.hpp
//!         https://maspypy.github.io/library/nt/lcm_convolution.hpp
//!         https://maspypy.github.io/library/nt/ext_gcd.hpp
//!         https://maspypy.github.io/library/nt/stern_brocot_tree.hpp
//!         https://maspypy.github.io/library/nt/rational_binary_search.hpp

use super::prime::prime_table;
use std::ops::{Add, Mul, Sub};

// region: DivisorZeta requires=PrimeTable
/// a[n] <- Σ_{d | n} a[d]。a[0] は使わない(長さ N + 1 で添字 1..=N)。
/// 全部 1 の配列に当てると約数の個数、a[i] = i に当てると約数の和の表になる。
pub fn divisor_zeta<T: Copy + Add<Output = T>>(a: &mut [T]) {
    let n = a.len() - 1;
    // 素数 p ごとに「p の指数の向き」へ累積和を取る。全部の素数で取り終えると、約数全体の和になる。
    // x を小さい順に回すので、a[x] は p の分を足し終えた値になっていて、p^2, p^3, … の分も伝わる
    for p in prime_table(n) {
        for x in 1..=n / p {
            a[p * x] = a[p * x] + a[x];
        }
    }
}

/// `divisor_zeta` の逆変換。
pub fn divisor_mobius<T: Copy + Sub<Output = T>>(a: &mut [T]) {
    let n = a.len() - 1;
    // 累積和を戻すので、divisor_zeta と逆に x を大きい順に回す(引く a[x] がまだ元の累積和のうちに使う)
    for p in prime_table(n) {
        for x in (1..=n / p).rev() {
            a[p * x] = a[p * x] - a[x];
        }
    }
}

/// a[n] <- Σ_{n | m} a[m]。
pub fn multiple_zeta<T: Copy + Add<Output = T>>(a: &mut [T]) {
    let n = a.len() - 1;
    for p in prime_table(n) {
        for x in (1..=n / p).rev() {
            a[x] = a[x] + a[p * x];
        }
    }
}

/// `multiple_zeta` の逆変換。
pub fn multiple_mobius<T: Copy + Sub<Output = T>>(a: &mut [T]) {
    let n = a.len() - 1;
    for p in prime_table(n) {
        for x in 1..=n / p {
            a[x] = a[x] - a[p * x];
        }
    }
}

/// c[k] = Σ_{gcd(i, j) = k} a[i] b[j]。添字は 1..=N(a[0], b[0] は 0 にしておく)。
pub fn gcd_convolution<T: Copy + Add<Output = T> + Sub<Output = T> + Mul<Output = T>>(a: &[T], b: &[T]) -> Vec<T> {
    assert_eq!(a.len(), b.len());
    let (mut a, mut b) = (a.to_vec(), b.to_vec());
    multiple_zeta(&mut a);
    multiple_zeta(&mut b);
    for (x, &y) in a.iter_mut().zip(&b) {
        *x = *x * y;
    }
    multiple_mobius(&mut a);
    a
}

/// c[k] = Σ_{lcm(i, j) = k} a[i] b[j](lcm が N を超える組は捨てる)。添字は 1..=N。
pub fn lcm_convolution<T: Copy + Add<Output = T> + Sub<Output = T> + Mul<Output = T>>(a: &[T], b: &[T]) -> Vec<T> {
    assert_eq!(a.len(), b.len());
    let (mut a, mut b) = (a.to_vec(), b.to_vec());
    divisor_zeta(&mut a);
    divisor_zeta(&mut b);
    for (x, &y) in a.iter_mut().zip(&b) {
        *x = *x * y;
    }
    divisor_mobius(&mut a);
    a
}
/// φ(0..=n) の表(φ(0) は 0)。n = Σ_{d | n} φ(d) なので、恒等関数に約数メビウス変換を当てる。
pub fn euler_phi_table(n: usize) -> Vec<usize> {
    let mut a: Vec<usize> = (0..=n).collect();
    divisor_mobius(&mut a);
    a
}
/// d(0..=n)(約数の個数、d(0) は 0)の表。全部 1 の列に約数ゼータ変換を当てる。
pub fn divisor_count_table(n: usize) -> Vec<usize> {
    let mut a = vec![1; n + 1];
    a[0] = 0;
    divisor_zeta(&mut a);
    a
}
/// σ(0..=n)(約数の和、σ(0) は 0)の表。恒等関数に約数ゼータ変換を当てる。
pub fn divisor_sum_table(n: usize) -> Vec<i64> {
    let mut a: Vec<i64> = (0..=n as i64).collect();
    divisor_zeta(&mut a);
    a
}
// endregion

// region: ExtGcd
/// (g, x, y) で a x + b y = g = gcd(a, b)。
pub fn ext_gcd(mut a: i64, mut b: i64) -> (i64, i64, i64) {
    let (mut x, mut y, mut x1, mut y1) = (1, 0, 0, 1);
    while b != 0 {
        let q = a / b;
        (a, b) = (b, a % b);
        (x, y, x1, y1) = (x1, y1, x - q * x1, y - q * y1);
    }
    (a, x, y)
}

/// 一次合同式 a x ≡ b (mod m) (m >= 1)。gcd(a, m) ≠ 1 でもよい。
/// 解なしなら None、あれば (x0, m / g) を返し、解は x ≡ x0 (mod m / g) の全体(0 <= x0 < m / g)。O(log m)。
pub fn solve_linear_congruence(a: i64, b: i64, m: i64) -> Option<(i64, i64)> {
    assert!(m >= 1);
    let (g, x, _) = ext_gcd(a.rem_euclid(m), m);
    let b = b.rem_euclid(m);
    if b % g != 0 {
        return None;
    }
    let m2 = m / g;
    // x * (b / g) は i64 を超えうる
    Some(((x as i128 * (b / g) as i128).rem_euclid(m2 as i128) as i64, m2))
}

/// ファレイ数列に a/b がはじめて現れるときの両隣 (x1, y1, x2, y2)。x1/y1 < a/b < x2/y2。
/// 19/12 なら 11/7 と 8/5。
pub fn farey_lr(a: i64, b: i64) -> (i64, i64, i64, i64) {
    assert!(a > 0 && b > 0);
    if a == b {
        return (0, 1, 1, 0);
    }
    let q = (a - 1) / b;
    let (x1, y1, x2, y2) = farey_lr(b, a - q * b);
    (q * x2 + y2, x2, q * x1 + y1, x1)
}
// endregion

// region: SternBrocotTree
/// Stern–Brocot 木。正の既約分数 (分子, 分母) がちょうど1回ずつ現れる二分探索木で、根は 1/1。
/// パスは「右に p[0] 回、左に p[1] 回、右に p[2] 回、…」(最初は右)。
pub struct SternBrocotTree;

impl SternBrocotTree {
    #[inline]
    fn ceil(a: i64, b: i64) -> i64 {
        a / b + ((a ^ b) > 0 && a % b != 0) as i64
    }

    /// (根からのパス, 部分木の範囲の左端, 右端)。範囲は開区間で、端は 0/1 や 1/0 になりうる。
    pub fn get_path_and_range(x: (i64, i64)) -> (Vec<i64>, (i64, i64), (i64, i64)) {
        let mut path = Vec::new();
        let (mut l, mut r) = ((0, 1), (1, 0));
        let mut det_l = l.0 * x.1 - l.1 * x.0;
        let mut det_r = r.0 * x.1 - r.1 * x.0;
        let mut det_m = det_l + det_r;
        loop {
            if det_m == 0 {
                break;
            }
            let k = Self::ceil(-det_m, det_r);
            path.push(k);
            l = (l.0 + k * r.0, l.1 + k * r.1);
            det_l += k * det_r;
            det_m += k * det_r;
            if det_m == 0 {
                break;
            }
            let k = Self::ceil(det_m, -det_l);
            path.push(k);
            r = (r.0 + k * l.0, r.1 + k * l.1);
            det_r += k * det_l;
            det_m += k * det_l;
        }
        (path, l, r)
    }

    pub fn get_path(x: (i64, i64)) -> Vec<i64> {
        Self::get_path_and_range(x).0
    }

    /// x の部分木に入る分数の範囲(開区間)。
    pub fn range(x: (i64, i64)) -> ((i64, i64), (i64, i64)) {
        let (_, l, r) = Self::get_path_and_range(x);
        (l, r)
    }

    /// x が y の部分木に入るか。
    pub fn in_subtree(x: (i64, i64), y: (i64, i64)) -> bool {
        let (l, r) = Self::range(y);
        let ok_l = x.0 as i128 * l.1 as i128 - x.1 as i128 * l.0 as i128 > 0;
        let ok_r = r.0 as i128 * x.1 as i128 - r.1 as i128 * x.0 as i128 > 0;
        ok_l && ok_r
    }

    pub fn from_path(p: &[i64]) -> (i64, i64) {
        let (mut l, mut r) = ((0, 1), (1, 0));
        for (i, &k) in p.iter().enumerate() {
            if i % 2 == 0 {
                l = (l.0 + k * r.0, l.1 + k * r.1);
            } else {
                r = (r.0 + k * l.0, r.1 + k * l.1);
            }
        }
        (l.0 + r.0, l.1 + r.1)
    }

    /// (左の子, 右の子)。
    pub fn child(x: (i64, i64)) -> ((i64, i64), (i64, i64)) {
        let (l, r) = Self::range(x);
        ((l.0 + x.0, l.1 + x.1), (x.0 + r.0, x.1 + r.1))
    }

    pub fn lca(x: (i64, i64), y: (i64, i64)) -> (i64, i64) {
        let (px, py) = (Self::get_path(x), Self::get_path(y));
        let mut p = Vec::new();
        for i in 0..px.len().min(py.len()) {
            let k = px[i].min(py[i]);
            p.push(k);
            if k < px[i] || k < py[i] {
                break;
            }
        }
        Self::from_path(&p)
    }

    /// x の祖先のうち深さ dep のもの(根が深さ 0)。x の深さが dep より浅ければ `None`。
    pub fn la(x: (i64, i64), mut dep: i64) -> Option<(i64, i64)> {
        let (mut l, mut r) = ((0, 1), (1, 0));
        let mut det_l = l.0 * x.1 - l.1 * x.0;
        let mut det_r = r.0 * x.1 - r.1 * x.0;
        let mut det_m = det_l + det_r;
        loop {
            if det_m == 0 || dep == 0 {
                break;
            }
            let k = dep.min(Self::ceil(-det_m, det_r));
            l = (l.0 + k * r.0, l.1 + k * r.1);
            det_l += k * det_r;
            det_m += k * det_r;
            dep -= k;
            if det_m == 0 || dep == 0 {
                break;
            }
            let k = dep.min(Self::ceil(det_m, -det_l));
            r = (r.0 + k * l.0, r.1 + k * l.1);
            det_r += k * det_l;
            det_m += k * det_l;
            dep -= k;
        }
        (dep == 0).then_some((l.0 + r.0, l.1 + r.1))
    }

    /// パスを "R 2 L 1" のような文字列にする。
    pub fn path_to_string(p: &[i64]) -> String {
        let mut parts = Vec::new();
        for (i, &k) in p.iter().enumerate() {
            if k != 0 {
                parts.push(format!("{} {}", if i % 2 == 0 { 'R' } else { 'L' }, k));
            }
        }
        parts.join(" ")
    }
}
// endregion

// region: RationalBinarySearch
/// 分子・分母が n 以下の分数の上で二分探索する。`check(a, b)` は a/b が条件を満たすか(小さい側が true)。
/// check(0, 1) = true、check(1, 0) = false であること。
///
/// 返り値は (a, b, c, d): a/b は true の最大、c/d は false の最小(どちらも分子・分母が n 以下)。3n があふれないこと。
pub fn rational_binary_search(mut check: impl FnMut(i64, i64) -> bool, n: i64) -> (i64, i64, i64, i64) {
    fn dfs(check: &mut impl FnMut(i64, i64) -> bool, n: i64, side: bool, a: &mut i64, b: &mut i64, c: i64, d: i64) {
        if *a + c > n || *b + d > n {
            return;
        }
        // (c, d) の方向へ、歩幅を倍々にして進めるだけ進み、戻りながら半分ずつ足す
        if check(*a + c, *b + d) == side {
            *a += c;
            *b += d;
            dfs(check, n, side, a, b, c + c, d + d);
        }
        if *a + c <= n && *b + d <= n && check(*a + c, *b + d) == side {
            *a += c;
            *b += d;
        }
    }
    assert!(check(0, 1) && !check(1, 0));
    let (mut a, mut b, mut c, mut d) = (0, 1, 1, 0);
    while a + c <= n && b + d <= n {
        dfs(&mut check, n, true, &mut a, &mut b, c, d);
        dfs(&mut check, n, false, &mut c, &mut d, a, b);
    }
    (a, b, c, d)
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    use num::integer::gcd;

    #[test]
    fn divisor_tables() {
        let (d, s) = (divisor_count_table(300), divisor_sum_table(300));
        assert_eq!((d[0], s[0]), (0, 0));
        for k in 1..=300usize {
            let ds: Vec<usize> = (1..=k).filter(|x| k % x == 0).collect();
            assert_eq!(d[k], ds.len());
            assert_eq!(s[k], ds.iter().sum::<usize>() as i64);
        }
        assert_eq!((divisor_count_table(0), divisor_sum_table(0)), (vec![0], vec![0]));
    }

    #[test]
    fn zeta_and_convolution() {
        for n in 0..60usize {
            let mut a: Vec<i64> = (0..=n).map(|_| rng(20) as i64 - 10).collect();
            let mut b: Vec<i64> = (0..=n).map(|_| rng(20) as i64 - 10).collect();
            a[0] = 0;
            b[0] = 0;
            let mut z = a.clone();
            divisor_zeta(&mut z);
            for k in 1..=n {
                assert_eq!(z[k], (1..=k).filter(|d| k % d == 0).map(|d| a[d]).sum::<i64>());
            }
            divisor_mobius(&mut z);
            assert_eq!(z, a);
            multiple_zeta(&mut z);
            for k in 1..=n {
                assert_eq!(z[k], (k..=n).filter(|m| m % k == 0).map(|m| a[m]).sum::<i64>());
            }
            multiple_mobius(&mut z);
            assert_eq!(z, a);
            let (mut g, mut l) = (vec![0i64; n + 1], vec![0i64; n + 1]);
            for i in 1..=n {
                for j in 1..=n {
                    let d = gcd(i as i64, j as i64) as usize;
                    g[d] += a[i] * b[j];
                    if i * j / d <= n {
                        l[i * j / d] += a[i] * b[j];
                    }
                }
            }
            assert_eq!(gcd_convolution(&a, &b), g);
            assert_eq!(lcm_convolution(&a, &b), l);
        }
    }

    #[test]
    fn phi_table() {
        let t = euler_phi_table(200);
        for n in 1..=200u64 {
            assert_eq!(
                t[n as usize],
                (1..=n).filter(|&k| gcd(k as i64, n as i64) == 1).count()
            );
        }
        assert_eq!(euler_phi_table(0), vec![0]);
    }

    #[test]
    fn linear_congruence() {
        for m in 1..40i64 {
            for a in -45..45i64 {
                for b in -45..45i64 {
                    let sol: Vec<i64> = (0..m).filter(|x| (a * x - b).rem_euclid(m) == 0).collect();
                    match solve_linear_congruence(a, b, m) {
                        None => assert!(sol.is_empty(), "{} {} {}", a, b, m),
                        Some((x0, m2)) => {
                            assert!(0 <= x0 && x0 < m2);
                            let want: Vec<i64> = (0..m).filter(|x| x % m2 == x0).collect();
                            assert_eq!(sol, want, "{} {} {}", a, b, m);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn ext_gcd_and_farey() {
        for _ in 0..5000 {
            let (a, b) = (rng(2001) as i64 - 1000, rng(2001) as i64 - 1000);
            let (g, x, y) = ext_gcd(a, b);
            assert_eq!(g.abs(), gcd(a, b));
            assert_eq!(a * x + b * y, g);
        }
        assert_eq!(farey_lr(19, 12), (11, 7, 8, 5));
        for a in 1..40 {
            for b in 1..40 {
                if gcd(a, b) != 1 {
                    continue;
                }
                let (x1, y1, x2, y2) = farey_lr(a, b);
                assert_eq!((x1 + x2, y1 + y2), (a, b));
                assert_eq!(x2 * y1 - x1 * y2, 1);
            }
        }
    }

    #[test]
    fn stern_brocot() {
        type P = (i64, i64);
        // 素朴に根から下りる: (パス, 範囲)
        let walk = |x: P| {
            let (mut l, mut r): (P, P) = ((0, 1), (1, 0));
            let mut dirs = Vec::new();
            loop {
                let m = (l.0 + r.0, l.1 + r.1);
                if m == x {
                    return (dirs, l, r);
                }
                if m.0 * x.1 < x.0 * m.1 {
                    dirs.push(true);
                    l = m;
                } else {
                    dirs.push(false);
                    r = m;
                }
            }
        };
        let mut nodes = Vec::new();
        for a in 1..25 {
            for b in 1..25 {
                if gcd(a, b) == 1 {
                    nodes.push((a, b));
                }
            }
        }
        for &x in &nodes {
            let (dirs, l, r) = walk(x);
            let (path, pl, pr) = SternBrocotTree::get_path_and_range(x);
            assert_eq!((pl, pr), (l, r));
            let mut expand = Vec::new();
            for (i, &k) in path.iter().enumerate() {
                expand.extend(std::iter::repeat(i % 2 == 0).take(k as usize));
            }
            assert_eq!(expand, dirs);
            assert_eq!(SternBrocotTree::from_path(&path), x);
            let (lc, rc) = SternBrocotTree::child(x);
            assert_eq!(walk(lc).0, [dirs.clone(), vec![false]].concat());
            assert_eq!(walk(rc).0, [dirs.clone(), vec![true]].concat());
            for dep in 0..dirs.len() as i64 + 3 {
                let want = (dep as usize <= dirs.len()).then(|| {
                    let (mut l, mut r): (P, P) = ((0, 1), (1, 0));
                    for &d in &dirs[..dep as usize] {
                        let m = (l.0 + r.0, l.1 + r.1);
                        if d {
                            l = m;
                        } else {
                            r = m;
                        }
                    }
                    (l.0 + r.0, l.1 + r.1)
                });
                assert_eq!(SternBrocotTree::la(x, dep), want);
            }
        }
        for _ in 0..3000 {
            let x = nodes[rng(nodes.len() as u64) as usize];
            let y = nodes[rng(nodes.len() as u64) as usize];
            let (dx, dy) = (walk(x).0, walk(y).0);
            let common = dx.iter().zip(&dy).take_while(|(a, b)| a == b).count();
            assert_eq!(
                SternBrocotTree::lca(x, y),
                SternBrocotTree::la(x, common as i64).unwrap()
            );
            // 自分自身は範囲(開区間)の中にあるので、部分木に含む
            assert_eq!(SternBrocotTree::in_subtree(x, y), common == dy.len());
        }
        assert_eq!(
            SternBrocotTree::path_to_string(&SternBrocotTree::get_path((3, 5))),
            "L 1 R 1 L 1"
        );
    }

    #[test]
    fn rational_search() {
        for _ in 0..3000 {
            let n = 1 + rng(40) as i64;
            // p/q 以下が true(または未満)
            let (p, q) = (rng(60) as i64, 1 + rng(60) as i64);
            let strict = rng(2) == 0;
            let chk = |a: i64, b: i64| if strict { a * q < p * b } else { a * q <= p * b };
            if !chk(0, 1) {
                continue;
            }
            let (a, b, c, d) = rational_binary_search(chk, n);
            assert!(chk(a, b) && !chk(c, d));
            assert!(a.max(b).max(c).max(d) <= n);
            // 間に分子・分母が n 以下の分数はない
            assert_eq!(b * c - a * d, 1);
            assert!(a + c > n || b + d > n);
        }
    }
}
