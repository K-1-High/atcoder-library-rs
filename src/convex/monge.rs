//! 移植元: https://maspypy.github.io/library/convex/monge/monge_dp_update.hpp
//!         https://maspypy.github.io/library/convex/monge/monge_matrix_product.hpp
//!         https://maspypy.github.io/library/convex/monge/monge_shortest_path.hpp
//!         https://maspypy.github.io/library/convex/monge/monge_shortest_path_d_edge.hpp
//!         https://maspypy.github.io/library/convex/monge/check_monge.hpp
//!         https://maspypy.github.io/library/convex/alien_trick.hpp

use super::monotone::monotone_minima;

// region: CheckMonge
/// [0, n] 上で f が Monge(a < b < c < d で f(a,d) + f(b,c) >= f(a,c) + f(b,d))か。
/// 破れていれば、その (a, b, c, d) を返す。$O(n^4)$ なので手元の確認用。
pub fn check_monge(n: usize, f: impl Fn(usize, usize) -> i64) -> Result<(), [usize; 4]> {
    for d in 0..=n {
        for c in 0..d {
            for b in 0..c {
                for a in 0..b {
                    if f(a, d) + f(b, c) < f(a, c) + f(b, d) {
                        return Err([a, b, c, d]);
                    }
                }
            }
        }
    }
    Ok(())
}
// endregion

// region: MongeDpUpdate requires=MonotoneMinima
/// newdp[j] = min_{i < j} (dp[i] + f(i, j))。f は Monge。届かない位置は `1 << 60`。
pub fn monge_dp_update(n: usize, dp: &[i64], f: impl Fn(usize, usize) -> i64) -> Vec<i64> {
    assert_eq!(dp.len(), n + 1);
    let better = |i: usize, j: usize, k: usize| {
        if i <= k {
            return false;
        }
        if i <= j {
            return true;
        }
        dp[j] + f(j, i) > dp[k] + f(k, i)
    };
    let idx = monotone_minima(n + 1, n + 1, better);
    (0..=n)
        .map(|j| if idx[j] < j { dp[idx[j]] + f(idx[j], j) } else { 1 << 60 })
        .collect()
}
// endregion

// region: MongeMatrixProduct
/// 上三角の Monge 行列 A, B について C[i][j] = min_k (A[i][k] + B[k][j])(i <= k <= j)。
/// i > j の欄は `1 << 60`。$O(n^2)$。
pub fn monge_matrix_product(
    n: usize,
    a: impl Fn(usize, usize) -> i64,
    b: impl Fn(usize, usize) -> i64,
) -> Vec<Vec<i64>> {
    let mut c = vec![vec![1i64 << 60; n + 1]; n + 1];
    let mut ks: Vec<usize> = (0..=n).collect();
    for i in 0..=n {
        c[i][i] = a(i, i) + b(i, i);
    }
    for s in 1..=n {
        let mut new_ks = vec![0; n + 1 - s];
        for i in 0..n + 1 - s {
            let j = i + s;
            for k in ks[i]..=ks[i + 1] {
                let v = a(i, k) + b(k, j);
                if v < c[i][j] {
                    c[i][j] = v;
                    new_ks[i] = k;
                }
            }
        }
        ks = new_ks;
    }
    c
}
// endregion

// region: MongeShortestPath
/// 頂点 0..=n で、辺 l -> r (l < r) の重みが Monge な f(l, r) のときの 0 から n への最短路。
/// dp[r] = min_{l < r} (dp[l] + f(l, r))。`cnt` は使った辺の数、`frm` は直前の頂点。
#[derive(Default)]
pub struct MongeShortestPath {
    pub dp: Vec<i64>,
    pub cnt: Vec<usize>,
    pub frm: Vec<usize>,
}

impl MongeShortestPath {
    pub fn new() -> Self {
        Self::default()
    }

    /// 最短路長 dp[n] を返す。同じ長さなら辺数の少ない方(`minimize_cnt = false` なら多い方)を選ぶ。
    pub fn solve(&mut self, n: usize, f: impl Fn(usize, usize) -> i64, minimize_cnt: bool) -> i64 {
        self.dp.clear();
        self.dp.resize(n + 1, 1 << 60);
        self.cnt.clear();
        self.cnt.resize(n + 1, usize::MAX);
        self.frm.clear();
        self.frm.resize(n + 1, 0);
        self.dp[0] = 0;
        self.cnt[0] = 0;
        if n > 0 {
            self.check(n, 0, &f, minimize_cnt);
            self.dfs(0, n, &f, minimize_cnt);
        }
        self.dp[n]
    }

    #[inline]
    fn check(&mut self, r: usize, l: usize, f: &impl Fn(usize, usize) -> i64, minimize_cnt: bool) {
        let x = self.dp[l] + f(l, r);
        let c = self.cnt[l] + 1;
        if self.dp[r] > x || (self.dp[r] == x && if minimize_cnt { c < self.cnt[r] } else { c > self.cnt[r] }) {
            self.dp[r] = x;
            self.cnt[r] = c;
            self.frm[r] = l;
        }
    }

    // simple larsch, https://noshi91.hatenablog.com/entry/2023/02/18/005856
    fn dfs(&mut self, l: usize, r: usize, f: &impl Fn(usize, usize) -> i64, minimize_cnt: bool) {
        if r - l == 1 {
            return;
        }
        let m = (l + r) / 2;
        for k in self.frm[l]..=self.frm[r] {
            self.check(m, k, f, minimize_cnt);
        }
        self.dfs(l, m, f, minimize_cnt);
        for k in l + 1..=m {
            self.check(r, k, f, minimize_cnt);
        }
        self.dfs(m, r, f, minimize_cnt);
    }

    /// 0 から n への最短路の頂点列。
    pub fn restore_path(&self) -> Vec<usize> {
        let mut path = Vec::new();
        let mut v = self.dp.len() - 1;
        while v > 0 {
            path.push(v);
            v = self.frm[v];
        }
        path.push(0);
        path.reverse();
        path
    }
}
// endregion

// region: AlienTrick
fn alien_trick_min(k: i64, mut solve: impl FnMut(i64) -> (i64, i64)) -> (i64, i64) {
    let (val_0, cnt_0) = solve(0);
    if cnt_0 == k {
        return (val_0, 0);
    }
    let (mut lo, mut hi) = (0, 0);
    let (mut val_lo, mut cnt_lo) = (val_0, cnt_0);
    let (mut val_hi, mut cnt_hi) = (val_0, cnt_0);
    if cnt_0 < k {
        lo = -1;
        (val_lo, cnt_lo) = solve(lo);
        while cnt_lo < k {
            let d = hi - lo;
            hi = lo;
            (val_hi, cnt_hi) = (val_lo, cnt_lo);
            lo -= 2 * d;
            (val_lo, cnt_lo) = solve(lo);
        }
    } else {
        hi = 1;
        (val_hi, cnt_hi) = solve(hi);
        while cnt_hi > k {
            let d = hi - lo;
            lo = hi;
            (val_lo, cnt_lo) = (val_hi, cnt_hi);
            hi += 2 * d;
            (val_hi, cnt_hi) = solve(hi);
        }
    }
    // ここで lo は個数が k 以上、hi は個数が k 以下になる上乗せ。以降は二分探索で挟み込む
    assert!(cnt_lo >= k && cnt_hi <= k);
    if cnt_lo == k {
        return (val_lo - lo * k, lo);
    }
    if cnt_hi == k {
        return (val_hi - hi * k, hi);
    }
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        let (val, cnt) = solve(mid);
        if cnt == k {
            return (val - mid * k, mid);
        }
        if cnt > k {
            (lo, val_lo) = (mid, val);
        } else {
            (hi, val_hi) = (mid, val);
        }
    }
    let (ans_lo, ans_hi) = (val_lo - lo * k, val_hi - hi * k);
    if ans_lo >= ans_hi { (ans_lo, lo) } else { (ans_hi, hi) }
}

/// 「ちょうど k 個使う」ときの最適値を、個数の制限を外した問題を繰り返し解いて求める(Alien DP)。
///
/// `solve(add)` は「1個使うごとに add を足す」問題の (最適値, そのときの個数) を返す。最適値は add × 個数 を含む。
/// 個数ごとの最適値が凸(最小化なら下に凸)であること。返り値は (k 個のときの最適値, そのときの add)。
pub fn alien_trick<const MINIMIZE: bool>(k: i64, mut solve: impl FnMut(i64) -> (i64, i64)) -> (i64, i64) {
    if MINIMIZE {
        return alien_trick_min(k, solve);
    }
    let (val, slope) = alien_trick_min(k, |pena| {
        let (val, cnt) = solve(-pena);
        (-val, cnt)
    });
    (-val, -slope)
}
// endregion

// region: MongeShortestPathDEdge requires=MongeShortestPath,AlienTrick
/// 辺をちょうど d 本使う 0 から n への最短路。返り値は (最短路長, Alien DP で使った上乗せ)。
pub fn monge_shortest_path_d_edge(n: usize, d: usize, f: impl Fn(usize, usize) -> i64) -> (i64, i64) {
    let mut solver = MongeShortestPath::new();
    alien_trick::<true>(d as i64, |pena| {
        let val = solver.solve(n, |l, r| f(l, r) + pena, true);
        (val, solver.cnt[n] as i64)
    })
}
// endregion

// region: Monge requires=CheckMonge,MongeDpUpdate,MongeMatrixProduct,MongeShortestPathDEdge
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    const INF: i64 = 1 << 60;

    fn rnd(lo: i64, hi: i64) -> i64 {
        lo + rng((hi - lo) as u64) as i64
    }

    fn points(n: usize) -> Vec<i64> {
        let mut x: Vec<i64> = (0..=n).map(|_| rnd(0, 60)).collect();
        x.sort_unstable();
        x
    }

    #[test]
    fn dp_update_and_check() {
        for _ in 0..300 {
            let n = rng(25) as usize;
            let x = points(n);
            let f = |l: usize, r: usize| (x[r] - x[l]).pow(2);
            assert!(check_monge(n.min(10), f).is_ok());
            let dp: Vec<i64> = (0..=n).map(|_| rnd(0, 500)).collect();
            let got = monge_dp_update(n, &dp, f);
            for j in 0..=n {
                let want = (0..j).map(|i| dp[i] + f(i, j)).min().unwrap_or(INF);
                assert_eq!(got[j], want);
            }
        }
        assert_eq!(check_monge(3, |l, r| -((r - l) as i64).pow(2)), Err([0, 1, 2, 3]));
    }

    #[test]
    fn matrix_product() {
        for _ in 0..200 {
            let n = rng(15) as usize;
            let (x, y) = (points(n), points(n));
            let a = |i: usize, j: usize| (x[j] - x[i]).pow(2);
            let b = |i: usize, j: usize| (y[j] - y[i]).pow(2) + (j - i) as i64;
            let c = monge_matrix_product(n, a, b);
            for i in 0..=n {
                for j in i..=n {
                    assert_eq!(c[i][j], (i..=j).map(|k| a(i, k) + b(k, j)).min().unwrap());
                }
            }
        }
    }

    #[test]
    fn shortest_path() {
        for _ in 0..300 {
            let n = rng(25) as usize;
            let x = points(n);
            let c = rnd(0, 200);
            let f = |l: usize, r: usize| (x[r] - x[l]).pow(2) + c;
            // want[d][v] = 辺 d 本で v に着く最短
            let mut want = vec![vec![INF; n + 1]; n + 1];
            want[0][0] = 0;
            for d in 1..=n {
                for r in 1..=n {
                    for l in 0..r {
                        want[d][r] = want[d][r].min(want[d - 1][l] + f(l, r));
                    }
                }
            }
            let best = (0..=n).map(|d| want[d][n]).min().unwrap();
            for minimize_cnt in [true, false] {
                let mut sp = MongeShortestPath::new();
                assert_eq!(sp.solve(n, f, minimize_cnt), best);
                let path = sp.restore_path();
                assert_eq!(path.windows(2).map(|w| f(w[0], w[1])).sum::<i64>(), best);
                assert_eq!(path.len() - 1, sp.cnt[n]);
                let ds = (0..=n).filter(|&d| want[d][n] == best);
                let d = if minimize_cnt { ds.min() } else { ds.max() };
                assert_eq!(sp.cnt[n], d.unwrap());
            }
            for d in 1..=n {
                assert_eq!(monge_shortest_path_d_edge(n, d, f).0, want[d][n]);
            }
        }
    }

    #[test]
    fn alien_max() {
        // 上に凸な g(k) = -(k - 7)^2 を、個数の制限なしの最大化を繰り返して求める
        let g = |k: i64| -(k - 7).pow(2);
        for k in 0..=20 {
            let (val, _) = alien_trick::<false>(k, |add| (0..=20).map(|c| (g(c) + add * c, c)).max().unwrap());
            assert_eq!(val, g(k));
        }
    }
}
