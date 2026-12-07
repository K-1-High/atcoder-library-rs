//! 移植元: https://maspypy.github.io/library/convex/monotone_minima.hpp
//!         https://maspypy.github.io/library/convex/smawk.hpp
//!         https://maspypy.github.io/library/convex/larsch.hpp
//!         https://maspypy.github.io/library/convex/minplus_convolution.hpp
//!         https://maspypy.github.io/library/convex/maxplus_convolution.hpp

// region: MonotoneMinima
/// H 行 W 列の表で、各行の最適な列を求める。`better(i, j, k)` は「行 i で列 k が列 j より良い」。
/// 最適な列が行について広義単調増加であること。
pub fn monotone_minima(h: usize, w: usize, mut better: impl FnMut(usize, usize, usize) -> bool) -> Vec<usize> {
    if h == 0 {
        return Vec::new();
    }
    assert!(w > 0);
    let mut idx = vec![0; h + 1];
    for y in 1..w {
        if better(0, idx[0], y) {
            idx[0] = y;
        }
    }
    // idx[h] は最終行の外側の番兵。大きい間隔 q の行から決めていくと、行 i の最適列は
    // 両隣 (i - q, i + q) の最適列のあいだに絞れるので、全体で O(H + W log H) で済む
    idx[h] = w - 1;
    let mut q = h.next_power_of_two() >> 1;
    while q > 0 {
        let mut i = q;
        while i < h {
            let (l, r) = (i - q, (i + q).min(h));
            let mut best = idx[l];
            for y in idx[l] + 1..=idx[r] {
                if better(i, best, y) {
                    best = y;
                }
            }
            idx[i] = best;
            i += q << 1;
        }
        q >>= 1;
    }
    idx.pop();
    idx
}
// endregion

// region: Smawk
/// H 行 W 列の表で、各行の最適な列を求める。`better(i, j, k)` は「行 i で列 k が列 j より良い」。
/// totally monotone(どの2行2列を取り出しても最適な列が単調)であること。
pub fn smawk(h: usize, w: usize, mut better: impl FnMut(usize, usize, usize) -> bool) -> Vec<usize> {
    fn rec(xs: &[usize], ys: &[usize], better: &mut impl FnMut(usize, usize, usize) -> bool) -> Vec<usize> {
        let n = xs.len();
        if n == 0 {
            return Vec::new();
        }
        let mut yy: Vec<usize> = Vec::new();
        for &y in ys {
            while let Some(&py) = yy.last() {
                if !better(xs[yy.len() - 1], py, y) {
                    break;
                }
                yy.pop();
            }
            if yy.len() < n {
                yy.push(y);
            }
        }
        let xx: Vec<usize> = xs.iter().skip(1).step_by(2).copied().collect();
        let ii = rec(&xx, &yy, better);
        let mut res = vec![0; n];
        for (i, &v) in ii.iter().enumerate() {
            res[2 * i + 1] = v;
        }
        let mut p = 0;
        for i in (0..n).step_by(2) {
            let lim = if i + 1 == n { *ys.last().unwrap() } else { res[i + 1] };
            let mut best = ys[p];
            while ys[p] < lim {
                p += 1;
                if better(xs[i], best, ys[p]) {
                    best = ys[p];
                }
            }
            res[i] = best;
        }
        res
    }
    if h == 0 {
        return Vec::new();
    }
    assert!(w > 0);
    let (xs, ys): (Vec<usize>, Vec<usize>) = ((0..h).collect(), (0..w).collect());
    rec(&xs, &ys, &mut better)
}
// endregion

// region: RowMinima requires=MonotoneMinima,Smawk
// endregion

// region: Larsch
/// n 行 n 列の totally monotone な表の下三角(行 i は列 0..=i)について、行 0 から順に最小の列を返す。
/// 列 j の値が「行 j - 1 までの答え」に依存してよい(オンライン)。
///
/// `get_argmin(f)` を n 回呼ぶ。f(i, j) は行 i・列 j の値で、j > i でも呼ばれるので、そのときは ∞ を返す。
pub struct Larsch {
    n: Vec<usize>,
    a: Vec<usize>,
    b: Vec<usize>,
    row_cur: Vec<usize>,
    state: Vec<usize>,
    col_cur: Vec<usize>,
    cols: Vec<Vec<usize>>,
}

impl Larsch {
    pub fn new(n: usize) -> Self {
        // 段 k の行は元の行 a[k] * i + b[k]。段が1つ深くなるごとに奇数番目の行だけを取り出す
        let (mut ns, mut a, mut b) = (vec![n], vec![1], vec![0]);
        while ns.last().unwrap() / 2 > 0 {
            let k = ns.len() - 1;
            ns.push(ns[k] / 2);
            a.push(2 * a[k]);
            b.push(a[k] + b[k]);
        }
        let d = ns.len();
        let cols = (1..d).map(|k| Vec::with_capacity(ns[k])).collect();
        Self {
            n: ns,
            a,
            b,
            row_cur: vec![0; d],
            state: vec![0; d],
            col_cur: vec![0; d - 1],
            cols,
        }
    }

    pub fn reset(&mut self) {
        self.row_cur.fill(0);
        self.state.fill(0);
        self.col_cur.fill(0);
        self.cols.iter_mut().for_each(|c| c.clear());
    }

    pub fn get_argmin<T: PartialOrd>(&mut self, f: impl Fn(usize, usize) -> T) -> usize {
        self.row_argmin(0, &f)
    }

    /// 段 k の列番号を元の列番号へ戻す。
    #[inline]
    fn map(&self, k: usize, mut j: usize) -> usize {
        for d in (0..k).rev() {
            j = self.cols[d][j];
        }
        j
    }

    #[inline]
    fn eval_row<T>(&self, k: usize, i: usize, j: usize, f: &impl Fn(usize, usize) -> T) -> T {
        f(self.a[k] * i + self.b[k], self.map(k, j))
    }

    #[inline]
    fn eval_col<T>(&self, k: usize, i: usize, j: usize, f: &impl Fn(usize, usize) -> T) -> T {
        f(self.a[k + 1] * i + self.b[k + 1], self.map(k, j))
    }

    fn row_argmin<T: PartialOrd>(&mut self, k: usize, f: &impl Fn(usize, usize) -> T) -> usize {
        let i = self.row_cur[k];
        self.row_cur[k] += 1;
        if i & 1 == 0 {
            let prev = self.state[k];
            let next = if i + 1 == self.n[k] {
                self.n[k] - 1
            } else {
                self.col_argmin(k, f)
            };
            self.state[k] = next;
            let mut ret = prev;
            for j in prev + 1..=next {
                if self.eval_row(k, i, ret, f) > self.eval_row(k, i, j, f) {
                    ret = j;
                }
            }
            ret
        } else {
            let s = self.state[k];
            if self.eval_row(k, i, s, f) <= self.eval_row(k, i, i, f) {
                s
            } else {
                i
            }
        }
    }

    fn push_col<T: PartialOrd>(&mut self, k: usize, j: usize, i: usize, f: &impl Fn(usize, usize) -> T) {
        while let Some(&last) = self.cols[k].last() {
            let size = self.cols[k].len();
            if size == i || !(self.eval_col(k, size - 1, last, f) > self.eval_col(k, size - 1, j, f)) {
                break;
            }
            self.cols[k].pop();
        }
        if self.cols[k].len() != self.n[k + 1] {
            self.cols[k].push(j);
        }
    }

    fn col_argmin<T: PartialOrd>(&mut self, k: usize, f: &impl Fn(usize, usize) -> T) -> usize {
        let i = self.col_cur[k];
        self.col_cur[k] += 1;
        if i == 0 {
            self.cols[k].clear();
            self.cols[k].push(0);
        } else {
            self.push_col(k, 2 * i - 1, i, f);
            self.push_col(k, 2 * i, i, f);
        }
        let r = self.row_argmin(k + 1, f);
        self.cols[k][r]
    }
}
// endregion

// region: MinPlusConvolution
const MINPLUS_INF: i64 = 1 << 60;

fn plus_conv_both<const MIN: bool>(a: &[i64], b: &[i64]) -> Vec<i64> {
    let (mut n, mut m) = (a.len(), b.len());
    if n == 0 || m == 0 {
        return Vec::new();
    }
    let inf = if MIN { MINPLUS_INF } else { -MINPLUS_INF };
    let better = |x: i64, y: i64| if MIN { x < y } else { x > y };
    let mut c = vec![inf; n + m - 1];
    while n > 0 && a[n - 1] == inf {
        n -= 1;
    }
    while m > 0 && b[m - 1] == inf {
        m -= 1;
    }
    if n == 0 || m == 0 {
        return c;
    }
    let (mut i, mut j) = (0, 0);
    while a[i] == inf {
        i += 1;
    }
    while b[j] == inf {
        j += 1;
    }
    c[i + j] = a[i] + b[j];
    for k in i + j + 1..n + m - 1 {
        if j == m - 1 || (i != n - 1 && better(a[i + 1] + b[j], a[i] + b[j + 1])) {
            i += 1;
        } else {
            j += 1;
        }
        if better(a[i] + b[j], c[k]) {
            c[k] = a[i] + b[j];
        }
    }
    c
}

fn plus_conv_one<const MIN: bool>(a: &[i64], b: &[i64]) -> Vec<i64> {
    let (n, m0) = (a.len(), b.len());
    if n == 0 || m0 == 0 {
        return Vec::new();
    }
    let inf = if MIN { MINPLUS_INF } else { -MINPLUS_INF };
    // ∞ + ∞ よりさらに悪い値。探索する範囲の初期値にする
    let big = inf + inf + if MIN { 1 } else { -1 };
    let mut c = vec![inf; n + m0 - 1];
    let mut m = m0;
    while m > 0 && b[m - 1] == inf {
        m -= 1;
    }
    if m == 0 {
        return c;
    }
    let mut b0 = 0;
    while b[b0] == inf {
        b0 += 1;
    }
    let z = n + m - b0 - 1;
    let mut idx = vec![0; z + 1];
    c[b0..n + m - 1].fill(big);
    idx[z] = n - 1;
    let mut q = z.next_power_of_two() >> 1;
    while q > 0 {
        let mut h = q;
        while h < z {
            let (l, r) = (h - q, (h + q).min(z));
            idx[h] = idx[l];
            for j in idx[l]..=idx[r] {
                if j > h || b0 + h - j >= m {
                    continue;
                }
                let v = a[j] + b[b0 + h - j];
                if if MIN { c[b0 + h] >= v } else { c[b0 + h] <= v } {
                    c[b0 + h] = v;
                    idx[h] = j;
                }
            }
            h += q << 1;
        }
        q >>= 1;
    }
    for h in 0..z {
        let j = idx[h];
        let k = b0 + h - j;
        c[b0 + h] = if a[j] == inf || b[k] == inf { inf } else { a[j] + b[k] };
    }
    c
}

/// c[k] = min_{i + j = k} (a[i] + b[j])。a も b も下に凸。定義されない位置は `1 << 60`(両端にだけ置ける)。
pub fn minplus_convolution_convex_convex(a: &[i64], b: &[i64]) -> Vec<i64> {
    plus_conv_both::<true>(a, b)
}

/// c[k] = min_{i + j = k} (a[i] + b[j])。a は任意(`1 << 60` はどこにあってもよい)、b は下に凸。
pub fn minplus_convolution_arbitrary_convex(a: &[i64], b: &[i64]) -> Vec<i64> {
    plus_conv_one::<true>(a, b)
}

/// c[k] = max_{i + j = k} (a[i] + b[j])。a も b も上に凸。定義されない位置は `-(1 << 60)`。
pub fn maxplus_convolution_concave_concave(a: &[i64], b: &[i64]) -> Vec<i64> {
    plus_conv_both::<false>(a, b)
}

/// c[k] = max_{i + j = k} (a[i] + b[j])。a は任意、b は上に凸。
pub fn maxplus_convolution_arbitrary_concave(a: &[i64], b: &[i64]) -> Vec<i64> {
    plus_conv_one::<false>(a, b)
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    const INF: i64 = 1 << 60;

    fn rnd(lo: i64, hi: i64) -> i64 {
        lo + rng((hi - lo) as u64) as i64
    }

    /// (x_i - y_j)^2 + c_j は、x と y が昇順なら Monge。
    fn monge(h: usize, w: usize) -> Vec<Vec<i64>> {
        let mut x: Vec<i64> = (0..h).map(|_| rnd(-30, 30)).collect();
        let mut y: Vec<i64> = (0..w).map(|_| rnd(-30, 30)).collect();
        x.sort_unstable();
        y.sort_unstable();
        let c: Vec<i64> = (0..w).map(|_| rnd(0, 200)).collect();
        (0..h)
            .map(|i| (0..w).map(|j| (x[i] - y[j]).pow(2) + c[j]).collect())
            .collect()
    }

    #[test]
    fn row_minima() {
        for _ in 0..500 {
            let (h, w) = (1 + rng(20) as usize, 1 + rng(20) as usize);
            let a = monge(h, w);
            let want: Vec<i64> = a.iter().map(|r| *r.iter().min().unwrap()).collect();
            let i1 = monotone_minima(h, w, |i, j, k| a[i][k] < a[i][j]);
            let i2 = smawk(h, w, |i, j, k| a[i][k] < a[i][j]);
            for i in 0..h {
                assert_eq!(a[i][i1[i]], want[i]);
                assert_eq!(a[i][i2[i]], want[i]);
            }
        }
        assert!(monotone_minima(0, 3, |_, _, _| false).is_empty());
        assert!(smawk(0, 3, |_, _, _| false).is_empty());
    }

    #[test]
    fn larsch_shortest_path() {
        for _ in 0..500 {
            let n = 1 + rng(40) as usize;
            let mut x: Vec<i64> = (0..=n).map(|_| rnd(0, 100)).collect();
            x.sort_unstable();
            let c = rnd(0, 300);
            let cost = |l: usize, r: usize| (x[r] - x[l]).pow(2) + c;
            let mut want = vec![INF; n + 1];
            want[0] = 0;
            for r in 1..=n {
                for l in 0..r {
                    want[r] = want[r].min(want[l] + cost(l, r));
                }
            }
            let mut dp = vec![INF; n + 1];
            dp[0] = 0;
            let mut larsch = Larsch::new(n);
            for round in 0..2 {
                if round == 1 {
                    larsch.reset();
                    dp[1..].fill(INF);
                }
                for r in 1..=n {
                    let l = larsch.get_argmin(|i, j| if i + 1 <= j { INF } else { dp[j] + cost(j, i + 1) });
                    dp[r] = dp[l] + cost(l, r);
                }
                assert_eq!(dp, want);
            }
        }
    }

    fn convex(n: usize, inf: bool) -> Vec<i64> {
        let mut d: Vec<i64> = (0..n).map(|_| rnd(-20, 21)).collect();
        d.sort_unstable();
        let mut a = vec![rnd(-50, 50)];
        for i in 1..n {
            a.push(a[i - 1] + d[i]);
        }
        if inf {
            let (l, r) = (rng(3) as usize, rng(3) as usize);
            for i in 0..n {
                if i < l || i + r >= n {
                    a[i] = INF;
                }
            }
        }
        a
    }

    fn naive(a: &[i64], b: &[i64]) -> Vec<i64> {
        let mut c = vec![INF; a.len() + b.len() - 1];
        for i in 0..a.len() {
            for j in 0..b.len() {
                if a[i] < INF && b[j] < INF {
                    c[i + j] = c[i + j].min(a[i] + b[j]);
                }
            }
        }
        c
    }

    fn neg(a: &[i64]) -> Vec<i64> {
        a.iter().map(|&v| -v).collect()
    }

    #[test]
    fn plus_convolution() {
        for _ in 0..2000 {
            let (n, m) = (1 + rng(15) as usize, 1 + rng(15) as usize);
            let (a, b) = (convex(n, rng(2) == 0), convex(m, rng(2) == 0));
            let want = naive(&a, &b);
            assert_eq!(minplus_convolution_convex_convex(&a, &b), want);
            assert_eq!(minplus_convolution_arbitrary_convex(&a, &b), want);
            assert_eq!(neg(&maxplus_convolution_concave_concave(&neg(&a), &neg(&b))), want);
            let arb: Vec<i64> = (0..n).map(|_| if rng(4) == 0 { INF } else { rnd(-100, 100) }).collect();
            let want = naive(&arb, &b);
            assert_eq!(minplus_convolution_arbitrary_convex(&arb, &b), want);
            assert_eq!(neg(&maxplus_convolution_arbitrary_concave(&neg(&arb), &neg(&b))), want);
        }
        assert!(minplus_convolution_convex_convex(&[], &[1]).is_empty());
    }
}
