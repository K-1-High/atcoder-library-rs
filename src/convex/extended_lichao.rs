//! 移植元: https://maspypy.github.io/library/convex/extended_lichao_1.hpp
//!         https://maspypy.github.io/library/convex/extended_lichao_2.hpp
//! 参考: https://codeforces.com/blog/entry/86731

// region: ExtendedLiChaoTree1
/// Li Chao tree に「全体・区間に一次関数を足す」を加えたもの。点 x の値は、あらかじめ渡した座標の上でだけ引ける。
/// `MINIMIZE = true` なら chmin と最小値、`false` なら chmax と最大値。
pub struct ExtendedLiChaoTree1<const MINIMIZE: bool> {
    xs: Vec<i64>,
    // (a, b)。b = INF は「関数なし」
    dat: Vec<(i64, i64)>,
    lazy: Vec<(i64, i64)>,
    n: usize,
}

impl<const MINIMIZE: bool> ExtendedLiChaoTree1<MINIMIZE> {
    const INF: i64 = 1 << 60;

    /// 値を引く座標を全部渡す。
    pub fn new(mut xs: Vec<i64>) -> Self {
        xs.sort_unstable();
        xs.dedup();
        let n = xs.len();
        let size = n.next_power_of_two();
        Self {
            xs,
            dat: vec![(0, Self::INF); 2 * size],
            lazy: vec![(0, 0); 2 * size],
            n,
        }
    }

    /// 最大化のときは符号を反転して、中身は常に最小化として扱う。
    #[inline]
    fn sg(x: i64) -> i64 {
        if MINIMIZE { x } else { -x }
    }

    #[inline]
    fn ev(f: (i64, i64), x: i64) -> i64 {
        f.0 * x + f.1
    }

    #[inline]
    fn add_f(f: &mut (i64, i64), g: (i64, i64)) {
        *f = if f.1 == Self::INF || g.1 == Self::INF {
            (0, Self::INF)
        } else {
            (f.0 + g.0, f.1 + g.1)
        };
    }

    /// 座標 x 以上で最小の座標の位置(座標の範囲 [l, r) を位置の範囲に直すのに使う)。
    fn lb(&self, x: i64) -> usize {
        self.xs.partition_point(|&y| y < x)
    }

    /// f(x) ← min(f(x), a x + b)(最大化なら max)。$O(\log N)$。
    pub fn chmin_line(&mut self, a: i64, b: i64) {
        if self.n > 0 {
            self.chmin_line_rec(1, (Self::sg(a), Self::sg(b)), 0, self.n);
        }
    }

    /// l <= x < r の範囲で f(x) ← min(f(x), a x + b)。$O(\log^2 N)$。
    pub fn chmin_segment(&mut self, l: i64, r: i64, a: i64, b: i64) {
        let (l, r) = (self.lb(l), self.lb(r));
        self.chmin_segment_rec(1, l, r, (Self::sg(a), Self::sg(b)), 0, self.n);
    }

    /// 全体に a x + b を足す。$O(1)$。
    pub fn add_line(&mut self, a: i64, b: i64) {
        self.add_segment_rec(1, 0, self.n, (Self::sg(a), Self::sg(b)), 0, self.n);
    }

    /// l <= x < r の範囲に a x + b を足す。$O(\log^2 N)$。
    pub fn add_segment(&mut self, l: i64, r: i64, a: i64, b: i64) {
        let (l, r) = (self.lb(l), self.lb(r));
        self.add_segment_rec(1, l, r, (Self::sg(a), Self::sg(b)), 0, self.n);
    }

    /// 座標 x での値。関数がまだ無ければ `None`。x は `new` に渡した座標であること。
    pub fn query(&self, x: i64) -> Option<i64> {
        let idx = self.lb(x);
        assert!(idx < self.n && self.xs[idx] == x);
        let (mut i, mut l, mut r) = (1, 0, self.n);
        let mut laz = (0i64, 0i64);
        let mut res = Self::INF;
        loop {
            if self.dat[i].1 != Self::INF {
                res = res.min(Self::ev(self.dat[i], x) + Self::ev(laz, x));
            }
            if r == l + 1 {
                break;
            }
            Self::add_f(&mut laz, self.lazy[i]);
            let m = (l + r) / 2;
            if idx < m {
                (i, r) = (2 * i, m);
            } else {
                (i, l) = (2 * i + 1, m);
            }
        }
        (res < Self::INF).then(|| Self::sg(res))
    }

    fn push(&mut self, i: usize) {
        let lz = self.lazy[i];
        for c in [2 * i, 2 * i + 1] {
            Self::add_f(&mut self.dat[c], lz);
            Self::add_f(&mut self.lazy[c], lz);
        }
        self.lazy[i] = (0, 0);
    }

    fn chmin_segment_rec(&mut self, i: usize, xl: usize, xr: usize, f: (i64, i64), node_l: usize, node_r: usize) {
        let (xl, xr) = (xl.max(node_l), xr.min(node_r));
        if xl >= xr {
            return;
        }
        if node_l < xl || xr < node_r {
            let node_m = (node_l + node_r) / 2;
            self.push(i);
            self.chmin_segment_rec(2 * i, xl, xr, f, node_l, node_m);
            self.chmin_segment_rec(2 * i + 1, xl, xr, f, node_m, node_r);
            return;
        }
        self.chmin_line_rec(i, f, node_l, node_r);
    }

    fn chmin_line_rec(&mut self, i: usize, f: (i64, i64), node_l: usize, node_r: usize) {
        let g = self.dat[i];
        let (xl, xr) = (self.xs[node_l], self.xs[node_r - 1]);
        let (fl, fr, gl, gr) = (Self::ev(f, xl), Self::ev(f, xr), Self::ev(g, xl), Self::ev(g, xr));
        if fl <= gl && fr <= gr {
            self.dat[i] = f;
            return;
        }
        if fl >= gl && fr >= gr {
            return;
        }
        let node_m = (node_l + node_r) / 2;
        let (fm, gm) = (Self::ev(f, self.xs[node_m]), Self::ev(g, self.xs[node_m]));
        self.push(i);
        if fm < gm {
            self.dat[i] = f;
            if fl < gl {
                self.chmin_line_rec(2 * i + 1, g, node_m, node_r);
            } else {
                self.chmin_line_rec(2 * i, g, node_l, node_m);
            }
        } else if gl < fl {
            self.chmin_line_rec(2 * i + 1, f, node_m, node_r);
        } else {
            self.chmin_line_rec(2 * i, f, node_l, node_m);
        }
    }

    fn add_segment_rec(&mut self, i: usize, xl: usize, xr: usize, f: (i64, i64), node_l: usize, node_r: usize) {
        let (xl, xr) = (xl.max(node_l), xr.min(node_r));
        if xl >= xr {
            return;
        }
        if node_l < xl || xr < node_r {
            // このノードの関数を子に下ろしてから、子の一部にだけ足す
            let node_m = (node_l + node_r) / 2;
            self.push(i);
            let g = self.dat[i];
            self.chmin_line_rec(2 * i, g, node_l, node_m);
            self.chmin_line_rec(2 * i + 1, g, node_m, node_r);
            self.dat[i] = (0, Self::INF);
            self.add_segment_rec(2 * i, xl, xr, f, node_l, node_m);
            self.add_segment_rec(2 * i + 1, xl, xr, f, node_m, node_r);
            return;
        }
        Self::add_f(&mut self.dat[i], f);
        Self::add_f(&mut self.lazy[i], f);
    }
}
// endregion

// region: ExtendedLiChaoTree2
/// Li Chao tree に「区間に定数を足す」と「区間の最小値(最大値)」を加えたもの。
/// 座標は、あらかじめ渡したものだけを扱う。
pub struct ExtendedLiChaoTree2<const MINIMIZE: bool> {
    xs: Vec<i64>,
    dat: Vec<(i64, i64)>,
    lazy: Vec<i64>,
    // ノードの範囲での、部分木に入っている関数だけを見た最小値
    val: Vec<i64>,
    n: usize,
}

impl<const MINIMIZE: bool> ExtendedLiChaoTree2<MINIMIZE> {
    const INF: i64 = 1 << 60;

    pub fn new(mut xs: Vec<i64>) -> Self {
        xs.sort_unstable();
        xs.dedup();
        let n = xs.len();
        let size = n.next_power_of_two();
        Self {
            xs,
            dat: vec![(0, Self::INF); 2 * size],
            lazy: vec![0; 2 * size],
            val: vec![Self::INF; 2 * size],
            n,
        }
    }

    #[inline]
    fn sg(x: i64) -> i64 {
        if MINIMIZE { x } else { -x }
    }

    #[inline]
    fn ev(f: (i64, i64), x: i64) -> i64 {
        f.0 * x + f.1
    }

    fn lb(&self, x: i64) -> usize {
        self.xs.partition_point(|&y| y < x)
    }

    /// f(x) ← min(f(x), a x + b)(最大化なら max)。$O(\log N)$。
    pub fn chmin_line(&mut self, a: i64, b: i64) {
        if self.n > 0 {
            self.chmin_line_rec(1, (Self::sg(a), Self::sg(b)), 0, self.n);
        }
    }

    /// l <= x < r の範囲で f(x) ← min(f(x), a x + b)。$O(\log^2 N)$。
    pub fn chmin_segment(&mut self, l: i64, r: i64, a: i64, b: i64) {
        let (l, r) = (self.lb(l), self.lb(r));
        self.chmin_segment_rec(1, l, r, (Self::sg(a), Self::sg(b)), 0, self.n);
    }

    /// 全体に b を足す。$O(1)$。
    pub fn add_line(&mut self, b: i64) {
        self.add_segment_rec(1, 0, self.n, Self::sg(b), 0, self.n);
    }

    /// l <= x < r の範囲に b を足す。$O(\log^2 N)$。
    pub fn add_segment(&mut self, l: i64, r: i64, b: i64) {
        let (l, r) = (self.lb(l), self.lb(r));
        self.add_segment_rec(1, l, r, Self::sg(b), 0, self.n);
    }

    /// l <= x < r にある座標での最小値(最大値)。関数が無ければ `None`。
    pub fn query(&self, l: i64, r: i64) -> Option<i64> {
        let ans = self.query_rec(1, self.lb(l), self.lb(r), 0, self.n, 0);
        (ans < Self::INF).then(|| Self::sg(ans))
    }

    fn push(&mut self, i: usize) {
        let lz = self.lazy[i];
        for c in [2 * i, 2 * i + 1] {
            if self.dat[c].1 != Self::INF {
                self.dat[c].1 += lz;
            }
            self.lazy[c] += lz;
            if self.val[c] < Self::INF {
                self.val[c] += lz;
            }
        }
        self.lazy[i] = 0;
    }

    fn chmin_segment_rec(&mut self, i: usize, xl: usize, xr: usize, f: (i64, i64), node_l: usize, node_r: usize) {
        let (xl, xr) = (xl.max(node_l), xr.min(node_r));
        if xl >= xr {
            return;
        }
        if node_l < xl || xr < node_r {
            let node_m = (node_l + node_r) / 2;
            self.push(i);
            self.chmin_segment_rec(2 * i, xl, xr, f, node_l, node_m);
            self.chmin_segment_rec(2 * i + 1, xl, xr, f, node_m, node_r);
            self.val[i] = self.val[i].min(self.val[2 * i]).min(self.val[2 * i + 1]);
            return;
        }
        self.chmin_line_rec(i, f, node_l, node_r);
    }

    fn chmin_line_rec(&mut self, i: usize, f: (i64, i64), node_l: usize, node_r: usize) {
        let g = self.dat[i];
        let (xl, xr) = (self.xs[node_l], self.xs[node_r - 1]);
        let (fl, fr, gl, gr) = (Self::ev(f, xl), Self::ev(f, xr), Self::ev(g, xl), Self::ev(g, xr));
        self.val[i] = self.val[i].min(fl).min(fr);
        if fl <= gl && fr <= gr {
            self.dat[i] = f;
            return;
        }
        if fl >= gl && fr >= gr {
            return;
        }
        let node_m = (node_l + node_r) / 2;
        let (fm, gm) = (Self::ev(f, self.xs[node_m]), Self::ev(g, self.xs[node_m]));
        self.push(i);
        if fm < gm {
            self.dat[i] = f;
            if fl < gl {
                self.chmin_line_rec(2 * i + 1, g, node_m, node_r);
            } else {
                self.chmin_line_rec(2 * i, g, node_l, node_m);
            }
        } else if gl < fl {
            self.chmin_line_rec(2 * i + 1, f, node_m, node_r);
        } else {
            self.chmin_line_rec(2 * i, f, node_l, node_m);
        }
    }

    fn add_segment_rec(&mut self, i: usize, xl: usize, xr: usize, b: i64, node_l: usize, node_r: usize) {
        let (xl, xr) = (xl.max(node_l), xr.min(node_r));
        if xl >= xr {
            return;
        }
        if node_l < xl || xr < node_r {
            let node_m = (node_l + node_r) / 2;
            self.push(i);
            let g = self.dat[i];
            self.chmin_line_rec(2 * i, g, node_l, node_m);
            self.chmin_line_rec(2 * i + 1, g, node_m, node_r);
            self.dat[i] = (0, Self::INF);
            self.add_segment_rec(2 * i, xl, xr, b, node_l, node_m);
            self.add_segment_rec(2 * i + 1, xl, xr, b, node_m, node_r);
            self.val[i] = self.val[2 * i].min(self.val[2 * i + 1]);
            return;
        }
        if self.dat[i].1 != Self::INF {
            self.dat[i].1 += b;
        }
        self.lazy[i] += b;
        if self.val[i] < Self::INF {
            self.val[i] += b;
        }
    }

    fn query_rec(&self, i: usize, l: usize, r: usize, node_l: usize, node_r: usize, mut laz: i64) -> i64 {
        let (l, r) = (l.max(node_l), r.min(node_r));
        if l >= r {
            return Self::INF;
        }
        if node_l < l || r < node_r {
            let node_m = (node_l + node_r) / 2;
            let mut ans = Self::INF;
            if self.dat[i].1 != Self::INF {
                ans = ans.min(Self::ev(self.dat[i], self.xs[l]).min(Self::ev(self.dat[i], self.xs[r - 1])) + laz);
            }
            laz += self.lazy[i];
            ans = ans.min(self.query_rec(2 * i, l, r, node_l, node_m, laz));
            ans.min(self.query_rec(2 * i + 1, l, r, node_m, node_r, laz))
        } else if self.val[i] == Self::INF {
            Self::INF
        } else {
            self.val[i] + laz
        }
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    fn rnd(lo: i64, hi: i64) -> i64 {
        lo + rng((hi - lo) as u64) as i64
    }

    fn random_xs() -> Vec<i64> {
        let mut xs: Vec<i64> = (0..1 + rng(12)).map(|_| rnd(-20, 21)).collect();
        xs.sort_unstable();
        xs.dedup();
        xs
    }

    fn better<const MINIMIZE: bool>(cur: Option<i64>, v: i64) -> i64 {
        match cur {
            None => v,
            Some(o) => {
                if MINIMIZE {
                    o.min(v)
                } else {
                    o.max(v)
                }
            }
        }
    }

    fn run_1<const MINIMIZE: bool>() {
        for _ in 0..2000 {
            let xs = random_xs();
            let mut t = ExtendedLiChaoTree1::<MINIMIZE>::new(xs.clone());
            let mut cur: Vec<Option<i64>> = vec![None; xs.len()];
            for _ in 0..30 {
                let (a, b) = (rnd(-5, 6), rnd(-30, 31));
                let (l, r) = (rnd(-22, 23), rnd(-22, 23));
                match rng(5) {
                    0 => {
                        t.chmin_line(a, b);
                        for (i, &x) in xs.iter().enumerate() {
                            cur[i] = Some(better::<MINIMIZE>(cur[i], a * x + b));
                        }
                    }
                    1 => {
                        t.chmin_segment(l, r, a, b);
                        for (i, &x) in xs.iter().enumerate() {
                            if l <= x && x < r {
                                cur[i] = Some(better::<MINIMIZE>(cur[i], a * x + b));
                            }
                        }
                    }
                    2 => {
                        t.add_line(a, b);
                        for (i, &x) in xs.iter().enumerate() {
                            cur[i] = cur[i].map(|v| v + a * x + b);
                        }
                    }
                    3 => {
                        t.add_segment(l, r, a, b);
                        for (i, &x) in xs.iter().enumerate() {
                            if l <= x && x < r {
                                cur[i] = cur[i].map(|v| v + a * x + b);
                            }
                        }
                    }
                    _ => {}
                }
                for (i, &x) in xs.iter().enumerate() {
                    assert_eq!(t.query(x), cur[i]);
                }
            }
        }
    }

    #[test]
    fn extended_1_brute() {
        run_1::<true>();
        run_1::<false>();
    }

    fn run_2<const MINIMIZE: bool>() {
        for _ in 0..2000 {
            let xs = random_xs();
            let mut t = ExtendedLiChaoTree2::<MINIMIZE>::new(xs.clone());
            let mut cur: Vec<Option<i64>> = vec![None; xs.len()];
            for _ in 0..30 {
                let (a, b) = (rnd(-5, 6), rnd(-30, 31));
                let (l, r) = (rnd(-22, 23), rnd(-22, 23));
                match rng(5) {
                    0 => {
                        t.chmin_line(a, b);
                        for (i, &x) in xs.iter().enumerate() {
                            cur[i] = Some(better::<MINIMIZE>(cur[i], a * x + b));
                        }
                    }
                    1 => {
                        t.chmin_segment(l, r, a, b);
                        for (i, &x) in xs.iter().enumerate() {
                            if l <= x && x < r {
                                cur[i] = Some(better::<MINIMIZE>(cur[i], a * x + b));
                            }
                        }
                    }
                    2 => {
                        t.add_line(b);
                        for v in cur.iter_mut() {
                            *v = v.map(|v| v + b);
                        }
                    }
                    3 => {
                        t.add_segment(l, r, b);
                        for (i, &x) in xs.iter().enumerate() {
                            if l <= x && x < r {
                                cur[i] = cur[i].map(|v| v + b);
                            }
                        }
                    }
                    _ => {}
                }
                for _ in 0..5 {
                    let (l, r) = (rnd(-22, 23), rnd(-22, 23));
                    let it = (0..xs.len())
                        .filter(|&i| l <= xs[i] && xs[i] < r)
                        .filter_map(|i| cur[i]);
                    let want = if MINIMIZE { it.min() } else { it.max() };
                    assert_eq!(t.query(l, r), want);
                }
            }
        }
    }

    #[test]
    fn extended_2_brute() {
        run_2::<true>();
        run_2::<false>();
    }
}
