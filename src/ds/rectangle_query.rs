//! 移植元: https://maspypy.github.io/library/ds/offline_query/point_add_rectangle_sum.hpp
//! https://maspypy.github.io/library/ds/offline_query/rectangle_add_point_sum.hpp
//! https://maspypy.github.io/library/ds/offline_query/rectangle_add_rectangle_sum.hpp

use std::ops::{Add, Mul, Sub};

// region: RectangleQuery
/// 足し算・引き算・掛け算ができる値(`i64` や `ModInt998244353`)。
pub trait Ring: Copy + Default + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + From<i64> {}
impl<T: Copy + Default + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + From<i64>> Ring for T {}

/// [0, i) の和を返す Fenwick 木。値は `[T; K]` をまとめて持つ。
struct Bit<T, const K: usize>(Vec<[T; K]>);

impl<T: Ring, const K: usize> Bit<T, K> {
    fn new(n: usize) -> Self {
        Self(vec![[T::default(); K]; n + 1])
    }
    fn add(&mut self, i: usize, x: [T; K]) {
        let mut i = i + 1;
        while i < self.0.len() {
            for k in 0..K {
                self.0[i][k] = self.0[i][k] + x[k];
            }
            i += i & i.wrapping_neg();
        }
    }
    fn sum(&self, mut i: usize) -> [T; K] {
        let mut s = [T::default(); K];
        while i > 0 {
            for k in 0..K {
                s[k] = s[k] + self.0[i][k];
            }
            i &= i - 1;
        }
        s
    }
}

fn compress(xs: &mut Vec<i64>) {
    xs.sort_unstable();
    xs.dedup();
}

fn lb(xs: &[i64], x: i64) -> usize {
    xs.partition_point(|&v| v < x)
}

/// 点 (x, y) に w を足す・長方形 [xl, xr) × [yl, yr) の和、をオフラインで答える。O((N + Q) log N)。
pub struct PointAddRectangleSum<T> {
    point: Vec<(i64, i64, T)>,
    rect: Vec<(i64, i64, i64, i64)>,
}

impl<T: Ring> Default for PointAddRectangleSum<T> {
    fn default() -> Self {
        Self {
            point: vec![],
            rect: vec![],
        }
    }
}

impl<T: Ring> PointAddRectangleSum<T> {
    pub fn new() -> Self {
        Self::default()
    }

    /// 点の追加は全クエリより先に起きた扱い(時系列にしたいなら Segtree2d など)
    pub fn add_point(&mut self, x: i64, y: i64, w: T) {
        self.point.push((x, y, w));
    }

    pub fn add_rect(&mut self, xl: i64, xr: i64, yl: i64, yr: i64) {
        self.rect.push((xl, xr, yl, yr));
    }

    pub fn calc(mut self) -> Vec<T> {
        let mut xs: Vec<i64> = self.point.iter().map(|p| p.0).collect();
        compress(&mut xs);
        self.point.sort_unstable_by_key(|p| p.1);
        // (y, 区間の x, クエリ番号, 符号)
        let mut ev: Vec<(i64, usize, usize, usize, bool)> = vec![];
        for (q, &(xl, xr, yl, yr)) in self.rect.iter().enumerate() {
            let (a, b) = (lb(&xs, xl), lb(&xs, xr));
            ev.push((yl, a, b, q, false));
            ev.push((yr, a, b, q, true));
        }
        ev.sort_unstable_by_key(|e| e.0);
        let mut bit = Bit::<T, 1>::new(xs.len());
        let mut res = vec![T::default(); self.rect.len()];
        let mut j = 0;
        for (y, a, b, q, plus) in ev {
            while j < self.point.len() && self.point[j].1 < y {
                bit.add(lb(&xs, self.point[j].0), [self.point[j].2]);
                j += 1;
            }
            let g = bit.sum(b.max(a))[0] - bit.sum(a)[0];
            res[q] = if plus { res[q] + g } else { res[q] - g };
        }
        res
    }
}

/// 長方形 [xl, xr) × [yl, yr) に w を足す・点 (x, y) の値、をオフラインで答える。
pub struct RectangleAddPointSum<T> {
    rect: Vec<(i64, i64, i64, T)>,
    point: Vec<(i64, i64)>,
}

impl<T: Ring> Default for RectangleAddPointSum<T> {
    fn default() -> Self {
        Self {
            rect: vec![],
            point: vec![],
        }
    }
}

impl<T: Ring> RectangleAddPointSum<T> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_rect(&mut self, xl: i64, xr: i64, yl: i64, yr: i64, w: T) {
        self.rect.push((yl, xl, xr, w));
        self.rect.push((yr, xl, xr, T::default() - w));
    }

    pub fn add_point(&mut self, x: i64, y: i64) {
        self.point.push((x, y));
    }

    pub fn calc(mut self) -> Vec<T> {
        let mut xs: Vec<i64> = self.point.iter().map(|p| p.0).collect();
        compress(&mut xs);
        let mut ord: Vec<usize> = (0..self.point.len()).collect();
        ord.sort_unstable_by_key(|&i| self.point[i].1);
        self.rect.sort_unstable_by_key(|r| r.0);
        let mut bit = Bit::<T, 1>::new(xs.len() + 1);
        let mut res = vec![T::default(); self.point.len()];
        let mut j = 0;
        for q in ord {
            let (x, y) = self.point[q];
            while j < self.rect.len() && self.rect[j].0 <= y {
                let (_, xl, xr, w) = self.rect[j];
                bit.add(lb(&xs, xl), [w]);
                bit.add(lb(&xs, xr), [T::default() - w]);
                j += 1;
            }
            res[q] = bit.sum(lb(&xs, x) + 1)[0];
        }
        res
    }
}

/// 長方形 [xl, xr) × [yl, yr) に w を足す・長方形の和、をオフラインで答える。
/// 加算はすべての和クエリより先に起きた扱い。
pub struct RectangleAddRectangleSum<T> {
    add: Vec<(i64, i64, T)>,
    ask: Vec<(i64, i64)>,
}

impl<T: Ring> Default for RectangleAddRectangleSum<T> {
    fn default() -> Self {
        Self {
            add: vec![],
            ask: vec![],
        }
    }
}

impl<T: Ring> RectangleAddRectangleSum<T> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_rect(&mut self, xl: i64, xr: i64, yl: i64, yr: i64, w: T) {
        let m = T::default() - w;
        self.add.extend([(xl, yl, w), (xl, yr, m), (xr, yl, m), (xr, yr, w)]);
    }

    pub fn sum_rect(&mut self, xl: i64, xr: i64, yl: i64, yr: i64) {
        self.ask.extend([(xl, yl), (xl, yr), (xr, yl), (xr, yr)]);
    }

    /// 点 (x, y) に w を置くと、[0, X) × [0, Y) の和に w (X - x)(Y - y) だけ効く(x < X, y < Y)。
    /// これを w, wx, wy, wxy の4つの和に分けて Fenwick 木で持つ。
    pub fn calc(mut self) -> Vec<T> {
        let mut xs: Vec<i64> = self.add.iter().map(|p| p.0).collect();
        compress(&mut xs);
        self.add.sort_unstable_by_key(|p| p.1);
        let mut ord: Vec<usize> = (0..self.ask.len()).collect();
        ord.sort_unstable_by_key(|&i| self.ask[i].1);
        let mut bit = Bit::<T, 4>::new(xs.len());
        let mut pre = vec![T::default(); self.ask.len()];
        let mut j = 0;
        for q in ord {
            let (qx, qy) = self.ask[q];
            while j < self.add.len() && self.add[j].1 < qy {
                let (x, y, w) = self.add[j];
                let (x, y) = (T::from(x), T::from(y));
                bit.add(lb(&xs, self.add[j].0), [w, w * x, w * y, w * x * y]);
                j += 1;
            }
            let [s, sx, sy, sxy] = bit.sum(lb(&xs, qx));
            let (x, y) = (T::from(qx), T::from(qy));
            pre[q] = s * x * y - sx * y - sy * x + sxy;
        }
        pre.chunks(4).map(|c| c[0] - c[1] - c[2] + c[3]).collect()
    }
}

/// 点の追加と長方形和が時系列で混ざる版。CDQ 分割統治で、並べた順に処理した答えを返す。O((N + Q) log^2 (N + Q))。
/// 点の追加が全クエリより先でよいなら `PointAddRectangleSum` の方が速い。
pub struct DynamicPointAddRectangleSum<T> {
    // (x, yl, yr, クエリ番号, 重み)。点は yl = y・クエリ番号 usize::MAX・重み w、クエリは重み ±1
    ev: Vec<(i64, i64, i64, usize, T)>,
    q: usize,
}

impl<T: Ring> Default for DynamicPointAddRectangleSum<T> {
    fn default() -> Self {
        Self { ev: vec![], q: 0 }
    }
}

impl<T: Ring> DynamicPointAddRectangleSum<T> {
    pub fn new() -> Self {
        Self::default()
    }

    /// 以降のクエリにだけ効く(それまでのクエリには効かない)
    pub fn add_point(&mut self, x: i64, y: i64, w: T) {
        self.ev.push((x, y, y, usize::MAX, w));
    }

    /// 長方形 [xl, xr) × [yl, yr) の、ここまでに足した点の重みの和を問い合わせる
    pub fn add_rect(&mut self, xl: i64, xr: i64, yl: i64, yr: i64) {
        let one = T::from(1);
        // x < xr の和から x < xl の和を引く
        self.ev.push((xr, yl, yr, self.q, one));
        self.ev.push((xl, yl, yr, self.q, T::default() - one));
        self.q += 1;
    }

    pub fn calc(self) -> Vec<T> {
        let mut ys: Vec<i64> = self.ev.iter().filter(|e| e.3 == usize::MAX).map(|e| e.1).collect();
        compress(&mut ys);
        let mut bit = Bit::<T, 1>::new(ys.len());
        let mut res = vec![T::default(); self.q];
        Self::rec(&self.ev, &ys, &mut bit, &mut res);
        res
    }

    /// 左半分の点を右半分のクエリに効かせる。x の小さい順に走査し、同じ x ではクエリを先にする(x < 右端 の厳密比較のため)。
    fn rec(ev: &[(i64, i64, i64, usize, T)], ys: &[i64], bit: &mut Bit<T, 1>, res: &mut [T]) {
        if ev.len() <= 1 {
            return;
        }
        let m = ev.len() / 2;
        Self::rec(&ev[..m], ys, bit, res);
        Self::rec(&ev[m..], ys, bit, res);
        let mut work: Vec<(i64, bool, usize)> = vec![];
        work.extend((0..m).filter(|&i| ev[i].3 == usize::MAX).map(|i| (ev[i].0, true, i)));
        work.extend((m..ev.len()).filter(|&i| ev[i].3 != usize::MAX).map(|i| (ev[i].0, false, i)));
        work.sort_unstable_by_key(|&(x, is_point, _)| (x, is_point));
        let mut added = vec![];
        for (_, is_point, i) in work {
            let e = &ev[i];
            if is_point {
                bit.add(lb(ys, e.1), [e.4]);
                added.push(i);
            } else {
                let g = bit.sum(lb(ys, e.2))[0] - bit.sum(lb(ys, e.1))[0];
                res[e.3] = res[e.3] + e.4 * g;
            }
        }
        for i in added {
            bit.add(lb(ys, ev[i].1), [T::default() - ev[i].4]);
        }
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    fn r() -> i64 {
        rng(12) as i64 - 3
    }

    fn rect() -> (i64, i64, i64, i64) {
        let (a, b, c, d) = (r(), r(), r(), r());
        (a.min(b), a.max(b), c.min(d), c.max(d))
    }

    #[test]
    fn naive() {
        for _ in 0..100 {
            let mut g = vec![vec![0i64; 12]; 12];
            let at = |x: i64, y: i64| ((x + 3) as usize, (y + 3) as usize);
            let mut pa = PointAddRectangleSum::<i64>::new();
            let mut ra = RectangleAddRectangleSum::<i64>::new();
            for _ in 0..rng(8) {
                let (x, y, w) = (r(), r(), rng(10) as i64);
                pa.add_point(x, y, w);
                ra.add_rect(x, x + 1, y, y + 1, w);
                let (i, j) = at(x, y);
                g[i][j] += w;
            }
            let mut rp = RectangleAddPointSum::<i64>::new();
            let mut h = vec![vec![0i64; 12]; 12];
            for _ in 0..rng(5) {
                let (xl, xr, yl, yr) = rect();
                let w = rng(10) as i64;
                rp.add_rect(xl, xr, yl, yr, w);
                ra.add_rect(xl, xr, yl, yr, w);
                for x in xl..xr {
                    for y in yl..yr {
                        let (i, j) = at(x, y);
                        h[i][j] += w;
                    }
                }
            }
            let qs: Vec<_> = (0..10).map(|_| rect()).collect();
            let ps: Vec<_> = (0..10).map(|_| (r(), r())).collect();
            qs.iter().for_each(|&(a, b, c, d)| {
                pa.add_rect(a, b, c, d);
                ra.sum_rect(a, b, c, d);
            });
            ps.iter().for_each(|&(x, y)| rp.add_point(x, y));
            let sum = |g: &Vec<Vec<i64>>, (a, b, c, d): (i64, i64, i64, i64)| {
                let mut s = 0;
                for x in a..b {
                    for y in c..d {
                        let (i, j) = at(x, y);
                        s += g[i][j];
                    }
                }
                s
            };
            let (a1, a2, a3) = (pa.calc(), rp.calc(), ra.calc());
            for (k, &q) in qs.iter().enumerate() {
                assert_eq!(a1[k], sum(&g, q));
                assert_eq!(a3[k], sum(&g, q) + sum(&h, q));
            }
            for (k, &(x, y)) in ps.iter().enumerate() {
                let (i, j) = at(x, y);
                assert_eq!(a2[k], h[i][j]);
            }
        }
    }
    #[test]
    fn dynamic_naive() {
        for _ in 0..200 {
            let mut d = DynamicPointAddRectangleSum::<i64>::new();
            let mut pts: Vec<(i64, i64, i64)> = vec![];
            let mut want = vec![];
            for _ in 0..rng(20) {
                if rng(2) == 0 {
                    let (x, y, w) = (r(), r(), rng(10) as i64 - 4);
                    d.add_point(x, y, w);
                    pts.push((x, y, w));
                } else {
                    let (a, b, c, e) = rect();
                    d.add_rect(a, b, c, e);
                    want.push(pts.iter().filter(|p| a <= p.0 && p.0 < b && c <= p.1 && p.1 < e).map(|p| p.2).sum::<i64>());
                }
            }
            assert_eq!(d.calc(), want);
        }
    }
}
