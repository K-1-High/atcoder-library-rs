//! 移植元: https://maspypy.github.io/library/ds/rectangle_union.hpp

use ac_library::{LazySegtree, MapMonoid, Monoid};

// region: RectangleUnion
pub struct MinCnt;
impl Monoid for MinCnt {
    /// (最小値, 最小値を取る長さの合計)
    type S = (i64, i64);
    fn identity() -> (i64, i64) {
        (1 << 60, 0)
    }
    fn binary_operation(a: &(i64, i64), b: &(i64, i64)) -> (i64, i64) {
        match a.0.cmp(&b.0) {
            std::cmp::Ordering::Less => *a,
            std::cmp::Ordering::Greater => *b,
            std::cmp::Ordering::Equal => (a.0, a.1 + b.1),
        }
    }
}

pub struct MinCntAdd;
impl MapMonoid for MinCntAdd {
    type M = MinCnt;
    type F = i64;
    fn identity_map() -> i64 {
        0
    }
    fn mapping(&f: &i64, &(m, c): &(i64, i64)) -> (i64, i64) {
        (m + f, c)
    }
    fn composition(f: &i64, g: &i64) -> i64 {
        f + g
    }
}

/// 長方形 [xl, xr) × [yl, yr) の和集合の面積。x で走査し、y 方向の「覆われている長さ」を
/// 遅延セグ木(覆っている枚数の最小値とその長さ)で持つ。
#[derive(Default)]
pub struct RectangleUnion {
    rects: Vec<(i64, i64, i64, i64)>,
}

impl RectangleUnion {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_rect(&mut self, xl: i64, xr: i64, yl: i64, yr: i64) {
        assert!(xl < xr && yl < yr);
        self.rects.push((xl, xr, yl, yr));
    }

    pub fn calc(&self) -> i64 {
        let mut ys: Vec<i64> = self.rects.iter().flat_map(|r| [r.2, r.3]).collect();
        ys.sort();
        ys.dedup();
        if ys.len() < 2 {
            return 0;
        }
        let rank = |y: i64| ys.binary_search(&y).unwrap();
        let mut ev: Vec<(i64, i64, usize, usize)> = vec![];
        for &(xl, xr, yl, yr) in &self.rects {
            ev.push((xl, 1, rank(yl), rank(yr)));
            ev.push((xr, -1, rank(yl), rank(yr)));
        }
        ev.sort();
        let init: Vec<(i64, i64)> = ys.windows(2).map(|w| (0, w[1] - w[0])).collect();
        let mut seg = LazySegtree::<MinCntAdd>::from(init);
        let total = ys[ys.len() - 1] - ys[0];
        let mut ans = 0;
        for i in 0..ev.len() - 1 {
            let (x, a, l, r) = ev[i];
            seg.apply_range(l..r, a);
            let (m, c) = seg.all_prod();
            ans += (ev[i + 1].0 - x) * (total - if m == 0 { c } else { 0 });
        }
        ans
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    #[test]
    fn naive() {
        for _ in 0..200 {
            let mut u = RectangleUnion::new();
            let mut grid = vec![vec![false; 12]; 12];
            for _ in 0..rng(6) {
                let (a, b) = (rng(12) as i64, rng(12) as i64);
                let (c, d) = (rng(12) as i64, rng(12) as i64);
                if a == b || c == d {
                    continue;
                }
                let (xl, xr, yl, yr) = (a.min(b), a.max(b), c.min(d), c.max(d));
                u.add_rect(xl, xr, yl, yr);
                for x in xl..xr {
                    for y in yl..yr {
                        grid[x as usize][y as usize] = true;
                    }
                }
            }
            let area = grid.iter().flatten().filter(|&&b| b).count() as i64;
            assert_eq!(u.calc(), area);
        }
    }
}
