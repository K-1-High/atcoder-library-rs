//! 移植元: https://maspypy.github.io/library/geo/convex_polygon_edge_voronoi.hpp
//!         https://maspypy.github.io/library/geo/convex_polygon_union_area.hpp
//!         https://maspypy.github.io/library/geo/count_points_in_triangles.hpp

use super::basic::Point;
use super::line::PointF;
use crate::ds::fenwick_misc::FenwickTree01;
use crate::random::rng;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

// region: ConvexPolygonEdgeVoronoi requires=Line
/// ボロノイ図の辺。多角形の辺 `i` と `j` から等距離にある線分で、
/// 位置は `p1 + t (p2 - p1)`、そこから両方の辺までの距離は `r1 + t (r2 - r1)`(0 <= t <= 1、r1 <= r2)。
#[derive(Clone, Copy, Debug)]
pub struct VoronoiEdge {
    pub i: usize,
    pub j: usize,
    pub p1: PointF,
    pub p2: PointF,
    pub r1: f64,
    pub r2: f64,
}

impl VoronoiEdge {
    pub fn point(&self, t: f64) -> PointF {
        PointF::new(
            self.p1.x + (self.p2.x - self.p1.x) * t,
            self.p1.y + (self.p2.y - self.p1.y) * t,
        )
    }

    pub fn radius(&self, t: f64) -> f64 {
        self.r1 + (self.r2 - self.r1) * t
    }
}

/// 凸多角形の内部を「いちばん近い辺」で分けた図(辺のボロノイ図、中心軸)。
/// 頂点は反時計回りで、隣り合う辺が一直線にならないこと。O(n log n)。
/// 4 本以上の辺に同時に接する円があると、その周りのつながり方は誤差で決まる。
pub struct ConvexPolygonEdgeVoronoi {
    pub n: usize,
    pub a: Vec<Point>,
    pub edges: Vec<VoronoiEdge>,
    /// 多角形の辺ごとの、その領域を囲むボロノイ辺の番号
    pub incident: Vec<Vec<usize>>,
    // 多角形の辺 i は u[i]・x <= h[i](u は外向きの単位法線)
    u: Vec<PointF>,
    h: Vec<f64>,
}

impl ConvexPolygonEdgeVoronoi {
    pub fn new(a: &[Point]) -> Self {
        let n = a.len();
        assert!(n >= 3);
        let mut u = Vec::with_capacity(n);
        let mut h = Vec::with_capacity(n);
        for i in 0..n {
            let (p, q) = (a[i], a[(i + 1) % n]);
            let (dx, dy) = ((q.x - p.x) as f64, (q.y - p.y) as f64);
            let d = dx.hypot(dy);
            // 反時計回りなので、右向きの法線が外向き
            u.push(PointF::new(dy / d, -dx / d));
            h.push(dy / d * p.x as f64 - dx / d * p.y as f64);
        }
        let mut res = Self {
            n,
            a: a.to_vec(),
            edges: vec![],
            incident: vec![vec![]; n],
            u,
            h,
        };
        res.build();
        res
    }

    /// 多角形の辺 `i` がいちばん近くなる領域(凸多角形、反時計回り)。
    pub fn cell(&self, i: usize) -> Vec<PointF> {
        let mut x: Vec<PointF> = vec![self.a[i].into(), self.a[(i + 1) % self.n].into()];
        for &k in &self.incident[i] {
            x.push(self.edges[k].p1);
            x.push(self.edges[k].p2);
        }
        // total_cmp は -0.0 を 0.0 より小さいとみなすので使わない
        x.sort_by(|p, q| (p.x, p.y).partial_cmp(&(q.x, q.y)).unwrap());
        x.dedup();
        if x.len() <= 2 {
            return x;
        }
        let mut hull: Vec<PointF> = vec![];
        // 移植元は上側をたどるときに下側の点まで取り除いてしまう(領域が 1 点や線分になる)
        let push = |hull: &mut Vec<PointF>, p: PointF, keep: usize| {
            while hull.len() > keep {
                let (a, b) = (hull[hull.len() - 2], hull[hull.len() - 1]);
                if (b.x - a.x) * (p.y - b.y) - (b.y - a.y) * (p.x - b.x) > 0.0 {
                    break;
                }
                hull.pop();
            }
            hull.push(p);
        };
        for &p in &x {
            push(&mut hull, p, 1);
        }
        let k = hull.len();
        for &p in x[..x.len() - 1].iter().rev() {
            push(&mut hull, p, k);
        }
        hull.pop();
        hull
    }

    fn add_edge(&mut self, i: usize, j: usize, mut p1: PointF, mut r1: f64, mut p2: PointF, mut r2: f64) {
        // 中心軸の枝に沿って半径は増える(同時に起きる出来事の近くの誤差を除く)
        if r1 > r2 {
            std::mem::swap(&mut p1, &mut p2);
            std::mem::swap(&mut r1, &mut r2);
        }
        let k = self.edges.len();
        self.edges.push(VoronoiEdge { i, j, p1, p2, r1, r2 });
        self.incident[i].push(k);
        self.incident[j].push(k);
    }

    // 残っている辺が a, b, c の順に並ぶとき、b が消える位置(3 辺に接する円の中心)と半径
    fn event(&self, a: usize, b: usize, c: usize) -> (PointF, f64) {
        let (u, h) = (&self.u, &self.h);
        let p = (u[a].x - u[b].x, u[a].y - u[b].y);
        let q = (u[b].x - u[c].x, u[b].y - u[c].y);
        let (s, t) = (h[a] - h[b], h[b] - h[c]);
        let det = p.0 * q.1 - p.1 * q.0;
        assert!(det != 0.0);
        let x = PointF::new((s * q.1 - p.1 * t) / det, (p.0 * t - s * q.0) / det);
        (x, h[b] - (u[b].x * x.x + u[b].y * x.y))
    }

    fn build(&mut self) {
        #[derive(PartialEq)]
        struct Key(f64);
        impl Eq for Key {}
        impl PartialOrd for Key {
            fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(o))
            }
        }
        impl Ord for Key {
            fn cmp(&self, o: &Self) -> std::cmp::Ordering {
                self.0.total_cmp(&o.0)
            }
        }
        let n = self.n;
        let mut nxt: Vec<usize> = (0..n).map(|i| (i + 1) % n).collect();
        let mut pre: Vec<usize> = (0..n).map(|i| (i + n - 1) % n).collect();
        let mut alive = vec![true; n];
        // 辺 i と次の辺の間の枝が、いまどこまで伸びているか
        let mut born_point: Vec<PointF> = (0..n).map(|i| self.a[(i + 1) % n].into()).collect();
        let mut born_radius = vec![0.0; n];
        let mut version = vec![0u32; n];
        let mut que = BinaryHeap::new();
        // 辺を内側へ平行移動していくと、短い辺から順につぶれて消える
        for b in 0..n {
            que.push(Reverse((Key(self.event(pre[b], b, nxt[b]).1), b, 0u32)));
        }
        let mut n_alive = n;
        while n_alive > 3 {
            let Reverse((_, b, ver)) = que.pop().unwrap();
            if !alive[b] || ver != version[b] {
                continue;
            }
            let (a, c) = (pre[b], nxt[b]);
            let (x, r) = self.event(a, b, c);
            self.add_edge(a, b, born_point[a], born_radius[a], x, r);
            self.add_edge(b, c, born_point[b], born_radius[b], x, r);
            alive[b] = false;
            n_alive -= 1;
            (nxt[a], pre[c]) = (c, a);
            (born_point[a], born_radius[a]) = (x, r);
            for v in [a, c] {
                version[v] += 1;
                que.push(Reverse((Key(self.event(pre[v], v, nxt[v]).1), v, version[v])));
            }
        }
        let a = (0..n).find(|&i| alive[i]).unwrap();
        let (b, c) = (nxt[a], nxt[nxt[a]]);
        let (x, r) = self.event(a, b, c);
        self.add_edge(a, b, born_point[a], born_radius[a], x, r);
        self.add_edge(b, c, born_point[b], born_radius[b], x, r);
        self.add_edge(c, a, born_point[c], born_radius[c], x, r);
    }
}
// endregion

// region: ConvexPolygonUnionArea requires=Point
/// 凸多角形たちの和集合の面積。各多角形は反時計回りで、一直線上に 3 頂点が並ばないこと。
/// 各辺のうち他の多角形の内部に入らない部分だけを足す。頂点の総数を n として O(n² log n)。
pub fn convex_polygon_union_area(dat: &[Vec<Point>]) -> f64 {
    for x in dat {
        let n = x.len();
        if n >= 3 {
            for i in 0..n {
                assert!((x[(i + 1) % n] - x[i]).det(x[(i + 2) % n] - x[i]) > 0);
            }
        }
    }
    let mut total = 0.0;
    for i in 0..dat.len() {
        for k in 0..dat[i].len() {
            let (a, b) = (dat[i][k], dat[i][(k + 1) % dat[i].len()]);
            let mut event: Vec<(f64, i32)> = vec![];
            for j in 0..dat.len() {
                if j == i {
                    continue;
                }
                // 辺 AB のうち多角形 j の内部にある範囲 [l, r)
                let (mut l, mut r) = (0.0f64, 1.0f64);
                for kk in 0..dat[j].len() {
                    let (c, d) = (dat[j][kk], dat[j][(kk + 1) % dat[j].len()]);
                    let norm = Point::new(-(d.y - c.y), d.x - c.x);
                    let off = norm.dot(c);
                    if (a - b).det(c - d) == 0 {
                        let sgn = a.dot(norm) - off;
                        if sgn > 0 {
                            continue;
                        }
                        if sgn < 0 {
                            (l, r) = (1.0, 0.0);
                            break;
                        }
                        // 同じ直線の上。逆向きなら内部に入らない。同じ向きなら番号の小さい多角形の辺を残す
                        if (b - a).dot(d - c) < 0 {
                            continue;
                        }
                        if j < i {
                            let len2 = (b - a).dot(b - a) as f64;
                            l = l.max((c - a).dot(b - a) as f64 / len2);
                            r = r.min((d - a).dot(b - a) as f64 / len2);
                        } else {
                            (l, r) = (1.0, 0.0);
                        }
                    } else {
                        let (va, vb) = (a.dot(norm) - off, b.dot(norm) - off);
                        let t = -va as f64 / (vb - va) as f64;
                        if va < vb {
                            l = l.max(t);
                        } else {
                            r = r.min(t);
                        }
                    }
                }
                if l < r {
                    event.push((l, 1));
                    event.push((r, -1));
                }
            }
            event.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
            let (mut prv, mut cnt, mut ans) = (0.0, 0, 0.0);
            for (x, t) in event {
                if cnt == 0 {
                    ans += x - prv;
                }
                prv = x;
                cnt += t;
            }
            ans += 1.0 - prv;
            total += a.det(b) as f64 * ans;
        }
    }
    total / 2.0
}
// endregion

// region: CountPointsInTriangles requires=Point,FenwickTree01,Rng
/// 点群 A の 3 点が作る三角形の内部(辺の上を含まない)にある点群 B の点の個数を O(1) で答える。
/// 前計算 O(nm log m)、メモリ O(n²)。座標は絶対値 1e9 まで。
/// 基準点を乱数で遠くに取り、基準点と A の 2 点が作る三角形ごとの個数を持っておく。
/// 基準点と A の点、A か B の点が一直線に並ぶと答えが狂う(確率は n(n + m) / 1e9 以下)。
pub struct CountPointsInTriangles {
    a: Vec<Point>,
    new_idx: Vec<usize>,
    point: Vec<i64>,
    seg: Vec<Vec<i64>>,
    tri: Vec<Vec<i64>>,
}

impl CountPointsInTriangles {
    pub fn new(a: &[Point], b: &[Point]) -> Self {
        const LIM: i64 = 1_000_000_010;
        assert!(a.iter().chain(b).all(|p| p.x.abs().max(p.y.abs()) < LIM));
        let o = Point::new(-LIM, rng(2 * LIM as u64) as i64 - LIM);
        let (n, m) = (a.len(), b.len());
        // 基準点から見るとどの点も右側にあるので、外積だけで偏角の順に並べられる
        let by_angle = |p: &Point, q: &Point| 0.cmp(&p.det(*q));
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&i, &j| by_angle(&(a[i] - o), &(a[j] - o)));
        let a: Vec<Point> = order.iter().map(|&i| a[i] - o).collect();
        let mut new_idx = vec![0; n];
        for (k, &i) in order.iter().enumerate() {
            new_idx[i] = k;
        }
        let mut b: Vec<Point> = b.iter().map(|&p| p - o).collect();
        b.sort_by(by_angle);
        let point: Vec<i64> = a.iter().map(|p| b.iter().filter(|q| *q == p).count() as i64).collect();
        let mut seg = vec![vec![0i64; n]; n];
        let mut tri = vec![vec![0i64; n]; n];
        let mut cnt = 0;
        for j in 0..n {
            while cnt < m && a[j].det(b[cnt]) < 0 {
                cnt += 1;
            }
            // 偏角が A[j] より小さい B の点を、A[j] のまわりの偏角の順に並べる
            let mut ord: Vec<usize> = (0..cnt).collect();
            ord.sort_by(|&x, &y| 0.cmp(&(b[x] - a[j]).det(b[y] - a[j])));
            let c: Vec<Point> = ord.iter().map(|&x| b[x] - a[j]).collect();
            let mut rk = vec![0; cnt];
            for (k, &x) in ord.iter().enumerate() {
                rk[x] = k;
            }
            let mut bit = FenwickTree01::new(cnt);
            let mut k = cnt;
            for i in (0..j).rev() {
                while k > 0 && a[i].det(b[k - 1]) > 0 {
                    k -= 1;
                    bit.add(rk[k]);
                }
                let p = a[i] - a[j];
                let lb = c.partition_point(|q| q.det(p) > 0);
                let ub = c.partition_point(|q| q.det(p) >= 0);
                seg[i][j] += bit.sum(lb, ub) as i64;
                tri[i][j] += bit.prefix_sum(lb) as i64;
            }
        }
        Self {
            a,
            new_idx,
            point,
            seg,
            tri,
        }
    }

    /// 三角形 A[i] A[j] A[k] の内部にある B の点の個数。3 点が一直線なら 0。
    pub fn count3(&self, i: usize, j: usize, k: usize) -> usize {
        let mut v = [self.new_idx[i], self.new_idx[j], self.new_idx[k]];
        v.sort_unstable();
        let [i, j, k] = v;
        let (a, seg, tri) = (&self.a, &self.seg, &self.tri);
        let d = (a[j] - a[i]).det(a[k] - a[i]);
        let res = if d == 0 {
            0
        } else if d > 0 {
            tri[i][j] + tri[j][k] - tri[i][k] - seg[i][k]
        } else {
            tri[i][k] - tri[i][j] - tri[j][k] - seg[i][j] - seg[j][k] - self.point[j]
        };
        res as usize
    }

    /// 線分 A[i] A[j] の上(両端を含まない)にある B の点の個数。
    pub fn count2(&self, i: usize, j: usize) -> usize {
        let (i, j) = (self.new_idx[i], self.new_idx[j]);
        self.seg[i.min(j)][i.max(j)] as usize
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geo::basic::{area2, convex_hull};

    fn rnd(lo: i64, hi: i64) -> i64 {
        lo + rng((hi - lo) as u64) as i64
    }

    fn pt(r: i64) -> Point {
        Point::new(rnd(-r, r + 1), rnd(-r, r + 1))
    }

    fn random_convex(r: i64) -> Vec<Point> {
        loop {
            let pts: Vec<Point> = (0..rnd(3, 10)).map(|_| pt(r)).collect();
            let h: Vec<Point> = convex_hull(&pts).into_iter().map(|i| pts[i]).collect();
            if h.len() >= 3 {
                return h;
            }
        }
    }

    fn areaf(p: &[(f64, f64)]) -> f64 {
        let m = p.len();
        (0..m)
            .map(|i| p[i].0 * p[(i + 1) % m].1 - p[i].1 * p[(i + 1) % m].0)
            .sum::<f64>()
            / 2.0
    }

    #[test]
    fn edge_voronoi_properties() {
        for _ in 0..2000 {
            let a = random_convex(rnd(2, 30));
            let n = a.len();
            let vor = ConvexPolygonEdgeVoronoi::new(&a);
            assert_eq!(vor.edges.len(), 2 * n - 3);
            let dist = |i: usize, p: PointF| {
                let (u, v) = (a[i], a[(i + 1) % n]);
                let (dx, dy) = ((v.x - u.x) as f64, (v.y - u.y) as f64);
                (dx * (p.y - u.y as f64) - dy * (p.x - u.x as f64)) / dx.hypot(dy)
            };
            for e in &vor.edges {
                assert!(e.r1 <= e.r2);
                for t in [0.0, 0.3, 1.0] {
                    let (p, r) = (e.point(t), e.radius(t));
                    assert!(
                        (dist(e.i, p) - r).abs() < 1e-7 && (dist(e.j, p) - r).abs() < 1e-7,
                        "{a:?} {e:?}"
                    );
                    for k in 0..n {
                        assert!(dist(k, p) > r - 1e-7, "{a:?} {e:?} {k}");
                    }
                }
            }
            let mut sum = 0.0;
            for i in 0..n {
                let cell: Vec<(f64, f64)> = vor.cell(i).iter().map(|p| (p.x, p.y)).collect();
                sum += areaf(&cell);
                // 領域の頂点はどれも、辺 i が最も近い(同率を含む)
                for &(x, y) in &cell {
                    let d = dist(i, PointF::new(x, y));
                    for k in 0..n {
                        assert!(dist(k, PointF::new(x, y)) > d - 1e-7, "{a:?} cell {i}");
                    }
                }
            }
            assert!((sum - area2(&a) as f64 / 2.0).abs() < 1e-6, "{a:?} {sum}");
        }
    }

    fn clip(poly: &[(f64, f64)], c: Point, d: Point) -> Vec<(f64, f64)> {
        let ev = |p: (f64, f64)| (d.x - c.x) as f64 * (p.1 - c.y as f64) - (d.y - c.y) as f64 * (p.0 - c.x as f64);
        let m = poly.len();
        let mut res = vec![];
        for i in 0..m {
            let (u, v) = (poly[i], poly[(i + 1) % m]);
            let (x, y) = (ev(u), ev(v));
            if x >= 0.0 {
                res.push(u);
            }
            if (x > 0.0 && y < 0.0) || (x < 0.0 && y > 0.0) {
                let s = x / (x - y);
                res.push((u.0 + (v.0 - u.0) * s, u.1 + (v.1 - u.1) * s));
            }
        }
        res
    }

    #[test]
    fn union_area_matches_inclusion_exclusion() {
        for _ in 0..3000 {
            let k = rnd(1, 5) as usize;
            let r = rnd(1, 6);
            let mut dat: Vec<Vec<Point>> = (0..k).map(|_| random_convex(r)).collect();
            // 同じ多角形や、辺を共有する多角形も混ぜる
            if k >= 2 && rng(3) == 0 {
                dat[1] = dat[0].clone();
            }
            let mut want = 0.0;
            for s in 1u32..1 << k {
                let mut cur: Option<Vec<(f64, f64)>> = None;
                for i in 0..k {
                    if s & (1 << i) != 0 {
                        let mut p = match cur {
                            None => dat[i].iter().map(|q| (q.x as f64, q.y as f64)).collect(),
                            Some(p) => p,
                        };
                        if s & ((1 << i) - 1) != 0 {
                            for e in 0..dat[i].len() {
                                p = clip(&p, dat[i][e], dat[i][(e + 1) % dat[i].len()]);
                            }
                        }
                        cur = Some(p);
                    }
                }
                let ar = areaf(&cur.unwrap());
                want += if s.count_ones() % 2 == 1 { ar } else { -ar };
            }
            let got = convex_polygon_union_area(&dat);
            assert!((got - want).abs() < 1e-7, "{dat:?} {got} {want}");
        }
    }

    #[test]
    fn count_points_matches_naive() {
        for _ in 0..1500 {
            let (n, m, r) = (rnd(1, 9) as usize, rnd(0, 30) as usize, rnd(1, 6));
            let a: Vec<Point> = (0..n).map(|_| pt(r)).collect();
            let b: Vec<Point> = (0..m).map(|_| pt(r)).collect();
            let cnt = CountPointsInTriangles::new(&a, &b);
            for i in 0..n {
                for j in 0..n {
                    let on = b
                        .iter()
                        .filter(|&&q| {
                            q != a[i] && q != a[j] && (a[j] - a[i]).det(q - a[i]) == 0 && (q - a[i]).dot(q - a[j]) < 0
                        })
                        .count();
                    assert_eq!(cnt.count2(i, j), on, "{a:?} {b:?} {i} {j}");
                    for k in 0..n {
                        let d = (a[j] - a[i]).det(a[k] - a[i]);
                        let inside = b
                            .iter()
                            .filter(|&&q| {
                                let s = [
                                    (a[j] - a[i]).det(q - a[i]),
                                    (a[k] - a[j]).det(q - a[j]),
                                    (a[i] - a[k]).det(q - a[k]),
                                ];
                                d != 0 && s.iter().all(|&x| x * d.signum() > 0)
                            })
                            .count();
                        assert_eq!(cnt.count3(i, j, k), inside, "{a:?} {b:?} {i} {j} {k}");
                    }
                }
            }
        }
    }
}
