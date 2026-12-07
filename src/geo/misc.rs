//! 移植元: https://maspypy.github.io/library/geo/apollonian_circle.hpp
//!         https://maspypy.github.io/library/geo/convex_polygon_dp_order.hpp
//!         https://maspypy.github.io/library/geo/definite_integral.hpp
//!         https://maspypy.github.io/library/geo/manhattan_nns.hpp
//!         https://maspypy.github.io/library/geo/max_norm_sum.hpp
//!         https://maspypy.github.io/library/geo/min_slope_sum.hpp
//!         https://maspypy.github.io/library/geo/minimum_three_distance_sum.hpp
//!         https://maspypy.github.io/library/geo/rotating_swaps.hpp

use super::basic::{Point, angle_cmp, angle_sort};
use super::line::{Circle, PointF, cross_point_circle};

// region: ApollonianCircle requires=Line
/// アポロニウスの円。PA : PB = wa : wb となる点 P の軌跡。`wa != wb`。
pub fn apollonian_circle(a: Point, b: Point, wa: i64, wb: i64) -> Circle {
    assert!(wa != wb);
    let (a, b, s, t) = (PointF::from(a), PointF::from(b), wa as f64, wb as f64);
    // 内分点と外分点が直径の両端になる
    let (x1, y1) = ((a.x * t + b.x * s) / (s + t), (a.y * t + b.y * s) / (s + t));
    let (x2, y2) = ((a.x * t - b.x * s) / (t - s), (a.y * t - b.y * s) / (t - s));
    let (ox, oy) = ((x1 + x2) / 2.0, (y1 + y2) / 2.0);
    Circle::new(ox, oy, (x1 - ox).hypot(y1 - oy))
}
// endregion

// region: ConvexPolygonDpOrder requires=AngleSort
/// 凸多角形を数える DP で辺 (i, j) を処理する順番。点はすべて異なること。
/// この順に i → j と遷移すると、通る辺の向きが偏角の昇順(同じ向きは続かない)になる。
/// 始点 v を固定して v → v と戻る道を数えると凸多角形になる。
/// 2 辺で往復する退化した道も含むので、辺を 3 本以上使ったかを状態に持つ。O(n² log n)。
pub fn convex_polygon_dp_order(a: &[Point]) -> Vec<(usize, usize)> {
    let n = a.len();
    let mut e = Vec::with_capacity(n * n.saturating_sub(1));
    for i in 0..n {
        for j in 0..n {
            if i != j {
                assert!(a[i] != a[j]);
                e.push((i, j));
            }
        }
    }
    e.sort_by(|&(p, q), &(r, s)| {
        let dir = a[q] - a[p];
        // 同じ向きの辺は、終点が先にあるものから処理する(同じ向きの辺がつながらないように)
        angle_cmp(dir, a[s] - a[r]).then_with(|| 0.cmp(&dir.dot(a[q] - a[s])))
    });
    e
}
// endregion

// region: DefiniteIntegral
/// シンプソン則で `f` を `[a, b]` で積分する。区間を `n` 等分する(`f` を 2n + 1 回呼ぶ)。
pub fn definite_integral(a: f64, b: f64, mut f: impl FnMut(f64) -> f64, n: usize) -> f64 {
    let dx = (b - a) / n as f64;
    let mut sum = 0.0;
    let mut fr = f(a);
    for i in 0..n {
        let lx = a + dx * i as f64;
        let fl = fr;
        fr = f(lx + dx);
        sum += fl + 4.0 * f(lx + dx / 2.0) + fr;
    }
    sum * dx / 6.0
}
// endregion

// region: ManhattanNns
/// `frm` の各点から、`to` の中でマンハッタン距離が最も近い点を探す。
/// `(距離, to の添字)` を返す。`to` は 1 点以上。O((n + m) log(n + m))。
pub fn manhattan_nns(frm: &[(i64, i64)], to: &[(i64, i64)]) -> (Vec<i64>, Vec<usize>) {
    assert!(!to.is_empty());
    const INF: i64 = 1 << 60;
    let (n, m) = (frm.len(), to.len());
    let mut points: Vec<(i64, i64)> = frm.iter().chain(to).copied().collect();
    let mut ys: Vec<i64> = to.iter().map(|p| p.1).collect();
    ys.sort_unstable();
    ys.dedup();
    let k = ys.len();
    let mut dist = vec![INF; n];
    let mut nbd = vec![usize::MAX; n];
    let mut order: Vec<usize> = (0..n + m).collect();
    order.sort_by_key(|&i| points[i].0);
    // 1 点更新・区間 min の (値, 添字) のセグメント木
    let prod = |seg: &[(i64, usize)], mut l: usize, mut r: usize| {
        let mut res = (INF, usize::MAX);
        l += k;
        r += k;
        while l < r {
            if l & 1 == 1 {
                res = res.min(seg[l]);
                l += 1;
            }
            if r & 1 == 1 {
                r -= 1;
                res = res.min(seg[r]);
            }
            l >>= 1;
            r >>= 1;
        }
        res.1
    };
    let set = |seg: &mut [(i64, usize)], i: usize, x: (i64, usize)| {
        let mut i = i + k;
        seg[i] = x;
        while i > 1 {
            i >>= 1;
            seg[i] = seg[2 * i].min(seg[2 * i + 1]);
        }
    };
    for _ in 0..2 {
        // 左にある点(x が小さい側)だけを見る。上にある点は y - x、下にある点は -(x + y) が最小のもの
        let mut seg1 = vec![(INF, usize::MAX); 2 * k];
        let mut seg2 = vec![(INF, usize::MAX); 2 * k];
        for &i in &order {
            let (x, y) = points[i];
            let idx = ys.partition_point(|&v| v < y);
            if i < n {
                for j in [prod(&seg1, idx, k), prod(&seg2, 0, idx)] {
                    if j != usize::MAX {
                        let d = (x - points[j].0).abs() + (y - points[j].1).abs();
                        if d < dist[i] {
                            dist[i] = d;
                            nbd[i] = j - n;
                        }
                    }
                }
            } else {
                set(&mut seg1, idx, (y - x, i));
                set(&mut seg2, idx, (-(x + y), i));
            }
        }
        order.reverse();
        for p in points.iter_mut() {
            p.0 = -p.0;
        }
    }
    (dist, nbd)
}
// endregion

// region: MaxNormSum requires=AngleSort
/// ベクトルの列から好きな個数を選び、和の長さを最大にする。
/// `(和の長さの 2 乗, 選んだ添字)` を返す。偏角で並べて、半平面に入る連続した区間を全部試す。O(n log n)。
pub fn max_norm_sum(dat: &[Point]) -> (i128, Vec<usize>) {
    let idx: Vec<usize> = angle_sort(dat)
        .into_iter()
        .filter(|&i| dat[i] != Point::new(0, 0))
        .collect();
    let n = idx.len();
    if n == 0 {
        return (0, vec![]);
    }
    let eval = |c: Point| c.x as i128 * c.x as i128 + c.y as i128 * c.y as i128;
    let (mut l, mut r) = (0, 1);
    let mut c = dat[idx[0]];
    let mut best = (eval(c), 0, 1);
    while l < n {
        let (a, b) = (dat[idx[l]], dat[idx[r % n]]);
        // 同じ向きのベクトルは、並び順で a より後ろにあるものだけ足す。1 周して戻ってきた分まで足すと、
        // a を外したあとの区間が半平面に収まらなくなる(移植元はここで最適を逃す)
        if r - l < n && (a.det(b) > 0 || (a.det(b) == 0 && a.dot(b) > 0 && r < n)) {
            c = c + b;
            r += 1;
        } else {
            c = c - a;
            l += 1;
        }
        if eval(c) > best.0 {
            best = (eval(c), l, r);
        }
    }
    (best.0, (best.1..best.2).map(|i| idx[i % n]).collect())
}
// endregion

// region: MinSlopeSum requires=Point
/// 下側凸包 `a` と `b`(x の昇順)から 1 点ずつ選んだ和 `a[i] + b[j]` のうち、傾き y / x が最小のもの。
/// どの和も x 座標が正であること。O(log n + log m)。
pub fn min_slope_sum(a: &[Point], b: &[Point]) -> Point {
    let better = |p: Point, q: Point| p.y * q.x < q.y * p.x;
    let (mut nl, mut nr) = (0, a.len());
    let (mut ml, mut mr) = (0, b.len());
    while nl + 1 < nr && ml + 1 < mr {
        let (n, m) = ((nl + nr) / 2, (ml + mr) / 2);
        let p = a[n] + b[m];
        let (pa, pb) = (a[n] - a[n - 1], b[m] - b[m - 1]);
        if better(pa, pb) {
            if better(pb, p) {
                nl = n;
            } else {
                mr = m;
            }
        } else if better(pa, p) {
            ml = m;
        } else {
            nr = n;
        }
    }
    while ml + 1 < mr {
        let m = (ml + mr) / 2;
        if better(a[nl] + b[m], a[nl] + b[m - 1]) {
            ml = m;
        } else {
            mr = m;
        }
    }
    while nl + 1 < nr {
        let n = (nl + nr) / 2;
        if better(a[n] + b[ml], a[n - 1] + b[ml]) {
            nl = n;
        } else {
            nr = n;
        }
    }
    a[nl] + b[ml]
}
// endregion

// region: MinimumThreeDistanceSum requires=CrossPoint
/// 3 点への距離の和が最小になる点(フェルマー点か、いずれかの頂点)での、その和。
pub fn minimum_three_distance_sum(a: PointF, mut b: PointF, mut c: PointF) -> f64 {
    let dist = |p: PointF, q: PointF| (p.x - q.x).hypot(p.y - q.y);
    if (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x) < 0.0 {
        std::mem::swap(&mut b, &mut c);
    }
    let (ab, ac, bc) = (dist(a, b), dist(a, c), dist(b, c));
    let mut ans = (ab + ac).min(ab + bc).min(ac + bc);
    // 辺を 120 度で見込む点の軌跡(円)を 2 本作り、その交点がフェルマー点
    let get = |a: PointF, b: PointF| {
        let p = PointF::new(b.x - a.x, b.y - a.y).rotate(-std::f64::consts::PI / 6.0);
        let s = (1.0f64 / 3.0).sqrt();
        let p = PointF::new(p.x * s, p.y * s);
        Circle::new(a.x + p.x, a.y + p.y, p.norm())
    };
    if let Some((p1, p2)) = cross_point_circle(&get(a, b), &get(b, c)) {
        for p in [p1, p2] {
            ans = ans.min(dist(p, a) + dist(p, b) + dist(p, c));
        }
    }
    ans
}
// endregion

// region: RotatingSwaps requires=AngleSort
/// 点を「ある向きへの射影」で並べた順番が、向きを 1 周させる間にどう入れ替わるか。
/// `(init, events)` を返す。`init` は向き (-1, -ε) で並べた順。`events` の `(i, j)` は、
/// i のすぐ後ろに j がいる状態から i と j が入れ替わることを表す。全部たどると `init` に戻る。
/// 同じ座標の点どうしは入れ替わらず、いつも元の添字の順に並ぶ。O(n² log n)。
pub fn rotating_swaps(point: &[Point]) -> (Vec<usize>, Vec<(usize, usize)>) {
    let n = point.len();
    let mut init: Vec<usize> = (0..n).collect();
    init.sort_by_key(|&i| (-point[i].x, -point[i].y));
    let pt: Vec<Point> = init.iter().map(|&i| point[i]).collect();
    let mut pairs = Vec::with_capacity(n * n.saturating_sub(1));
    for i in 0..n {
        for j in 0..n {
            if pt[i] != pt[j] {
                pairs.push((i, j));
            }
        }
    }
    pairs.sort_by(|&(i1, j1), &(i2, j2)| {
        let rot = |p: Point| Point::new(-p.y, p.x);
        let (p1, p2) = (rot(pt[j1] - pt[i1]), rot(pt[j2] - pt[i2]));
        // 同じ向きで同時に並ぶ点たちは、まとめて逆順になる。直前の順番でのペアの辞書順に入れ替える
        let d = Point::new(p1.y, -p1.x);
        angle_cmp(p1, p2)
            .then_with(|| pt[i1].dot(p1).cmp(&pt[i2].dot(p1)))
            .then_with(|| (pt[j1].dot(d), pt[i1].dot(d)).cmp(&(pt[j2].dot(d), pt[i2].dot(d))))
            .then_with(|| i2.cmp(&i1))
            .then_with(|| j1.cmp(&j2))
    });
    let events = pairs.into_iter().map(|(i, j)| (init[i], init[j])).collect();
    (init, events)
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geo::basic::convex_hull;
    use crate::random::rng;

    fn rnd(lo: i64, hi: i64) -> i64 {
        lo + rng((hi - lo) as u64) as i64
    }

    fn pt(r: i64) -> Point {
        Point::new(rnd(-r, r + 1), rnd(-r, r + 1))
    }

    #[test]
    fn apollonian() {
        for _ in 0..2000 {
            let (a, b, wa, wb) = (pt(10), pt(10), rnd(1, 6), rnd(1, 6));
            if a == b || wa == wb {
                continue;
            }
            let c = apollonian_circle(a, b, wa, wb);
            for k in 0..8 {
                let th = k as f64 * 0.7;
                let (x, y) = (c.o.x + c.r * th.cos(), c.o.y + c.r * th.sin());
                let pa = (x - a.x as f64).hypot(y - a.y as f64);
                let pb = (x - b.x as f64).hypot(y - b.y as f64);
                assert!(
                    (pa * wb as f64 - pb * wa as f64).abs() < 1e-7 * (1.0 + c.r),
                    "{a:?} {b:?} {wa} {wb}"
                );
            }
        }
    }

    #[test]
    fn dp_order_counts_convex_polygons() {
        for _ in 0..300 {
            let n = rnd(1, 9) as usize;
            let mut a: Vec<Point> = (0..n).map(|_| pt(3)).collect();
            a.sort();
            a.dedup();
            let n = a.len();
            let order = convex_polygon_dp_order(&a);
            let mut got = 0u64;
            for v in 0..n {
                // dp[頂点][使った辺の数(3 で頭打ち)]
                let mut dp = vec![[0u64; 4]; n];
                for &(i, j) in &order {
                    for k in 0..4 {
                        let ways = dp[i][k] + (i == v && k == 0) as u64;
                        dp[j][(k + 1).min(3)] += ways;
                    }
                }
                got += dp[v][3];
            }
            let mut want = 0u64;
            for s in 0u32..1 << n {
                if s.count_ones() >= 3 {
                    let sub: Vec<Point> = (0..n).filter(|&i| s & (1 << i) != 0).map(|i| a[i]).collect();
                    want += (convex_hull(&sub).len() == sub.len()) as u64;
                }
            }
            assert_eq!(got, want, "{a:?}");
        }
    }

    #[test]
    fn simpson() {
        let f = |x: f64| 2.0 * x * x * x - x * x + 3.0;
        let prim = |x: f64| x.powi(4) / 2.0 - x.powi(3) / 3.0 + 3.0 * x;
        assert!((definite_integral(-1.0, 2.5, f, 7) - (prim(2.5) - prim(-1.0))).abs() < 1e-9);
        assert!((definite_integral(0.0, std::f64::consts::PI, f64::sin, 200) - 2.0).abs() < 1e-8);
    }

    #[test]
    fn manhattan_nns_matches_naive() {
        for _ in 0..2000 {
            let (n, m, r) = (rnd(0, 8) as usize, rnd(1, 8) as usize, rnd(1, 8));
            let frm: Vec<(i64, i64)> = (0..n).map(|_| (rnd(-r, r + 1), rnd(-r, r + 1))).collect();
            let to: Vec<(i64, i64)> = (0..m).map(|_| (rnd(-r, r + 1), rnd(-r, r + 1))).collect();
            let (dist, nbd) = manhattan_nns(&frm, &to);
            let d = |p: (i64, i64), q: (i64, i64)| (p.0 - q.0).abs() + (p.1 - q.1).abs();
            for i in 0..n {
                assert_eq!(
                    dist[i],
                    to.iter().map(|&q| d(frm[i], q)).min().unwrap(),
                    "{frm:?} {to:?}"
                );
                assert_eq!(dist[i], d(frm[i], to[nbd[i]]));
            }
        }
    }

    #[test]
    fn max_norm_sum_matches_naive() {
        for _ in 0..3000 {
            let n = rnd(0, 9) as usize;
            let dat: Vec<Point> = (0..n).map(|_| pt(4)).collect();
            let (best, ids) = max_norm_sum(&dat);
            let want = (0u32..1 << n)
                .map(|s| {
                    (0..n)
                        .filter(|&i| s & (1 << i) != 0)
                        .fold(Point::new(0, 0), |c, i| c + dat[i])
                        .norm2()
                })
                .max()
                .unwrap();
            assert_eq!(best, want as i128, "{dat:?}");
            let sum = ids.iter().fold(Point::new(0, 0), |c, &i| c + dat[i]);
            assert_eq!(sum.norm2() as i128, best);
            let mut sorted = ids.clone();
            sorted.sort();
            sorted.dedup();
            assert_eq!(sorted.len(), ids.len());
        }
    }

    fn lower_hull(x0: i64) -> Vec<Point> {
        let mut steps: Vec<Point> = (0..rnd(0, 6)).map(|_| Point::new(rnd(1, 5), rnd(-6, 7))).collect();
        steps.sort_by(|p, q| (p.y * q.x).cmp(&(q.y * p.x)));
        steps.dedup_by(|p, q| p.y * q.x == q.y * p.x);
        let mut res = vec![Point::new(x0, rnd(-8, 9))];
        for s in steps {
            res.push(*res.last().unwrap() + s);
        }
        res
    }

    #[test]
    fn min_slope_sum_matches_naive() {
        for _ in 0..5000 {
            let (a, b) = (lower_hull(rnd(-3, 4)), lower_hull(rnd(4, 8)));
            let got = min_slope_sum(&a, &b);
            let mut best = a[0] + b[0];
            for &p in &a {
                for &q in &b {
                    let s = p + q;
                    if s.y * best.x < best.y * s.x {
                        best = s;
                    }
                }
            }
            assert_eq!(got.y * best.x, best.y * got.x, "{a:?} {b:?}");
        }
    }

    #[test]
    fn three_distance_sum_matches_search() {
        for _ in 0..300 {
            let p: Vec<PointF> = (0..3)
                .map(|_| PointF::new(rnd(-9, 10) as f64, rnd(-9, 10) as f64))
                .collect();
            let f = |x: f64, y: f64| p.iter().map(|q| (x - q.x).hypot(y - q.y)).sum::<f64>();
            // 凸関数なので三分探索を入れ子にする
            let g = |x: f64| {
                let (mut lo, mut hi) = (-10.0f64, 10.0f64);
                for _ in 0..80 {
                    let (m1, m2) = (lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0);
                    if f(x, m1) < f(x, m2) {
                        hi = m2;
                    } else {
                        lo = m1;
                    }
                }
                f(x, lo)
            };
            let (mut lo, mut hi) = (-10.0f64, 10.0f64);
            for _ in 0..80 {
                let (m1, m2) = (lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0);
                if g(m1) < g(m2) {
                    hi = m2;
                } else {
                    lo = m1;
                }
            }
            let got = minimum_three_distance_sum(p[0], p[1], p[2]);
            assert!((got - g(lo)).abs() < 1e-6, "{p:?} {got} {}", g(lo));
        }
    }

    #[test]
    fn rotating_swaps_keeps_sorted_order() {
        for _ in 0..500 {
            let n = rnd(0, 8) as usize;
            let point: Vec<Point> = (0..n).map(|_| pt(3)).collect();
            let (init, events) = rotating_swaps(&point);
            let dir = |&(i, j): &(usize, usize)| {
                let v = point[j] - point[i];
                Point::new(-v.y, v.x)
            };
            let mut perm = init.clone();
            let mut pos = vec![0; n];
            for (k, &v) in perm.iter().enumerate() {
                pos[v] = k;
            }
            for (t, e) in events.iter().enumerate() {
                let (i, j) = *e;
                assert_eq!(pos[i] + 1, pos[j], "{point:?}");
                perm.swap(pos[i], pos[j]);
                pos.swap(i, j);
                // 同じ向きのイベントが全部済んだら、その向きを少し過ぎたときの順番になっている
                if t + 1 == events.len() || angle_cmp(dir(e), dir(&events[t + 1])) != std::cmp::Ordering::Equal {
                    let d = dir(e);
                    let d2 = Point::new(-d.y, d.x);
                    let mut want: Vec<usize> = (0..n).collect();
                    want.sort_by_key(|&v| (point[v].dot(d), point[v].dot(d2), v));
                    assert_eq!(perm, want, "{point:?} after {t}");
                }
            }
            assert_eq!(perm, init);
            let distinct = (0..n)
                .flat_map(|i| (0..n).map(move |j| (i, j)))
                .filter(|&(i, j)| point[i] != point[j])
                .count();
            assert_eq!(events.len(), distinct);
        }
    }
}
