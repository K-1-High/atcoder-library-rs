//! 移植元: https://github.com/kth-competitive-programming/kactl/blob/main/content/geometry/CirclePolygonIntersection.h
//! (考え方は同じ。辺と円の交点は既存の cross_point_circle_line で求める)

use super::line::{Circle, PointF, cross_point_circle_line};

// region: CirclePolygonArea requires=CrossPoint
/// 円 `c` と単純多角形 `poly`(頂点を順に並べたもの。時計回りでも反時計回りでもよい)の共通部分の面積。O(N)。
///
/// 円の中心から見た三角形 (中心, poly[i], poly[i+1]) ごとに、円との共通部分の面積を符号付きで足す。
/// 多角形の外にはみ出した部分は、向きが逆の三角形と打ち消し合う(多角形の面積の公式と同じ考え方)。
pub fn circle_polygon_area(c: &Circle, poly: &[PointF]) -> f64 {
    let n = poly.len();
    // 中心を原点に移してから計算する。移さないと、中心と同じ頂点が丸め誤差でわずかにずれ、角度が π になることがある
    let origin = Circle::new(0.0, 0.0, c.r);
    (0..n)
        .map(|i| triangle_part(&origin, poly[i] - c.o, poly[(i + 1) % n] - c.o))
        .sum::<f64>()
        .abs()
}

/// 原点を中心とする円 c と三角形 (原点, p, q) の共通部分の符号付き面積(p → q が反時計回りなら正)。
fn triangle_part(c: &Circle, p: PointF, q: PointF) -> f64 {
    // 扇形: 原点から見て a から b までの符号付きの角度 θ で、r²θ/2。原点そのものは角度が決まらないので 0
    let sector = |a: PointF, b: PointF| {
        if a.dot(a) == 0.0 || b.dot(b) == 0.0 {
            return 0.0;
        }
        c.r * c.r * a.det(b).atan2(a.dot(b)) / 2.0
    };
    let d = q - p;
    if d.dot(d) == 0.0 {
        return 0.0; // 同じ点が続いている
    }
    // 辺を延ばした直線と円の交点を、辺上の位置 t (p + t d、辺の上は 0 <= t <= 1) に直す
    let mut ts: Vec<f64> = cross_point_circle_line(c, d.y, -d.x, d.x * p.y - d.y * p.x)
        .into_iter()
        .map(|x| (x - p).dot(d) / d.dot(d))
        .collect();
    if ts.len() < 2 {
        return sector(p, q); // 直線が円と交わらない(接する)ので、全部円の外
    }
    ts.sort_by(|a, b| a.total_cmp(b));
    let (s, t) = (ts[0].max(0.0), ts[1].min(1.0));
    if s >= t {
        return sector(p, q); // 円の中を通る区間が辺の外
    }
    // 辺を [0, s] (円の外)、[s, t] (円の中)、[t, 1] (円の外) に分ける
    let (u, v) = (p + d * s, p + d * t);
    sector(p, u) + u.det(v) / 2.0 + sector(v, q)
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;
    use std::f64::consts::PI;

    fn pts(v: &[(f64, f64)]) -> Vec<PointF> {
        v.iter().map(|&(x, y)| PointF::new(x, y)).collect()
    }

    fn shoelace(p: &[PointF]) -> f64 {
        let n = p.len();
        ((0..n)
            .map(|i| p[i].x * p[(i + 1) % n].y - p[(i + 1) % n].x * p[i].y)
            .sum::<f64>()
            / 2.0)
            .abs()
    }

    #[test]
    fn exact_cases() {
        let c = Circle::new(0.0, 0.0, 2.0);
        // 多角形が円の中: 多角形の面積
        let tri = pts(&[(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]);
        assert!((circle_polygon_area(&c, &tri) - 0.5).abs() < 1e-12);
        // 円が多角形の中: 円の面積(時計回りでも同じ)
        let mut big = pts(&[(-5.0, -5.0), (5.0, -5.0), (5.0, 5.0), (-5.0, 5.0)]);
        assert!((circle_polygon_area(&c, &big) - 4.0 * PI).abs() < 1e-9);
        big.reverse();
        assert!((circle_polygon_area(&c, &big) - 4.0 * PI).abs() < 1e-9);
        // 4 分の 1 の円
        let sq = pts(&[(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)]);
        assert!((circle_polygon_area(&c, &sq) - PI).abs() < 1e-9);
        // 直線 x = h より右の弓形: r² acos(h/r) - h √(r² - h²)
        for h in [-1.5, -0.3, 0.0, 0.7, 1.9] {
            let half = pts(&[(h, -5.0), (5.0, -5.0), (5.0, 5.0), (h, 5.0)]);
            let want = 4.0 * (h / 2.0f64).acos() - h * (4.0 - h * h).sqrt();
            assert!((circle_polygon_area(&c, &half) - want).abs() < 1e-9, "{}", h);
        }
        // 頂点が中心と同じ(中心の座標が整数でない): 丸め誤差で角度が π にならないこと
        let c2 = Circle::new(1.1, 2.3, 2.0);
        let sq2 = pts(&[(1.1, 2.3), (5.1, 2.3), (5.1, 6.3), (1.1, 6.3)]);
        assert!((circle_polygon_area(&c2, &sq2) - PI).abs() < 1e-9);
        let tri2 = pts(&[(1.1, 2.3), (-0.56, 5.57), (8.34, -7.63)]);
        assert!(circle_polygon_area(&c2, &tri2) <= shoelace(&tri2));
        // 離れている
        let far = pts(&[(10.0, 10.0), (11.0, 10.0), (10.0, 11.0)]);
        assert_eq!(circle_polygon_area(&c, &far), 0.0);
    }

    #[test]
    fn random_star_polygons() {
        // 原点まわりに角度順で並べた星形の多角形(凹んでもよい)と、ずらした円。格子点で数えた面積と比べる
        for _ in 0..30 {
            let k = 3 + rng(8) as usize;
            let mut ang: Vec<f64> = (0..k).map(|_| rng(1_000_000) as f64 / 1_000_000.0 * 2.0 * PI).collect();
            ang.sort_by(|a, b| a.total_cmp(b));
            ang.dedup();
            // 隣り合う角度の差が π 以上だと、角度順に並べても自己交差することがある(単純多角形でなくなる)
            let gap = (0..ang.len()).map(|i| {
                if i + 1 < ang.len() {
                    ang[i + 1] - ang[i]
                } else {
                    ang[0] + 2.0 * PI - ang[i]
                }
            });
            if ang.len() < 3 || gap.fold(0.0, f64::max) >= PI {
                continue;
            }
            let poly: Vec<PointF> = ang.iter().map(|&a| polar(1.0 + rng(40) as f64 / 10.0, a)).collect();
            let c = Circle::new(
                rng(40) as f64 / 10.0 - 2.0,
                rng(40) as f64 / 10.0 - 2.0,
                0.5 + rng(30) as f64 / 10.0,
            );
            let got = circle_polygon_area(&c, &poly);
            let step = 0.01;
            let mut cnt = 0usize;
            for i in 0..1000 {
                for j in 0..1000 {
                    let (x, y) = (-5.0 + (i as f64 + 0.5) * step, -5.0 + (j as f64 + 0.5) * step);
                    if c.contain(PointF::new(x, y)) && inside(&poly, x, y) {
                        cnt += 1;
                    }
                }
            }
            let want = cnt as f64 * step * step;
            assert!((got - want).abs() < 0.03 + 0.01 * want, "{} {}", got, want);
            assert!(got <= shoelace(&poly) + 1e-9 && got <= PI * c.r * c.r + 1e-9);
        }
    }

    /// 点が多角形の内部か(偶奇規則)
    fn inside(p: &[PointF], x: f64, y: f64) -> bool {
        let n = p.len();
        let mut res = false;
        for i in 0..n {
            let (a, b) = (p[i], p[(i + 1) % n]);
            if (a.y > y) != (b.y > y) && x < a.x + (y - a.y) * (b.x - a.x) / (b.y - a.y) {
                res = !res;
            }
        }
        res
    }

    /// 原点からの距離 r、角度 a の点
    fn polar(r: f64, a: f64) -> PointF {
        PointF::new(r * a.cos(), r * a.sin())
    }
}
