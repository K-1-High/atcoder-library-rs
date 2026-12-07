//! 移植元: https://maspypy.github.io/library/geo/base.hpp
//!         https://maspypy.github.io/library/geo/cross_point.hpp
//!         https://maspypy.github.io/library/geo/distance.hpp
//!         https://maspypy.github.io/library/geo/projection.hpp
//!         https://maspypy.github.io/library/geo/reflection.hpp
//!         https://maspypy.github.io/library/geo/triangle_area.hpp
//!         https://maspypy.github.io/library/geo/incircle.hpp
//!         https://maspypy.github.io/library/geo/outcircle.hpp
//!         https://maspypy.github.io/library/geo/perpendicular_bisector.hpp
//!         https://maspypy.github.io/library/geo/minimum_enclosing_circle.hpp
//!         https://maspypy.github.io/library/geo/furthest_pair.hpp
//!         https://maspypy.github.io/library/geo/minkowski_sum.hpp
//!         https://maspypy.github.io/library/geo/pick_formula.hpp
//!         https://maspypy.github.io/library/geo/manhattan_mst.hpp

use super::basic::{Point, convex_hull};
use crate::random::rng;
use std::collections::BTreeMap;

// region: Line requires=Point
/// a → b → c と進むとき、左に曲がるなら +1、右なら -1、一直線なら 0。
pub fn ccw(a: Point, b: Point, c: Point) -> i64 {
    (b - a).det(c - a).signum()
}

/// 直線 a x + b y + c = 0(整数係数)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Line {
    pub a: i64,
    pub b: i64,
    pub c: i64,
}

impl Line {
    pub fn new(a: i64, b: i64, c: i64) -> Self {
        Self { a, b, c }
    }

    /// 2点を通る直線。p から q を見て左側で eval が正になる。
    pub fn from_points(p: Point, q: Point) -> Self {
        // p = q だと (0, 0, 0) になり、どの点でも eval が 0 の直線もどきが黙って出来る
        debug_assert!(p != q, "Line::from_points: 2点が同じで直線が定まらない");
        Self {
            a: p.y - q.y,
            b: q.x - p.x,
            c: p.x * q.y - p.y * q.x,
        }
    }

    pub fn eval(&self, p: Point) -> i64 {
        self.a * p.x + self.b * p.y + self.c
    }

    /// 同じ直線が同じ (a, b, c) になるようにそろえる(最大公約数で割り、符号を決める)。
    pub fn normalize(&mut self) {
        use num::integer::gcd;
        let g = gcd(gcd(self.a.abs(), self.b.abs()), self.c.abs());
        // a = b = c = 0 は直線を表さないので、0 で割らずそのままにする
        if g == 0 {
            return;
        }
        (self.a, self.b, self.c) = (self.a / g, self.b / g, self.c / g);
        if self.b < 0 || (self.b == 0 && self.a < 0) {
            (self.a, self.b, self.c) = (-self.a, -self.b, -self.c);
        }
    }

    pub fn is_parallel(&self, o: &Line) -> bool {
        self.a * o.b - self.b * o.a == 0
    }

    pub fn is_orthogonal(&self, o: &Line) -> bool {
        self.a * o.a + self.b * o.b == 0
    }

    pub fn is_same(&self, o: &Line) -> bool {
        self.a * o.b == self.b * o.a && self.a * o.c == self.c * o.a && self.b * o.c == self.c * o.b
    }
}

/// 線分 a-b(両端を含む)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Segment {
    pub a: Point,
    pub b: Point,
}

impl Segment {
    pub fn new(a: Point, b: Point) -> Self {
        Self { a, b }
    }

    /// 点 c が線分の上にあるか。
    pub fn contain(&self, c: Point) -> bool {
        (c - self.a).det(self.b - self.a) == 0
            && (c - self.a).dot(self.b - self.a) >= 0
            && (c - self.b).dot(self.a - self.b) >= 0
    }

    pub fn to_line(&self) -> Line {
        Line::from_points(self.a, self.b)
    }
}

/// 実数座標の点。
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct PointF {
    pub x: f64,
    pub y: f64,
}

impl PointF {
    pub fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }
    pub fn norm(self) -> f64 {
        self.x.hypot(self.y)
    }
    pub fn angle(self) -> f64 {
        self.y.atan2(self.x)
    }
    /// 反時計回りに theta ラジアン回す。
    pub fn rotate(self, theta: f64) -> Self {
        let (s, c) = theta.sin_cos();
        Self::new(c * self.x - s * self.y, s * self.x + c * self.y)
    }
    pub fn dot(self, o: PointF) -> f64 {
        self.x * o.x + self.y * o.y
    }
    /// 外積。o が self の左側(反時計回り)なら正。
    pub fn det(self, o: PointF) -> f64 {
        self.x * o.y - self.y * o.x
    }
}

impl std::ops::Add for PointF {
    type Output = PointF;
    fn add(self, o: PointF) -> PointF {
        PointF::new(self.x + o.x, self.y + o.y)
    }
}

impl std::ops::Sub for PointF {
    type Output = PointF;
    fn sub(self, o: PointF) -> PointF {
        PointF::new(self.x - o.x, self.y - o.y)
    }
}

impl std::ops::Mul<f64> for PointF {
    type Output = PointF;
    fn mul(self, k: f64) -> PointF {
        PointF::new(self.x * k, self.y * k)
    }
}

impl From<Point> for PointF {
    fn from(p: Point) -> Self {
        Self::new(p.x as f64, p.y as f64)
    }
}

/// 円(中心と半径)。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Circle {
    pub o: PointF,
    pub r: f64,
}

impl Circle {
    pub fn new(x: f64, y: f64, r: f64) -> Self {
        Self {
            o: PointF::new(x, y),
            r,
        }
    }

    /// 点が円の内部か周上にあるか。
    pub fn contain(&self, p: PointF) -> bool {
        let (dx, dy) = (p.x - self.o.x, p.y - self.o.y);
        dx * dx + dy * dy <= self.r * self.r
    }
}

/// 2点間の距離。
pub fn distance(a: Point, b: Point) -> f64 {
    ((a.x - b.x) as f64).hypot((a.y - b.y) as f64)
}
// endregion

// region: CrossPoint requires=Line
/// 2直線の交点。平行でないこと。
pub fn cross_point(l1: &Line, l2: &Line) -> PointF {
    let det = l1.a * l2.b - l1.b * l2.a;
    assert!(det != 0);
    let x = -(l1.c as f64) * l2.b as f64 + l1.b as f64 * l2.c as f64;
    let y = -(l1.a as f64) * l2.c as f64 + l1.c as f64 * l2.a as f64;
    PointF::new(x / det as f64, y / det as f64)
}

/// 2直線の交点を分数で。(x, y, d) で交点は (x / d, y / d)、d > 0。座標の3乗程度の値が出る。
pub fn cross_point_exact(l1: &Line, l2: &Line) -> (i128, i128, i128) {
    let (a1, b1, c1) = (l1.a as i128, l1.b as i128, l1.c as i128);
    let (a2, b2, c2) = (l2.a as i128, l2.b as i128, l2.c as i128);
    let det = a1 * b2 - b1 * a2;
    assert!(det != 0);
    let (x, y) = (-c1 * b2 + b1 * c2, -a1 * c2 + c1 * a2);
    if det < 0 { (-x, -y, -det) } else { (x, y, det) }
}

/// 2線分の交わり方。0 = 交わらない、1 = ちょうど1点、2 = 2点以上(重なる)。整数で厳密に判定する。
/// `include_ends = false` なら、端点で触れるだけのものは交わりに数えない。
pub fn count_cross(s1: &Segment, s2: &Segment, include_ends: bool) -> u8 {
    let (l1, l2) = (s1.to_line(), s2.to_line());
    if l1.is_parallel(&l2) {
        if l1.eval(s2.a) != 0 {
            return 0;
        }
        // 4点が一直線上。x(縦線なら y)で区間として比べる
        let pick = |p: Point| if s1.a.x == s1.b.x { p.y } else { p.x };
        let (a1, b1) = (pick(s1.a).min(pick(s1.b)), pick(s1.a).max(pick(s1.b)));
        let (a2, b2) = (pick(s2.a).min(pick(s2.b)), pick(s2.a).max(pick(s2.b)));
        let (a, b) = (a1.max(a2), b1.min(b2));
        return if a < b {
            2
        } else if a > b {
            0
        } else {
            include_ends as u8
        };
    }
    let (a1, b1) = (l2.eval(s1.a), l2.eval(s1.b));
    let (a2, b2) = (l1.eval(s2.a), l1.eval(s2.b));
    let (a1, b1) = (a1.min(b1), a1.max(b1));
    let (a2, b2) = (a2.min(b2), a2.max(b2));
    let ok = if include_ends {
        a1 <= 0 && 0 <= b1 && a2 <= 0 && 0 <= b2
    } else {
        a1 < 0 && 0 < b1 && a2 < 0 && 0 < b2
    };
    ok as u8
}

/// 円と直線 a x + b y + c = 0 の交点(0〜2個)。
pub fn cross_point_circle_line(c: &Circle, la: f64, lb: f64, lc: f64) -> Vec<PointF> {
    // 円の中心を原点に移して解く。係数の大きい方で割るように、必要なら x と y を入れ替える
    let (mut a, mut b, cc) = (la, lb, la * c.o.x + lb * c.o.y + lc);
    let r = c.r;
    let sw = a.abs() < b.abs();
    if sw {
        std::mem::swap(&mut a, &mut b);
    }
    let d = 4.0 * cc * cc * b * b - 4.0 * (a * a + b * b) * (cc * cc - a * a * r * r);
    if d < 0.0 {
        return Vec::new();
    }
    let sq = d.sqrt();
    let ys = [
        (-2.0 * b * cc + sq) / (2.0 * (a * a + b * b)),
        (-2.0 * b * cc - sq) / (2.0 * (a * a + b * b)),
    ];
    let mut res: Vec<PointF> = ys
        .iter()
        .map(|&y| {
            let x = (-b * y - cc) / a;
            let (x, y) = if sw { (y, x) } else { (x, y) };
            PointF::new(x + c.o.x, y + c.o.y)
        })
        .collect();
    if d == 0.0 {
        res.pop();
    }
    res
}

/// 2円の交点(2個。接するなら同じ点が2つ)。交わらないか中心が同じなら `None`。
pub fn cross_point_circle(c1: &Circle, c2: &Circle) -> Option<(PointF, PointF)> {
    let (a, b) = (c1.o, c2.o);
    if a == b {
        return None;
    }
    let v = PointF::new(b.x - a.x, b.y - a.y);
    let d = v.norm();
    let cos_val = (c1.r * c1.r + d * d - c2.r * c2.r) / (2.0 * c1.r * d);
    if !(-1.0..=1.0).contains(&cos_val) {
        return None;
    }
    let (t, u) = (cos_val.acos(), v.angle());
    let at = |th: f64| PointF::new(a.x + c1.r * th.cos(), a.y + c1.r * th.sin());
    Some((at(u + t), at(u - t)))
}
// endregion

// region: GeoDistance requires=CrossPoint
/// 線分と点の距離。
pub fn distance_segment_point(s: &Segment, p: Point) -> f64 {
    let (a, b) = (s.a, s.b);
    let b1 = (b - a).dot(p - a) >= 0;
    let b2 = (a - b).dot(p - b) >= 0;
    if b1 && !b2 {
        return distance(b, p);
    }
    if !b1 && b2 {
        return distance(a, p);
    }
    distance_point_line(p, &s.to_line())
}

/// 2線分の距離。
pub fn distance_segments(s1: &Segment, s2: &Segment) -> f64 {
    if count_cross(s1, s2, true) > 0 {
        return 0.0;
    }
    distance_segment_point(s1, s2.a)
        .min(distance_segment_point(s1, s2.b))
        .min(distance_segment_point(s2, s1.a))
        .min(distance_segment_point(s2, s1.b))
}

/// 点と直線の距離。
pub fn distance_point_line(p: Point, l: &Line) -> f64 {
    (l.eval(p) as f64).abs() / (l.a as f64).hypot(l.b as f64)
}

/// 線分と点の距離を (a, b) で(距離 = sqrt(a / b))。座標の4乗の値が出る。
pub fn distance_exact(s: &Segment, p: Point) -> (i128, i128) {
    let (a, b) = (s.a, s.b);
    let b1 = (b - a).dot(p - a) >= 0;
    let b2 = (a - b).dot(p - b) >= 0;
    if b1 && !b2 {
        return ((b - p).norm2() as i128, 1);
    }
    if !b1 && b2 {
        return ((a - p).norm2() as i128, 1);
    }
    let l = s.to_line();
    let e = l.eval(p) as i128;
    (e * e, (l.a as i128).pow(2) + (l.b as i128).pow(2))
}

/// 点 p から直線 l に下ろした垂線の足。
pub fn projection(p: Point, l: &Line) -> PointF {
    let t = l.eval(p) as f64 / (l.a * l.a + l.b * l.b) as f64;
    PointF::new(p.x as f64 - t * l.a as f64, p.y as f64 - t * l.b as f64)
}

/// 点 p を直線 l について折り返した点。
pub fn reflection(p: Point, l: &Line) -> PointF {
    let t = l.eval(p) as f64 / (l.a * l.a + l.b * l.b) as f64;
    PointF::new(p.x as f64 - 2.0 * t * l.a as f64, p.y as f64 - 2.0 * t * l.b as f64)
}
// endregion

// region: TriangleCircle requires=Line
pub fn triangle_area(a: Point, b: Point, c: Point) -> f64 {
    (b - a).det(c - a).abs() as f64 * 0.5
}

/// 内接円。
pub fn incircle(a: Point, b: Point, c: Point) -> Circle {
    let (la, lb, lc) = (distance(b, c), distance(c, a), distance(a, b));
    let s = la + lb + lc;
    let x = (la * a.x as f64 + lb * b.x as f64 + lc * c.x as f64) / s;
    let y = (la * a.y as f64 + lb * b.y as f64 + lc * c.y as f64) / s;
    Circle::new(x, y, 2.0 * triangle_area(a, b, c) / s)
}

/// 外接円。3点が一直線上にないこと。
pub fn outcircle(a: Point, b: Point, c: Point) -> Circle {
    let (b1, b2) = ((b.x - a.x) as f64, (b.y - a.y) as f64);
    let (c1, c2) = ((c.x - a.x) as f64, (c.y - a.y) as f64);
    let (bb, cc) = ((b1 * b1 + b2 * b2) / 2.0, (c1 * c1 + c2 * c2) / 2.0);
    let det = b1 * c2 - b2 * c1;
    let (x, y) = ((bb * c2 - b2 * cc) / det, (b1 * cc - bb * c1) / det);
    Circle::new(x + a.x as f64, y + a.y as f64, x.hypot(y))
}

/// 点 p が三角形 abc の外接円の内側(1)・周上(0)・外側(-1)のどれか。整数で厳密に判定する(座標の4乗が出るので 128 bit)。
pub fn outcircle_side(a: Point, b: Point, c: Point, p: Point) -> i64 {
    let d = (b - a).det(c - a);
    assert!(d != 0);
    let (b, c) = if d < 0 { (c, b) } else { (b, c) };
    let row = |q: Point| {
        let (dx, dy) = ((q.x - p.x) as i128, (q.y - p.y) as i128);
        [dx, dy, dx * dx + dy * dy]
    };
    let m = [row(a), row(b), row(c)];
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        + m[0][1] * (m[1][2] * m[2][0] - m[1][0] * m[2][2])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    det.signum() as i64
}

/// 線分 ab の垂直二等分線。
pub fn perpendicular_bisector(a: Point, b: Point) -> Line {
    assert!(a != b);
    Line::new(2 * (b.x - a.x), 2 * (b.y - a.y), a.norm2() - b.norm2())
}
// endregion

// region: MinimumEnclosingCircle requires=TriangleCircle,Rng
/// すべての点を含む最小の円と、それを決める点の番号(1〜3個)。点を乱数で並べ替えて、期待 $O(n)$。
/// 含むかどうかは整数で厳密に判定する。
pub fn minimum_enclosing_circle(points: &[Point]) -> (Circle, Vec<usize>) {
    let n = points.len();
    assert!(n >= 1);
    if n == 1 {
        return (Circle::new(points[0].x as f64, points[0].y as f64, 0.0), vec![0]);
    }
    let mut idx: Vec<usize> = (0..n).collect();
    for i in 0..n {
        let j = rng(i as u64 + 1) as usize;
        idx.swap(i, j);
    }
    let p: Vec<Point> = idx.iter().map(|&i| points[i]).collect();
    // 今の円を決めている点(1〜3個)
    let mut c: (usize, Option<usize>, Option<usize>) = (0, None, None);
    let contain = |c: (usize, Option<usize>, Option<usize>), q: Point| -> bool {
        match c {
            (i, None, _) => q == p[i],
            (i, Some(j), None) => (p[i] - q).dot(p[j] - q) <= 0,
            (i, Some(j), Some(k)) => outcircle_side(p[i], p[j], p[k], q) >= 0,
        }
    };
    for i in 1..n {
        if contain(c, p[i]) {
            continue;
        }
        c = (0, Some(i), None);
        for j in 1..i {
            if contain(c, p[j]) {
                continue;
            }
            c = (i, Some(j), None);
            for k in 0..j {
                if contain(c, p[k]) {
                    continue;
                }
                c = (i, Some(j), Some(k));
            }
        }
    }
    match c {
        (i, Some(j), None) => {
            let (a, b) = (PointF::from(p[i]), PointF::from(p[j]));
            let r = (a.x - b.x).hypot(a.y - b.y) / 2.0;
            (
                Circle::new(0.5 * (a.x + b.x), 0.5 * (a.y + b.y), r),
                vec![idx[i], idx[j]],
            )
        }
        (i, Some(j), Some(k)) => (outcircle(p[i], p[j], p[k]), vec![idx[i], idx[j], idx[k]]),
        // 全部の点が同じ座標(元の実装はこの場合に配列の外を読む)
        (i, None, _) => (Circle::new(p[i].x as f64, p[i].y as f64, 0.0), vec![idx[i]]),
    }
}
// endregion

// region: FurthestPair requires=ConvexHull
/// 最も離れた2点の番号(最遠点対)。点は2個以上。凸包の上で、平行な2直線ではさみながら1周する。
pub fn furthest_pair(point: &[Point]) -> (usize, usize) {
    assert!(point.len() >= 2);
    let mut best = -1;
    let mut ans = (0, 1);
    let mut upd = |i: usize, j: usize| {
        let d = (point[i] - point[j]).norm2();
        if d > best {
            best = d;
            ans = (i, j);
        }
    };
    upd(0, 1);
    let mut hull = convex_hull(point);
    let n = hull.len();
    if n == 1 {
        return ans;
    }
    if n == 2 {
        return (hull[0], hull[1]);
    }
    // 辺 i の反対側で、辺と最も平行から遠ざかる頂点が候補
    hull.extend_from_within(..);
    let c = |i: usize| point[hull[i]];
    let mut j = 1;
    for i in 0..n {
        j = j.max(i);
        while j < 2 * n - 1 && (c(i + 1) - c(i)).det(c(j + 1) - c(j)) > 0 {
            j += 1;
        }
        upd(hull[i], hull[j]);
    }
    ans
}
// endregion

// region: MinkowskiSum requires=Point
/// 2つの凸多角形(頂点は反時計回り)の Minkowski 和 {a + b}。返る多角形も反時計回りで、一直線上の余分な頂点は除く。
/// 両方の辺を偏角の順に併合する。
pub fn minkowski_sum(a: &[Point], b: &[Point]) -> Vec<Point> {
    fn rotate_to_min(v: &mut Vec<Point>) {
        let k = (0..v.len()).min_by_key(|&i| v[i]).unwrap();
        v.rotate_left(k);
    }
    // 偏角が (-π, 0] なら -1、(0, π] なら 1
    fn half(p: Point) -> i32 {
        if p.y != 0 {
            p.y.signum() as i32
        } else if p.x > 0 {
            -1
        } else if p.x < 0 {
            1
        } else {
            0
        }
    }
    fn less(l: Point, r: Point) -> bool {
        let (x, y) = (half(l), half(r));
        if x != y { x < y } else { l.det(r) > 0 }
    }
    fn rotate_to_first(v: &mut Vec<Point>) {
        let mut k = 0;
        for i in 1..v.len() {
            if less(v[i], v[k]) {
                k = i;
            }
        }
        v.rotate_left(k);
    }
    let (mut a, mut b) = (a.to_vec(), b.to_vec());
    rotate_to_min(&mut a);
    rotate_to_min(&mut b);
    if a.len() > b.len() {
        std::mem::swap(&mut a, &mut b);
    }
    if a.len() == 1 {
        return b.iter().map(|&p| p + a[0]).collect();
    }
    let p0 = a[0] + b[0];
    let (na, nb) = (a.len(), b.len());
    let mut da: Vec<Point> = (0..na).map(|i| a[(i + 1) % na] - a[i]).collect();
    let mut db: Vec<Point> = (0..nb).map(|i| b[(i + 1) % nb] - b[i]).collect();
    rotate_to_first(&mut da);
    rotate_to_first(&mut db);
    let (mut i, mut j) = (0, 0);
    let mut c = vec![Point::new(0, 0)];
    for _ in 0..na + nb {
        let last = *c.last().unwrap();
        if i == na || (j < nb && less(db[j], da[i])) {
            c.push(last + db[j]);
            j += 1;
        } else {
            c.push(last + da[i]);
            i += 1;
        }
    }
    c.pop();
    rotate_to_min(&mut c);
    let shift = p0 - c[0];
    c.iter_mut().for_each(|x| *x = *x + shift);
    c.push(c[0]);
    let mut ans: Vec<Point> = Vec::new();
    for &p in &c {
        while ans.len() >= 2 {
            let (x, y) = (ans[ans.len() - 2], ans[ans.len() - 1]);
            if (y - x).det(p - x) != 0 || (y - x).dot(p - y) < 0 {
                break;
            }
            ans.pop();
        }
        ans.push(p);
    }
    ans.pop();
    ans
}
// endregion

// region: PickFormula requires=Point
/// 格子点を頂点とする単純多角形について (面積の2倍(符号つき), 内部の格子点の数, 周上の格子点の数)。
/// ピックの定理: 面積 = 内部 + 周上 / 2 - 1。頂点は反時計回りに渡す。
pub fn pick_formula(poly: &[Point]) -> (i128, i128, i128) {
    use num::integer::gcd;
    let n = poly.len();
    let (mut area2, mut bd) = (0i128, 0i128);
    for i in 0..n {
        let (a, b) = (poly[i], poly[(i + 1) % n]);
        area2 += a.x as i128 * b.y as i128 - a.y as i128 * b.x as i128;
        bd += gcd(b.x - a.x, b.y - a.y) as i128;
    }
    (area2, (area2 + 2 - bd) / 2, bd)
}
// endregion

// region: ManhattanMst
/// マンハッタン距離での最小全域木の辺 (i, j, 距離)。
/// 各点から8方向それぞれで最も近い点への辺だけを候補にすれば足りる(候補は $O(n)$ 本)。
pub fn manhattan_mst(xy: &[(i64, i64)]) -> Vec<(usize, usize, i64)> {
    let n = xy.len();
    let mut xy = xy.to_vec();
    let mut cand: Vec<(i64, usize, usize)> = Vec::with_capacity(4 * n);
    let mut idx: Vec<usize> = (0..n).collect();
    for _ in 0..2 {
        xy.iter_mut().for_each(|p| p.0 = -p.0);
        for _ in 0..2 {
            xy.iter_mut().for_each(|p| *p = (p.1, p.0));
            idx.sort_by_key(|&i| xy[i].0 + xy[i].1);
            // -y をキーに、まだ相手が決まっていない点を持つ
            let mut mp: BTreeMap<i64, usize> = BTreeMap::new();
            for &i in &idx {
                let (x, y) = xy[i];
                while let Some((&key, &j)) = mp.range(-y..).next() {
                    let (dx, dy) = (x - xy[j].0, y - xy[j].1);
                    if dy > dx {
                        break;
                    }
                    cand.push((dx + dy, i, j));
                    mp.remove(&key);
                }
                mp.insert(-y, i);
            }
        }
    }
    cand.sort_unstable();
    let mut uf = ac_library::Dsu::new(n);
    let mut res = Vec::with_capacity(n.saturating_sub(1));
    for (cost, i, j) in cand {
        if !uf.same(i, j) {
            uf.merge(i, j);
            res.push((i, j, cost));
        }
    }
    res
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_zero_line_is_noop() {
        let mut l = Line::new(0, 0, 0);
        l.normalize();
        assert_eq!(l, Line::new(0, 0, 0));
    }

    #[test]
    #[should_panic(expected = "2点が同じ")]
    fn from_points_same_point_panics() {
        Line::from_points(Point::new(1, 2), Point::new(1, 2));
    }


    fn rnd(lo: i64, hi: i64) -> i64 {
        lo + rng((hi - lo) as u64) as i64
    }

    fn pt(r: i64) -> Point {
        Point::new(rnd(-r, r + 1), rnd(-r, r + 1))
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-7 * (1.0 + a.abs().max(b.abs()))
    }

    #[test]
    fn lines_and_segments() {
        for _ in 0..5000 {
            let (a, b, c, d) = (pt(6), pt(6), pt(6), pt(6));
            if a == b || c == d {
                continue;
            }
            assert_eq!(ccw(a, b, c), (b - a).det(c - a).signum());
            let (l1, l2) = (Line::from_points(a, b), Line::from_points(c, d));
            assert_eq!((l1.eval(a), l1.eval(b)), (0, 0));
            assert_eq!(l1.eval(c).signum(), (b - a).det(c - a).signum());
            let mut n1 = l1;
            n1.normalize();
            let mut n2 = Line::from_points(b, a);
            n2.normalize();
            assert_eq!(n1, n2);
            assert_eq!(l1.is_same(&l2), l1.eval(c) == 0 && l1.eval(d) == 0);
            assert_eq!(l1.is_parallel(&l2), (b - a).det(d - c) == 0);
            assert_eq!(l1.is_orthogonal(&l2), (b - a).dot(d - c) == 0);
            let (s1, s2) = (Segment::new(a, b), Segment::new(c, d));
            // 格子点を 12 倍に細かくして、線分上の点を素朴に数える(交点は分母が小さい有理点なので粗く確認)
            let on = |s: &Segment, p: Point| s.contain(p);
            let mut common = 0;
            for x in -6..=6 {
                for y in -6..=6 {
                    let p = Point::new(x, y);
                    if on(&s1, p) && on(&s2, p) {
                        common += 1;
                    }
                }
            }
            let cc = count_cross(&s1, &s2, true);
            if common >= 2 {
                assert_eq!(cc, 2);
            }
            if cc == 0 {
                assert_eq!(common, 0);
            }
            if !l1.is_parallel(&l2) {
                let p = cross_point(&l1, &l2);
                let (x, y, dd) = cross_point_exact(&l1, &l2);
                assert!(close(p.x, x as f64 / dd as f64) && close(p.y, y as f64 / dd as f64));
                // 交点が両方の線分の上にあるか(パラメータで判定)
                let t = (c - a).det(d - c) as f64 / (b - a).det(d - c) as f64;
                let u = (c - a).det(b - a) as f64 / (b - a).det(d - c) as f64;
                let (inc, exc) = (
                    (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u),
                    0.0 < t && t < 1.0 && 0.0 < u && u < 1.0,
                );
                assert_eq!(cc, inc as u8);
                assert_eq!(count_cross(&s1, &s2, false), exc as u8);
            }
            // 距離: 線分を細かく刻んで近似
            let q = pt(8);
            fn fine(s: Segment) -> Vec<PointF> {
                (0..=2000)
                    .map(|i| {
                        let t = i as f64 / 2000.0;
                        PointF::new(
                            s.a.x as f64 + (s.b.x - s.a.x) as f64 * t,
                            s.a.y as f64 + (s.b.y - s.a.y) as f64 * t,
                        )
                    })
                    .collect()
            }
            let (f1, f2) = (fine(s1), fine(s2));
            let want = f1
                .iter()
                .map(|p| (p.x - q.x as f64).hypot(p.y - q.y as f64))
                .fold(f64::MAX, f64::min);
            let got = distance_segment_point(&s1, q);
            assert!((got - want).abs() < 1e-2 && got <= want + 1e-9);
            let (ea, eb) = distance_exact(&s1, q);
            assert!(close((ea as f64 / eb as f64).sqrt(), got));
            let ds = distance_segments(&s1, &s2);
            let want = f1
                .iter()
                .step_by(20)
                .flat_map(|p| f2.iter().step_by(20).map(move |r| (p.x - r.x).hypot(p.y - r.y)))
                .fold(f64::MAX, f64::min);
            assert!(ds <= want + 1e-9 && want - ds < 0.3);
            // 射影と折り返し
            let h = projection(q, &l1);
            assert!(close(l1.a as f64 * h.x + l1.b as f64 * h.y + l1.c as f64, 0.0));
            assert!(close(
                (h.x - q.x as f64).hypot(h.y - q.y as f64),
                distance_point_line(q, &l1)
            ));
            let r = reflection(q, &l1);
            assert!(close((r.x + q.x as f64) / 2.0, h.x) && close((r.y + q.y as f64) / 2.0, h.y));
        }
    }

    #[test]
    fn circles() {
        for _ in 0..3000 {
            let (a, b, c) = (pt(10), pt(10), pt(10));
            if (b - a).det(c - a) == 0 {
                continue;
            }
            let oc = outcircle(a, b, c);
            for p in [a, b, c] {
                assert!(close((oc.o.x - p.x as f64).hypot(oc.o.y - p.y as f64), oc.r));
            }
            let ic = incircle(a, b, c);
            for (p, q) in [(a, b), (b, c), (c, a)] {
                let l = Line::from_points(p, q);
                let d = (l.a as f64 * ic.o.x + l.b as f64 * ic.o.y + l.c as f64).abs() / (l.a as f64).hypot(l.b as f64);
                assert!(close(d, ic.r));
            }
            assert!(close(triangle_area(a, b, c), (b - a).det(c - a).abs() as f64 / 2.0));
            let q = pt(12);
            let d2 = (oc.o.x - q.x as f64).powi(2) + (oc.o.y - q.y as f64).powi(2);
            let side = outcircle_side(a, b, c, q);
            if (d2 - oc.r * oc.r).abs() > 1e-6 {
                assert_eq!(side, if d2 < oc.r * oc.r { 1 } else { -1 });
            } else {
                assert_eq!(side, 0);
            }
            let l = perpendicular_bisector(a, b);
            assert!(close(l.a as f64 * oc.o.x + l.b as f64 * oc.o.y + l.c as f64, 0.0));
            // 円と直線
            let circ = Circle::new(a.x as f64, a.y as f64, rnd(1, 8) as f64);
            let ln = Line::from_points(b, c);
            let ps = cross_point_circle_line(&circ, ln.a as f64, ln.b as f64, ln.c as f64);
            let dist = distance_point_line(a, &ln);
            if (dist - circ.r).abs() > 1e-6 {
                assert_eq!(ps.len(), if dist < circ.r { 2 } else { 0 });
            }
            for p in &ps {
                assert!(close((p.x - circ.o.x).hypot(p.y - circ.o.y), circ.r));
                assert!((ln.a as f64 * p.x + ln.b as f64 * p.y + ln.c as f64).abs() < 1e-6);
            }
            // 2円
            let c2 = Circle::new(b.x as f64, b.y as f64, rnd(1, 8) as f64);
            let d = distance(a, b);
            match cross_point_circle(&circ, &c2) {
                None => assert!(a == b || d > circ.r + c2.r - 1e-9 || d < (circ.r - c2.r).abs() + 1e-9),
                Some((p, q)) => {
                    for r in [p, q] {
                        assert!(close((r.x - circ.o.x).hypot(r.y - circ.o.y), circ.r));
                        assert!(((r.x - c2.o.x).hypot(r.y - c2.o.y) - c2.r).abs() < 1e-6);
                    }
                }
            }
        }
    }

    #[test]
    fn enclosing_same_points() {
        let ps = vec![Point::new(3, -2); 5];
        let (c, support) = minimum_enclosing_circle(&ps);
        assert_eq!((c.o.x, c.o.y, c.r, support.len()), (3.0, -2.0, 0.0, 1));
    }

    #[test]
    fn enclosing_and_furthest() {
        for _ in 0..500 {
            let n = 1 + rng(9) as usize;
            let ps: Vec<Point> = (0..n).map(|_| pt(8)).collect();
            let (c, support) = minimum_enclosing_circle(&ps);
            assert!(
                ps.iter()
                    .all(|&p| (c.o.x - p.x as f64).hypot(c.o.y - p.y as f64) <= c.r + 1e-7)
            );
            for &i in &support {
                assert!(close((c.o.x - ps[i].x as f64).hypot(c.o.y - ps[i].y as f64), c.r));
            }
            // 最小性: 2点または3点で決まる円のうち、全点を含む最小のもの
            let mut best = f64::MAX;
            let all_in = |o: PointF, r: f64| {
                ps.iter()
                    .all(|&p| (o.x - p.x as f64).hypot(o.y - p.y as f64) <= r + 1e-7)
            };
            for i in 0..n {
                for j in 0..n {
                    let o = PointF::new((ps[i].x + ps[j].x) as f64 / 2.0, (ps[i].y + ps[j].y) as f64 / 2.0);
                    let r = distance(ps[i], ps[j]) / 2.0;
                    if all_in(o, r) {
                        best = best.min(r);
                    }
                    for k in 0..n {
                        if (ps[j] - ps[i]).det(ps[k] - ps[i]) != 0 {
                            let oc = outcircle(ps[i], ps[j], ps[k]);
                            if all_in(oc.o, oc.r) {
                                best = best.min(oc.r);
                            }
                        }
                    }
                }
            }
            assert!(close(c.r, best), "{} {}", c.r, best);
            if n >= 2 {
                let (i, j) = furthest_pair(&ps);
                let want = (0..n)
                    .flat_map(|i| (0..n).map(move |j| (i, j)))
                    .map(|(i, j)| (ps[i] - ps[j]).norm2())
                    .max()
                    .unwrap();
                assert_eq!((ps[i] - ps[j]).norm2(), want);
            }
        }
    }

    #[test]
    fn minkowski_pick_mst() {
        for _ in 0..500 {
            let hull_of = |m: usize| {
                let ps: Vec<Point> = (0..m).map(|_| pt(6)).collect();
                convex_hull(&ps).into_iter().map(|i| ps[i]).collect::<Vec<Point>>()
            };
            let (a, b) = (hull_of(1 + rng(7) as usize), hull_of(1 + rng(7) as usize));
            let sum = minkowski_sum(&a, &b);
            let all: Vec<Point> = a.iter().flat_map(|&p| b.iter().map(move |&q| p + q)).collect();
            let want: Vec<Point> = convex_hull(&all).into_iter().map(|i| all[i]).collect();
            let norm = |mut v: Vec<Point>| {
                let k = (0..v.len()).min_by_key(|&i| v[i]).unwrap();
                v.rotate_left(k);
                v
            };
            assert_eq!(norm(sum), norm(want));

            // ピックの定理: 凸多角形で、内部・周上の格子点を素朴に数える
            if a.len() >= 3 {
                let (area2, inner, bd) = pick_formula(&a);
                let (mut ci, mut cb) = (0, 0);
                for x in -6..=6 {
                    for y in -6..=6 {
                        let p = Point::new(x, y);
                        let ds: Vec<i64> = (0..a.len())
                            .map(|i| (a[(i + 1) % a.len()] - a[i]).det(p - a[i]))
                            .collect();
                        if ds.iter().all(|&d| d > 0) {
                            ci += 1;
                        } else if ds.iter().all(|&d| d >= 0) {
                            cb += 1;
                        }
                    }
                }
                assert_eq!((inner, bd), (ci, cb));
                assert_eq!(area2, 2 * inner + bd - 2);
            }

            let n = 1 + rng(9) as usize;
            let xy: Vec<(i64, i64)> = (0..n).map(|_| (rnd(-8, 9), rnd(-8, 9))).collect();
            let es = manhattan_mst(&xy);
            assert_eq!(es.len(), n - 1);
            let dist = |i: usize, j: usize| (xy[i].0 - xy[j].0).abs() + (xy[i].1 - xy[j].1).abs();
            assert!(es.iter().all(|&(i, j, c)| dist(i, j) == c));
            // 素朴な Prim
            let mut used = vec![false; n];
            let mut d = vec![i64::MAX; n];
            d[0] = 0;
            let mut total = 0;
            for _ in 0..n {
                let v = (0..n).filter(|&v| !used[v]).min_by_key(|&v| d[v]).unwrap();
                used[v] = true;
                total += d[v];
                for u in 0..n {
                    if !used[u] {
                        d[u] = d[u].min(dist(u, v));
                    }
                }
            }
            assert_eq!(es.iter().map(|e| e.2).sum::<i64>(), total);
            let mut uf = ac_library::Dsu::new(n);
            es.iter().for_each(|&(i, j, _)| {
                uf.merge(i, j);
            });
            assert_eq!(uf.size(0), n);
        }
    }
}
