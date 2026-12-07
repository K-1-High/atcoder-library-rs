//! 移植元: https://maspypy.github.io/library/geo3d/base.hpp
//!         https://maspypy.github.io/library/geo3d/cross_point.hpp

use std::ops::{Add, Neg, Sub};

// region: Geo3d
/// 整数座標の 3 次元の点(ベクトル)。外積の成分は座標の 2 乗の大きさになる。
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Point3d {
    pub x: i64,
    pub y: i64,
    pub z: i64,
}

impl Point3d {
    pub fn new(x: i64, y: i64, z: i64) -> Self {
        Self { x, y, z }
    }
    pub fn dot(self, o: Self) -> i64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    pub fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }
    pub fn norm(self) -> f64 {
        (self.dot(self) as f64).sqrt()
    }
    pub fn scale(self, t: i64) -> Self {
        Self::new(self.x * t, self.y * t, self.z * t)
    }
    /// 向きが同じか逆か(零ベクトルはどれとも平行)。
    pub fn is_parallel(self, o: Self) -> bool {
        self.cross(o) == Self::default()
    }
}

impl Add for Point3d {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }
}

impl Sub for Point3d {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }
}

impl Neg for Point3d {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

/// 3 次元の直線 a + t d。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Line3d {
    pub a: Point3d,
    pub d: Point3d,
}

impl Line3d {
    /// 異なる 2 点を通る直線。
    pub fn new(a: Point3d, b: Point3d) -> Self {
        assert!(a != b);
        Self { a, d: b - a }
    }
    pub fn is_parallel(&self, o: &Line3d) -> bool {
        self.d.is_parallel(o.d)
    }
    /// 点が直線の上にあるか。
    pub fn contain(&self, p: Point3d) -> bool {
        (p - self.a).is_parallel(self.d)
    }
}

/// 平面 a x + b y + c z = d((a, b, c) が法線)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plane {
    pub normal: Point3d,
    pub d: i64,
}

impl Plane {
    /// 一直線上にない 3 点を通る平面。法線は (B - A) × (C - A)。
    pub fn new(a: Point3d, b: Point3d, c: Point3d) -> Self {
        let normal = (b - a).cross(c - a);
        Self {
            normal,
            d: normal.dot(a),
        }
    }

    /// 点が法線の側にあれば 1、反対側なら -1、平面の上なら 0。
    pub fn side(&self, p: Point3d) -> i64 {
        (self.normal.dot(p) - self.d).signum()
    }

    /// 直線との交点。直線が平面と平行でないこと。
    pub fn cross_point(&self, l: &Line3d) -> [f64; 3] {
        let (x, y) = (self.normal.dot(l.a), self.normal.dot(l.d));
        assert!(y != 0);
        let t = (self.d - x) as f64 / y as f64;
        [
            l.a.x as f64 + t * l.d.x as f64,
            l.a.y as f64 + t * l.d.y as f64,
            l.a.z as f64 + t * l.d.z as f64,
        ]
    }
}

/// 2 直線の共通点の数。0 = 無い(平行かねじれ)、1 = ちょうど 1 点、2 = 同じ直線。整数で厳密に判定する。
pub fn count_cross_3d(l1: &Line3d, l2: &Line3d) -> u8 {
    if l1.is_parallel(l2) {
        return if l1.contain(l2.a) { 2 } else { 0 };
    }
    ((l1.a - l2.a).dot(l1.d.cross(l2.d)) == 0) as u8
}

/// 2 直線の交点。`count_cross_3d` が 1 のときだけ呼ぶこと。
pub fn cross_point_3d(l1: &Line3d, l2: &Line3d) -> [f64; 3] {
    let (d1, d2, a) = (l1.d, l2.d, l2.a - l1.a);
    // 3 つの座標平面のうち、射影しても平行にならないものを使う
    let proj = [
        (d1.x, d1.y, d2.x, d2.y, a.x, a.y),
        (d1.y, d1.z, d2.y, d2.z, a.y, a.z),
        (d1.z, d1.x, d2.z, d2.x, a.z, a.x),
    ];
    let (_, _, x2, y2, ax, ay, det) = proj
        .iter()
        .map(|&(x1, y1, x2, y2, ax, ay)| (x1, y1, x2, y2, ax, ay, x1 * y2 - y1 * x2))
        .find(|t| t.6 != 0)
        .expect("lines are not parallel");
    let t = (ax * y2 - ay * x2) as f64 / det as f64;
    [
        l1.a.x as f64 + t * d1.x as f64,
        l1.a.y as f64 + t * d1.y as f64,
        l1.a.z as f64 + t * d1.z as f64,
    ]
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    fn pt(r: i64) -> Point3d {
        let f = || rng(2 * r as u64 + 1) as i64 - r;
        Point3d::new(f(), f(), f())
    }

    fn on_line(l: &Line3d, p: [f64; 3]) -> bool {
        let v = [p[0] - l.a.x as f64, p[1] - l.a.y as f64, p[2] - l.a.z as f64];
        let d = [l.d.x as f64, l.d.y as f64, l.d.z as f64];
        let c = [
            v[1] * d[2] - v[2] * d[1],
            v[2] * d[0] - v[0] * d[2],
            v[0] * d[1] - v[1] * d[0],
        ];
        c.iter().all(|x| x.abs() < 1e-7)
    }

    #[test]
    fn lines_and_planes() {
        let (mut seen1, mut seen2) = (0, 0);
        for _ in 0..200000 {
            let r = 1 + rng(4) as i64;
            let (a, b, c, d) = (pt(r), pt(r), pt(r), pt(r));
            if a == b || c == d {
                continue;
            }
            let (l1, l2) = (Line3d::new(a, b), Line3d::new(c, d));
            assert!(l1.contain(a) && l1.contain(b) && l1.contain(a + l1.d.scale(3)));
            let cnt = count_cross_3d(&l1, &l2);
            // 愚直: 4 点が同一平面にあり、平行でなければ交わる
            let coplanar = (b - a).cross(c - a).dot(d - a) == 0;
            let parallel = (b - a).cross(d - c) == Point3d::default();
            let want = if parallel {
                if (c - a).cross(b - a) == Point3d::default() {
                    2
                } else {
                    0
                }
            } else {
                coplanar as u8
            };
            assert_eq!(cnt, want, "{a:?} {b:?} {c:?} {d:?}");
            if cnt == 1 {
                seen1 += 1;
                let p = cross_point_3d(&l1, &l2);
                assert!(on_line(&l1, p) && on_line(&l2, p), "{a:?} {b:?} {c:?} {d:?} {p:?}");
            }
            let e = pt(r);
            if (b - a).cross(c - a) != Point3d::default() {
                let pl = Plane::new(a, b, c);
                assert_eq!((pl.side(a), pl.side(b), pl.side(c)), (0, 0, 0));
                assert_eq!(pl.side(e), (b - a).cross(c - a).dot(e - a).signum());
                let l = Line3d::new(d, if e == d { d + Point3d::new(1, 2, 3) } else { e });
                if pl.normal.dot(l.d) != 0 {
                    seen2 += 1;
                    let p = pl.cross_point(&l);
                    let v =
                        pl.normal.x as f64 * p[0] + pl.normal.y as f64 * p[1] + pl.normal.z as f64 * p[2] - pl.d as f64;
                    assert!(v.abs() < 1e-6 && on_line(&l, p));
                }
            }
        }
        assert!(seen1 > 100 && seen2 > 100);
    }
}
