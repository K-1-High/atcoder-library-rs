//! 移植元: https://maspypy.github.io/library/geo/base.hpp ほか
//! (convex_hull, angle_sort, polygon, inside_polygon, closest_pair)

use crate::random::rng;
use rustc_hash::FxHashMap;
use std::ops::{Add, Sub};

// region: Point
/// 整数座標の点(ベクトル)。外積・内積は i64 なので、座標は 3e9 程度まで。
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Point {
    pub x: i64,
    pub y: i64,
}

impl Point {
    pub fn new(x: i64, y: i64) -> Self {
        Self { x, y }
    }
    pub fn dot(self, o: Point) -> i64 {
        self.x * o.x + self.y * o.y
    }
    /// 外積。o が self の左側(反時計回り)なら正。
    pub fn det(self, o: Point) -> i64 {
        self.x * o.y - self.y * o.x
    }
    pub fn norm2(self) -> i64 {
        self.dot(self)
    }
    /// 距離の 2 乗を i128 で返す。座標が 3e9 を超えて `norm2` があふれるときに使う(座標は 1e18 まで)。
    pub fn norm2_i128(self) -> i128 {
        (self.x as i128) * (self.x as i128) + (self.y as i128) * (self.y as i128)
    }
}

impl Add for Point {
    type Output = Point;
    fn add(self, o: Point) -> Point {
        Point::new(self.x + o.x, self.y + o.y)
    }
}

impl Sub for Point {
    type Output = Point;
    fn sub(self, o: Point) -> Point {
        Point::new(self.x - o.x, self.y - o.y)
    }
}
// endregion

// region: ConvexHull requires=Point
/// 凸包の頂点の添字を反時計回りに(辺上の点は含めない)。Andrew の単調連鎖法 O(n log n)。
/// 先頭は (x, y) が辞書順最小の点。同じ点は1つにまとめる。
pub fn convex_hull(p: &[Point]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..p.len()).collect();
    idx.sort_by_key(|&i| p[i]);
    idx.dedup_by_key(|i| p[*i]);
    if idx.len() <= 2 {
        return idx;
    }
    let mut hull: Vec<usize> = vec![];
    for pass in 0..2 {
        let start = hull.len();
        let it: Box<dyn Iterator<Item = &usize>> = if pass == 0 {
            Box::new(idx.iter())
        } else {
            Box::new(idx.iter().rev())
        };
        for &k in it {
            while hull.len() >= start + 2 {
                let (i, j) = (hull[hull.len() - 2], hull[hull.len() - 1]);
                if (p[j] - p[i]).det(p[k] - p[i]) > 0 {
                    break;
                }
                hull.pop();
            }
            hull.push(k);
        }
        hull.pop();
    }
    hull
}
// endregion

// region: AngleSort requires=Point
/// 偏角の比較。(-π, π] の順(x 軸の負の向きが最後)。原点は角度 0 と同じ扱い。
pub fn angle_cmp(a: Point, b: Point) -> std::cmp::Ordering {
    // 下半分(y < 0)、x 軸の正の側(と原点)、上半分と x 軸の負の側、の順
    let half = |p: Point| {
        if p.y < 0 {
            0
        } else if p.y == 0 && p.x >= 0 {
            1
        } else {
            2
        }
    };
    half(a).cmp(&half(b)).then_with(|| 0.cmp(&a.det(b)))
}

/// 偏角で並べた添字。
pub fn angle_sort(p: &[Point]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..p.len()).collect();
    idx.sort_by(|&i, &j| angle_cmp(p[i], p[j]));
    idx
}
// endregion

// region: Polygon requires=Point
/// 多角形の面積の 2 倍(頂点を反時計回りに並べると正)。
pub fn area2(poly: &[Point]) -> i64 {
    let n = poly.len();
    (0..n).map(|i| poly[i].det(poly[(i + 1) % n])).sum()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Inside {
    In,
    On,
    Out,
}

/// 点 q が単純多角形の内側・辺上・外側のどれか。q から右へ伸ばした半直線と辺の交差の偶奇で判定。O(n)。
pub fn inside_polygon(poly: &[Point], q: Point) -> Inside {
    let n = poly.len();
    let mut cross = false;
    for i in 0..n {
        let (mut a, mut b) = (poly[i] - q, poly[(i + 1) % n] - q);
        if a.det(b) == 0 && a.dot(b) <= 0 {
            return Inside::On;
        }
        if a.y > b.y {
            std::mem::swap(&mut a, &mut b);
        }
        if a.y <= 0 && 0 < b.y && a.det(b) > 0 {
            cross = !cross;
        }
    }
    if cross { Inside::In } else { Inside::Out }
}
// endregion

// region: ClosestPair requires=Point,Rng
/// 最も近い2点の添字(乱択で期待 O(n))。点を無作為な順に足しながら、今の最短距離 w を幅とする
/// 格子のハッシュ表(`FxHashMap`)に入れ、新しい点は周り 3×3 マスだけ調べる。最短距離が縮んだら表を作り直す。
pub fn closest_pair(points: &[Point]) -> (usize, usize) {
    let n = points.len();
    assert!(n >= 2);
    // Fisher-Yates
    let mut ord: Vec<usize> = (0..n).collect();
    for i in 0..n {
        let j = rng(i as u64 + 1) as usize;
        ord.swap(i, j);
    }
    let p: Vec<Point> = ord.iter().map(|&i| points[i]).collect();
    let calc = |i: usize, j: usize| (p[j] - p[i]).norm2();
    let mut best = calc(0, 1);
    let mut res = (0, 1);
    if best == 0 {
        return (ord[0], ord[1]);
    }
    let mut w = best.isqrt();
    // マスごとの点を、表(マス -> 先頭の点 + 1)と nxt のリストで持つ
    let mut mp: FxHashMap<(i64, i64), u32> = FxHashMap::default();
    mp.reserve(n);
    let mut nxt = vec![0u32; n];
    let insert = |mp: &mut FxHashMap<(i64, i64), u32>, nxt: &mut [u32], i: usize, w: i64| {
        let e = mp.entry((p[i].x / w, p[i].y / w)).or_insert(0);
        nxt[i] = *e;
        *e = i as u32 + 1;
    };
    insert(&mut mp, &mut nxt, 0, w);
    insert(&mut mp, &mut nxt, 1, w);
    for i in 2..n {
        let (a, b) = (p[i].x / w, p[i].y / w);
        let mut upd = false;
        for dx in -1..=1 {
            for dy in -1..=1 {
                let mut j = mp.get(&(a + dx, b + dy)).copied().unwrap_or(0);
                while j != 0 {
                    let d = calc(i, j as usize - 1);
                    if d < best {
                        (best, res, upd) = (d, (i, j as usize - 1), true);
                    }
                    j = nxt[j as usize - 1];
                }
            }
        }
        if upd {
            if best == 0 {
                break;
            }
            w = best.isqrt();
            mp.clear();
            for j in 0..i {
                insert(&mut mp, &mut nxt, j, w);
            }
        }
        insert(&mut mp, &mut nxt, i, w);
    }
    (ord[res.0], ord[res.1])
}

/// 最も近い2点の添字(分割統治で決定的に O(n log n))。
pub fn closest_pair_dc(points: &[Point]) -> (usize, usize) {
    let n = points.len();
    assert!(n >= 2);
    let mut ord: Vec<usize> = (0..n).collect();
    ord.sort_by_key(|&i| points[i]);
    let p: Vec<Point> = ord.iter().map(|&i| points[i]).collect();
    let mut best = (p[0] - p[1]).norm2();
    let mut pair = (0, 1);
    // [l, r) を y の順に並べた添字を返しながら、境界 x = p[m].x の近くの点どうしを調べる
    fn rec(p: &[Point], l: usize, r: usize, best: &mut i64, pair: &mut (usize, usize)) -> Vec<usize> {
        if r == l + 1 {
            return vec![l];
        }
        let m = (l + r) / 2;
        let (i0, i1) = (rec(p, l, m, best, pair), rec(p, m, r, best, pair));
        let mut merged = Vec::with_capacity(r - l);
        let mut near: Vec<usize> = vec![];
        let (mut a, mut b) = (0, 0);
        for _ in l..r {
            let idx = if a == i0.len() || (b < i1.len() && p[i0[a]].y >= p[i1[b]].y) {
                b += 1;
                i1[b - 1]
            } else {
                a += 1;
                i0[a - 1]
            };
            merged.push(idx);
            let dx = p[m].x - p[idx].x;
            if dx * dx > *best {
                continue;
            }
            for &j in near.iter().rev() {
                let dy = p[idx].y - p[j].y;
                if *best == 0 || dy * dy > *best {
                    break;
                }
                let d = (p[idx] - p[j]).norm2();
                if d < *best {
                    *best = d;
                    *pair = (idx, j);
                }
            }
            near.push(idx);
        }
        merged
    }
    rec(&p, 0, n, &mut best, &mut pair);
    (ord[pair.0], ord[pair.1])
}
// endregion

// region: ConvexHullWithArea requires=ConvexHull,Polygon
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    fn rp(r: u64) -> Point {
        Point::new(rng(2 * r + 1) as i64 - r as i64, rng(2 * r + 1) as i64 - r as i64)
    }

    #[test]
    fn naive() {
        for _ in 0..300 {
            let n = 2 + rng(15) as usize;
            let p: Vec<Point> = (0..n).map(|_| rp(5)).collect();
            // 凸包: 全点が各辺の左側(または辺上)にあり、頂点は狭義に凸
            let h = convex_hull(&p);
            let m = h.len();
            if m >= 3 {
                for i in 0..m {
                    let (a, b, c) = (p[h[i]], p[h[(i + 1) % m]], p[h[(i + 2) % m]]);
                    assert!((b - a).det(c - a) > 0);
                    assert!(p.iter().all(|&q| (b - a).det(q - a) >= 0));
                }
            }
            // 凸包の面積と、各点の内外判定
            if m >= 3 {
                let poly: Vec<Point> = h.iter().map(|&i| p[i]).collect();
                assert!(area2(&poly) > 0);
                for &q in &p {
                    assert_ne!(inside_polygon(&poly, q), Inside::Out);
                }
                for &v in &poly {
                    assert_eq!(inside_polygon(&poly, v), Inside::On);
                }
            }
            // 最近点対
            let best = (0..n)
                .flat_map(|a| (a + 1..n).map(move |b| (a, b)))
                .map(|(a, b)| (p[a] - p[b]).norm2())
                .min()
                .unwrap();
            for (i, j) in [closest_pair(&p), closest_pair_dc(&p)] {
                assert!(i != j);
                assert_eq!((p[i] - p[j]).norm2(), best);
            }
            let far: Vec<Point> = (0..n).map(|_| rp(1_000_000_000)).collect();
            let fb = (0..n)
                .flat_map(|a| (a + 1..n).map(move |b| (a, b)))
                .map(|(a, b)| (far[a] - far[b]).norm2())
                .min()
                .unwrap();
            for (i, j) in [closest_pair(&far), closest_pair_dc(&far)] {
                assert_eq!((far[i] - far[j]).norm2(), fb);
            }
            // 偏角ソート: atan2 と同じ順(原点は除く)
            let q: Vec<Point> = p.iter().copied().filter(|v| *v != Point::new(0, 0)).collect();
            let o = angle_sort(&q);
            let ang = |v: Point| (v.y as f64).atan2(v.x as f64);
            assert!(o.windows(2).all(|w| ang(q[w[0]]) <= ang(q[w[1]]) + 1e-12));
        }
        // 正方形の内外
        let sq = [Point::new(0, 0), Point::new(4, 0), Point::new(4, 4), Point::new(0, 4)];
        assert_eq!(inside_polygon(&sq, Point::new(2, 2)), Inside::In);
        assert_eq!(inside_polygon(&sq, Point::new(4, 2)), Inside::On);
        assert_eq!(inside_polygon(&sq, Point::new(5, 2)), Inside::Out);
    }
}
