//! 移植元: https://maspypy.github.io/library/geo/polygon_triangulation.hpp
//!         https://maspypy.github.io/library/random/random_polygon.hpp

use super::basic::{Point, convex_hull};
use super::line::{Segment, ccw, count_cross};
use super::misc2::CountPointsInTriangles;
use crate::ds::splay::SplayTree;
use crate::graph::misc7::PlanarGraph;
use crate::random::rng;
use ac_library::{MapMonoid, Monoid};
use std::collections::BTreeSet;
use std::convert::Infallible;

// region: RandomPolygon requires=CountPointsInTriangles,ConvexHull,CrossPoint
/// 頂点数 `n` の単純多角形(辺が交わらない)を乱数で作る。座標は絶対値 `xy_abs_max` 以下の整数。
/// 反時計回りで、隣り合う 3 頂点は一直線に並ばない。テストの入力づくり用。
/// 凸包から始めて、残りの点を「辺に差し込んでも交わらない」場所へ 1 つずつ入れる。
pub fn random_polygon(n: usize, xy_abs_max: i64) -> Vec<Point> {
    let m = xy_abs_max;
    let rnd = || Point::new(rng(2 * m as u64 + 1) as i64 - m, rng(2 * m as u64 + 1) as i64 - m);
    if n <= 2 {
        loop {
            let a: Vec<Point> = (0..n).map(|_| rnd()).collect();
            if n < 2 || a[0] != a[1] {
                return a;
            }
        }
    }
    let trial = || -> Option<Vec<Point>> {
        let mut s = BTreeSet::new();
        while s.len() < n {
            s.insert(rnd());
        }
        let point: Vec<Point> = s.into_iter().collect();
        let strict = convex_hull(&point);
        if strict.len() < 3 {
            return None;
        }
        // 凸包の辺の上にある点も、最初から周に入れておく
        let mut hull = vec![];
        for k in 0..strict.len() {
            let (a, b) = (point[strict[k]], point[strict[(k + 1) % strict.len()]]);
            let mut on: Vec<usize> = (0..n)
                .filter(|&c| point[c] != b && (b - a).det(point[c] - a) == 0)
                .collect();
            on.sort_by_key(|&c| (b - a).dot(point[c] - a));
            hull.extend(on);
        }
        let ct = CountPointsInTriangles::new(&point, &point);
        let mut done = vec![false; n];
        for &i in &hull {
            done[i] = true;
        }
        let mut other: Vec<usize> = (0..n).filter(|&i| !done[i]).collect();
        let mut fail = 0;
        while !other.is_empty() {
            if fail > 1000 {
                return None;
            }
            fail += 1;
            let (i, j) = (rng(hull.len() as u64) as usize, rng(other.len() as u64) as usize);
            let last = other.len() - 1;
            other.swap(j, last);
            let (a, b, c) = (hull[i], hull[(i + 1) % hull.len()], other[last]);
            if (point[b] - point[a]).det(point[c] - point[a]) < 0 {
                continue;
            }
            if ct.count3(a, b, c) > 0 || ct.count2(a, c) + ct.count2(b, c) > 0 {
                continue;
            }
            let crosses = [a, b].iter().any(|&v| {
                let s1 = Segment::new(point[v], point[c]);
                (0..hull.len()).any(|k| {
                    count_cross(
                        &s1,
                        &Segment::new(point[hull[k]], point[hull[(k + 1) % hull.len()]]),
                        false,
                    ) > 0
                })
            });
            if crosses {
                continue;
            }
            fail = 0;
            hull.insert(i + 1, other.pop().unwrap());
        }
        let res: Vec<Point> = hull.iter().map(|&i| point[i]).collect();
        let straight = (0..n).any(|i| (res[(i + 2) % n] - res[i]).det(res[(i + 1) % n] - res[i]) == 0);
        if straight { None } else { Some(res) }
    };
    loop {
        if let Some(mut ans) = trial() {
            ans.rotate_left(rng(n as u64) as usize);
            return ans;
        }
    }
}
// endregion

// region: PolygonTriangulation requires=PlanarGraph,SplayTree,Line
/// x 座標について単調な多角形(反時計回り)の三角形分割。三角形を頂点の添字 3 つ(反時計回り)で返す。
/// 辞書順で最小の頂点から最大の頂点まで、上側も下側も辞書順に単調であること。O(n log n)(並べ替えのぶん)。
pub fn monotone_polygon_triangulation(point: &[Point]) -> Vec<(usize, usize, usize)> {
    let big = point.len();
    let rot = (0..big).min_by_key(|&i| point[i]).unwrap();
    let pt: Vec<Point> = (0..big).map(|i| point[(i + rot) % big]).collect();
    let n = (0..big).max_by_key(|&i| pt[i]).unwrap();
    assert!((0..n).all(|i| pt[i] < pt[i + 1]) && (n..big).all(|i| pt[(i + 1) % big] < pt[i]));
    let mut res = vec![];
    // 0 なら下側の鎖、1 なら上側の鎖
    let side = |i: usize| (i >= n) as u8;
    let mut order: Vec<usize> = (0..big).collect();
    order.sort_by_key(|&i| pt[i]);
    let mut stack = vec![order[0], order[1]];
    let mut s = side(order[1]);
    for &v in &order[2..big - 1] {
        let t = side(v);
        if s == t {
            // 同じ鎖の上を進む間は、凸になっている角を切り落とす
            let want = if s == 0 { 1 } else { -1 };
            while stack.len() >= 2 && ccw(pt[stack[stack.len() - 2]], pt[stack[stack.len() - 1]], pt[v]) == want {
                let (a, b) = (stack[stack.len() - 2], stack[stack.len() - 1]);
                res.push(if s == 0 { (a, b, v) } else { (a, v, b) });
                stack.pop();
            }
            stack.push(v);
        } else {
            // 反対の鎖の頂点からは、積んである頂点が全部見える
            for w in stack.windows(2) {
                res.push(if s == 0 { (w[0], w[1], v) } else { (w[0], v, w[1]) });
            }
            stack = vec![*stack.last().unwrap(), v];
            s = t;
        }
    }
    for w in stack.windows(2) {
        res.push(if s == 0 { (w[0], w[1], n) } else { (w[0], n, w[1]) });
    }
    res.into_iter()
        .map(|(a, b, c)| ((a + rot) % big, (b + rot) % big, (c + rot) % big))
        .collect()
}

// 走査線が横切っている辺を下から順に並べておく splay 木の型(積は使わない)
struct PolygonEdgeList(Infallible);
impl Monoid for PolygonEdgeList {
    type S = usize;
    fn identity() -> usize {
        usize::MAX
    }
    fn binary_operation(a: &usize, b: &usize) -> usize {
        *a.min(b)
    }
}
impl MapMonoid for PolygonEdgeList {
    type M = PolygonEdgeList;
    type F = ();
    fn identity_map() {}
    fn mapping(_: &(), x: &usize) -> usize {
        *x
    }
    fn composition(_: &(), _: &()) {}
}

/// 単純多角形(反時計回り、辺が交わらない)の三角形分割。三角形を頂点の添字 3 つ(反時計回り)で返す。
/// 走査線で対角線を引いて x 単調な多角形に分け、それぞれを三角形に分ける。O(n log n)。
pub fn polygon_triangulation(point: &[Point]) -> Vec<(usize, usize, usize)> {
    #[derive(Clone, Copy, PartialEq)]
    enum VType {
        Merge,
        Split,
        Start,
        End,
        Upper,
        Lower,
    }
    let n = point.len();
    assert!(n >= 3);
    let pre = |i: usize| if i > 0 { i - 1 } else { n - 1 };
    let nxt = |i: usize| if i < n - 1 { i + 1 } else { 0 };
    let vtype = |i: usize| {
        let (l, r) = (pre(i), nxt(i));
        let (p, pl, pr) = (point[i], point[l], point[r]);
        if p < pl && p < pr {
            if ccw(pl, p, pr) == 1 {
                VType::Start
            } else {
                VType::Split
            }
        } else if pl < p && pr < p {
            if ccw(pl, p, pr) == 1 { VType::End } else { VType::Merge }
        } else if pl < p {
            VType::Lower
        } else {
            VType::Upper
        }
    };
    // 辺 k は頂点 k から次の頂点へ。splay 木のノード k がそのまま辺 k を表す
    let mut st = SplayTree::<PolygonEdgeList, false>::new();
    for i in 0..n {
        st.new_node(i);
    }
    let mut root: Option<u32> = None;
    let mut helper: Vec<Option<usize>> = vec![None; n];
    let mut merged = vec![false; n];
    let mut g = PlanarGraph::new(point.to_vec());
    for i in 0..n {
        g.add(i, nxt(i));
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| point[i]);
    for &i in &order {
        let t = vtype(i);
        // helper が合流点(Merge)のままなら、そこへ対角線を引く
        let mut fix_up = |v: usize, e: usize, g: &mut PlanarGraph| {
            let w = helper[e].unwrap();
            if vtype(w) == VType::Merge && !merged[w] {
                merged[w] = true;
                g.add(v, w);
            }
        };
        // 点より下にある辺と、上にある辺に分ける
        let below = |k: &usize| ccw(point[*k], point[nxt(*k)], point[i]) == -1;
        match t {
            VType::Merge | VType::End | VType::Upper => {
                // 辺 i を取り除く
                st.splay(i as u32, true);
                let k = st.left_size(i as u32);
                let (l, _, mut r) = st.split3(Some(i as u32), k, k + 1);
                fix_up(i, i, &mut g);
                if t == VType::Merge {
                    let j = st.get(&mut r, 0);
                    fix_up(i, j, &mut g);
                    helper[j] = Some(i);
                    root = st.merge(l, r);
                } else if t == VType::End {
                    root = st.merge(l, r);
                } else {
                    root = st.merge3(l, Some(pre(i) as u32), r);
                    helper[pre(i)] = Some(i);
                }
            }
            VType::Split | VType::Start => {
                let (l, mut r) = st.split_max_right(root, below);
                if t == VType::Split {
                    let j = st.get(&mut r, 0);
                    let w = helper[j].unwrap();
                    merged[w] = true;
                    g.add(i, w);
                    helper[j] = Some(i);
                }
                helper[pre(i)] = Some(i);
                root = st.merge3(l, Some(pre(i) as u32), r);
            }
            VType::Lower => {
                let (l, mut r) = st.split_max_right(root, below);
                let j = st.get(&mut r, 0);
                root = st.merge(l, r);
                fix_up(i, j, &mut g);
                helper[j] = Some(i);
            }
        }
    }
    g.build();
    let mut ans = vec![];
    for f in 1..g.nf {
        let (mut vs, _) = g.get_face_data(f);
        vs.pop();
        let sub: Vec<Point> = vs.iter().map(|&v| point[v]).collect();
        for (a, b, c) in monotone_polygon_triangulation(&sub) {
            ans.push((vs[a], vs[b], vs[c]));
        }
    }
    ans
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geo::basic::{Inside, area2, inside_polygon};

    #[test]
    fn random_polygon_is_simple() {
        for iter in 0..300 {
            let n = 1 + iter % 25;
            let p = random_polygon(n, 6);
            assert_eq!(p.len(), n);
            if n < 3 {
                continue;
            }
            assert!(area2(&p) > 0, "{p:?}");
            for i in 0..n {
                assert!((p[(i + 1) % n] - p[i]).det(p[(i + 2) % n] - p[i]) != 0);
                for j in 0..i {
                    let (s1, s2) = (Segment::new(p[i], p[(i + 1) % n]), Segment::new(p[j], p[(j + 1) % n]));
                    let adjacent = (i + 1) % n == j || (j + 1) % n == i;
                    assert_eq!(count_cross(&s1, &s2, true), adjacent as u8, "{p:?} {i} {j}");
                }
            }
        }
    }

    #[test]
    fn triangulation_is_valid() {
        for iter in 0..2000 {
            let n = 3 + iter % 30;
            let p = random_polygon(n, if iter % 2 == 0 { 5 } else { 30 });
            let tri = polygon_triangulation(&p);
            assert_eq!(tri.len(), n - 2, "{p:?}");
            let dbl: Vec<Point> = p.iter().map(|q| Point::new(2 * q.x, 2 * q.y)).collect();
            let mut sum = 0;
            for &(a, b, c) in &tri {
                let ar = (p[b] - p[a]).det(p[c] - p[a]);
                assert!(ar > 0, "{p:?} {a} {b} {c}");
                sum += ar;
                for (u, v) in [(a, b), (b, c), (c, a)] {
                    assert!(inside_polygon(&dbl, p[u] + p[v]) != Inside::Out, "{p:?} {u} {v}");
                    for i in 0..n {
                        let cross = count_cross(&Segment::new(p[u], p[v]), &Segment::new(p[i], p[(i + 1) % n]), false);
                        let same = (u == i && v == (i + 1) % n) || (v == i && u == (i + 1) % n);
                        assert_eq!(cross, if same { 2 } else { 0 }, "{p:?} {u} {v}");
                    }
                }
            }
            assert_eq!(sum, area2(&p), "{p:?}");
        }
    }
}
