//! 移植元: https://maspypy.github.io/library/geo/delaunay_triangulation.hpp
//!         https://maspypy.github.io/library/geo/delaunay_triangulation_of_convex_polygon.hpp

use super::basic::Point;
use super::line::outcircle_side;
use crate::ds::fastset::FastSet;
use crate::random::rng;
use ac_library::Dsu;

// region: Delaunay requires=Point
// quad-edge 構造。辺 1 本につき、向きつきの辺 2 本と、それと直交する双対の辺 2 本を 4 個続きで持つ
struct QuadEdges<'a> {
    p: &'a [Point],
    // 始点(双対の辺は使わないので usize::MAX)
    origin: Vec<usize>,
    rot: Vec<usize>,
    onext: Vec<usize>,
    free: Vec<usize>,
}

impl QuadEdges<'_> {
    fn rev(&self, e: usize) -> usize {
        self.rot[self.rot[e]]
    }
    fn lnext(&self, e: usize) -> usize {
        self.rot[self.onext[self.rev(self.rot[e])]]
    }
    fn oprev(&self, e: usize) -> usize {
        self.rot[self.onext[self.rot[e]]]
    }
    fn dest(&self, e: usize) -> usize {
        self.origin[self.rev(e)]
    }

    fn make_edge(&mut self, from: usize, to: usize) -> usize {
        let k = self.free.pop().unwrap_or_else(|| {
            let k = self.origin.len();
            self.origin.resize(k + 4, 0);
            self.rot.resize(k + 4, 0);
            self.onext.resize(k + 4, 0);
            k
        });
        self.origin[k..k + 4].copy_from_slice(&[from, to, usize::MAX, usize::MAX]);
        self.rot[k..k + 4].copy_from_slice(&[k + 2, k + 3, k + 1, k]);
        self.onext[k..k + 4].copy_from_slice(&[k, k + 1, k + 3, k + 2]);
        k
    }

    fn splice(&mut self, a: usize, b: usize) {
        let (i, j) = (self.rot[self.onext[a]], self.rot[self.onext[b]]);
        self.onext.swap(i, j);
        self.onext.swap(a, b);
    }

    fn delete_edge(&mut self, e: usize) {
        self.splice(e, self.oprev(e));
        let r = self.rev(e);
        self.splice(r, self.oprev(r));
        self.free.push(e & !3);
    }

    fn connect(&mut self, a: usize, b: usize) -> usize {
        let e = self.make_edge(self.dest(a), self.origin[b]);
        self.splice(e, self.lnext(a));
        self.splice(self.rev(e), b);
        e
    }

    // 点 q から見た a → b の向き
    fn cross(&self, q: usize, a: usize, b: usize) -> i64 {
        (self.p[a] - self.p[q]).det(self.p[b] - self.p[q])
    }
    fn left_of(&self, q: usize, e: usize) -> bool {
        self.cross(q, self.origin[e], self.dest(e)) > 0
    }
    fn right_of(&self, q: usize, e: usize) -> bool {
        self.cross(q, self.origin[e], self.dest(e)) < 0
    }

    // d が三角形 abc(反時計回り)の外接円の内側にあるか
    fn in_circle(&self, a: usize, b: usize, c: usize, d: usize) -> bool {
        let row = |i: usize| {
            let (x, y) = (self.p[i].x as i128, self.p[i].y as i128);
            [x, y, x * x + y * y]
        };
        let det3 = |a: [i128; 3], b: [i128; 3], c: [i128; 3]| {
            a[0] * (b[1] * c[2] - c[1] * b[2]) - a[1] * (b[0] * c[2] - c[0] * b[2]) + a[2] * (b[0] * c[1] - c[0] * b[1])
        };
        let (a, b, c, d) = (row(a), row(b), row(c), row(d));
        -det3(b, c, d) + det3(a, c, d) - det3(a, b, d) + det3(a, b, c) > 0
    }

    // 点 l..=r の三角形分割を作り、凸包の辺 2 本(左端から反時計回りに出る辺、右端から時計回りに出る辺)を返す
    fn build(&mut self, l: usize, r: usize) -> (usize, usize) {
        if r - l + 1 == 2 {
            let res = self.make_edge(l, r);
            return (res, self.rev(res));
        }
        if r - l + 1 == 3 {
            let (a, b) = (self.make_edge(l, l + 1), self.make_edge(l + 1, r));
            self.splice(self.rev(a), b);
            let sg = self.cross(l, l + 1, r).signum();
            if sg == 0 {
                return (a, self.rev(b));
            }
            let c = self.connect(b, a);
            return if sg == 1 { (a, self.rev(b)) } else { (self.rev(c), c) };
        }
        let mid = (l + r) / 2;
        let (mut ldo, mut ldi) = self.build(l, mid);
        let (mut rdi, mut rdo) = self.build(mid + 1, r);
        // 左右の凸包の下側の共通接線
        loop {
            if self.left_of(self.origin[rdi], ldi) {
                ldi = self.lnext(ldi);
            } else if self.right_of(self.origin[ldi], rdi) {
                rdi = self.onext[self.rev(rdi)];
            } else {
                break;
            }
        }
        let mut basel = self.connect(self.rev(rdi), ldi);
        if self.origin[ldi] == self.origin[ldo] {
            ldo = self.rev(basel);
        }
        if self.origin[rdi] == self.origin[rdo] {
            rdo = basel;
        }
        // 接線を上へ持ち上げながら、左右をつなぐ辺を張っていく
        loop {
            let valid = |s: &Self, e: usize, basel: usize| s.right_of(s.dest(e), basel);
            let mut lcand = self.onext[self.rev(basel)];
            if valid(self, lcand, basel) {
                while self.in_circle(
                    self.dest(basel),
                    self.origin[basel],
                    self.dest(lcand),
                    self.dest(self.onext[lcand]),
                ) {
                    let t = self.onext[lcand];
                    self.delete_edge(lcand);
                    lcand = t;
                }
            }
            let mut rcand = self.oprev(basel);
            if valid(self, rcand, basel) {
                while self.in_circle(
                    self.dest(basel),
                    self.origin[basel],
                    self.dest(rcand),
                    self.dest(self.oprev(rcand)),
                ) {
                    let t = self.oprev(rcand);
                    self.delete_edge(rcand);
                    rcand = t;
                }
            }
            let (lv, rv) = (valid(self, lcand, basel), valid(self, rcand, basel));
            if !lv && !rv {
                break;
            }
            if !lv
                || (rv
                    && self.in_circle(
                        self.dest(lcand),
                        self.origin[lcand],
                        self.origin[rcand],
                        self.dest(rcand),
                    ))
            {
                basel = self.connect(rcand, self.rev(basel));
            } else {
                basel = self.connect(self.rev(basel), self.rev(lcand));
            }
        }
        (ldo, rdo)
    }
}

/// ドロネー三角形分割。どの三角形の外接円も、内部に他の点を含まない。
/// 三角形を頂点の添字 3 つ(反時計回り)で返す。点はすべて異なること。
/// 全部の点が一直線上にあるときは空。分割統治で O(n log n)。座標は絶対値 1e9 まで。
pub fn delaunay(point: &[Point]) -> Vec<(usize, usize, usize)> {
    let n = point.len();
    if n < 2 {
        return vec![];
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| point[i]);
    let p: Vec<Point> = order.iter().map(|&i| point[i]).collect();
    assert!(p.windows(2).all(|w| w[0] != w[1]));
    let mut q = QuadEdges {
        p: &p,
        origin: vec![],
        rot: vec![],
        onext: vec![],
        free: vec![],
    };
    let (mut e, _) = q.build(0, n - 1);
    let mut used = vec![false; q.origin.len()];
    let mut edges = vec![e];
    while q.cross(q.dest(q.onext[e]), q.dest(e), q.origin[e]) < 0 {
        e = q.onext[e];
    }
    // 面を 1 つずつたどって頂点を集める。最初にたどる面は外側なので捨てる
    let mut vs = vec![];
    let mut outer = true;
    let mut k = 0;
    loop {
        if !used[e] {
            let mut curr = e;
            loop {
                used[curr] = true;
                vs.push(q.origin[curr]);
                edges.push(q.rev(curr));
                curr = q.lnext(curr);
                if curr == e {
                    break;
                }
            }
            if outer {
                vs.clear();
                outer = false;
            }
        }
        if k == edges.len() {
            break;
        }
        e = edges[k];
        k += 1;
    }
    vs.chunks(3).map(|t| (order[t[0]], order[t[1]], order[t[2]])).collect()
}

/// ユークリッド最小全域木の辺 `(i, j)` を n - 1 本返す(n < 2 なら空)。最小全域木の辺はドロネーの辺に含まれるので、
/// その O(n) 本だけでクラスカル法をする。全部が一直線上のときは、座標順に隣り合う点を結ぶ。O(n log n)。
pub fn euclid_mst(point: &[Point]) -> Vec<(usize, usize)> {
    let n = point.len();
    let mut cand = vec![];
    for (i, j, k) in delaunay(point) {
        cand.extend([(i, j), (j, k), (k, i)]);
    }
    if cand.is_empty() {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&i| point[i]);
        cand.extend(order.windows(2).map(|w| (w[0], w[1])));
    }
    cand.sort_by_key(|&(i, j)| (point[i] - point[j]).norm2_i128());
    let mut uf = Dsu::new(n);
    cand.retain(|&(i, j)| !uf.same(i, j) && {
        uf.merge(i, j);
        true
    });
    cand
}
// endregion

// region: DelaunayOfConvexPolygon requires=TriangleCircle,FastSet,Rng
/// 凸多角形の頂点(反時計回り)のドロネー三角形分割。三角形を頂点の添字 3 つ(反時計回り)で返す。
/// `farthest` なら最遠点ドロネー(どの三角形の外接円も、他の点を全部含む)。
/// 頂点を乱数の順に足し、辺の反転で直す。期待 O(n log n)。座標の 4 乗が 128 bit に収まること。
pub fn delaunay_triangulation_of_convex_polygon(a: &[Point], farthest: bool) -> Vec<[usize; 3]> {
    let n = a.len();
    if n <= 2 {
        return vec![];
    }
    let mut order: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        order.swap(i, rng(i as u64 + 1) as usize);
    }
    order[n - 3..].sort_unstable();
    // 頂点 a から出る三角形の辺。nxt は同じ三角形の次の辺、rev は向かい合う三角形の辺
    struct E {
        a: usize,
        nxt: usize,
        rev: Option<usize>,
    }
    let (v0, v1, v2) = (order[n - 3], order[n - 2], order[n - 1]);
    order.truncate(n - 3);
    let mut dat = vec![
        E {
            a: v0,
            nxt: 1,
            rev: None,
        },
        E {
            a: v1,
            nxt: 2,
            rev: None,
        },
        E {
            a: v2,
            nxt: 0,
            rev: None,
        },
    ];
    // 頂点から、次の頂点へ向かう外周の辺
    let mut v_to_e = vec![usize::MAX; n];
    (v_to_e[v0], v_to_e[v1], v_to_e[v2]) = (0, 1, 2);
    let mut fs = FastSet::new(n);
    for v in [v0, v1, v2] {
        fs.insert(v);
    }
    let mut stack = vec![];
    while let Some(v) = order.pop() {
        let l = fs.prev(v).or_else(|| fs.prev(n)).unwrap();
        let r = fs.next(v).or_else(|| fs.next(0)).unwrap();
        fs.insert(v);
        let k = v_to_e[l];
        let s = dat.len();
        (v_to_e[l], v_to_e[v]) = (s + 1, s + 2);
        dat[k].rev = Some(s);
        dat.push(E {
            a: r,
            nxt: s + 1,
            rev: Some(k),
        });
        dat.push(E {
            a: l,
            nxt: s + 2,
            rev: None,
        });
        dat.push(E {
            a: v,
            nxt: s,
            rev: None,
        });
        stack.push(k);
        while let Some(i) = stack.pop() {
            let Some(j) = dat[i].rev else { continue };
            let i1 = dat[i].nxt;
            let i2 = dat[i1].nxt;
            let j1 = dat[j].nxt;
            let j2 = dat[j1].nxt;
            let (pb, pc, pa, pd) = (dat[i].a, dat[i1].a, dat[i2].a, dat[j2].a);
            let side = outcircle_side(a[pa], a[pb], a[pc], a[pd]);
            if side != if farthest { -1 } else { 1 } {
                continue;
            }
            // 対角線 b-c を a-d に張り替える
            dat[i] = E {
                a: pd,
                nxt: i2,
                rev: Some(j),
            };
            dat[j] = E {
                a: pa,
                nxt: j2,
                rev: Some(i),
            };
            (dat[i1].nxt, dat[i2].nxt, dat[j1].nxt, dat[j2].nxt) = (j, j1, i, i1);
            stack.extend([j2, j1, i2, i1]);
        }
    }
    let mut ans = vec![];
    for i in 0..dat.len() {
        let j = dat[i].nxt;
        let k = dat[j].nxt;
        if i < j && i < k {
            ans.push([dat[i].a, dat[j].a, dat[k].a]);
        }
    }
    ans
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geo::basic::{Inside, area2, convex_hull, inside_polygon};

    fn rnd(lo: i64, hi: i64) -> i64 {
        lo + rng((hi - lo) as u64) as i64
    }

    fn pt(r: i64) -> Point {
        Point::new(rnd(-r, r + 1), rnd(-r, r + 1))
    }

    #[test]
    fn delaunay_is_valid() {
        for iter in 0..3000 {
            let r = if iter % 3 == 0 { 1_000_000_000 } else { rnd(1, 12) };
            let mut p: Vec<Point> = (0..rnd(0, 40)).map(|_| pt(r)).collect();
            p.sort();
            p.dedup();
            for i in (1..p.len()).rev() {
                p.swap(i, rng(i as u64 + 1) as usize);
            }
            let n = p.len();
            let tri = delaunay(&p);
            let hull: Vec<Point> = convex_hull(&p).into_iter().map(|i| p[i]).collect();
            if hull.len() <= 2 {
                assert!(tri.is_empty(), "{p:?}");
                continue;
            }
            // 凸包の周上にある点の数を h とすると、三角形は 2n - 2 - h 個
            let h = p.iter().filter(|&&q| inside_polygon(&hull, q) == Inside::On).count();
            assert_eq!(tri.len(), 2 * n - 2 - h, "{p:?}");
            let mut sum = 0;
            for &(i, j, k) in &tri {
                let ar = (p[j] - p[i]).det(p[k] - p[i]);
                assert!(ar > 0);
                sum += ar;
                if n <= 25 {
                    for &q in &p {
                        assert!(outcircle_side(p[i], p[j], p[k], q) <= 0, "{p:?} {i} {j} {k}");
                    }
                }
            }
            assert_eq!(sum, area2(&hull), "{p:?}");
        }
    }

    #[test]
    fn euclid_mst_matches_prim() {
        for iter in 0..2000 {
            let r = if iter % 3 == 0 { 1_000_000_000 } else { rnd(1, 12) };
            let mut p: Vec<Point> = (0..rnd(0, 30)).map(|_| pt(r)).collect();
            p.sort();
            p.dedup();
            let n = p.len();
            let mst = euclid_mst(&p);
            assert_eq!(mst.len(), n.saturating_sub(1), "{p:?}");
            let d = |i: usize, j: usize| (p[i] - p[j]).norm2_i128();
            // Prim 法で作った木と、辺の 2 乗距離の多重集合を比べる(最小全域木ならここが一致する)
            let mut best = vec![i128::MAX; n];
            let mut done = vec![false; n];
            let mut want = vec![];
            for s in 0..n.min(1) {
                best[s] = 0;
            }
            for t in 0..n {
                let v = (0..n).filter(|&v| !done[v]).min_by_key(|&v| best[v]).unwrap();
                done[v] = true;
                if t > 0 {
                    want.push(best[v]);
                }
                for u in 0..n {
                    best[u] = best[u].min(d(u, v));
                }
            }
            let mut have: Vec<i128> = mst.iter().map(|&(i, j)| d(i, j)).collect();
            have.sort();
            want.sort();
            assert_eq!(have, want, "{p:?}");
        }
    }

    #[test]
    fn delaunay_degenerate() {
        assert!(delaunay(&[]).is_empty());
        assert!(delaunay(&[Point::new(3, 4)]).is_empty());
        let line: Vec<Point> = (0..7).map(|i| Point::new(2 * i, 3 * i)).collect();
        assert!(delaunay(&line).is_empty());
    }

    #[test]
    fn convex_polygon_delaunay_is_valid() {
        for _ in 0..3000 {
            let r = rnd(1, 15);
            let pts: Vec<Point> = (0..rnd(1, 30)).map(|_| pt(r)).collect();
            let a: Vec<Point> = convex_hull(&pts).into_iter().map(|i| pts[i]).collect();
            let n = a.len();
            for farthest in [false, true] {
                let tri = delaunay_triangulation_of_convex_polygon(&a, farthest);
                assert_eq!(tri.len(), n.saturating_sub(2));
                let mut sum = 0;
                for &[i, j, k] in &tri {
                    let ar = (a[j] - a[i]).det(a[k] - a[i]);
                    assert!(ar > 0, "{a:?}");
                    sum += ar;
                    for &q in &a {
                        let side = outcircle_side(a[i], a[j], a[k], q);
                        assert!(if farthest { side >= 0 } else { side <= 0 }, "{a:?} {farthest}");
                    }
                }
                if n >= 3 {
                    assert_eq!(sum, area2(&a));
                }
            }
        }
    }
}
