//! 移植元: https://maspypy.github.io/library/geo/dynamic_upper_hull.hpp
//!         https://maspypy.github.io/library/geo/convex_layers.hpp
//!         https://maspypy.github.io/library/geo/incremental_convex_hull.hpp
//!         https://maspypy.github.io/library/geo/convex_polygon.hpp

use super::basic::{Inside, Point};
use super::line::Line;
use std::collections::BTreeSet;

// region: DynamicUpperHull requires=Point
#[derive(Clone, Copy)]
struct HullNode {
    l: usize,
    r: usize,
    // 左右の子の凸包をつなぐ橋の両端
    bl: usize,
    br: usize,
}

/// 点の追加・削除ができる上側凸包。点の候補は先に全部渡しておく(オフライン)。
/// x 座標の順に並べたセグメント木で、各節点に左右の子の凸包をつなぐ橋を持つ。
/// 構築 O(n log n)、追加・削除 O(log² n)、`get` は出力の頂点数 × O(log n)。座標は絶対値 1e9 まで。
pub struct DynamicUpperHull {
    n: usize,
    sz: usize,
    p: Vec<Point>,
    seg: Vec<Option<HullNode>>,
    to_original: Vec<usize>,
    to_seg: Vec<usize>,
}

impl DynamicUpperHull {
    /// `isin` なら全部の点が入った状態、そうでなければ空で始める。
    pub fn new(points: &[Point], isin: bool) -> Self {
        Self::with_flags(points, &vec![isin; points.len()])
    }

    /// `isin[i]` の点だけが入った状態で始める。
    pub fn with_flags(points: &[Point], isin: &[bool]) -> Self {
        let n = points.len();
        let mut to_original: Vec<usize> = (0..n).collect();
        to_original.sort_by_key(|&i| points[i]);
        let p: Vec<Point> = to_original.iter().map(|&i| points[i]).collect();
        let sz = n.next_power_of_two();
        let mut to_seg = vec![0; n];
        let mut seg = vec![None; 2 * sz];
        for i in 0..n {
            to_seg[to_original[i]] = i;
            if isin[to_original[i]] {
                seg[sz + i] = Some(HullNode {
                    l: i,
                    r: i + 1,
                    bl: i,
                    br: i,
                });
            }
        }
        let mut res = Self {
            n,
            sz,
            p,
            seg,
            to_original,
            to_seg,
        };
        for i in (1..sz).rev() {
            res.update(i);
        }
        res
    }

    pub fn insert(&mut self, i: usize) {
        let i = self.to_seg[i];
        self.seg[self.sz + i] = Some(HullNode {
            l: i,
            r: i + 1,
            bl: i,
            br: i,
        });
        self.update_path(i);
    }

    pub fn erase(&mut self, i: usize) {
        let i = self.to_seg[i];
        self.seg[self.sz + i] = None;
        self.update_path(i);
    }

    fn update_path(&mut self, i: usize) {
        let mut i = (self.sz + i) / 2;
        while i > 0 {
            self.update(i);
            i /= 2;
        }
    }

    fn update(&mut self, i: usize) {
        let (Some(lc), Some(rc)) = (self.seg[2 * i], self.seg[2 * i + 1]) else {
            self.seg[i] = self.seg[2 * i].or(self.seg[2 * i + 1]);
            return;
        };
        let (sz, pt) = (self.sz, &self.p);
        let (mut p, mut q) = (2 * i, 2 * i + 1);
        let x = pt[rc.l].x as i128;
        while p < sz || q < sz {
            if p < sz && self.seg[2 * p].is_none() {
                p = 2 * p + 1;
                continue;
            }
            if p < sz && self.seg[2 * p + 1].is_none() {
                p *= 2;
                continue;
            }
            if q < sz && self.seg[2 * q].is_none() {
                q = 2 * q + 1;
                continue;
            }
            if q < sz && self.seg[2 * q + 1].is_none() {
                q *= 2;
                continue;
            }
            let (np, nq) = (self.seg[p].unwrap(), self.seg[q].unwrap());
            let (a, b, c, d) = (np.bl, np.br, nq.bl, nq.br);
            if a != b && (pt[b] - pt[a]).det(pt[c] - pt[a]) > 0 {
                p *= 2;
            } else if c != d && (pt[c] - pt[b]).det(pt[d] - pt[b]) > 0 {
                q = 2 * q + 1;
            } else if a == b {
                q *= 2;
            } else if c == d {
                p = 2 * p + 1;
            } else {
                // 2 本の橋を延長した交点が、左右の境目のどちら側にあるかで進む先を決める
                let c1 = (pt[b] - pt[a]).det(pt[c] - pt[a]) as i128;
                let c2 = (pt[a] - pt[b]).det(pt[d] - pt[b]) as i128;
                if c1 + c2 == 0 || c1 * (pt[d].x as i128) + c2 * (pt[c].x as i128) < x * (c1 + c2) {
                    p = 2 * p + 1;
                } else {
                    q *= 2;
                }
            }
        }
        self.seg[i] = Some(HullNode {
            l: lc.l,
            r: rc.r,
            bl: self.seg[p].unwrap().l,
            br: self.seg[q].unwrap().l,
        });
    }

    /// 上側凸包の頂点(渡したときの添字)を、辞書順で最小の点から最大の点へ向かう順に。
    /// 辺の上にある点も含む。同じ座標の点を複数入れないこと。
    pub fn get(&self) -> Vec<usize> {
        let mut res = vec![];
        self.dfs(1, 0, self.n, &mut res);
        res
    }

    fn dfs(&self, k: usize, l: usize, r: usize, res: &mut Vec<usize>) {
        let Some(node) = self.seg[k] else { return };
        if l >= r {
            return;
        }
        if k >= self.sz {
            res.push(self.to_original[node.l]);
        } else if self.seg[2 * k].is_none() {
            self.dfs(2 * k + 1, l, r, res);
        } else if self.seg[2 * k + 1].is_none() || r <= node.bl {
            self.dfs(2 * k, l, r, res);
        } else if node.br <= l {
            self.dfs(2 * k + 1, l, r, res);
        } else {
            self.dfs(2 * k, l, node.bl + 1, res);
            self.dfs(2 * k + 1, node.br, r, res);
        }
    }
}
// endregion

// region: ConvexLayers requires=DynamicUpperHull
/// 凸包を外側から 1 枚ずつはがしていく。各層の点の添字を反時計回りに返す。
/// 辺の上にある点もその層に入る。点はすべて異なること。O(n log² n)。
pub fn convex_layers(points: &[Point]) -> Vec<Vec<usize>> {
    let n = points.len();
    let mut upper = DynamicUpperHull::new(points, true);
    let neg: Vec<Point> = points.iter().map(|p| Point::new(-p.x, -p.y)).collect();
    let mut lower = DynamicUpperHull::new(&neg, true);
    let mut ans = vec![];
    let mut done = 0;
    while done < n {
        let mut a = lower.get();
        let b = upper.get();
        if a.iter().rev().eq(b.iter()) {
            // 残りが全部一直線上にある。移植元は両端以外を 2 回ずつ出力する
            a = b;
        } else {
            a.pop();
            a.extend(&b[..b.len() - 1]);
            a.reverse();
        }
        for &i in &a {
            done += 1;
            upper.erase(i);
            lower.erase(i);
        }
        ans.push(a);
    }
    ans
}
// endregion

// region: IncrementalConvexHull requires=Polygon
/// 凸包に点を足したときの変化。辺は反時計回りの向き。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HullEvent {
    AddVertex(Point),
    RemoveVertex(Point),
    AddEdge(Point, Point),
    RemoveEdge(Point, Point),
}

/// 点を足していける下側凸包(辞書順で最小の点から最大の点まで)。
/// `STRICT` なら辺の上にある点は頂点にしない。
#[derive(Clone, Default)]
pub struct IncrementalConvexHullLower<const STRICT: bool> {
    pub s: BTreeSet<Point>,
}

impl<const STRICT: bool> IncrementalConvexHullLower<STRICT> {
    pub fn new() -> Self {
        Self { s: BTreeSet::new() }
    }

    pub fn len(&self) -> usize {
        self.s.len()
    }

    pub fn is_empty(&self) -> bool {
        self.s.is_empty()
    }

    /// 点を足す。頂点と辺の増減を、起きた順に `f` へ渡す。ならし O(log n)。
    pub fn add(&mut self, p: Point, f: &mut impl FnMut(HullEvent)) {
        let s = self.side(p);
        // 移植元は、STRICT でないとき同じ点を 2 回足すと辺を二重に数える
        if s == Inside::In || (s == Inside::On && (STRICT || self.s.contains(&p))) {
            return;
        }
        f(HullEvent::AddVertex(p));
        // left と right は p に近い順。最後の 1 点だけが残り、それより手前は凸包から外れる
        let mut left: Vec<Point> = vec![];
        for &a in self.s.range(..p).rev() {
            if let Some(&b) = left.last() {
                let det = (b - a).det(p - a);
                if det > 0 || (!STRICT && det == 0) {
                    break;
                }
            }
            left.push(a);
        }
        let mut right: Vec<Point> = vec![];
        for &b in self.s.range((std::ops::Bound::Excluded(p), std::ops::Bound::Unbounded)) {
            if let Some(&a) = right.last() {
                let det = (a - p).det(b - p);
                if det > 0 || (!STRICT && det == 0) {
                    break;
                }
            }
            right.push(b);
        }
        self.s.insert(p);
        for side in [&left, &right] {
            for q in &side[..side.len().saturating_sub(1)] {
                self.s.remove(q);
                f(HullEvent::RemoveVertex(*q));
            }
        }
        if !left.is_empty() && !right.is_empty() {
            f(HullEvent::RemoveEdge(left[0], right[0]));
        }
        for w in left.windows(2) {
            f(HullEvent::RemoveEdge(w[1], w[0]));
        }
        for w in right.windows(2) {
            f(HullEvent::RemoveEdge(w[0], w[1]));
        }
        if let Some(&a) = left.last() {
            f(HullEvent::AddEdge(a, p));
        }
        if let Some(&b) = right.last() {
            f(HullEvent::AddEdge(p, b));
        }
    }

    /// 下側凸包より上なら `In`、折れ線の上なら `On`、下か、x の範囲の外なら `Out`。
    pub fn side(&self, p: Point) -> Inside {
        let Some(&p2) = self.s.range(p..).next() else {
            return Inside::Out;
        };
        if p2 == p {
            return Inside::On;
        }
        let Some(&p1) = self.s.range(..p).next_back() else {
            return Inside::Out;
        };
        match (p - p1).det(p2 - p1) {
            0 => Inside::On,
            d if d > 0 => Inside::Out,
            _ => Inside::In,
        }
    }
}

/// 点を足していける凸包。面積と辺の数をいつでも取れる。
/// `STRICT` なら辺の上にある点は頂点にしない。
#[derive(Clone, Default)]
pub struct IncrementalConvexHull<const STRICT: bool> {
    pub lower: IncrementalConvexHullLower<STRICT>,
    /// 上側凸包。点の符号を反転して下側凸包として持つ
    pub upper: IncrementalConvexHullLower<STRICT>,
    cnt_e: usize,
    det_sum: i64,
    empty: bool,
}

impl<const STRICT: bool> IncrementalConvexHull<STRICT> {
    pub fn new() -> Self {
        Self {
            lower: IncrementalConvexHullLower::new(),
            upper: IncrementalConvexHullLower::new(),
            cnt_e: 0,
            det_sum: 0,
            empty: true,
        }
    }

    /// 辺の数(3 点以上なら頂点の数と同じ。2 点なら往復で 2、1 点なら 0)。
    pub fn len(&self) -> usize {
        self.cnt_e
    }

    /// まだ 1 点も足していないか。
    pub fn is_empty(&self) -> bool {
        self.empty
    }

    /// 面積の 2 倍。
    pub fn area2(&self) -> i64 {
        self.det_sum
    }

    pub fn add(&mut self, p: Point) {
        self.add_with(p, |_| {});
    }

    /// 点を足し、頂点と辺の増減を `f` へ渡す。
    /// 左右の端の点は下側と上側の両方に属するので、頂点の増減は 2 回ずつ届く。
    pub fn add_with(&mut self, p: Point, mut f: impl FnMut(HullEvent)) {
        use HullEvent::*;
        let neg = |p: Point| Point::new(-p.x, -p.y);
        self.empty = false;
        let (cnt, det) = (&mut self.cnt_e, &mut self.det_sum);
        self.lower.add(p, &mut |ev| {
            match ev {
                AddEdge(a, b) => (*cnt, *det) = (*cnt + 1, *det + a.det(b)),
                RemoveEdge(a, b) => (*cnt, *det) = (*cnt - 1, *det - a.det(b)),
                _ => {}
            }
            f(ev)
        });
        self.upper.add(neg(p), &mut |ev| {
            f(match ev {
                AddVertex(q) => AddVertex(neg(q)),
                RemoveVertex(q) => RemoveVertex(neg(q)),
                AddEdge(a, b) => {
                    (*cnt, *det) = (*cnt + 1, *det + a.det(b));
                    AddEdge(neg(a), neg(b))
                }
                RemoveEdge(a, b) => {
                    (*cnt, *det) = (*cnt - 1, *det - a.det(b));
                    RemoveEdge(neg(a), neg(b))
                }
            })
        });
    }

    /// 点が凸包の内側・周上・外側のどれか。O(log n)。
    pub fn side(&self, p: Point) -> Inside {
        match (self.lower.side(p), self.upper.side(Point::new(-p.x, -p.y))) {
            (Inside::On, _) | (_, Inside::On) => Inside::On,
            (Inside::In, Inside::In) => Inside::In,
            _ => Inside::Out,
        }
    }
}
// endregion

// region: ConvexPolygon requires=Polygon,Line
/// 反時計回りの凸多角形。頂点を二分探索して、点の内外・内積の最大最小・直線との交点を O(log n) で求める。
/// `STRICT` なら 3 頂点以上で、一直線上に 3 頂点が並ばないこと。
/// `STRICT` でなければ 1 点・線分も許し、辺の上に頂点があってもよい(使えるのは `side` と `area_between` だけ)。
#[derive(Clone, Debug)]
pub struct ConvexPolygon<const STRICT: bool> {
    pub n: usize,
    pub point: Vec<Point>,
    /// 面積の 2 倍
    pub area2: i64,
    // 2 周分の外積の累積和
    area: Vec<i64>,
    // 前後の頂点と一直線にならない頂点
    base: usize,
}

impl<const STRICT: bool> ConvexPolygon<STRICT> {
    pub fn new(point: Vec<Point>) -> Self {
        let n = point.len();
        assert!(n >= 1 && (!STRICT || n >= 3));
        let mut area = vec![0; 2 * n + 1];
        for i in 0..2 * n {
            let (p, q) = (point[i % n], point[(i + 1) % n]);
            assert!(n == 1 || p != q);
            area[i + 1] = area[i] + p.det(q);
        }
        let area2 = area[n];
        assert!(area2 >= 0 && (n < 3 || area2 > 0));
        let mut base = 0;
        if n >= 3 {
            for i in (0..n).rev() {
                let det = (point[(i + 1) % n] - point[i]).det(point[(i + 2) % n] - point[i]);
                assert!(det > 0 || (!STRICT && det == 0));
                if det > 0 {
                    base = (i + 1) % n;
                }
            }
        }
        Self {
            n,
            point,
            area2,
            area,
            base,
        }
    }

    pub fn nxt_idx(&self, i: usize) -> usize {
        if i + 1 == self.n { 0 } else { i + 1 }
    }

    pub fn prev_idx(&self, i: usize) -> usize {
        if i == 0 { self.n - 1 } else { i - 1 }
    }

    /// 点が内側・周上・外側のどれか。O(log n)。
    pub fn side(&self, p: Point) -> Inside {
        let (n, pt) = (self.n, &self.point);
        if n == 1 {
            return if p == pt[0] { Inside::On } else { Inside::Out };
        }
        if n == 2 {
            let (a, b) = (pt[0], pt[1]);
            let on = (b - a).det(p - a) == 0 && (b - a).dot(p - a) >= 0 && (a - b).dot(p - b) >= 0;
            return if on { Inside::On } else { Inside::Out };
        }
        // 扇形に分けるときの要は、角になっている頂点 base にする。
        // 移植元は頂点 0 を使うので、頂点 0 を通る辺の上に別の頂点があると周上の点の判定を誤る
        let g = |k: usize| pt[(self.base + k) % n];
        let g0 = g(0);
        let (mut l, mut r) = (1, n - 1);
        let mut a = (g(l) - g0).det(p - g0);
        let mut b = (g(r) - g0).det(p - g0);
        if a < 0 || b > 0 {
            return Inside::Out;
        }
        let on_last_edge = |k: usize| (g(k) - g0).det(g(n - 1) - g0) == 0;
        while r - l >= 2 {
            let m = (l + r) / 2;
            let c = (g(m) - g0).det(p - g0);
            if c < 0 || (c == 0 && on_last_edge(m)) {
                (r, b) = (m, c);
            } else {
                (l, a) = (m, c);
            }
        }
        let c = (g(r) - g(l)).det(p - g(l));
        let x = a.min(-b).min(c);
        if x < 0 {
            return Inside::Out;
        }
        if x > 0 {
            return Inside::In;
        }
        if p == g0 || c == 0 {
            return Inside::On;
        }
        // base から伸ばした対角線の上にあるだけなら内側
        let on_edge = if a == 0 {
            (g(1) - g0).det(g(l) - g0) == 0
        } else {
            on_last_edge(r)
        };
        if on_edge { Inside::On } else { Inside::In }
    }

    /// 頂点 i, i+1, ..., j(n で割った余りで見る)が作る多角形の面積の 2 倍。`i <= j <= i + n`。
    pub fn area_between(&self, i: usize, j: usize) -> i64 {
        let n = self.n;
        assert!(i <= j && j <= i + n);
        if j == i + n {
            return self.area2;
        }
        let (i, mut j) = (i % n, j % n);
        if i > j {
            j += n;
        }
        self.area[j] - self.area[i] + self.point[j % n].det(self.point[i])
    }
}

impl ConvexPolygon<true> {
    /// `comp(i, j)` を「頂点 i のほうが j より良い」として、いちばん良い頂点を探す。
    /// 1 周の中で良さが 1 回下がって 1 回上がる(山が 1 つ)こと。O(log n)。
    pub fn periodic_min_comp(&self, comp: impl Fn(usize, usize) -> bool) -> usize {
        let n = self.n;
        let (mut l, mut m, mut r) = (0, n, 2 * n);
        while r - l != 2 {
            let (l1, r1) = ((l + m) / 2, (m + r + 1) / 2);
            if comp(l1 % n, m % n) {
                (r, m) = (m, l1);
            } else if comp(r1 % n, m % n) {
                (l, m) = (m, r1);
            } else {
                (l, r) = (l1, r1);
            }
        }
        m % n
    }

    fn extreme_dot(&self, p: Point, better: impl Fn(i64, i64) -> bool) -> (i64, usize, usize) {
        if p == Point::new(0, 0) {
            return (0, 0, 0);
        }
        let pt = &self.point;
        let idx = self.periodic_min_comp(|i, j| better(pt[i].dot(p), pt[j].dot(p)));
        let val = pt[idx].dot(p);
        let (prv, nxt) = (self.prev_idx(idx), self.nxt_idx(idx));
        if pt[prv].dot(p) == val {
            (val, prv, idx)
        } else if pt[nxt].dot(p) == val {
            (val, idx, nxt)
        } else {
            (val, idx, idx)
        }
    }

    /// 頂点との内積の最小値 `(値, i, j)`。`i == j` ならその頂点だけ、`i != j` なら辺 i → j の全体で最小になる。
    /// `p` が零ベクトルなら `(0, 0, 0)`。
    pub fn min_dot(&self, p: Point) -> (i64, usize, usize) {
        self.extreme_dot(p, |x, y| x < y)
    }

    /// 頂点との内積の最大値。返り値の形は `min_dot` と同じ。
    pub fn max_dot(&self, p: Point) -> (i64, usize, usize) {
        self.extreme_dot(p, |x, y| x > y)
    }

    /// 外側の点 `p` から見える範囲 `(a, b)`。a から反時計回りに b まで進む辺が、
    /// p を右側か真横(辺の延長上)に見る辺のすべて。
    pub fn visible_range(&self, p: Point) -> (usize, usize) {
        let pt = &self.point;
        let mut a = self.periodic_min_comp(|i, j| (pt[i] - p).det(pt[j] - p) < 0);
        let mut b = self.periodic_min_comp(|i, j| (pt[i] - p).det(pt[j] - p) > 0);
        if (p - pt[a]).det(p - pt[self.prev_idx(a)]) == 0 {
            a = self.prev_idx(a);
        }
        if (p - pt[b]).det(p - pt[self.nxt_idx(b)]) == 0 {
            b = self.nxt_idx(b);
        }
        (a, b)
    }

    /// 外側の点 `p` からの接線の接点 `(a, b)`。全頂点 v について `det(p→a, p→v) <= 0`、`det(p→b, p→v) >= 0`
    /// (a は p から見て最も左、b は最も右の頂点)。回転する直線で挟む問題で、接点だけ欲しいときに使う。
    pub fn tangents(&self, p: Point) -> (usize, usize) {
        self.visible_range(p)
    }

    /// 外側の 2 点を結ぶ線分が、多角形の内部を通るか。
    pub fn check_cross(&self, a: Point, b: Point) -> bool {
        for (a, b) in [(b, a), (a, b)] {
            let (i, j) = self.visible_range(a);
            if (self.point[i] - a).det(b - a) >= 0 || (self.point[j] - a).det(b - a) <= 0 {
                return false;
            }
        }
        true
    }

    /// 直線 AB と周の共通点の個数(0, 1, 2)。辺と重なって無限個あるときは `None`。
    pub fn count_boundary_cross_line(&self, a: Point, b: Point) -> Option<usize> {
        assert!(a != b);
        let d = b - a;
        let normal = Point::new(-d.y, d.x);
        let (min_value, min_i, min_j) = self.min_dot(normal);
        let (max_value, max_i, max_j) = self.max_dot(normal);
        let (lo, hi) = (min_value - normal.dot(a), max_value - normal.dot(a));
        if lo > 0 || hi < 0 {
            Some(0)
        } else if (lo == 0 && min_i != min_j) || (hi == 0 && max_i != max_j) {
            None
        } else if lo == 0 || hi == 0 {
            Some(1)
        } else {
            Some(2)
        }
    }

    /// 直線 AB と周の交点を `(t, eid, s)` の形で、t の昇順に返す。
    /// 交点は A + t (B - A) で、辺 eid の上を s : (1 - s) に分ける点(0 <= s < 1)。
    /// 辺と重なるときは、その辺の両端を返す。
    pub fn boundary_cross_line(&self, a: Point, b: Point) -> Vec<(f64, usize, f64)> {
        let cnt = self.count_boundary_cross_line(a, b);
        if cnt == Some(0) {
            return vec![];
        }
        let (n, pt) = (self.n, &self.point);
        let d = b - a;
        let normal = Point::new(-d.y, d.x);
        let (min_value, min_i, min_j) = self.min_dot(normal);
        let (_, max_i, max_j) = self.max_dot(normal);
        let lo = min_value - normal.dot(a);
        let vertex_data = |i: usize| {
            let t = if d.x != 0 {
                (pt[i].x - a.x) as f64 / d.x as f64
            } else {
                (pt[i].y - a.y) as f64 / d.y as f64
            };
            (t, i, 0.0)
        };
        let mut ans = match cnt {
            None => {
                let (i, j) = if lo == 0 { (min_i, min_j) } else { (max_i, max_j) };
                vec![vertex_data(i), vertex_data(j)]
            }
            Some(1) => return vec![vertex_data(if lo == 0 { min_i } else { max_i })],
            _ => {
                let eval = |i: usize| normal.dot(pt[i % n]) - normal.dot(a);
                // check が成り立つ最後の位置(ok 側から ng 側へ向かって)
                let search = |check: &dyn Fn(usize) -> bool, mut ok: usize, mut ng: usize| {
                    while ng - ok > 1 {
                        let x = (ok + ng) / 2;
                        if check(x) {
                            ok = x;
                        } else {
                            ng = x;
                        }
                    }
                    ok
                };
                let (lo_i, mut hi_i) = (min_i, max_i);
                if hi_i < lo_i {
                    hi_i += n;
                }
                let p = search(&|i| eval(i) < 0, lo_i, hi_i);
                let q = search(&|i| eval(i) > 0, hi_i, lo_i + n);
                let edge_data = |eid: usize| {
                    let j = self.nxt_idx(eid);
                    let (x, y) = (eval(eid), eval(eid + 1));
                    if x == 0 {
                        return vertex_data(eid);
                    }
                    if y == 0 {
                        return vertex_data(j);
                    }
                    let (e, f) = (pt[eid], pt[j] - pt[eid]);
                    let den = d.det(f) as f64;
                    ((e - a).det(f) as f64 / den, eid, (e - a).det(d) as f64 / den)
                };
                vec![edge_data(p % n), edge_data(q % n)]
            }
        };
        if ans[1].0 < ans[0].0 {
            ans.swap(0, 1);
        }
        ans
    }

    /// 直線 `l` の正の側(`l.eval` が正になる側。`Line::from_points(p, q)` なら p から q を見て左)に
    /// ある部分の面積の 2 倍。O(log n)。
    pub fn left_area2(&self, l: &Line) -> f64 {
        let (n, pt) = (self.n, &self.point);
        let normal = Point::new(l.a, l.b);
        assert!(normal != Point::new(0, 0));
        let (min_value, a, _) = self.min_dot(normal);
        let (max_value, mut b, _) = self.max_dot(normal);
        if min_value + l.c >= 0 {
            return self.area2 as f64;
        }
        if max_value + l.c <= 0 {
            return 0.0;
        }
        if b < a {
            b += n;
        }
        let eval = |i: usize| l.eval(pt[i % n]);
        let search = |positive: bool, mut ok: usize, mut ng: usize| {
            while ng - ok > 1 {
                let x = (ok + ng) / 2;
                if (eval(x) > 0) == positive && eval(x) != 0 {
                    ok = x;
                } else {
                    ng = x;
                }
            }
            ok
        };
        let (p, q) = (search(false, a, b), search(true, b, a + n));
        let cut = |i: usize| {
            let (x, y) = (eval(i) as f64, eval(i + 1) as f64);
            let s = x / (x - y);
            let (u, v) = (pt[i % n], pt[(i + 1) % n]);
            (
                v.x as f64 * s + u.x as f64 * (1.0 - s),
                v.y as f64 * s + u.y as f64 * (1.0 - s),
            )
        };
        let (x, y) = (cut(p), cut(q));
        let (pa, pc) = (pt[p % n], pt[q % n]);
        let det = |u: (f64, f64), v: (f64, f64)| u.0 * v.1 - u.1 * v.0;
        let rel = |u: (f64, f64)| (u.0 - pc.x as f64, u.1 - pc.y as f64);
        self.area_between(p, q) as f64 - det(rel((pa.x as f64, pa.y as f64)), rel(x)) + det(rel(y), rel(x))
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geo::basic::{area2, convex_hull, inside_polygon};
    use crate::geo::line::Segment;
    use crate::random::rng;
    use std::collections::BTreeMap;

    fn rnd(lo: i64, hi: i64) -> i64 {
        lo + rng((hi - lo) as u64) as i64
    }

    fn pt(r: i64) -> Point {
        Point::new(rnd(-r, r + 1), rnd(-r, r + 1))
    }

    fn naive_upper(points: &[Point], isin: &[bool]) -> Vec<Point> {
        let mut ps: Vec<Point> = (0..points.len()).filter(|&i| isin[i]).map(|i| points[i]).collect();
        ps.sort();
        ps.dedup();
        let mut h: Vec<Point> = vec![];
        for p in ps {
            while h.len() >= 2 && (h[h.len() - 1] - h[h.len() - 2]).det(p - h[h.len() - 2]) > 0 {
                h.pop();
            }
            h.push(p);
        }
        h
    }

    #[test]
    fn dynamic_upper_hull_matches_naive() {
        for _ in 0..600 {
            let (n, r) = (rnd(1, 20) as usize, rnd(1, 9));
            let mut points: Vec<Point> = (0..n).map(|_| pt(r)).collect();
            points.sort();
            points.dedup();
            for i in (1..points.len()).rev() {
                points.swap(i, rng(i as u64 + 1) as usize);
            }
            let n = points.len();
            let mut isin: Vec<bool> = (0..n).map(|_| rng(2) == 0).collect();
            let mut hull = DynamicUpperHull::with_flags(&points, &isin);
            for _ in 0..30 {
                let got: Vec<Point> = hull.get().into_iter().map(|i| points[i]).collect();
                assert_eq!(got, naive_upper(&points, &isin), "{points:?} {isin:?}");
                let i = rng(n as u64) as usize;
                if isin[i] {
                    hull.erase(i);
                } else {
                    hull.insert(i);
                }
                isin[i] = !isin[i];
            }
        }
    }

    #[test]
    fn convex_layers_matches_naive() {
        for _ in 0..500 {
            let (n, r) = (rnd(0, 25) as usize, rnd(1, 7));
            let mut points: Vec<Point> = (0..n).map(|_| pt(r)).collect();
            points.sort();
            points.dedup();
            for i in (1..points.len()).rev() {
                points.swap(i, rng(i as u64 + 1) as usize);
            }
            let layers = convex_layers(&points);
            let mut rest: Vec<usize> = (0..points.len()).collect();
            for layer in &layers {
                let sub: Vec<Point> = rest.iter().map(|&i| points[i]).collect();
                let want: Vec<usize> = rest
                    .iter()
                    .copied()
                    .filter(|&i| naive_side(&sub, points[i]) == Inside::On)
                    .collect();
                let mut got = layer.clone();
                got.sort();
                assert_eq!(got, want, "{points:?}");
                let poly: Vec<Point> = layer.iter().map(|&i| points[i]).collect();
                let m = poly.len();
                let hull: Vec<Point> = convex_hull(&sub).into_iter().map(|k| sub[k]).collect();
                if hull.len() >= 3 {
                    assert_eq!(area2(&poly), area2(&hull), "{points:?}");
                    for i in 0..m {
                        assert!((poly[(i + 1) % m] - poly[i]).det(poly[(i + 2) % m] - poly[i]) >= 0);
                    }
                } else {
                    assert!(
                        poly.windows(2).all(|w| w[0] < w[1]) || poly.windows(2).all(|w| w[0] > w[1]),
                        "{points:?}"
                    );
                }
                rest.retain(|i| !layer.contains(i));
            }
            assert!(rest.is_empty());
        }
    }

    fn naive_side(pts: &[Point], q: Point) -> Inside {
        let hull: Vec<Point> = convex_hull(pts).into_iter().map(|i| pts[i]).collect();
        match hull.len() {
            1 => {
                if hull[0] == q {
                    Inside::On
                } else {
                    Inside::Out
                }
            }
            2 => {
                if Segment::new(hull[0], hull[1]).contain(q) {
                    Inside::On
                } else {
                    Inside::Out
                }
            }
            _ => inside_polygon(&hull, q),
        }
    }

    fn incremental<const STRICT: bool>() {
        for _ in 0..600 {
            let (n, r) = (rnd(1, 25) as usize, rnd(1, 7));
            let mut hull = IncrementalConvexHull::<STRICT>::new();
            let mut pts: Vec<Point> = vec![];
            let mut vs: BTreeMap<Point, i32> = BTreeMap::new();
            let mut es: BTreeMap<(Point, Point), i32> = BTreeMap::new();
            assert!(hull.is_empty());
            for _ in 0..n {
                let p = pt(r);
                pts.push(p);
                hull.add_with(p, |ev| match ev {
                    HullEvent::AddVertex(v) => *vs.entry(v).or_default() += 1,
                    HullEvent::RemoveVertex(v) => {
                        *vs.get_mut(&v).expect("removed vertex exists") -= 1;
                        if vs[&v] == 0 {
                            vs.remove(&v);
                        }
                    }
                    HullEvent::AddEdge(a, b) => {
                        assert!(es.insert((a, b), 1).is_none());
                    }
                    HullEvent::RemoveEdge(a, b) => {
                        assert!(es.remove(&(a, b)).is_some());
                    }
                });
                let h: Vec<Point> = convex_hull(&pts).into_iter().map(|i| pts[i]).collect();
                let m = h.len();
                assert_eq!(hull.area2(), area2(&h), "{pts:?}");
                assert_eq!(hull.len(), es.len());
                // 周の上にある点(STRICT なら凸包の頂点だけ)
                let mut on: Vec<Point> = pts
                    .iter()
                    .copied()
                    .filter(|&q| naive_side(&pts, q) == Inside::On)
                    .collect();
                on.sort();
                on.dedup();
                if STRICT {
                    on = h.clone();
                    on.sort();
                }
                assert_eq!(vs.keys().copied().collect::<Vec<_>>(), on, "{pts:?}");
                if STRICT {
                    let want: Vec<(Point, Point)> = if m == 1 {
                        vec![]
                    } else {
                        (0..m).map(|i| (h[i], h[(i + 1) % m])).collect()
                    };
                    let mut want = want;
                    want.sort();
                    assert_eq!(es.keys().copied().collect::<Vec<_>>(), want, "{pts:?}");
                } else {
                    assert_eq!(es.len(), if m <= 2 { 2 * (on.len() - 1) } else { on.len() }, "{pts:?}");
                }
                for _ in 0..5 {
                    let q = pt(r + 1);
                    assert_eq!(hull.side(q), naive_side(&pts, q), "{pts:?} {q:?}");
                }
            }
        }
    }

    #[test]
    fn incremental_convex_hull_matches_naive() {
        incremental::<true>();
        incremental::<false>();
    }

    fn random_convex(r: i64) -> Vec<Point> {
        loop {
            let pts: Vec<Point> = (0..rnd(3, 14)).map(|_| pt(r)).collect();
            let h: Vec<Point> = convex_hull(&pts).into_iter().map(|i| pts[i]).collect();
            if h.len() >= 3 {
                // 始点はどこでもよい
                let k = rng(h.len() as u64) as usize;
                return h[k..].iter().chain(&h[..k]).copied().collect();
            }
        }
    }

    #[test]
    fn convex_polygon_side() {
        for _ in 0..1500 {
            let r = rnd(1, 7);
            let h = random_convex(r);
            let poly = ConvexPolygon::<true>::new(h.clone());
            assert_eq!(poly.area2, area2(&h));
            for _ in 0..20 {
                let q = pt(r + 1);
                assert_eq!(poly.side(q), inside_polygon(&h, q), "{h:?} {q:?}");
            }
            // 辺の中点を頂点に足した多角形(座標を 2 倍にする)
            let n = h.len();
            let mut loose = vec![];
            for i in 0..n {
                let (a, b) = (h[i], h[(i + 1) % n]);
                loose.push(Point::new(2 * a.x, 2 * a.y));
                if rng(2) == 0 {
                    loose.push(a + b);
                }
            }
            let poly2 = ConvexPolygon::<false>::new(loose.clone());
            for _ in 0..20 {
                let q = pt(2 * r + 1);
                assert_eq!(poly2.side(q), inside_polygon(&loose, q), "{loose:?} {q:?}");
            }
            let m = loose.len();
            for _ in 0..10 {
                let i = rng(2 * m as u64) as usize;
                let j = i + rng(m as u64 + 1) as usize;
                let sub: Vec<Point> = (i..=j).map(|k| loose[k % m]).collect();
                let want = if j == i + m { area2(&loose) } else { area2(&sub) };
                assert_eq!(poly2.area_between(i, j), want);
            }
            let (a, b) = (pt(r), pt(r));
            let one = ConvexPolygon::<false>::new(vec![a]);
            assert_eq!(one.side(b), if a == b { Inside::On } else { Inside::Out });
            if a != b {
                let two = ConvexPolygon::<false>::new(vec![a, b]);
                let q = pt(r);
                assert_eq!(
                    two.side(q),
                    if Segment::new(a, b).contain(q) {
                        Inside::On
                    } else {
                        Inside::Out
                    }
                );
            }
        }
    }

    #[test]
    fn convex_polygon_dot_and_visible() {
        for _ in 0..3000 {
            let r = rnd(1, 7);
            let h = random_convex(r);
            let n = h.len();
            let poly = ConvexPolygon::<true>::new(h.clone());
            let p = pt(4);
            for (maximize, (val, i, j)) in [(false, poly.min_dot(p)), (true, poly.max_dot(p))] {
                if p == Point::new(0, 0) {
                    assert_eq!((val, i, j), (0, 0, 0));
                    continue;
                }
                let dots: Vec<i64> = h.iter().map(|q| q.dot(p)).collect();
                let want = if maximize {
                    *dots.iter().max().unwrap()
                } else {
                    *dots.iter().min().unwrap()
                };
                assert_eq!(val, want);
                let best: Vec<usize> = (0..n).filter(|&k| dots[k] == want).collect();
                if i == j {
                    assert_eq!(best, [i]);
                } else {
                    assert_eq!(j, (i + 1) % n);
                    let mut ij = vec![i, j];
                    ij.sort();
                    assert_eq!(best, ij);
                }
            }
            let q = pt(r + 2);
            if inside_polygon(&h, q) == Inside::Out {
                let (a, b) = poly.visible_range(q);
                let mut in_range = vec![false; n];
                let mut k = a;
                while k != b {
                    in_range[k] = true;
                    k = (k + 1) % n;
                }
                for i in 0..n {
                    let seen = (h[(i + 1) % n] - h[i]).det(q - h[i]) <= 0;
                    assert_eq!(in_range[i], seen, "{h:?} {q:?} {a} {b}");
                }
                let (ta, tb) = poly.tangents(q);
                for v in &h {
                    assert!((h[ta] - q).det(*v - q) <= 0 && (h[tb] - q).det(*v - q) >= 0, "{h:?} {q:?}");
                }
                let q2 = pt(r + 2);
                if inside_polygon(&h, q2) == Inside::Out && q2 != q {
                    // q + t (q2 - q) が内部に入る t の範囲を分数で求める
                    let (mut lo, mut hi) = ((0i64, 1i64), (1i64, 1i64));
                    let mut ok = true;
                    for i in 0..n {
                        let e = h[(i + 1) % n] - h[i];
                        let (c, d) = (e.det(q - h[i]), e.det(q2 - q));
                        // c + t d > 0
                        if d == 0 {
                            ok &= c > 0;
                        } else if d > 0 {
                            if -c * lo.1 > lo.0 * d {
                                lo = (-c, d);
                            }
                        } else if c * hi.1 < hi.0 * -d {
                            hi = (c, -d);
                        }
                    }
                    let want = ok && lo.0 * hi.1 < hi.0 * lo.1;
                    assert_eq!(poly.check_cross(q, q2), want, "{h:?} {q:?} {q2:?}");
                }
            }
        }
    }

    #[test]
    fn convex_polygon_line() {
        for _ in 0..3000 {
            let r = rnd(1, 7);
            let h = random_convex(r);
            let n = h.len();
            let poly = ConvexPolygon::<true>::new(h.clone());
            let (a, b) = (pt(r + 1), pt(r + 1));
            if a == b {
                continue;
            }
            let line = Line::from_points(a, b);
            let ev: Vec<i64> = h.iter().map(|&q| line.eval(q)).collect();
            let overlap = (0..n).any(|i| ev[i] == 0 && ev[(i + 1) % n] == 0);
            let cnt = (0..n)
                .filter(|&i| ev[i] == 0 || (ev[i] < 0) != (ev[(i + 1) % n] < 0) && ev[(i + 1) % n] != 0)
                .count();
            let got = poly.count_boundary_cross_line(a, b);
            assert_eq!(got, if overlap { None } else { Some(cnt) }, "{h:?} {a:?} {b:?}");
            let cross = poly.boundary_cross_line(a, b);
            assert_eq!(cross.len(), got.unwrap_or(2));
            for w in cross.windows(2) {
                assert!(w[0].0 <= w[1].0);
            }
            for &(t, eid, s) in &cross {
                assert!((0.0..1.0).contains(&s));
                let (u, v) = (h[eid], h[(eid + 1) % n]);
                let x1 = a.x as f64 + t * (b.x - a.x) as f64;
                let y1 = a.y as f64 + t * (b.y - a.y) as f64;
                let x2 = u.x as f64 * (1.0 - s) + v.x as f64 * s;
                let y2 = u.y as f64 * (1.0 - s) + v.y as f64 * s;
                assert!((x1 - x2).abs() < 1e-9 && (y1 - y2).abs() < 1e-9, "{h:?} {a:?} {b:?}");
            }
            // 半平面で切った多角形の面積
            let mut clipped: Vec<(f64, f64)> = vec![];
            for i in 0..n {
                let (u, v) = (h[i], h[(i + 1) % n]);
                let (x, y) = (ev[i] as f64, ev[(i + 1) % n] as f64);
                if x >= 0.0 {
                    clipped.push((u.x as f64, u.y as f64));
                }
                if (x > 0.0 && y < 0.0) || (x < 0.0 && y > 0.0) {
                    let s = x / (x - y);
                    clipped.push((u.x as f64 + (v.x - u.x) as f64 * s, u.y as f64 + (v.y - u.y) as f64 * s));
                }
            }
            let m = clipped.len();
            let want: f64 = (0..m)
                .map(|i| clipped[i].0 * clipped[(i + 1) % m].1 - clipped[i].1 * clipped[(i + 1) % m].0)
                .sum();
            let got = poly.left_area2(&line);
            assert!((got - want).abs() < 1e-7, "{h:?} {a:?} {b:?} {got} {want}");
        }
    }
}
