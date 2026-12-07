//! 移植元: https://maspypy.github.io/library/geo/lower_convex_hull_segtree.hpp
//!         https://maspypy.github.io/library/geo/range_closest_pair_query.hpp

use super::basic::Inside;
use rustc_hash::FxHashMap;

// region: LowerConvexHullSegtree requires=Polygon
/// 点の出し入れができる下側凸包。位置 i の点を `set` で置き換える。
/// 点は位置の順に (x, y) の辞書順で並んでいること(入っていない位置の x も順番を守る)。
/// 各節点に左右の子の凸包をつなぐ橋を持つ。`set` は O(log² n)。
/// `ALLOW_180` なら辺の上にある点も凸包に入れる(このとき同じ座標の点は入れない)。
pub struct LowerConvexHullSegtree<const ALLOW_180: bool> {
    n: usize,
    size: usize,
    point: Vec<(i64, i64)>,
    // 橋の両端(その区間に点が無ければ None)
    dat: Vec<Option<(usize, usize)>>,
    max_x: Vec<i64>,
}

impl<const ALLOW_180: bool> LowerConvexHullSegtree<ALLOW_180> {
    /// 点が 1 つも入っていない状態で作る。
    pub fn new(n: usize) -> Self {
        let size = n.next_power_of_two();
        Self {
            n,
            size,
            point: vec![(0, 0); n],
            dat: vec![None; 2 * size],
            max_x: vec![0; 2 * size],
        }
    }

    /// `f(i)` が `(入っているか, x, y)` を返す。
    pub fn from_fn(n: usize, mut f: impl FnMut(usize) -> (bool, i64, i64)) -> Self {
        let mut res = Self::new(n);
        for i in 0..n {
            let (exist, x, y) = f(i);
            res.point[i] = (x, y);
            res.dat[res.size + i] = exist.then_some((i, i));
            res.max_x[res.size + i] = x;
        }
        for i in (1..res.size).rev() {
            res.update(i);
        }
        res
    }

    pub fn set(&mut self, i: usize, exist: bool, x: i64, y: i64) {
        self.point[i] = (x, y);
        let mut k = self.size + i;
        self.dat[k] = exist.then_some((i, i));
        self.max_x[k] = x;
        while k > 1 {
            k /= 2;
            self.update(k);
        }
    }

    /// 点が凸包より上なら `In`、凸包の上なら `On`、下か、左右の範囲の外なら `Out`。O(log n)。
    pub fn side(&self, x: i64, y: i64) -> Inside {
        if self.dat[1].is_none() {
            return Inside::Out;
        }
        let a = (x, y);
        let mut p = 1;
        loop {
            p = self.down_while_trivial(p);
            let (li, ri) = self.dat[p].unwrap();
            let (l, r) = (self.point[li], self.point[ri]);
            if a < l {
                p *= 2;
            } else if a == l || a == r {
                return Inside::On;
            } else if a < r {
                return match Self::ccw(l, a, r) {
                    0 => Inside::On,
                    1 => Inside::Out,
                    _ => Inside::In,
                };
            } else {
                p = 2 * p + 1;
            }
            if p >= 2 * self.size {
                return Inside::Out;
            }
        }
    }

    /// 入っている点 (x, y) についての a x + b y の最小値(`b >= 0`)。点が無ければ `None`。O(log n)。
    pub fn min_dot(&self, a: i64, b: i64) -> Option<i128> {
        self.min_dot_at(1, a, b)
    }

    /// 位置が `[l, r)` の点だけで見た a x + b y の最小値。O(log² n)。
    pub fn min_dot_range(&self, l: usize, r: usize, a: i64, b: i64) -> Option<i128> {
        let (mut l, mut r) = (l + self.size, r + self.size);
        let mut ans: Option<i128> = None;
        let mut take = |p: usize| {
            if let Some(v) = self.min_dot_at(p, a, b) {
                ans = Some(ans.map_or(v, |w| w.min(v)));
            }
        };
        while l < r {
            if l & 1 == 1 {
                take(l);
                l += 1;
            }
            if r & 1 == 1 {
                r -= 1;
                take(r);
            }
            l /= 2;
            r /= 2;
        }
        ans
    }

    /// 下側凸包の点の位置を、左から右へ。出力の点数 × O(log n)。
    pub fn get_hull(&self) -> Vec<usize> {
        let mut res = vec![];
        if self.n > 0 {
            self.dfs(1, 0, self.n - 1, &mut res);
        }
        res
    }

    // 位置が lo 以上 hi 以下の範囲で、節点 p の凸包に残る点
    fn dfs(&self, p: usize, lo: usize, hi: usize, res: &mut Vec<usize>) {
        if self.dat[p].is_none() || hi < lo {
            return;
        }
        let p = self.down_while_trivial(p);
        if self.size <= p {
            res.push(p - self.size);
            return;
        }
        let (l, r) = self.dat[p].unwrap();
        if l >= hi {
            self.dfs(2 * p, lo, hi, res);
        } else if lo >= r {
            self.dfs(2 * p + 1, lo, hi, res);
        } else {
            self.dfs(2 * p, lo, l, res);
            self.dfs(2 * p + 1, r, hi, res);
        }
    }

    // A, B, C は辞書順。x が同じ 2 点は、真上へ向かう辺として扱う
    fn ccw(a: (i64, i64), b: (i64, i64), c: (i64, i64)) -> i32 {
        let (x1, mut y1) = (b.0 - a.0, b.1 - a.1);
        let (x2, mut y2) = (c.0 - b.0, c.1 - b.1);
        if x1 == 0 {
            y1 = 1;
        }
        if x2 == 0 {
            y2 = 1;
        }
        (x1 as i128 * y2 as i128 - x2 as i128 * y1 as i128).signum() as i32
    }

    // 片方の子にしか点が無い間、そちらへ降りる
    fn down_while_trivial(&self, mut p: usize) -> usize {
        while p < self.size {
            if self.dat[2 * p].is_none() {
                p = 2 * p + 1;
            } else if self.dat[2 * p + 1].is_none() {
                p *= 2;
            } else {
                break;
            }
        }
        p
    }

    fn update(&mut self, i: usize) {
        if self.dat[2 * i].is_none() {
            self.dat[i] = self.dat[2 * i + 1];
            self.max_x[i] = self.max_x[2 * i + 1];
        } else if self.dat[2 * i + 1].is_none() {
            self.dat[i] = self.dat[2 * i];
            self.max_x[i] = self.max_x[2 * i];
        } else {
            self.max_x[i] = self.max_x[2 * i + 1];
            self.dat[i] = Some(self.find_bridge(i));
        }
    }

    fn find_bridge(&self, i: usize) -> (usize, usize) {
        let thresh = if ALLOW_180 { 0 } else { 1 };
        let (mut p, mut q) = (2 * i, 2 * i + 1);
        loop {
            p = self.down_while_trivial(p);
            q = self.down_while_trivial(q);
            if self.size <= p && self.size <= q {
                break;
            }
            let ((pl, pr), (ql, qr)) = (self.dat[p].unwrap(), self.dat[q].unwrap());
            let (a, b, c, d) = (self.point[pl], self.point[pr], self.point[ql], self.point[qr]);
            if p >= self.size {
                q = if Self::ccw(b, c, d) < thresh { 2 * q + 1 } else { 2 * q };
            } else if q >= self.size {
                p = if Self::ccw(a, b, c) < thresh { 2 * p } else { 2 * p + 1 };
            } else if Self::ccw(a, b, c) < thresh {
                p *= 2;
            } else if Self::ccw(b, c, d) < thresh {
                q = 2 * q + 1;
            } else {
                // 2 本の橋を延長した交点の x 座標が、左右の境目のどちら側か
                let (x1, y1, x2, y2) = (a.0 as i128, a.1 as i128, b.0 as i128, b.1 as i128);
                let (x3, y3, x4, y4) = (c.0 as i128, c.1 as i128, d.0 as i128, d.1 as i128);
                let num = (x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - x4 * y3);
                let den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4);
                if den == 0 || num <= self.max_x[p] as i128 * den {
                    p = 2 * p + 1;
                } else {
                    q *= 2;
                }
            }
        }
        (p - self.size, q - self.size)
    }

    fn min_dot_at(&self, mut p: usize, a: i64, b: i64) -> Option<i128> {
        assert!(b >= 0);
        self.dat[p]?;
        let dot = |i: usize| a as i128 * self.point[i].0 as i128 + b as i128 * self.point[i].1 as i128;
        loop {
            p = self.down_while_trivial(p);
            if self.size <= p {
                return Some(dot(p - self.size));
            }
            let (l, r) = self.dat[p].unwrap();
            p = if dot(l) <= dot(r) { 2 * p } else { 2 * p + 1 };
        }
    }
}
// endregion

// region: RangeClosestPairQuery
/// 点 `point[l..r]` の中の最近点対の距離の 2 乗を、クエリ `(l, r)` ごとに答える(オフライン)。
/// 座標は 0 以上 2^30 未満、`r - l >= 2`。O(n log X · 定数 + (n log X + q) log n)。
/// r を増やしながら、左端 l ごとの答えを持つ。答えが 2^(k-1) 以上 2^k 未満の l をレベル k と呼び、
/// 幅 2^k の格子に入れておく。1 つの格子には高々 8 点しか入らないので、新しい点の周り 9 マスを見れば足りる。
pub fn range_closest_pair_query(point: &[(i64, i64)], query: &[(usize, usize)]) -> Vec<i64> {
    const K: usize = 30;
    const NIL: u32 = u32::MAX;
    const INF: i64 = 1 << 62;
    let (n, q) = (point.len(), query.len());
    assert!(point.iter().all(|&(x, y)| 0 <= x && x < 1 << K && 0 <= y && y < 1 << K));
    assert!(query.iter().all(|&(l, r)| l + 2 <= r && r <= n));
    let dist = |i: usize, j: usize| {
        let (dx, dy) = (point[i].0 - point[j].0, point[i].1 - point[j].1);
        dx * dx + dy * dy
    };
    // レベルごとの、点が入るマスの番号と、マスごとの 9 近傍
    let mut idx = vec![NIL; K * n];
    let mut nbd: Vec<[u32; 9]> = vec![];
    for k in 1..K {
        let mut mp: FxHashMap<u64, u32> = FxHashMap::default();
        let key = |x: i64, y: i64| (x as u64) << 32 | (y as u64 & 0xffff_ffff);
        for i in 0..n {
            let next = nbd.len() as u32 + mp.len() as u32;
            idx[k * n + i] = *mp.entry(key(point[i].0 >> k, point[i].1 >> k)).or_insert(next);
        }
        nbd.resize(nbd.len() + mp.len(), [NIL; 9]);
        for i in 0..n {
            let (x, y) = (point[i].0 >> k, point[i].1 >> k);
            let me = idx[k * n + i] as usize;
            let mut s = 0;
            for dx in -1..=1 {
                for dy in -1..=1 {
                    nbd[me][s] = mp.get(&key(x + dx, y + dy)).copied().unwrap_or(NIL);
                    s += 1;
                }
            }
        }
    }
    let mut dat = vec![[NIL; 8]; nbd.len()];
    // 区間 chmin・1 点取得の双対セグメント木
    let size = n.next_power_of_two();
    let mut seg = vec![INF; 2 * size];
    let get = |seg: &[i64], i: usize| {
        let mut i = i + size;
        let mut res = seg[i];
        while i > 1 {
            i /= 2;
            res = res.min(seg[i]);
        }
        res
    };
    let mut level = vec![0usize; n];
    let mut query_at: Vec<Vec<usize>> = vec![vec![]; n];
    for (qid, &(_, r)) in query.iter().enumerate() {
        query_at[r - 1].push(qid);
    }
    let mut ans = vec![0; q];
    let mut upd: Vec<(usize, i64)> = vec![];
    for r in 0..n {
        upd.clear();
        for k in 1..K {
            for &cell in &nbd[idx[k * n + r] as usize] {
                if cell != NIL {
                    for &j in &dat[cell as usize] {
                        if j != NIL {
                            upd.push((j as usize, dist(r, j as usize)));
                        }
                    }
                }
            }
        }
        for &(i, d) in &upd {
            if get(&seg, i) < d {
                continue;
            }
            let lv = if d == 0 {
                0
            } else {
                d.ilog2() as usize / 2 + 1
            };
            // 左端が i 以下の答えを d で更新する
            let (mut a, mut b) = (size, size + i + 1);
            while a < b {
                if a & 1 == 1 {
                    seg[a] = seg[a].min(d);
                    a += 1;
                }
                if b & 1 == 1 {
                    b -= 1;
                    seg[b] = seg[b].min(d);
                }
                a /= 2;
                b /= 2;
            }
            // 答えが小さくなった左端を、細かい格子へ移す。レベルは左へ行くほど小さいので、止まったら終わり
            let mut i = i + 1;
            while i > 0 && level[i - 1] > lv {
                i -= 1;
                let slot = dat[idx[level[i] * n + i] as usize]
                    .iter_mut()
                    .find(|j| **j == i as u32)
                    .unwrap();
                *slot = NIL;
                level[i] = lv;
                if lv > 0 {
                    // 1 マス 8 点以下という不変条件が崩れると点を黙って落として答えが狂うので、止める
                    let slot = dat[idx[lv * n + i] as usize].iter_mut().find(|j| **j == NIL);
                    *slot.expect("range_closest_pair_query: 1 マスに 9 点以上入った") = i as u32;
                }
            }
        }
        level[r] = K - 1;
        let slot = dat[idx[(K - 1) * n + r] as usize].iter_mut().find(|j| **j == NIL);
        *slot.expect("range_closest_pair_query: 1 マスに 9 点以上入った") = r as u32;
        for &qid in &query_at[r] {
            ans[qid] = get(&seg, query[qid].0);
        }
    }
    ans
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    fn rnd(lo: i64, hi: i64) -> i64 {
        lo + rng((hi - lo) as u64) as i64
    }

    fn check_hull<const ALLOW_180: bool>() {
        for _ in 0..1500 {
            let (n, r) = (rnd(1, 20) as usize, rnd(1, 8));
            let mut pts: Vec<(i64, i64)> = (0..n).map(|_| (rnd(-r, r + 1), rnd(-r, r + 1))).collect();
            pts.sort();
            pts.dedup();
            let n = pts.len();
            let mut exist: Vec<bool> = (0..n).map(|_| rng(2) == 0).collect();
            let mut seg = LowerConvexHullSegtree::<ALLOW_180>::from_fn(n, |i| (exist[i], pts[i].0, pts[i].1));
            for _ in 0..25 {
                let ccw = LowerConvexHullSegtree::<ALLOW_180>::ccw;
                let mut hull: Vec<usize> = vec![];
                for i in (0..n).filter(|&i| exist[i]) {
                    while hull.len() >= 2 {
                        let c = ccw(pts[hull[hull.len() - 2]], pts[hull[hull.len() - 1]], pts[i]);
                        if c > 0 || (ALLOW_180 && c == 0) {
                            break;
                        }
                        hull.pop();
                    }
                    hull.push(i);
                }
                assert_eq!(seg.get_hull(), hull, "{pts:?} {exist:?}");
                let (a, b) = (rnd(-5, 6), rnd(0, 6));
                let dots = |l: usize, r: usize| {
                    (l..r)
                        .filter(|&i| exist[i])
                        .map(|i| (a * pts[i].0 + b * pts[i].1) as i128)
                        .min()
                };
                assert_eq!(seg.min_dot(a, b), dots(0, n));
                let l = rng(n as u64 + 1) as usize;
                let rr = l + rng((n - l) as u64 + 1) as usize;
                assert_eq!(seg.min_dot_range(l, rr, a, b), dots(l, rr));
                let qp = (rnd(-r - 1, r + 2), rnd(-r - 1, r + 2));
                let want = if hull.is_empty() || qp < pts[hull[0]] || qp > pts[*hull.last().unwrap()] {
                    Inside::Out
                } else if hull.iter().any(|&i| pts[i] == qp) {
                    Inside::On
                } else {
                    let k = hull.iter().position(|&i| pts[i] > qp).unwrap();
                    match ccw(pts[hull[k - 1]], qp, pts[hull[k]]) {
                        0 => Inside::On,
                        1 => Inside::Out,
                        _ => Inside::In,
                    }
                };
                assert_eq!(seg.side(qp.0, qp.1), want, "{pts:?} {exist:?} {qp:?}");
                let i = rng(n as u64) as usize;
                exist[i] = !exist[i];
                seg.set(i, exist[i], pts[i].0, pts[i].1);
            }
        }
    }

    #[test]
    fn lower_hull_segtree_matches_naive() {
        check_hull::<false>();
        check_hull::<true>();
    }

    #[test]
    fn range_closest_pair_matches_naive() {
        for iter in 0..400 {
            let n = rnd(2, 40) as usize;
            let r = [4, 30, 1000, 1 << 30][iter % 4];
            // 近い点のかたまりも混ぜる
            let mut point: Vec<(i64, i64)> = vec![];
            while point.len() < n {
                let (x, y) = (rnd(0, r), rnd(0, r));
                point.push((x, y));
                if rng(3) == 0 && point.len() < n {
                    point.push(((x + rnd(0, 3)).min(r - 1), (y + rnd(0, 3)).min(r - 1)));
                }
            }
            let mut query = vec![];
            for _ in 0..30 {
                let l = rng(n as u64 - 1) as usize;
                let rr = l + 2 + rng((n - l - 1) as u64) as usize;
                query.push((l, rr));
            }
            let got = range_closest_pair_query(&point, &query);
            for (qid, &(l, rr)) in query.iter().enumerate() {
                let mut best = i64::MAX;
                for i in l..rr {
                    for j in l..i {
                        let (dx, dy) = (point[i].0 - point[j].0, point[i].1 - point[j].1);
                        best = best.min(dx * dx + dy * dy);
                    }
                }
                assert_eq!(got[qid], best, "{point:?} {l} {rr}");
            }
        }
    }

    #[test]
    fn range_closest_pair_dense_keeps_cell_invariant() {
        // 狭い範囲に点を詰めても、1 マス 8 点の assert に当たらない
        for r in [8, 16, 64, 256] {
            for _ in 0..20 {
                let point: Vec<(i64, i64)> = (0..300).map(|_| (rnd(0, r), rnd(0, r))).collect();
                let query: Vec<(usize, usize)> = (0..50).map(|i| (i * 5, 300 - i)).collect();
                range_closest_pair_query(&point, &query);
            }
        }
    }
}
