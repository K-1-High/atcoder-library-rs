//! 移植元: https://maspypy.github.io/library/matroid/ の
//! graphic_matroid, partition_matroid, matroid_intersection, K_forest

use ac_library::MfGraph;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

// region: MatroidIntersection
/// マトロイドの独立性オラクル。`prepare(&i)` で今の独立集合 I を渡してから、問い合わせる。
pub trait Matroid {
    /// 台集合の大きさ。
    fn size(&self) -> usize;
    fn prepare(&mut self, i: &[bool]);
    /// I に要素 e(I に入っていない)を足しても独立か。
    fn can_add(&self, e: usize) -> bool;
}

/// 交差の 1 つ目のマトロイド用。I の要素 e を除くと足せるようになる j を列挙する。
pub trait MatroidRmAdd: Matroid {
    fn for_rm_add(&self, e: usize, f: &mut dyn FnMut(usize));
}

/// 交差の 2 つ目のマトロイド用。I にない要素 e を足したとき、代わりに除けば独立に戻る j を列挙する。
pub trait MatroidAddRm: Matroid {
    fn for_add_rm(&self, e: usize, f: &mut dyn FnMut(usize));
}

/// グラフ的マトロイド(台集合は辺、独立 = 閉路を含まない)。
pub struct GraphicMatroid {
    n: usize,
    edges: Vec<(usize, usize)>,
    adj: Vec<Vec<(usize, usize)>>,
    i: Vec<bool>,
    root: Vec<usize>,
    dep: Vec<usize>,
    // 親への辺の番号
    par: Vec<usize>,
}

impl GraphicMatroid {
    pub fn new(n: usize, edges: &[(usize, usize)]) -> Self {
        let mut adj = vec![vec![]; n];
        for (id, &(a, b)) in edges.iter().enumerate() {
            adj[a].push((b, id));
            adj[b].push((a, id));
        }
        Self {
            n,
            edges: edges.to_vec(),
            adj,
            i: vec![],
            root: vec![],
            dep: vec![],
            par: vec![],
        }
    }
}

impl Matroid for GraphicMatroid {
    fn size(&self) -> usize {
        self.edges.len()
    }
    fn prepare(&mut self, i: &[bool]) {
        assert_eq!(i.len(), self.edges.len());
        self.i = i.to_vec();
        self.root = vec![usize::MAX; self.n];
        self.dep = vec![0; self.n];
        self.par = vec![usize::MAX; self.n];
        // I の辺が作る森を、成分ごとに BFS で根つきにする
        for s in 0..self.n {
            if self.root[s] != usize::MAX {
                continue;
            }
            self.root[s] = s;
            let mut que = vec![s];
            let mut ql = 0;
            while ql < que.len() {
                let v = que[ql];
                ql += 1;
                for &(to, id) in &self.adj[v] {
                    if self.i[id] && self.root[to] == usize::MAX {
                        self.root[to] = s;
                        self.dep[to] = self.dep[v] + 1;
                        self.par[to] = id;
                        que.push(to);
                    }
                }
            }
        }
    }
    fn can_add(&self, e: usize) -> bool {
        let (a, b) = self.edges[e];
        self.root[a] != self.root[b]
    }
}

impl MatroidAddRm for GraphicMatroid {
    fn for_add_rm(&self, e: usize, f: &mut dyn FnMut(usize)) {
        debug_assert!(!self.i[e]);
        let (mut a, mut b) = self.edges[e];
        if self.root[a] != self.root[b] {
            // 足しても閉路ができないので、どれを除いてもよい
            (0..self.edges.len()).filter(|&j| self.i[j]).for_each(f);
            return;
        }
        // 閉路になる a - b の道の辺
        let up = |v: usize, j: usize| self.edges[j].0 ^ self.edges[j].1 ^ v;
        if self.dep[a] > self.dep[b] {
            std::mem::swap(&mut a, &mut b);
        }
        while self.dep[a] < self.dep[b] {
            let j = self.par[b];
            f(j);
            b = up(b, j);
        }
        while a != b {
            let (ja, jb) = (self.par[a], self.par[b]);
            f(ja);
            f(jb);
            a = up(a, ja);
            b = up(b, jb);
        }
    }
}

/// 分割マトロイド(各要素に色があり、色 c は `capacity[c]` 個まで)。
pub struct PartitionMatroid {
    color: Vec<usize>,
    cap: Vec<usize>,
    cnt: Vec<usize>,
    by_color: Vec<Vec<usize>>,
    i: Vec<bool>,
}

impl PartitionMatroid {
    pub fn new(color: &[usize], capacity: &[usize]) -> Self {
        let mut by_color = vec![vec![]; capacity.len()];
        for (e, &c) in color.iter().enumerate() {
            by_color[c].push(e);
        }
        Self {
            color: color.to_vec(),
            cap: capacity.to_vec(),
            cnt: vec![],
            by_color,
            i: vec![],
        }
    }
}

impl Matroid for PartitionMatroid {
    fn size(&self) -> usize {
        self.color.len()
    }
    fn prepare(&mut self, i: &[bool]) {
        self.i = i.to_vec();
        self.cnt = vec![0; self.cap.len()];
        for (e, &c) in self.color.iter().enumerate() {
            self.cnt[c] += i[e] as usize;
        }
    }
    fn can_add(&self, e: usize) -> bool {
        self.cnt[self.color[e]] < self.cap[self.color[e]]
    }
}

impl MatroidRmAdd for PartitionMatroid {
    fn for_rm_add(&self, e: usize, f: &mut dyn FnMut(usize)) {
        debug_assert!(self.i[e]);
        let c = self.color[e];
        // 余裕がある色の要素は、もともと足せる(始点になっている)
        if self.cnt[c] < self.cap[c] {
            return;
        }
        self.by_color[c].iter().copied().filter(|&j| !self.i[j]).for_each(f);
    }
}

/// 重みつきマトロイド交差。2 つのマトロイドの両方で独立な集合を、大きさを 1 ずつ増やしながら、
/// 各大きさで重み最大に保つ(最短路による増加路 + ポテンシャル)。
/// https://codeforces.com/contest/1556/problem/H
pub struct MatroidIntersection<'a, M1: MatroidRmAdd, M2: MatroidAddRm> {
    m1: &'a mut M1,
    m2: &'a mut M2,
    n: usize,
    weight: Vec<i64>,
    pot: Vec<i64>,
}

impl<'a, M1: MatroidRmAdd, M2: MatroidAddRm> MatroidIntersection<'a, M1, M2> {
    pub fn new(m1: &'a mut M1, m2: &'a mut M2, weight: &[i64]) -> Self {
        let n = m1.size();
        assert!(n == m2.size() && n == weight.len());
        Self {
            m1,
            m2,
            n,
            weight: weight.to_vec(),
            pot: vec![0; n],
        }
    }

    /// 共通独立集合 I の大きさを 1 増やす。増やせたら重みの増分を返し、増やせなければ `None`(I はそのまま)。
    /// 空集合から始めて繰り返し呼ぶと、I は各大きさでの重み最大の共通独立集合になる。
    pub fn step(&mut self, i: &mut [bool]) -> Option<i64> {
        const INF: i64 = 1 << 60;
        let n = self.n;
        assert_eq!(i.len(), n);
        self.m1.prepare(i);
        self.m2.prepare(i);
        // 実際の距離 = pot + dist
        let mut dist = vec![INF; n];
        let mut par = vec![usize::MAX; n];
        let mut que = BinaryHeap::new();
        for v in 0..n {
            if !i[v] && self.m1.can_add(v) {
                dist[v] = -self.weight[v] - self.pot[v];
                que.push(Reverse((dist[v], v)));
            }
        }
        let (mut t, mut best) = (usize::MAX, INF);
        while let Some(Reverse((pri, v))) = que.pop() {
            if pri != dist[v] {
                continue;
            }
            if !i[v] && self.m2.can_add(v) && dist[v] + self.pot[v] < best {
                best = dist[v] + self.pot[v];
                t = v;
            }
            let (dv, pv) = (dist[v], self.pot[v]);
            let (weight, pot) = (&self.weight, &self.pot);
            let mut relax = |w: usize, x: i64| {
                debug_assert!(x >= 0);
                if dv + x < dist[w] {
                    dist[w] = dv + x;
                    par[w] = v;
                    que.push(Reverse((dist[w], w)));
                }
            };
            if i[v] {
                self.m1.for_rm_add(v, &mut |w| relax(w, -weight[w] + pv - pot[w]));
            } else {
                self.m2.for_add_rm(v, &mut |w| relax(w, weight[w] + pv - pot[w]));
            }
        }
        if t == usize::MAX {
            return None;
        }
        let ans = -(self.pot[t] + dist[t]);
        for v in 0..n {
            if dist[v] < INF {
                self.pot[v] += dist[v];
            }
        }
        // ポテンシャルを反転後の I に合わせて取り替える(次の step の最短路で辺の長さが負にならないようにする)
        let (mut w1, mut w2) = (vec![0; n], vec![0; n]);
        for v in 0..n {
            if i[v] {
                w1[v] = self.pot[v];
                w2[v] = self.weight[v] - self.pot[v];
            } else {
                w1[v] = self.weight[v] + self.pot[v];
                w2[v] = -self.pot[v];
            }
        }
        let mut v = t;
        while v != usize::MAX {
            i[v] = !i[v];
            v = par[v];
        }
        for v in 0..n {
            self.pot[v] = if i[v] { w1[v] } else { -w2[v] };
        }
        Some(ans)
    }
}
// endregion

// region: KForest
/// 多重辺 (a, b, 重複度) の集まりが、K 個の森に分けられるか(どの頂点集合 S についても、S の中の辺が K(|S| - 1) 本以下か)。
/// 最大流を N 回。https://codeforces.com/contest/1951/problem/I
pub fn is_k_forest(k: i64, n: usize, dat: &[(usize, usize, i64)]) -> bool {
    const INF: i64 = 1 << 60;
    let m = dat.len();
    let sm: i64 = dat.iter().map(|d| d.2).sum();
    if n == 0 {
        return sm == 0;
    }
    if sm > k * (n as i64 - 1) {
        return false;
    }
    let (s, t) = (0, 1 + n + m);
    for r in 0..n {
        // 各頂点(r 以外)が K 本ずつ辺を引き受ける割り当てがあるか
        let mut g = MfGraph::<i64>::new(t + 1);
        for v in 0..n {
            if v != r {
                g.add_edge(s, 1 + v, k);
            }
        }
        for (i, &(a, b, c)) in dat.iter().enumerate() {
            g.add_edge(1 + a, 1 + n + i, INF);
            g.add_edge(1 + b, 1 + n + i, INF);
            g.add_edge(1 + n + i, t, c);
        }
        if g.flow(s, t) < sm {
            return false;
        }
    }
    true
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;
    use ac_library::Dsu;

    #[test]
    fn rainbow_forest() {
        for _ in 0..300 {
            let n = 1 + rng(6) as usize;
            let m = rng(9) as usize;
            let edges: Vec<(usize, usize)> = (0..m)
                .map(|_| (rng(n as u64) as usize, rng(n as u64) as usize))
                .collect();
            let nc = 1 + rng(4) as usize;
            let color: Vec<usize> = (0..m).map(|_| rng(nc as u64) as usize).collect();
            let cap: Vec<usize> = (0..nc).map(|_| rng(3) as usize).collect();
            let weight: Vec<i64> = (0..m).map(|_| rng(21) as i64 - 5).collect();
            // 全探索: 大きさごとの重み最大
            let mut best: Vec<Option<i64>> = vec![None; m + 1];
            for s in 0..1usize << m {
                let sel: Vec<usize> = (0..m).filter(|i| s & (1 << i) != 0).collect();
                let mut uf = Dsu::new(n);
                let forest = sel.iter().all(|&i| {
                    !uf.same(edges[i].0, edges[i].1) && {
                        uf.merge(edges[i].0, edges[i].1);
                        true
                    }
                });
                let mut cnt = vec![0; nc];
                sel.iter().for_each(|&i| cnt[color[i]] += 1);
                if forest && (0..nc).all(|c| cnt[c] <= cap[c]) {
                    let w: i64 = sel.iter().map(|&i| weight[i]).sum();
                    let b = &mut best[sel.len()];
                    *b = Some(b.map_or(w, |x| x.max(w)));
                }
            }
            let mut m1 = PartitionMatroid::new(&color, &cap);
            let mut m2 = GraphicMatroid::new(n, &edges);
            let mut mi = MatroidIntersection::new(&mut m1, &mut m2, &weight);
            let mut i = vec![false; m];
            let mut total = 0;
            let mut k = 0;
            assert_eq!(best[0], Some(0));
            while let Some(gain) = mi.step(&mut i) {
                total += gain;
                k += 1;
                assert_eq!(i.iter().filter(|&&b| b).count(), k);
                assert_eq!(best[k], Some(total), "{edges:?} {color:?} {cap:?} {weight:?}");
                assert_eq!((0..m).filter(|&e| i[e]).map(|e| weight[e]).sum::<i64>(), total);
            }
            assert!(k == m || best[k + 1].is_none());
        }
    }

    #[test]
    fn k_forest() {
        for _ in 0..500 {
            let n = 1 + rng(6) as usize;
            let k = rng(4) as i64;
            let dat: Vec<(usize, usize, i64)> = (0..rng(6))
                .map(|_| (rng(n as u64) as usize, rng(n as u64) as usize, rng(4) as i64))
                .filter(|d| d.0 != d.1)
                .collect();
            // Nash-Williams: どの S でも、中の辺 <= K (|S| - 1)
            let want = (1..1usize << n).all(|s| {
                let e: i64 = dat
                    .iter()
                    .filter(|d| s & (1 << d.0) != 0 && s & (1 << d.1) != 0)
                    .map(|d| d.2)
                    .sum();
                e <= k * (s.count_ones() as i64 - 1)
            });
            assert_eq!(is_k_forest(k, n, &dat), want, "{k} {n} {dat:?}");
        }
    }
}
