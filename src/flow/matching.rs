//! 移植元: https://maspypy.github.io/library/flow/bipartite_matching_dense.hpp
//!         https://maspypy.github.io/library/flow/rank_maximal_bipartite_matching.hpp

use crate::ds::bit_array::BitArray;
use crate::graph::base::Graph;
use crate::graph::basic::bipartite_coloring;

// region: BipartiteMatchingDense requires=BitArray
/// 密な二部グラフの最大マッチング。左の頂点ごとの隣接をビット列で渡す。$O(N_1^2 N_2 / 64)$。
pub struct BipartiteMatchingDense<'a> {
    n1: usize,
    n2: usize,
    adj: &'a [BitArray],
    /// 左の頂点の相手。
    pub match_1: Vec<Option<usize>>,
    /// 右の頂点の相手。
    pub match_2: Vec<Option<usize>>,
    que: Vec<usize>,
    prev: Vec<Option<usize>>,
    vis: Vec<u64>,
}

impl<'a> BipartiteMatchingDense<'a> {
    /// `adj[u]` は長さ n2 で、左 u と右 v が隣り合うとき v 番目が 1。
    pub fn new(adj: &'a [BitArray], n1: usize, n2: usize) -> Self {
        assert!(adj.len() == n1 && adj.iter().all(|a| a.len() == n2));
        let mut res = Self {
            n1,
            n2,
            adj,
            match_1: vec![None; n1],
            match_2: vec![None; n2],
            que: vec![0; n1],
            prev: vec![None; n1],
            vis: Vec::new(),
        };
        for s in 0..n1 {
            res.bfs(s);
        }
        res
    }

    fn reset_vis(&mut self) {
        self.vis.clear();
        self.vis.resize(self.n2.div_ceil(64), !0);
    }

    fn bfs(&mut self, s: usize) {
        if self.match_1[s].is_some() {
            return;
        }
        let (mut l, mut r) = (0, 0);
        self.prev[s] = None;
        self.reset_vis();
        self.que[r] = s;
        r += 1;
        while l < r {
            let u = self.que[l];
            l += 1;
            for w in 0..self.vis.len() {
                let mut x = self.vis[w] & self.adj[u].dat[w];
                self.vis[w] &= !x;
                while x != 0 {
                    let v = w << 6 | x.trailing_zeros() as usize;
                    x &= x - 1;
                    if let Some(m) = self.match_2[v] {
                        self.que[r] = m;
                        r += 1;
                        self.prev[m] = Some(u);
                        continue;
                    }
                    // 増加路を逆にたどって付け替える
                    let (mut a, mut b) = (Some(u), Some(v));
                    while let Some(x) = a {
                        let t = self.match_1[x];
                        self.match_1[x] = b;
                        self.match_2[b.unwrap()] = Some(x);
                        a = self.prev[x];
                        b = t;
                    }
                    return;
                }
            }
        }
    }

    /// マッチングの辺 (左, 右)。
    pub fn matching(&self) -> Vec<(usize, usize)> {
        (0..self.n1).filter_map(|v| Some((v, self.match_1[v]?))).collect()
    }

    /// 最小頂点被覆 (左の頂点, 右の頂点)。大きさは最大マッチングと同じ。
    pub fn vertex_cover(&mut self) -> (Vec<usize>, Vec<usize>) {
        let mut que = Vec::with_capacity(self.n1);
        self.reset_vis();
        let mut done = vec![false; self.n1];
        for i in 0..self.n1 {
            if self.match_1[i].is_none() {
                done[i] = true;
                que.push(i);
            }
        }
        let mut l = 0;
        while l < que.len() {
            let a = que[l];
            l += 1;
            for w in 0..self.vis.len() {
                let mut x = self.vis[w] & self.adj[a].dat[w];
                self.vis[w] &= !x;
                while x != 0 {
                    let b = w << 6 | x.trailing_zeros() as usize;
                    x &= x - 1;
                    let to = self.match_2[b].unwrap();
                    if !done[to] {
                        done[to] = true;
                        que.push(to);
                    }
                }
            }
        }
        let left = (0..self.n1).filter(|&i| !done[i]).collect();
        let right = (0..self.n2)
            .filter(|&i| self.vis[i >> 6] & (1 << (i & 63)) == 0)
            .collect();
        (left, right)
    }
}
// endregion

// region: RankMaximalBipartiteMatching requires=Graph,BipartiteColoring
/// 辺に 0 以上 K 未満の重みがついた二部グラフで、
/// (重み K-1 の辺の本数, 重み K-2 の本数, ...) が辞書順で最大になるマッチングを求める。
pub struct RankMaximalBipartiteMatching<'a> {
    n: usize,
    g: &'a Graph<i64, false>,
    color: Vec<usize>,
    dist: Vec<i32>,
    /// 各頂点の相手。
    pub mate: Vec<Option<usize>>,
    que: Vec<usize>,
    vis: Vec<bool>,
    vcover: Vec<bool>,
    // 辺の管理。頂点 v の辺のうち [lid, mid) が有効、[mid, rid) がまだ無効
    dat: Vec<(usize, i64)>,
    lid: Vec<usize>,
    mid: Vec<usize>,
    rid: Vec<usize>,
}

impl<'a> RankMaximalBipartiteMatching<'a> {
    /// 辺のコストを重みとして使う。二部グラフでなければ panic。
    pub fn new(g: &'a Graph<i64, false>) -> Self {
        let n = g.n();
        let mut unit = Graph::<i64, false>::new(n);
        for e in g.edges() {
            unit.add(e.frm, e.to, 1);
        }
        unit.build();
        let color = bipartite_coloring(&unit).expect("二部グラフでない");
        let k = g.edges().iter().map(|e| e.cost).max().unwrap_or(0) + 1;
        let mut res = Self {
            n,
            g,
            color,
            dist: vec![-1; n],
            mate: vec![None; n],
            que: vec![0; n],
            vis: vec![false; n],
            vcover: vec![false; n],
            dat: Vec::new(),
            lid: Vec::new(),
            mid: Vec::new(),
            rid: Vec::new(),
        };
        for v in 0..n {
            res.lid.push(res.dat.len());
            if res.color[v] == 0 {
                for e in &g[v] {
                    res.dat.push((e.to, e.cost));
                }
            }
        }
        res.lid.push(res.dat.len());
        res.mid = res.lid[..n].to_vec();
        res.rid = res.lid[1..].to_vec();
        for w in (0..k).rev() {
            res.solve(w);
        }
        res
    }

    fn solve(&mut self, k: i64) {
        let n = self.n;
        // 重み k の辺を有効にする
        for v in 0..n {
            if self.vcover[v] {
                continue;
            }
            for i in self.mid[v]..self.rid[v] {
                if self.dat[i].1 == k {
                    self.dat.swap(self.mid[v], i);
                    self.mid[v] += 1;
                }
            }
        }
        loop {
            self.bfs();
            self.vis.fill(false);
            let mut flow = 0;
            for v in 0..n {
                if self.color[v] == 0 && self.mate[v].is_none() && self.dfs(v) {
                    flow += 1;
                }
            }
            if flow == 0 {
                break;
            }
        }
        for v in 0..n {
            self.vcover[v] = (self.color[v] == 1) ^ (self.dist[v] == -1);
        }
        // 最小頂点被覆の頂点は、ここまでの重みの大きい辺の最大マッチングで全部使われている。
        // どの最大マッチングの辺も被覆の頂点をちょうど 1 つ含むので、両端が被覆に入る辺は今後も使われない。
        // 有効な辺のうち、両端が頂点被覆に入っているものを消す
        for v in 0..n {
            if !self.vcover[v] {
                continue;
            }
            for i in (self.lid[v]..self.mid[v]).rev() {
                if self.vcover[self.dat[i].0] {
                    self.dat.swap(i, self.mid[v] - 1);
                    self.dat.swap(self.mid[v] - 1, self.rid[v] - 1);
                    self.mid[v] -= 1;
                    self.rid[v] -= 1;
                }
            }
        }
        // 被覆の頂点に重みの小さい辺を使わせると、大きい辺の本数が減ってしまう。
        // 無効な辺のうち、どちらかの端が頂点被覆に入っているものを消す
        for v in 0..n {
            if self.vcover[v] {
                self.rid[v] = self.mid[v];
                continue;
            }
            for i in (self.mid[v]..self.rid[v]).rev() {
                if self.vcover[self.dat[i].0] {
                    self.dat.swap(i, self.rid[v] - 1);
                    self.rid[v] -= 1;
                }
            }
        }
    }

    fn bfs(&mut self) {
        self.dist.fill(-1);
        let (mut ql, mut qr) = (0, 0);
        for v in 0..self.n {
            if self.color[v] == 0 && self.mate[v].is_none() {
                self.que[qr] = v;
                qr += 1;
                self.dist[v] = 0;
            }
        }
        while ql < qr {
            let v = self.que[ql];
            ql += 1;
            for i in self.lid[v]..self.mid[v] {
                let to = self.dat[i].0;
                self.dist[to] = 0;
                if let Some(w) = self.mate[to] {
                    if self.dist[w] == -1 {
                        self.dist[w] = self.dist[v] + 1;
                        self.que[qr] = w;
                        qr += 1;
                    }
                }
            }
        }
    }

    fn dfs(&mut self, v: usize) -> bool {
        self.vis[v] = true;
        for i in self.lid[v]..self.mid[v] {
            let to = self.dat[i].0;
            let ok = match self.mate[to] {
                None => true,
                Some(w) => !self.vis[w] && self.dist[w] == self.dist[v] + 1 && self.dfs(w),
            };
            if ok {
                self.mate[to] = Some(v);
                self.mate[v] = Some(to);
                return true;
            }
        }
        false
    }

    /// マッチングに使う辺の番号。多重辺では重みが最大のものを選ぶ。
    pub fn get_matching_edges(&self) -> Vec<usize> {
        let mut best: Vec<Option<(i64, usize)>> = vec![None; self.n];
        for e in self.g.edges() {
            let (a, b) = if self.color[e.frm] == 1 {
                (e.to, e.frm)
            } else {
                (e.frm, e.to)
            };
            if self.mate[a] == Some(b) && best[a].is_none_or(|x| x.0 < e.cost) {
                best[a] = Some((e.cost, e.id));
            }
        }
        best.into_iter().flatten().map(|x| x.1).collect()
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flow::bipartite_matching::BipartiteMatching;
    use crate::random::rng;

    #[test]
    fn dense_vs_sparse() {
        for _ in 0..2000 {
            let (n1, n2) = (rng(8) as usize, rng(if rng(4) == 0 { 150 } else { 8 }) as usize);
            let p = 1 + rng(5);
            let mut adj = vec![BitArray::new(n2, false); n1];
            let mut es = Vec::new();
            for a in 0..n1 {
                for b in 0..n2 {
                    if rng(p) == 0 {
                        adj[a].set(b, true);
                        es.push((a, b));
                    }
                }
            }
            let mut x = BipartiteMatchingDense::new(&adj, n1, n2);
            let want = BipartiteMatching::new(n1, n2, &es).size();
            let m = x.matching();
            assert_eq!(m.len(), want);
            let mut used = vec![false; n2];
            for &(a, b) in &m {
                assert!(adj[a].get(b) && !used[b] && x.match_2[b] == Some(a));
                used[b] = true;
            }
            let (left, right) = x.vertex_cover();
            assert_eq!(left.len() + right.len(), want);
            assert!(es.iter().all(|&(a, b)| left.contains(&a) || right.contains(&b)));
        }
    }

    #[test]
    fn rank_maximal_brute() {
        for _ in 0..3000 {
            let (n1, n2) = (rng(5) as usize, rng(5) as usize);
            let n = n1 + n2;
            // 左右の番号を混ぜる
            let mut perm: Vec<usize> = (0..n).collect();
            for i in 1..n {
                perm.swap(i, rng(i as u64 + 1) as usize);
            }
            let k = 1 + rng(4) as i64;
            let mut g = Graph::<i64, false>::new(n);
            let mut es = Vec::new();
            if n1 > 0 && n2 > 0 {
                for _ in 0..rng(9) {
                    let (a, b, w) = (
                        perm[rng(n1 as u64) as usize],
                        perm[n1 + rng(n2 as u64) as usize],
                        rng(k as u64) as i64,
                    );
                    if rng(2) == 0 {
                        g.add(a, b, w);
                    } else {
                        g.add(b, a, w);
                    }
                    es.push((a, b, w));
                }
            }
            g.build();
            let kk = es.iter().map(|e| e.2).max().unwrap_or(0) as usize + 1;
            let score = |ids: &[usize]| -> Vec<usize> {
                let mut c = vec![0; kk];
                for &i in ids {
                    c[kk - 1 - es[i].2 as usize] += 1;
                }
                c
            };
            let mut best = vec![0; kk];
            for s in 0u32..1 << es.len() {
                let ids: Vec<usize> = (0..es.len()).filter(|&i| s & (1 << i) != 0).collect();
                let mut used = vec![false; n];
                let mut ok = true;
                for &i in &ids {
                    ok &= !used[es[i].0] && !used[es[i].1];
                    used[es[i].0] = true;
                    used[es[i].1] = true;
                }
                if ok {
                    best = best.max(score(&ids));
                }
            }
            let x = RankMaximalBipartiteMatching::new(&g);
            let ids = x.get_matching_edges();
            let mut used = vec![false; n];
            for &i in &ids {
                assert!(!used[es[i].0] && !used[es[i].1]);
                used[es[i].0] = true;
                used[es[i].1] = true;
            }
            assert_eq!(score(&ids), best);
        }
    }
}
