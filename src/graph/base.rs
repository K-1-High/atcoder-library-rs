//! 移植元: https://maspypy.github.io/library/graph/base.hpp

use std::cell::RefCell;
use std::ops::Index;

// region: Graph
/// 辺。`id` は `add` した順番(0 始まり)。無向グラフでは逆向きの辺も同じ `id` を持つ。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Edge<T> {
    pub frm: usize,
    pub to: usize,
    pub cost: T,
    pub id: usize,
}

/// 隣接リストを CSR(1本の配列 + 各頂点の開始位置)で持つグラフ。
/// `add` で辺を足し、`build` のあと `g[v]` で v から出る辺のスライスが取れる。
/// `Vec<Vec<Edge>>` より確保が1回で済み、キャッシュにも乗りやすい。
/// C++ の `get_eid` は `edge_id_map`(graph/misc3.rs)にある。次数は呼ぶたびに数える。
pub struct Graph<T, const DIRECTED: bool> {
    n: usize,
    edges: Vec<Edge<T>>,
    indptr: Vec<usize>,
    csr: Vec<Edge<T>>,
    prepared: bool,
    /// `rearrange` の作業領域(頂点の新しい番号、使った辺の印)
    scratch: RefCell<(Vec<u32>, Vec<bool>)>,
}

impl<T: Copy, const DIRECTED: bool> Graph<T, DIRECTED> {
    pub fn new(n: usize) -> Self {
        Graph {
            n,
            edges: Vec::new(),
            indptr: Vec::new(),
            csr: Vec::new(),
            prepared: false,
            scratch: RefCell::new((Vec::new(), Vec::new())),
        }
    }
    /// 辺の列 `(frm, to, cost)` から build 済みのグラフを作る(`new`・`add` のループ・`build` の 3 行の代わり)。
    /// 辺の `id` は列の順。
    pub fn from_edges(n: usize, edges: &[(usize, usize, T)]) -> Self {
        let mut g = Self::new(n);
        for &(a, b, c) in edges {
            g.add(a, b, c);
        }
        g.build();
        g
    }
    pub fn n(&self) -> usize {
        self.n
    }
    pub fn m(&self) -> usize {
        self.edges.len()
    }
    /// `add` した順の辺の一覧。
    pub fn edges(&self) -> &[Edge<T>] {
        &self.edges
    }
    pub fn add(&mut self, frm: usize, to: usize, cost: T) {
        assert!(!self.prepared, "build のあとに辺は足せない");
        assert!(frm < self.n && to < self.n);
        let id = self.edges.len();
        self.edges.push(Edge { frm, to, cost, id });
    }
    /// 辺の `id` を指定して足す(`rearrange` で元の辺番号を残すときなど)。
    pub fn add_with_id(&mut self, frm: usize, to: usize, cost: T, id: usize) {
        assert!(!self.prepared, "build のあとに辺は足せない");
        assert!(frm < self.n && to < self.n);
        self.edges.push(Edge { frm, to, cost, id });
    }
    /// 各頂点の次数(有向なら入次数 + 出次数)。自己ループは 2 と数える。
    pub fn deg_array(&self) -> Vec<usize> {
        let mut deg = vec![0; self.n];
        for e in &self.edges {
            deg[e.frm] += 1;
            deg[e.to] += 1;
        }
        deg
    }
    /// (入次数, 出次数)。
    pub fn deg_array_inout(&self) -> (Vec<usize>, Vec<usize>) {
        let (mut indeg, mut outdeg) = (vec![0; self.n], vec![0; self.n]);
        for e in &self.edges {
            indeg[e.to] += 1;
            outdeg[e.frm] += 1;
        }
        (indeg, outdeg)
    }
    /// 頂点 `vs[i]` が新しいグラフの頂点 i になる誘導部分グラフ。
    /// `keep_eid` なら辺の `id` を元のまま残す。計算量は `vs` の次数の和(作業領域は使い回す)。
    pub fn rearrange(&self, vs: &[usize], keep_eid: bool) -> Graph<T, DIRECTED> {
        let mut guard = self.scratch.borrow_mut();
        let (new_idx, used_e) = &mut *guard;
        if new_idx.len() != self.n {
            *new_idx = vec![u32::MAX; self.n];
        }
        for (i, &v) in vs.iter().enumerate() {
            new_idx[v] = i as u32;
        }
        let mut g = Graph::new(vs.len());
        let mut history = vec![];
        for &v in vs {
            for e in &self[v] {
                if used_e.len() <= e.id {
                    used_e.resize(e.id + 1, false);
                }
                if used_e[e.id] {
                    continue;
                }
                let (a, b) = (new_idx[e.frm], new_idx[e.to]);
                if a != u32::MAX && b != u32::MAX {
                    history.push(e.id);
                    used_e[e.id] = true;
                    if keep_eid {
                        g.add_with_id(a as usize, b as usize, e.cost, e.id);
                    } else {
                        g.add(a as usize, b as usize, e.cost);
                    }
                }
            }
        }
        for &v in vs {
            new_idx[v] = u32::MAX;
        }
        for id in history {
            used_e[id] = false;
        }
        g.build();
        g
    }
    pub fn build(&mut self) {
        assert!(!self.prepared);
        self.prepared = true;
        let mut indptr = vec![0; self.n + 1];
        for e in &self.edges {
            indptr[e.frm + 1] += 1;
            if !DIRECTED {
                indptr[e.to + 1] += 1;
            }
        }
        for v in 0..self.n {
            indptr[v + 1] += indptr[v];
        }
        let mut counter = indptr.clone();
        let mut csr: Vec<Option<Edge<T>>> = vec![None; indptr[self.n]];
        for &e in &self.edges {
            csr[counter[e.frm]] = Some(e);
            counter[e.frm] += 1;
            if !DIRECTED {
                csr[counter[e.to]] = Some(Edge {
                    frm: e.to,
                    to: e.frm,
                    ..e
                });
                counter[e.to] += 1;
            }
        }
        self.csr = csr.into_iter().map(|e| e.unwrap()).collect();
        self.indptr = indptr;
    }
}

impl<const DIRECTED: bool> Graph<i64, DIRECTED> {
    /// 重みなしの辺の列 `(frm, to)` から build 済みのグラフを作る。重みはすべて 1。
    pub fn from_pairs(n: usize, edges: &[(usize, usize)]) -> Self {
        let mut g = Self::new(n);
        for &(a, b) in edges {
            g.add(a, b, 1);
        }
        g.build();
        g
    }
}

impl<T: Copy> Graph<T, false> {
    /// 無向の木を、根 `root` から葉へ向かう有向の木にする。辺の順番(`id`)は元のまま。
    pub fn to_directed_tree(&self, root: usize) -> Graph<T, true> {
        assert!(self.prepared && self.edges.len() + 1 == self.n);
        let mut par = vec![usize::MAX; self.n];
        let mut st = vec![root];
        par[root] = root;
        while let Some(v) = st.pop() {
            for e in &self[v] {
                if par[e.to] == usize::MAX {
                    par[e.to] = v;
                    st.push(e.to);
                }
            }
        }
        let mut g = Graph::new(self.n);
        for e in &self.edges {
            let (a, b) = if par[e.frm] == e.to && e.frm != root {
                (e.to, e.frm)
            } else {
                (e.frm, e.to)
            };
            assert!(par[b] == a);
            g.add_with_id(a, b, e.cost, e.id);
        }
        g.build();
        g
    }
}

impl<T, const DIRECTED: bool> Index<usize> for Graph<T, DIRECTED> {
    type Output = [Edge<T>];
    fn index(&self, v: usize) -> &[Edge<T>] {
        assert!(self.prepared, "build を先に呼ぶ");
        &self.csr[self.indptr[v]..self.indptr[v + 1]]
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_edges_matches_add_build() {
        let es = [(0, 1, 5), (1, 2, 7), (2, 0, 1), (1, 1, 3)];
        let ps: Vec<(usize, usize)> = es.iter().map(|&(a, b, _)| (a, b)).collect();
        let mut want = Graph::<i64, false>::new(3);
        es.iter().for_each(|&(a, b, c)| want.add(a, b, c));
        want.build();
        let got = Graph::<i64, false>::from_edges(3, &es);
        let unit = Graph::<i64, true>::from_pairs(3, &ps);
        for v in 0..3 {
            assert_eq!(got[v], want[v]);
            assert!(unit[v].iter().all(|e| e.cost == 1 && e.frm == v));
            assert_eq!(unit[v].len(), es.iter().filter(|e| e.0 == v).count());
        }
        assert_eq!((got.m(), unit.m()), (4, 4));
    }

    #[test]
    fn csr_matches_adjacency_lists() {
        let mut s = 777u64;
        let mut next = |m: u64| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % m) as usize
        };
        let n = 20;
        let mut und: Graph<i64, false> = Graph::new(n);
        let mut dir: Graph<i64, true> = Graph::new(n);
        let mut adj_u = vec![vec![]; n];
        let mut adj_d = vec![vec![]; n];
        for id in 0..50 {
            let (a, b, c) = (next(n as u64), next(n as u64), next(100) as i64);
            und.add(a, b, c);
            dir.add(a, b, c);
            adj_u[a].push((b, c, id));
            adj_u[b].push((a, c, id));
            adj_d[a].push((b, c, id));
        }
        und.build();
        dir.build();
        for v in 0..n {
            let mut got: Vec<_> = und[v].iter().map(|e| (e.to, e.cost, e.id)).collect();
            got.sort();
            adj_u[v].sort();
            assert_eq!(got, adj_u[v]);
            assert!(und[v].iter().all(|e| e.frm == v));
            let got: Vec<_> = dir[v].iter().map(|e| (e.to, e.cost, e.id)).collect();
            assert_eq!(got, adj_d[v]);
        }
    }
}
