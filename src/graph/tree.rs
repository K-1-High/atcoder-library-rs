//! 移植元: https://maspypy.github.io/library/graph/tree.hpp

use crate::graph::base::Graph;
use std::ops::{Add, Sub};

// region: Tree requires=Graph
/// `path_decomposition_detail` が返す区間の種類。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PathKind {
    HeavyUp,
    LightUp,
    HeavyDown,
    LightDown,
}

/// HLD(重軽分解)済みの根付き木。LCA・k 個上の祖先・距離・パス分解などを O(log n) で答える。
///
/// 頂点を「重い子を先に辿る DFS 順」に並べ、`lid[v]` をその順番、`[lid[v], rid[v])` を
/// v の部分木とする。`order[lid[v]] == v`。パス分解はこの順番上の区間の列になるので、
/// 区間を `Segtree` に載せればパス上の集約ができる。
/// C++ の `-1` 番兵(根の親、根の辺、`jump` の失敗)は `Option` にした。
/// C++ の HLD=false 版(重い子を選ばない DFS 順)は移植していない。
pub struct Tree<T> {
    pub n: usize,
    pub lid: Vec<usize>,
    pub rid: Vec<usize>,
    pub head: Vec<usize>,
    pub order: Vec<usize>,
    pub parent: Vec<Option<usize>>,
    pub depth: Vec<usize>,
    pub depth_weighted: Vec<T>,
    /// 頂点 v と親を結ぶ辺の id(根は `None`)
    pub v_to_e: Vec<Option<usize>>,
    /// 辺 id の子側の頂点
    pub e_to_v: Vec<usize>,
}

impl<T> Tree<T>
where
    T: Copy + Default + Add<Output = T> + Sub<Output = T>,
{
    /// 無向の木 `g`(辺数 n-1、`build` 済み)を根 `root` で根付きにする。
    pub fn new(g: &Graph<T, false>, root: usize) -> Self {
        let n = g.n();
        assert_eq!(g.m() + 1, n, "木は辺が n-1 本");
        assert!(root < n);
        let mut t = Tree {
            n,
            lid: vec![0; n],
            rid: vec![0; n],
            head: vec![root; n],
            order: Vec::with_capacity(n),
            parent: vec![None; n],
            depth: vec![0; n],
            depth_weighted: vec![T::default(); n],
            v_to_e: vec![None; n],
            e_to_v: vec![0; n.saturating_sub(1)],
        };
        // 1回目の DFS: 親・深さ・部分木サイズ(一時的に rid に入れる)
        let mut st = vec![root];
        while let Some(v) = st.pop() {
            t.order.push(v);
            for e in &g[v] {
                if Some(e.to) == t.parent[v] {
                    continue;
                }
                t.parent[e.to] = Some(v);
                t.depth[e.to] = t.depth[v] + 1;
                t.depth_weighted[e.to] = t.depth_weighted[v] + e.cost;
                t.v_to_e[e.to] = Some(e.id);
                t.e_to_v[e.id] = e.to;
                st.push(e.to);
            }
        }
        assert_eq!(t.order.len(), n, "連結でない");
        for &v in t.order.iter().rev() {
            t.rid[v] += 1;
            if let Some(p) = t.parent[v] {
                t.rid[p] += t.rid[v];
            }
        }
        // 2回目の DFS: 重い子を最後に積んで最初に取り出し、同じ heavy path を連番にする
        let mut st = vec![root];
        let mut k = 0;
        while let Some(v) = st.pop() {
            t.order[k] = v;
            t.lid[v] = k;
            t.rid[v] += k;
            k += 1;
            let heavy = g[v]
                .iter()
                .filter(|e| Some(e.to) != t.parent[v])
                .max_by_key(|e| t.rid[e.to])
                .map(|e| e.to);
            for e in g[v].iter().rev() {
                if Some(e.to) == t.parent[v] || Some(e.to) == heavy {
                    continue;
                }
                t.head[e.to] = e.to;
                st.push(e.to);
            }
            if let Some(h) = heavy {
                t.head[h] = t.head[v];
                st.push(h);
            }
        }
        t
    }

    pub fn lca(&self, mut u: usize, mut v: usize) -> usize {
        loop {
            if self.lid[u] > self.lid[v] {
                std::mem::swap(&mut u, &mut v);
            }
            if self.head[u] == self.head[v] {
                return u;
            }
            v = self.parent[self.head[v]].unwrap();
        }
    }

    /// v から k 個上の祖先(k は深さ以下)。
    pub fn la(&self, mut v: usize, mut k: usize) -> usize {
        assert!(k <= self.depth[v]);
        loop {
            let u = self.head[v];
            if self.lid[v] - self.lid[u] >= k {
                return self.order[self.lid[v] - k];
            }
            k -= self.lid[v] - self.lid[u] + 1;
            v = self.parent[u].unwrap();
        }
    }

    pub fn dist(&self, a: usize, b: usize) -> usize {
        let c = self.lca(a, b);
        self.depth[a] + self.depth[b] - 2 * self.depth[c]
    }

    pub fn dist_weighted(&self, a: usize, b: usize) -> T {
        let c = self.lca(a, b);
        self.depth_weighted[a] + self.depth_weighted[b] - self.depth_weighted[c] - self.depth_weighted[c]
    }

    /// a, b, c の3つを結ぶパスが交わる頂点。
    pub fn meet(&self, a: usize, b: usize, c: usize) -> usize {
        self.lca(a, b) ^ self.lca(a, c) ^ self.lca(b, c)
    }

    pub fn subtree_size(&self, v: usize) -> usize {
        self.rid[v] - self.lid[v]
    }

    /// a が b の部分木に入っているか。
    pub fn in_subtree(&self, a: usize, b: usize) -> bool {
        self.lid[b] <= self.lid[a] && self.lid[a] < self.rid[b]
    }

    /// a から b へのパスを k 歩進んだ頂点。パスが k より短ければ `None`。
    pub fn jump(&self, a: usize, b: usize, k: usize) -> Option<usize> {
        let c = self.lca(a, b);
        let (d_ac, d_bc) = (self.depth[a] - self.depth[c], self.depth[b] - self.depth[c]);
        if k > d_ac + d_bc {
            None
        } else if k <= d_ac {
            Some(self.la(a, k))
        } else {
            Some(self.la(b, d_ac + d_bc - k))
        }
    }

    pub fn collect_child(&self, v: usize) -> Vec<usize> {
        let mut res = Vec::new();
        let mut k = self.lid[v] + 1;
        while k < self.rid[v] {
            res.push(self.order[k]);
            k = self.rid[self.order[k]];
        }
        res
    }

    /// v の重い子(HLD で v と同じ鎖に続く子)。葉なら `None`。
    pub fn heavy_child(&self, v: usize) -> Option<usize> {
        let k = self.lid[v] + 1;
        (k < self.n)
            .then(|| self.order[k])
            .filter(|&w| self.parent[w] == Some(v))
    }

    /// v を先頭とする重い鎖の頂点を、上から順に。v は鎖の先頭であること。
    pub fn heavy_path_at(&self, v: usize) -> Vec<usize> {
        assert_eq!(self.head[v], v);
        let mut k = self.lid[v];
        let mut res = Vec::new();
        while k < self.n && self.head[self.order[k]] == v {
            res.push(self.order[k]);
            k += 1;
        }
        res
    }

    /// 全頂点について、その頂点が属する重い鎖の末端。
    pub fn tail_table(&self) -> Vec<usize> {
        let mut tail = vec![0; self.n];
        for &v in self.order.iter().rev() {
            tail[v] = self.heavy_child(v).map_or(v, |w| tail[w]);
        }
        tail
    }

    /// v の軽い子(別の鎖の先頭になる子)の一覧。
    pub fn collect_light(&self, v: usize) -> Vec<usize> {
        let mut res = Vec::new();
        let mut k = self.lid[v] + 1;
        while k < self.rid[v] {
            let w = self.order[k];
            if self.head[w] == w {
                res.push(w);
            }
            k = self.rid[w];
        }
        res
    }

    /// オイラーツアー(辺を下りるときと上るときに1つずつ進む)での、v に入る時刻と出る時刻。
    pub fn elid(&self, v: usize) -> usize {
        2 * self.lid[v] - self.depth[v]
    }

    pub fn erid(&self, v: usize) -> usize {
        2 * self.rid[v] - self.depth[v] - 1
    }

    /// 木を root で根付けたときの v の部分木の大きさ。
    pub fn subtree_size_rooted(&self, v: usize, root: usize) -> usize {
        if v == root {
            return self.n;
        }
        let x = self.jump(v, root, 1).unwrap();
        if self.in_subtree(v, x) {
            self.rid[v] - self.lid[v]
        } else {
            self.n - self.rid[x] + self.lid[x]
        }
    }

    /// u→v のパスを、重い鎖に沿った部分と軽い辺1本ずつに分けた (始点, 終点, 種類) の列。
    pub fn path_decomposition_detail(&self, mut u: usize, mut v: usize) -> Vec<(usize, usize, PathKind)> {
        let (mut up, mut down) = (Vec::new(), Vec::new());
        while self.head[u] != self.head[v] {
            if self.lid[u] < self.lid[v] {
                if v != self.head[v] {
                    down.push((self.head[v], v, PathKind::HeavyDown));
                    v = self.head[v];
                }
                let p = self.parent[v].unwrap();
                down.push((p, v, PathKind::LightDown));
                v = p;
            } else {
                if u != self.head[u] {
                    up.push((u, self.head[u], PathKind::HeavyUp));
                    u = self.head[u];
                }
                let p = self.parent[u].unwrap();
                up.push((u, p, PathKind::LightUp));
                u = p;
            }
        }
        if self.lid[u] < self.lid[v] {
            down.push((u, v, PathKind::HeavyDown));
        } else if self.lid[v] < self.lid[u] {
            up.push((u, v, PathKind::HeavyUp));
        }
        up.extend(down.into_iter().rev());
        up
    }

    /// パス a-b とパス c-d の共通部分(これもパス)の両端。交わらなければ `None`。
    pub fn path_intersection(&self, a: usize, b: usize, c: usize, d: usize) -> Option<(usize, usize)> {
        let (x, y) = (self.meet(a, b, c), self.meet(a, b, d));
        if x != y {
            return Some((x, y));
        }
        (x == self.meet(a, c, d)).then_some((x, x))
    }

    /// u から v へ向かって、`check(頂点)` が true である間進んだ最後の頂点。check(u) が false なら `None`。
    /// check はパスに沿って単調(一度 false になったら戻らない)であること。
    pub fn max_path(&self, check: impl Fn(usize) -> bool, u: usize, v: usize) -> Option<usize> {
        if !check(u) {
            return None;
        }
        let mut u = u;
        for (a, b) in self.path_decomposition(u, v, false) {
            if !check(self.order[a]) {
                return Some(u);
            }
            if check(self.order[b]) {
                u = self.order[b];
                continue;
            }
            // lid 上で a(true)と b(false)の間を二分探索
            let (mut ok, mut ng) = (a as isize, b as isize);
            while (ok - ng).abs() > 1 {
                let mid = (ok + ng) / 2;
                if check(self.order[mid as usize]) {
                    ok = mid;
                } else {
                    ng = mid;
                }
            }
            return Some(self.order[ok as usize]);
        }
        Some(u)
    }

    pub fn collect_subtree(&self, v: usize) -> Vec<usize> {
        self.order[self.lid[v]..self.rid[v]].to_vec()
    }

    /// u から v へのパス上の頂点を順に並べる(両端を含む)。O(パス長)。
    pub fn restore_path(&self, mut u: usize, mut v: usize) -> Vec<usize> {
        let (mut l, mut r) = (Vec::new(), Vec::new());
        while self.depth[u] > self.depth[v] {
            l.push(u);
            u = self.parent[u].unwrap();
        }
        while self.depth[u] < self.depth[v] {
            r.push(v);
            v = self.parent[v].unwrap();
        }
        while u != v {
            l.push(u);
            r.push(v);
            u = self.parent[u].unwrap();
            v = self.parent[v].unwrap();
        }
        l.push(u);
        l.extend(r.into_iter().rev());
        l
    }

    /// u→v のパスを `lid` 上の閉区間 `(始点, 終点)` の列に分解する(O(log n) 個)。
    /// 始点 > 終点 の区間は上り(lid の減る向き)。`edge` が true なら LCA を除く(辺に値がある場合)。
    pub fn path_decomposition(&self, mut u: usize, mut v: usize, edge: bool) -> Vec<(usize, usize)> {
        let (mut up, mut down) = (Vec::new(), Vec::new());
        while self.head[u] != self.head[v] {
            if self.lid[u] < self.lid[v] {
                down.push((self.lid[self.head[v]], self.lid[v]));
                v = self.parent[self.head[v]].unwrap();
            } else {
                up.push((self.lid[u], self.lid[self.head[u]]));
                u = self.parent[self.head[u]].unwrap();
            }
        }
        let e = edge as usize;
        if self.lid[u] < self.lid[v] {
            down.push((self.lid[u] + e, self.lid[v]));
        } else if self.lid[v] + e <= self.lid[u] {
            up.push((self.lid[u], self.lid[v] + e));
        }
        up.extend(down.into_iter().rev());
        up
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;

    fn random_tree(seed: u64, n: usize) -> (Graph<i64, false>, Vec<(usize, usize, i64)>) {
        let mut s = seed;
        let mut next = |m: u64| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s % m
        };
        // 頂点番号をシャッフルして、親の番号が小さいとは限らない木にする
        let mut perm: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            perm.swap(i, next(i as u64 + 1) as usize);
        }
        let mut g = Graph::new(n);
        let mut es = Vec::new();
        for i in 1..n {
            let p = next(i as u64) as usize;
            let c = next(10) as i64 + 1;
            g.add(perm[p], perm[i], c);
            es.push((perm[p], perm[i], c));
        }
        g.build();
        (g, es)
    }

    #[test]
    fn tree_queries_match_naive() {
        for seed in 1..=20u64 {
            let n = 40;
            let (g, es) = random_tree(seed * 7919, n);
            let root = (seed as usize) % n;
            let t = Tree::new(&g, root);

            // ナイーブ: 根からの BFS で親・深さ・重み付き深さ
            let mut par = vec![None; n];
            let mut dep = vec![0usize; n];
            let mut dw = vec![0i64; n];
            let mut seen = vec![false; n];
            let mut q = std::collections::VecDeque::from([root]);
            seen[root] = true;
            while let Some(v) = q.pop_front() {
                for &(a, b, c) in &es {
                    for (x, y) in [(a, b), (b, a)] {
                        if x == v && !seen[y] {
                            seen[y] = true;
                            par[y] = Some(v);
                            dep[y] = dep[v] + 1;
                            dw[y] = dw[v] + c;
                            q.push_back(y);
                        }
                    }
                }
            }
            let anc = |mut v: usize, k: usize| {
                for _ in 0..k {
                    v = par[v].unwrap();
                }
                v
            };
            let naive_lca = |mut a: usize, mut b: usize| {
                while dep[a] > dep[b] {
                    a = par[a].unwrap();
                }
                while dep[b] > dep[a] {
                    b = par[b].unwrap();
                }
                while a != b {
                    a = par[a].unwrap();
                    b = par[b].unwrap();
                }
                a
            };
            assert_eq!(t.parent, par);
            assert_eq!(t.depth, dep);
            for a in 0..n {
                let sub: Vec<usize> = (0..n)
                    .filter(|&x| x == a || (1..=dep[x]).any(|k| anc(x, k) == a))
                    .collect();
                assert_eq!(t.subtree_size(a), sub.len());
                let mut cs = t.collect_subtree(a);
                cs.sort();
                assert_eq!(cs, sub);
                let mut ch = t.collect_child(a);
                ch.sort();
                assert_eq!(ch, (0..n).filter(|&x| par[x] == Some(a)).collect::<Vec<_>>());
                for k in 0..=dep[a] {
                    assert_eq!(t.la(a, k), anc(a, k));
                }
                for b in 0..n {
                    let c = naive_lca(a, b);
                    assert_eq!(t.lca(a, b), c);
                    assert_eq!(t.dist(a, b), dep[a] + dep[b] - 2 * dep[c]);
                    assert_eq!(t.dist_weighted(a, b), dw[a] + dw[b] - 2 * dw[c]);
                    assert_eq!(t.in_subtree(a, b), sub_contains(&t, a, b, &par));
                    let path = t.restore_path(a, b);
                    let x = (a * 7 + b * 3) % n;
                    let (p1, p2) = (t.restore_path(a, x), t.restore_path(b, x));
                    let m: Vec<usize> = path
                        .iter()
                        .copied()
                        .filter(|v| p1.contains(v) && p2.contains(v))
                        .collect();
                    assert_eq!(m, vec![t.meet(a, b, x)]);
                    assert_eq!(path.len(), t.dist(a, b) + 1);
                    for (k, &x) in path.iter().enumerate() {
                        assert_eq!(t.jump(a, b, k), Some(x));
                    }
                    assert_eq!(t.jump(a, b, path.len()), None);
                    // パス分解を展開すると restore_path と一致する
                    for edge in [false, true] {
                        let mut got = Vec::new();
                        for (x, y) in t.path_decomposition(a, b, edge) {
                            if x <= y {
                                got.extend((x..=y).map(|i| t.order[i]));
                            } else {
                                got.extend((y..=x).rev().map(|i| t.order[i]));
                            }
                        }
                        let want: Vec<usize> = path.iter().copied().filter(|&x| !(edge && x == c)).collect();
                        assert_eq!(got, want);
                    }
                }
            }
        }
    }

    fn sub_contains(_t: &Tree<i64>, a: usize, b: usize, par: &[Option<usize>]) -> bool {
        let mut x = Some(a);
        while let Some(v) = x {
            if v == b {
                return true;
            }
            x = par[v];
        }
        false
    }

    #[test]
    fn deferred_parts() {
        use crate::random::rng;
        for _ in 0..300 {
            let n = 1 + rng(14) as usize;
            let mut g = Graph::<i64, false>::new(n);
            for v in 1..n {
                g.add(rng(v as u64) as usize, v, 1);
            }
            g.build();
            let t = Tree::new(&g, rng(n as u64) as usize);
            let tail = t.tail_table();
            let mut seen = vec![false; n];
            for v in 0..n {
                let ch = t.collect_child(v);
                let light = t.collect_light(v);
                assert_eq!(
                    light,
                    ch.iter()
                        .copied()
                        .filter(|&c| Some(c) != t.heavy_child(v))
                        .collect::<Vec<_>>()
                );
                if let Some(h) = t.heavy_child(v) {
                    assert!(ch.iter().all(|&c| t.subtree_size(c) <= t.subtree_size(h)));
                } else {
                    assert!(ch.is_empty());
                }
                if t.head[v] == v {
                    let path = t.heavy_path_at(v);
                    assert_eq!(*path.last().unwrap(), tail[v]);
                    for w in path.windows(2) {
                        assert_eq!(t.heavy_child(w[0]), Some(w[1]));
                    }
                    path.iter().for_each(|&w| {
                        assert!(!seen[w]);
                        seen[w] = true;
                        assert_eq!(tail[w], tail[v]);
                    });
                }
                for root in 0..n {
                    assert_eq!(t.subtree_size_rooted(v, root), Tree::new(&g, root).subtree_size(v));
                }
            }
            assert!(seen.iter().all(|&x| x));
            // オイラーツアーの時刻: 入る時刻が 0..2n-1 の中で親より後、出る時刻は部分木の全部より後
            for v in 0..n {
                assert_eq!(t.erid(v) - t.elid(v), 2 * t.subtree_size(v) - 1);
                if let Some(p) = t.parent[v] {
                    assert!(t.elid(p) < t.elid(v) && t.erid(v) < t.erid(p));
                }
            }
            for _ in 0..30 {
                let r = |_: u8| rng(n as u64) as usize;
                let (a, b, c, d) = (r(0), r(0), r(0), r(0));
                let (p1, p2) = (t.restore_path(a, b), t.restore_path(c, d));
                let common: Vec<usize> = p1.iter().copied().filter(|x| p2.contains(x)).collect();
                match t.path_intersection(a, b, c, d) {
                    None => assert!(common.is_empty()),
                    Some((x, y)) => {
                        let mut q = t.restore_path(x, y);
                        let mut cm = common.clone();
                        q.sort_unstable();
                        cm.sort_unstable();
                        assert_eq!(q, cm);
                    }
                }
                // パスの最初の k 個だけ true
                let k = rng(p1.len() as u64 + 1) as usize;
                let got = t.max_path(|x| p1.iter().position(|&y| y == x).map_or(false, |i| i < k), a, b);
                assert_eq!(got, k.checked_sub(1).map(|i| p1[i]));
                let det = t.path_decomposition_detail(a, b);
                let mut walk = vec![a];
                for &(x, y, kind) in &det {
                    assert_eq!(*walk.last().unwrap(), x);
                    let seg = t.restore_path(x, y);
                    match kind {
                        PathKind::LightUp => assert!(t.parent[x] == Some(y) && t.head[x] == x),
                        PathKind::LightDown => assert!(t.parent[y] == Some(x) && t.head[y] == y),
                        PathKind::HeavyUp => assert!(t.head[x] == t.head[y] && t.depth[x] > t.depth[y]),
                        PathKind::HeavyDown => assert!(t.head[x] == t.head[y] && t.depth[x] < t.depth[y]),
                    }
                    walk.extend(&seg[1..]);
                }
                assert_eq!(walk, p1);
            }
        }
    }
}
