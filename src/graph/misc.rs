//! 移植元: https://maspypy.github.io/library/graph/compress_tree.hpp
//!         https://maspypy.github.io/library/graph/prufer_code.hpp
//!         https://maspypy.github.io/library/graph/dominator_tree.hpp
//!         https://maspypy.github.io/library/graph/directed_mst.hpp
//!         https://maspypy.github.io/library/graph/tree_center.hpp
//!         https://maspypy.github.io/library/graph/shortest_path/grid_bfs.hpp
//!         https://maspypy.github.io/library/graph/range_to_range_graph.hpp
//!         https://maspypy.github.io/library/graph/tree_all_distances.hpp

use crate::graph::base::Graph;
use crate::graph::centroid::centroid_decomposition_1;
use crate::graph::tree::Tree;
use std::collections::VecDeque;
use std::ops::{Add, Sub};

// region: CompressTree requires=Tree
/// 木の頂点集合 vs と、その2点ずつの LCA だけを残した木(virtual tree / auxiliary tree)を作る。
///
/// 返り値は (残した頂点の一覧, 圧縮後の木)。一覧の 0 番目が根(残りは見つけた順)。木は添字 0..k の有向グラフで、
/// 辺は親から子へ、重みは元の木での距離(`depth_weighted` の差)。頂点数は 2|vs| - 1 以下。
pub fn compress_tree<T>(tree: &Tree<T>, vs: &[usize]) -> (Vec<usize>, Graph<T, true>)
where
    T: Copy + Default + Add<Output = T> + Sub<Output = T>,
{
    compress_tree_with(tree, vs, |a, b| tree.lca(a, b))
}

/// `compress_tree` の LCA を差し替える版。`FastLca` を作ってあるなら `|a, b| fl.lca(a, b)` を渡すと
/// LCA が O(1) になる。
pub fn compress_tree_with<T>(
    tree: &Tree<T>,
    vs: &[usize],
    lca: impl Fn(usize, usize) -> usize,
) -> (Vec<usize>, Graph<T, true>)
where
    T: Copy + Default + Add<Output = T> + Sub<Output = T>,
{
    assert!(!vs.is_empty());
    let mut key = vs.to_vec();
    key.sort_unstable_by_key(|&v| tree.lid[v]);
    key.dedup();
    let n = key.len();
    let root = lca(key[0], key[n - 1]);
    let mut v_list = Vec::with_capacity(2 * n);
    let mut par: Vec<usize> = Vec::with_capacity(2 * n);
    v_list.push(root);
    par.push(0);
    // st は根から今の頂点までの道(圧縮後の番号)
    let mut st = vec![0usize];
    for &v in &key {
        if v == root {
            continue;
        }
        let l = lca(v_list[*st.last().unwrap()], v);
        while st.len() >= 2 && tree.depth[v_list[st[st.len() - 2]]] >= tree.depth[l] {
            let b = st.pop().unwrap();
            par[b] = *st.last().unwrap();
        }
        if v_list[*st.last().unwrap()] != l {
            let a = v_list.len();
            v_list.push(l);
            par.push(0);
            par[*st.last().unwrap()] = a;
            *st.last_mut().unwrap() = a;
        }
        st.push(v_list.len());
        v_list.push(v);
        par.push(0);
    }
    while st.len() >= 2 {
        let b = st.pop().unwrap();
        par[b] = *st.last().unwrap();
    }
    let mut g = Graph::<T, true>::new(v_list.len());
    for v in 1..v_list.len() {
        let p = par[v];
        g.add(p, v, tree.depth_weighted[v_list[v]] - tree.depth_weighted[v_list[p]]);
    }
    g.build();
    (v_list, g)
}
// endregion

// region: PruferCode requires=Graph
/// ラベル付き木を Prüfer 列にする。長さ n - 1 で、末尾は必ず n - 1(n = 1 なら空)。
/// 「番号最小の葉を取り除き、その隣の頂点を書く」を繰り返す。
pub fn to_prufer_code<T: Copy>(g: &Graph<T, false>) -> Vec<usize> {
    let n = g.n();
    // 頂点 0 個の木はないが、n - 1 で落とすより空の列を返す方が呼び出し側で場合分けが要らない
    if n == 0 {
        return Vec::new();
    }
    let mut par = vec![usize::MAX; n];
    let mut st = vec![n - 1];
    while let Some(v) = st.pop() {
        for e in &g[v] {
            if e.to != par[v] {
                par[e.to] = v;
                st.push(e.to);
            }
        }
    }
    let mut deg: Vec<usize> = (0..n).map(|v| g[v].len()).collect();
    let mut res = vec![0; n - 1];
    let mut p = 0;
    let mut leaf = None;
    for r in res.iter_mut() {
        let l = leaf.unwrap_or_else(|| {
            while deg[p] != 1 {
                p += 1;
            }
            p
        });
        *r = par[l];
        deg[l] -= 1;
        deg[par[l]] -= 1;
        // 取り除いたことで新しくできた葉が、次に見る番号より小さければ、それが次の最小の葉
        leaf = (deg[par[l]] == 1 && par[l] < p).then_some(par[l]);
    }
    res
}

/// Prüfer 列(長さ n - 1、末尾は n - 1)から木の辺の一覧を作る。
pub fn from_prufer_code(code: &[usize]) -> Vec<(usize, usize)> {
    let n = code.len() + 1;
    if n == 1 {
        return Vec::new();
    }
    assert_eq!(code[n - 2], n - 1);
    let mut deg = vec![1usize; n];
    code.iter().for_each(|&v| deg[v] += 1);
    let mut edges = Vec::with_capacity(n - 1);
    let mut p = 0;
    let mut leaf = None;
    for &c in code {
        let l = leaf.unwrap_or_else(|| {
            while deg[p] != 1 {
                p += 1;
            }
            p
        });
        edges.push((c, l));
        deg[l] -= 1;
        deg[c] -= 1;
        leaf = (c < p && deg[c] == 1).then_some(c);
    }
    edges
}
// endregion

// region: DominatorTree requires=Graph
/// 有向グラフの支配木。idom[v] = root から v へのどの道も必ず通る頂点のうち、v に最も近いもの。
/// root と、root から届かない頂点は `None`。Lengauer–Tarjan。
/// https://codeforces.com/contest/757/problem/F
pub fn dominator_tree<T: Copy>(g: &Graph<T, true>, root: usize) -> Vec<Option<usize>> {
    const NIL: usize = usize::MAX;
    let n = g.n();
    let (mut par, mut ord, mut vs) = (vec![NIL; n], vec![NIL; n], Vec::with_capacity(n));
    // DFS 順(行きがけ)と DFS 木の親
    let mut st = vec![(root, 0usize)];
    ord[root] = 0;
    vs.push(root);
    while let Some(&mut (v, ref mut i)) = st.last_mut() {
        if *i == g[v].len() {
            st.pop();
            continue;
        }
        let to = g[v][*i].to;
        *i += 1;
        if ord[to] == NIL {
            par[to] = v;
            ord[to] = vs.len();
            vs.push(to);
            st.push((to, 0));
        }
    }
    let mut rev: Vec<Vec<usize>> = vec![Vec::new(); n];
    for e in g.edges() {
        rev[e.to].push(e.frm);
    }
    // sdom[v] = 半支配者。mi[v] = anc を上る道で sdom の DFS 順が最小の頂点。
    // anc[v] = すでに処理した側での v の親(経路圧縮の対象)。us[v] = idom を後で決めるために覚えておく頂点
    let mut sdom: Vec<usize> = (0..n).collect();
    let mut mi = sdom.clone();
    let mut anc = vec![NIL; n];
    let mut us = vec![0; n];
    // 経路圧縮つきで、v から anc をたどった道の上で sdom が最小の頂点を mi[v] に集める
    let mut path = Vec::new();
    let mut find = |v: usize, anc: &mut Vec<usize>, mi: &mut Vec<usize>, sdom: &Vec<usize>| {
        path.clear();
        let mut x = v;
        while anc[x] != NIL {
            path.push(x);
            x = anc[x];
        }
        for &u in path.iter().rev() {
            let a = anc[u];
            if ord[sdom[mi[a]]] < ord[sdom[mi[u]]] {
                mi[u] = mi[a];
            }
            anc[u] = x;
        }
    };
    let mut bucket: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in (1..vs.len()).rev() {
        let w = vs[i];
        for &v in &rev[w] {
            if ord[v] == NIL {
                continue;
            }
            find(v, &mut anc, &mut mi, &sdom);
            if ord[sdom[mi[v]]] < ord[sdom[w]] {
                sdom[w] = sdom[mi[v]];
            }
        }
        bucket[sdom[w]].push(w);
        for v in std::mem::take(&mut bucket[par[w]]) {
            find(v, &mut anc, &mut mi, &sdom);
            us[v] = mi[v];
        }
        anc[w] = par[w];
    }
    let mut idom = vec![None; n];
    for i in 1..vs.len() {
        let w = vs[i];
        idom[w] = if sdom[w] == sdom[us[w]] {
            Some(sdom[w])
        } else {
            idom[us[w]]
        };
    }
    idom
}
// endregion

// region: DirectedMst requires=Graph
/// 最小有向全域木(root から全頂点へ届く、辺の重みの和が最小の有向木)。
/// (重みの和, 使う辺の id)。root から届かない頂点があれば `None`。
/// 各頂点に入る辺を「全体に加算できる併合ヒープ」で持ち、閉路を縮約しながら最小の入辺を選ぶ。$O(M \log M)$。
pub fn directed_mst(g: &Graph<i64, true>, root: usize) -> Option<(i64, Vec<usize>)> {
    const NIL: u32 = u32::MAX;
    #[derive(Clone, Copy)]
    struct Node {
        l: u32,
        r: u32,
        to: usize,
        id: usize,
        cost: i64,
        lazy: i64,
        s: u32,
    }
    fn add(h: &mut [Node], a: u32, x: i64) -> u32 {
        if a != NIL {
            h[a as usize].cost += x;
            h[a as usize].lazy += x;
        }
        a
    }
    fn meld(h: &mut [Node], mut a: u32, mut b: u32) -> u32 {
        if a == NIL {
            return b;
        }
        if b == NIL {
            return a;
        }
        if h[a as usize].cost > h[b as usize].cost {
            std::mem::swap(&mut a, &mut b);
        }
        // b は a の下に入るので、a にたまっている加算を先に打ち消しておく
        let lz = h[a as usize].lazy;
        add(h, b, -lz);
        let r = h[a as usize].r;
        let nr = if r != NIL { meld(h, r, b) } else { b };
        let l = h[a as usize].l;
        let (l, nr) = if l == NIL || h[l as usize].s < h[nr as usize].s {
            (nr, l)
        } else {
            (l, nr)
        };
        let n = &mut h[a as usize];
        n.l = l;
        n.r = nr;
        let rs = if nr != NIL { h[nr as usize].s } else { 0 };
        h[a as usize].s = rs + 1;
        a
    }
    let (n, m) = (g.n(), g.m());
    let mut heap: Vec<Node> = Vec::with_capacity(m);
    let mut que = vec![NIL; n];
    for e in g.edges() {
        heap.push(Node {
            l: NIL,
            r: NIL,
            to: e.frm,
            id: e.id,
            cost: e.cost,
            lazy: 0,
            s: 1,
        });
        let node = heap.len() as u32 - 1;
        que[e.to] = meld(&mut heap, que[e.to], node);
    }
    // used: 0 = 未処理、1 = 今の道の上、2 = 確定
    let mut used = vec![0u8; n + m];
    used[root] = 2;
    // best[v] = v(縮約後の頂点)が選んだ入辺の (始点, id, その時点の重み)
    let mut best = vec![(0usize, 0usize, 0i64); n + m];
    let mut par = vec![usize::MAX; n + m];
    let mut rt: Vec<usize> = (0..n + m).collect();
    let mut uf = ac_library::Dsu::new(n + m);
    let mut nxt = n;
    for s in 0..n {
        if used[s] != 0 {
            continue;
        }
        let mut path = vec![s];
        loop {
            let a = *path.last().unwrap();
            used[a] = 1;
            if que[a] == NIL {
                return None;
            }
            // 最小の入辺を取り出す
            let top = heap[que[a] as usize];
            best[a] = (top.to, top.id, top.cost);
            let (l, r) = (add(&mut heap, top.l, top.lazy), add(&mut heap, top.r, top.lazy));
            que[a] = meld(&mut heap, l, r);
            let to = rt[uf.leader(top.to)];
            if used[to] == 0 {
                path.push(to);
                continue;
            }
            if used[to] == 2 {
                break;
            }
            // 道の上に戻ってきた: 閉路を新しい頂点 v に縮約する
            let v = nxt;
            nxt += 1;
            que.push(NIL);
            loop {
                let w = path.pop().unwrap();
                let sub = best[w].2;
                let qw = add(&mut heap, que[w], -sub);
                que[v] = meld(&mut heap, que[v], qw);
                uf.merge(v, w);
                par[w] = v;
                used[w] = 2;
                if w == to {
                    break;
                }
            }
            let l = uf.leader(v);
            rt[l] = v;
            path.push(v);
        }
        for &v in &path {
            used[v] = 2;
        }
    }
    // 縮約を新しい方からほどき、各頂点に入る辺を1本ずつ決める
    let mut res = Vec::new();
    let mut done = vec![false; nxt];
    done[root] = true;
    for v in (0..nxt).rev() {
        if done[v] {
            continue;
        }
        let id = best[v].1;
        res.push(id);
        let mut x = g.edges()[id].to;
        while x != usize::MAX && !done[x] {
            done[x] = true;
            x = par[x];
        }
    }
    let cost = res.iter().map(|&i| g.edges()[i].cost).sum();
    Some((cost, res))
}
// endregion

// region: TreeCenter requires=Graph
/// 木の中心(最も遠い頂点までの距離が最小になる点)。直径の長さが偶数であること(必要なら重みを2倍にする)。
/// (a, b, d): 辺 a-b の上で a から d 進んだ点。頂点 v がちょうど中心なら (v, v, 0)。
pub fn tree_center(g: &Graph<i64, false>) -> (usize, usize, i64) {
    // s からの距離と親
    let dists = |s: usize| {
        let n = g.n();
        let (mut dist, mut par) = (vec![0i64; n], vec![usize::MAX; n]);
        let mut st = vec![s];
        while let Some(v) = st.pop() {
            for e in &g[v] {
                if e.to != par[v] {
                    par[e.to] = v;
                    dist[e.to] = dist[v] + e.cost;
                    st.push(e.to);
                }
            }
        }
        (dist, par)
    };
    let far = |d: &[i64]| (0..d.len()).max_by_key(|&v| d[v]).unwrap();
    let a = far(&dists(0).0);
    let (dist, par) = dists(a);
    let b = far(&dist);
    let d = dist[b];
    assert!(d % 2 == 0);
    // 直径の道を b から a へたどり、距離が半分になるところを探す
    let mut v = b;
    loop {
        if dist[v] == d / 2 {
            return (v, v, 0);
        }
        let p = par[v];
        if dist[p] < d / 2 {
            return (p, v, d / 2 - dist[p]);
        }
        v = p;
    }
}
// endregion

// region: GridBfs
/// 各マスに最短で着く直前のマス。始点と届かないマスは `None`。
pub type GridParent = Vec<Vec<Option<(usize, usize)>>>;

/// グリッドの BFS。`walls` に含まれる文字のマスは通れない。`dmax` は 4(上下左右)か 8(斜めも)。
/// 届かないマス(と壁)は `None`。
pub fn grid_bfs<T: PartialEq>(g: &[Vec<T>], sx: usize, sy: usize, walls: &[T], dmax: usize) -> Vec<Vec<Option<usize>>> {
    grid_bfs_with_parent(g, sx, sy, walls, dmax).0
}

/// `grid_bfs` の距離に加えて、各マスに最短で着く直前のマス(始点と届かないマスは `None`)も返す。
/// 経路を出力する問題では、これを終点からたどれば復元できる(`grid_bfs_path`)。$O(HW)$。
pub fn grid_bfs_with_parent<T: PartialEq>(
    g: &[Vec<T>],
    sx: usize,
    sy: usize,
    walls: &[T],
    dmax: usize,
) -> (Vec<Vec<Option<usize>>>, GridParent) {
    assert!(dmax == 4 || dmax == 8);
    const DX: [isize; 8] = [1, 0, -1, 0, 1, -1, -1, 1];
    const DY: [isize; 8] = [0, 1, 0, -1, 1, 1, -1, -1];
    let h = g.len();
    // 空のグリッドは到達できる場所がないので、空の距離表を返す
    if h == 0 || g[0].is_empty() {
        return (vec![Vec::new(); h], vec![Vec::new(); h]);
    }
    let w = g[0].len();
    assert!(sx < h && sy < w, "grid_bfs: 始点 ({sx}, {sy}) がグリッド {h}x{w} の外");
    let mut dist = vec![vec![None; w]; h];
    let mut par = vec![vec![None; w]; h];
    let mut que = VecDeque::new();
    if !walls.contains(&g[sx][sy]) {
        dist[sx][sy] = Some(0);
        que.push_back((sx, sy));
    }
    while let Some((x, y)) = que.pop_front() {
        let d = dist[x][y].unwrap();
        for k in 0..dmax {
            let (nx, ny) = (x as isize + DX[k], y as isize + DY[k]);
            if nx < 0 || ny < 0 || nx >= h as isize || ny >= w as isize {
                continue;
            }
            let (nx, ny) = (nx as usize, ny as usize);
            if dist[nx][ny].is_none() && !walls.contains(&g[nx][ny]) {
                dist[nx][ny] = Some(d + 1);
                par[nx][ny] = Some((x, y));
                que.push_back((nx, ny));
            }
        }
    }
    (dist, par)
}

/// (sx, sy) から (gx, gy) への最短経路を、始点と終点を含むマスの列で返す。届かなければ `None`。$O(HW)$。
pub fn grid_bfs_path<T: PartialEq>(
    g: &[Vec<T>],
    (sx, sy): (usize, usize),
    (gx, gy): (usize, usize),
    walls: &[T],
    dmax: usize,
) -> Option<Vec<(usize, usize)>> {
    let (dist, par) = grid_bfs_with_parent(g, sx, sy, walls, dmax);
    dist[gx][gy]?;
    let mut path = vec![(gx, gy)];
    while let Some(p) = par[path.last().unwrap().0][path.last().unwrap().1] {
        path.push(p);
    }
    path.reverse();
    Some(path)
}
// endregion

// region: RangeToRangeGraph requires=Graph
/// 「区間 [l, r) の各頂点から」「区間 [l, r) の各頂点へ」の辺を、$O(\log n)$ 本の辺で表すグラフ。
/// 元の頂点 0..n のほかに、セグ木の形の補助頂点を上り用・下り用に持つ。`build` で有向グラフにする。
pub struct RangeToRangeGraph<T> {
    n: usize,
    n_node: usize,
    edges: Vec<(usize, usize, T)>,
}

impl<T: Copy + Default> RangeToRangeGraph<T> {
    pub fn new(n: usize) -> Self {
        let mut g = Self {
            n,
            n_node: n * 3,
            edges: Vec::new(),
        };
        for i in 2..2 * n {
            g.edges.push((g.upper(i / 2), g.upper(i), T::default()));
        }
        for i in 2..2 * n {
            g.edges.push((g.lower(i), g.lower(i / 2), T::default()));
        }
        g
    }

    /// 今の頂点数(補助頂点を含む)。
    pub fn n_node(&self) -> usize {
        self.n_node
    }

    // セグ木のノード i(葉は n + 元の番号)に当たる頂点。上から下へ流す側
    fn upper(&self, i: usize) -> usize {
        if i >= self.n { i - self.n } else { self.n + i }
    }

    // 下から上へ集める側
    fn lower(&self, i: usize) -> usize {
        if i >= self.n { i - self.n } else { 2 * self.n + i }
    }

    pub fn add(&mut self, frm: usize, to: usize, wt: T) {
        self.edges.push((frm, to, wt));
    }

    /// [frm_l, frm_r) の各頂点から to へ。
    pub fn add_from_range(&mut self, frm_l: usize, frm_r: usize, to: usize, wt: T) {
        let (mut l, mut r) = (frm_l + self.n, frm_r + self.n);
        while l < r {
            if l & 1 == 1 {
                self.add(self.lower(l), to, wt);
                l += 1;
            }
            if r & 1 == 1 {
                r -= 1;
                self.add(self.lower(r), to, wt);
            }
            l >>= 1;
            r >>= 1;
        }
    }

    /// frm から [to_l, to_r) の各頂点へ。
    pub fn add_to_range(&mut self, frm: usize, to_l: usize, to_r: usize, wt: T) {
        let (mut l, mut r) = (to_l + self.n, to_r + self.n);
        while l < r {
            if l & 1 == 1 {
                self.add(frm, self.upper(l), wt);
                l += 1;
            }
            if r & 1 == 1 {
                r -= 1;
                self.add(frm, self.upper(r), wt);
            }
            l >>= 1;
            r >>= 1;
        }
    }

    /// [frm_l, frm_r) の各頂点から [to_l, to_r) の各頂点へ。中継の頂点を1つ足す。
    pub fn add_range_to_range(&mut self, frm_l: usize, frm_r: usize, to_l: usize, to_r: usize, wt: T) {
        let mid = self.n_node;
        self.n_node += 1;
        self.add_from_range(frm_l, frm_r, mid, wt);
        self.add_to_range(mid, to_l, to_r, T::default());
    }

    pub fn build(&self) -> Graph<T, true> {
        let mut g = Graph::<T, true>::new(self.n_node);
        for &(a, b, c) in &self.edges {
            g.add(a, b, c);
        }
        g.build();
        g
    }
}
// endregion

// region: TreeAllDistances requires=CentroidDecomposition
/// 木の頂点の組(順序なし)を距離ごとに数える。ans[d] = 距離が d の組の数。合計は C(n, 2)。
/// 1/3 重心分解で2色に分け、距離の度数分布を畳み込む。$O(n \log^2 n)$。
pub fn tree_all_distances<T: Copy>(g: &Graph<T, false>) -> Vec<i64> {
    let n = g.n();
    let mut ans = vec![0i64; n];
    centroid_decomposition_1(g, |par, _, l1, r1, l2, r2| {
        let k = par.len();
        let mut dist = vec![0usize; k];
        for i in 1..k {
            dist[i] = dist[par[i]] + 1;
        }
        let mx = *dist.iter().max().unwrap();
        let (mut f, mut h) = (vec![0i64; mx + 1], vec![0i64; mx + 1]);
        (l1..r1).for_each(|i| f[dist[i]] += 1);
        (l2..r2).for_each(|i| h[dist[i]] += 1);
        while f.last() == Some(&0) {
            f.pop();
        }
        while h.last() == Some(&0) {
            h.pop();
        }
        if f.is_empty() || h.is_empty() {
            return;
        }
        for (i, v) in ac_library::convolution_i64(&f, &h).into_iter().enumerate() {
            ans[i] += v;
        }
    });
    if n >= 2 {
        ans[1] = n as i64 - 1;
    }
    ans
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edge_cases_empty() {
        assert!(to_prufer_code(&Graph::<i64, false>::new(0)).is_empty());
        assert_eq!(grid_bfs::<u8>(&[], 0, 0, &[], 4), Vec::<Vec<Option<usize>>>::new());
        assert_eq!(grid_bfs::<u8>(&[vec![], vec![]], 0, 0, &[], 4), vec![vec![]; 2]);
    }

    #[test]
    #[should_panic(expected = "始点")]
    fn grid_bfs_start_out_of_range() {
        grid_bfs(&vec![vec![0u8; 2]; 2], 2, 0, &[], 4);
    }

    use crate::random::rng;

    fn random_tree(n: usize, wmax: u64) -> Graph<i64, false> {
        let mut g = Graph::<i64, false>::new(n);
        for v in 1..n {
            g.add(rng(v as u64) as usize, v, 1 + rng(wmax) as i64);
        }
        g.build();
        g
    }

    #[test]
    fn compress() {
        for _ in 0..500 {
            let n = 1 + rng(15) as usize;
            let g = random_tree(n, 5);
            let tree = Tree::new(&g, rng(n as u64) as usize);
            let keys: Vec<usize> = (0..1 + rng(6)).map(|_| rng(n as u64) as usize).collect();
            let (vs, h) = compress_tree(&tree, &keys);
            let fl = crate::graph::misc4::FastLca::new(&tree);
            let (vs2, h2) = compress_tree_with(&tree, &keys, |a, b| fl.lca(a, b));
            assert_eq!(vs, vs2);
            assert_eq!(
                h.edges().iter().map(|e| (e.frm, e.to, e.cost)).collect::<Vec<_>>(),
                h2.edges().iter().map(|e| (e.frm, e.to, e.cost)).collect::<Vec<_>>()
            );
            // 残るのは、キーと、キー2つの LCA
            let mut want: Vec<usize> = keys.clone();
            for &a in &keys {
                for &b in &keys {
                    want.push(tree.lca(a, b));
                }
            }
            want.sort_unstable();
            want.dedup();
            let mut got = vs.clone();
            got.sort_unstable();
            assert_eq!(got, want);
            assert_eq!(h.m() + 1, vs.len());
            for e in h.edges() {
                let (p, c) = (vs[e.frm], vs[e.to]);
                assert!(tree.in_subtree(c, p) && p != c);
                assert_eq!(e.cost, tree.depth_weighted[c] - tree.depth_weighted[p]);
                // 間に残した頂点はない
                assert!(
                    want.iter()
                        .all(|&x| x == p || x == c || !(tree.in_subtree(c, x) && tree.in_subtree(x, p)))
                );
            }
        }
    }

    #[test]
    fn prufer() {
        for _ in 0..500 {
            let n = 1 + rng(10) as usize;
            let g = random_tree(n, 1);
            let code = to_prufer_code(&g);
            assert_eq!(code.len(), n - 1);
            let norm = |es: Vec<(usize, usize)>| {
                let mut es: Vec<(usize, usize)> = es.into_iter().map(|(a, b)| (a.min(b), a.max(b))).collect();
                es.sort_unstable();
                es
            };
            let orig = norm(g.edges().iter().map(|e| (e.frm, e.to)).collect());
            assert_eq!(norm(from_prufer_code(&code)), orig);
            // 素朴に: 最小の葉を取り除いていく
            let mut alive = vec![true; n];
            let mut naive = Vec::new();
            for _ in 0..n - 1 {
                let deg = |v: usize, alive: &[bool]| {
                    orig.iter()
                        .filter(|&&(a, b)| (a == v || b == v) && alive[a] && alive[b])
                        .count()
                };
                let leaf = (0..n).find(|&v| alive[v] && deg(v, &alive) == 1).unwrap();
                let &(a, b) = orig
                    .iter()
                    .find(|&&(a, b)| (a == leaf || b == leaf) && alive[a] && alive[b])
                    .unwrap();
                naive.push(a + b - leaf);
                alive[leaf] = false;
            }
            assert_eq!(code, naive);
            // 列 → 木 → 列
            let mut c: Vec<usize> = (0..n.saturating_sub(1)).map(|_| rng(n as u64) as usize).collect();
            if n >= 2 {
                c[n - 2] = n - 1;
            }
            let mut t = Graph::<i64, false>::new(n);
            from_prufer_code(&c).into_iter().for_each(|(a, b)| t.add(a, b, 1));
            t.build();
            assert_eq!(to_prufer_code(&t), c);
        }
    }

    fn reach(n: usize, es: &[(usize, usize)], root: usize, banned: Option<usize>) -> Vec<bool> {
        let mut seen = vec![false; n];
        if banned == Some(root) {
            return seen;
        }
        seen[root] = true;
        let mut st = vec![root];
        while let Some(v) = st.pop() {
            for &(a, b) in es {
                if a == v && !seen[b] && Some(b) != banned {
                    seen[b] = true;
                    st.push(b);
                }
            }
        }
        seen
    }

    #[test]
    fn dominator() {
        for _ in 0..1000 {
            let n = 1 + rng(8) as usize;
            let es: Vec<(usize, usize)> = (0..rng(16))
                .map(|_| (rng(n as u64) as usize, rng(n as u64) as usize))
                .collect();
            let mut g = Graph::<i64, true>::new(n);
            es.iter().for_each(|&(a, b)| g.add(a, b, 0));
            g.build();
            let root = rng(n as u64) as usize;
            let idom = dominator_tree(&g, root);
            let base = reach(n, &es, root, None);
            // dom[w] = w を支配する頂点(w 自身を除く)
            let dom: Vec<Vec<usize>> = (0..n)
                .map(|w| {
                    (0..n)
                        .filter(|&v| v != w && base[w] && !reach(n, &es, root, Some(v))[w])
                        .collect()
                })
                .collect();
            for w in 0..n {
                if !base[w] || w == root {
                    assert_eq!(idom[w], None);
                } else {
                    // 直近の支配頂点 = 支配頂点のうち、自分を支配する頂点が最も多いもの
                    let want = dom[w].iter().copied().max_by_key(|&v| dom[v].len());
                    assert_eq!(idom[w], want, "{:?} root {} w {}", es, root, w);
                }
            }
        }
    }

    #[test]
    fn dmst() {
        for _ in 0..2000 {
            let n = 1 + rng(6) as usize;
            let es: Vec<(usize, usize, i64)> = (0..rng(12))
                .map(|_| (rng(n as u64) as usize, rng(n as u64) as usize, rng(10) as i64))
                .collect();
            let mut g = Graph::<i64, true>::new(n);
            es.iter().for_each(|&(a, b, c)| g.add(a, b, c));
            g.build();
            let root = rng(n as u64) as usize;
            // 各頂点の入辺を1本ずつ選ぶ全通り
            let cand: Vec<Vec<usize>> = (0..n)
                .map(|v| (0..es.len()).filter(|&i| es[i].1 == v && v != root).collect())
                .collect();
            let mut best: Option<i64> = None;
            let mut pick = vec![0usize; n];
            'outer: loop {
                if (0..n).all(|v| v == root || !cand[v].is_empty()) {
                    let chosen: Vec<(usize, usize)> = (0..n)
                        .filter(|&v| v != root)
                        .map(|v| (es[cand[v][pick[v]]].0, v))
                        .collect();
                    if reach(n, &chosen, root, None).iter().all(|&x| x) {
                        let c: i64 = (0..n).filter(|&v| v != root).map(|v| es[cand[v][pick[v]]].2).sum();
                        best = Some(best.map_or(c, |b| b.min(c)));
                    }
                } else {
                    break;
                }
                let mut v = 0;
                loop {
                    if v == n {
                        break 'outer;
                    }
                    if v != root {
                        pick[v] += 1;
                        if pick[v] < cand[v].len() {
                            break;
                        }
                        pick[v] = 0;
                    }
                    v += 1;
                }
            }
            let got = directed_mst(&g, root);
            assert_eq!(got.as_ref().map(|x| x.0), best, "{:?} {}", es, root);
            if let Some((cost, ids)) = got {
                assert_eq!(ids.len(), n - 1);
                assert_eq!(ids.iter().map(|&i| es[i].2).sum::<i64>(), cost);
                let chosen: Vec<(usize, usize)> = ids.iter().map(|&i| (es[i].0, es[i].1)).collect();
                assert!(reach(n, &chosen, root, None).iter().all(|&x| x));
            }
        }
    }

    #[test]
    fn center_and_distances() {
        for _ in 0..500 {
            let n = 1 + rng(12) as usize;
            let mut g = Graph::<i64, false>::new(n);
            for v in 1..n {
                g.add(rng(v as u64) as usize, v, 2 * (1 + rng(4) as i64));
            }
            g.build();
            let ts: Vec<Tree<i64>> = (0..n).map(|r| Tree::new(&g, r)).collect();
            let diam = (0..n)
                .map(|v| *ts[v].depth_weighted.iter().max().unwrap())
                .max()
                .unwrap();
            let (a, b, d) = tree_center(&g);
            // 中心からの最遠距離は直径の半分
            let ecc = (0..n)
                .map(|u| {
                    let (da, db) = (ts[a].depth_weighted[u], ts[b].depth_weighted[u]);
                    if a == b {
                        da
                    } else {
                        (da + d).min(db + ts[a].depth_weighted[b] - d)
                    }
                })
                .max()
                .unwrap();
            assert_eq!(ecc, diam / 2);
            let cnt = tree_all_distances(&g);
            let mut want = vec![0i64; n];
            for u in 0..n {
                for v in u + 1..n {
                    want[ts[u].depth[v]] += 1;
                }
            }
            assert_eq!(cnt, want);
        }
        // 大きめの木で畳み込みの経路も通す
        let n = 3000;
        let g = random_tree(n, 1);
        assert_eq!(tree_all_distances(&g).iter().sum::<i64>(), (n * (n - 1) / 2) as i64);
    }

    #[test]
    fn grid() {
        let g: Vec<Vec<u8>> = ["..#.", ".#..", "...."].iter().map(|r| r.bytes().collect()).collect();
        let d = grid_bfs(&g, 0, 0, b"#", 4);
        assert_eq!(d[0], vec![Some(0), Some(1), None, Some(7)]);
        assert_eq!(d[2], vec![Some(2), Some(3), Some(4), Some(5)]);
        let d = grid_bfs(&g, 0, 0, b"#", 8);
        assert_eq!(d[0][3], Some(3));
        assert!(grid_bfs(&g, 0, 2, b"#", 4).iter().flatten().all(|x| x.is_none()));
    }

    #[test]
    fn grid_path_random() {
        for _ in 0..300 {
            let (h, w) = (1 + rng(5) as usize, 1 + rng(5) as usize);
            let g: Vec<Vec<u8>> = (0..h).map(|_| (0..w).map(|_| b".#"[(rng(3) == 0) as usize]).collect()).collect();
            let dmax = if rng(2) == 0 { 4 } else { 8 };
            let (s, t) = ((rng(h as u64) as usize, rng(w as u64) as usize), (rng(h as u64) as usize, rng(w as u64) as usize));
            let dist = grid_bfs(&g, s.0, s.1, b"#", dmax);
            let Some(p) = grid_bfs_path(&g, s, t, b"#", dmax) else {
                assert_eq!(dist[t.0][t.1], None);
                continue;
            };
            assert_eq!((p[0], *p.last().unwrap(), p.len() - 1), (s, t, dist[t.0][t.1].unwrap()));
            for (a, b) in p.iter().zip(&p[1..]) {
                let (dx, dy) = (a.0.abs_diff(b.0), a.1.abs_diff(b.1));
                assert!(dx.max(dy) == 1 && (dmax == 8 || dx + dy == 1));
                assert_ne!(g[b.0][b.1], b'#');
            }
        }
    }

    #[test]
    fn range_to_range() {
        for _ in 0..300 {
            let n = 1 + rng(8) as usize;
            let mut rg = RangeToRangeGraph::<i64>::new(n);
            const INF: i64 = 1 << 60;
            let mut d = vec![vec![INF; n]; n];
            (0..n).for_each(|v| d[v][v] = 0);
            for _ in 0..rng(6) {
                let r = |_: u8| {
                    let (x, y) = (rng(n as u64 + 1) as usize, rng(n as u64 + 1) as usize);
                    (x.min(y), x.max(y))
                };
                let ((fl, fr), (tl, tr), w) = (r(0), r(0), rng(10) as i64);
                match rng(4) {
                    0 if fl < n && tl < n => {
                        rg.add(fl, tl, w);
                        d[fl][tl] = d[fl][tl].min(w);
                    }
                    1 if tl < n => {
                        rg.add_from_range(fl, fr, tl, w);
                        (fl..fr).for_each(|a| d[a][tl] = d[a][tl].min(w));
                    }
                    2 if fl < n => {
                        rg.add_to_range(fl, tl, tr, w);
                        (tl..tr).for_each(|b| d[fl][b] = d[fl][b].min(w));
                    }
                    3 => {
                        rg.add_range_to_range(fl, fr, tl, tr, w);
                        for a in fl..fr {
                            for b in tl..tr {
                                d[a][b] = d[a][b].min(w);
                            }
                        }
                    }
                    _ => {}
                }
            }
            for k in 0..n {
                for a in 0..n {
                    for b in 0..n {
                        d[a][b] = d[a][b].min(d[a][k] + d[k][b]);
                    }
                }
            }
            let g = rg.build();
            for s in 0..n {
                let (dist, _) = crate::graph::shortest_path::dijkstra(&g, s);
                for t in 0..n {
                    assert_eq!(dist[t], Some(d[s][t]).filter(|&x| x < INF));
                }
            }
        }
    }
}
