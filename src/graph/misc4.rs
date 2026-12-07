//! 移植元: https://maspypy.github.io/library/graph/stable_matching.hpp
//! ほか stable_roommates.hpp, shortest_path/top2_dijkstra.hpp, fast_lca.hpp, bipartite_vertex_coloring_ng1.hpp,
//! incremental_scc.hpp, blackbox/scc.hpp, maximum_matching_between_vertex_edge.hpp,
//! maximum_matching_of_line_graph.hpp, unicyclic_graph.hpp

use crate::ds::sparse_table::SparseTable;
use crate::graph::base::Graph;
use crate::graph::tree::Tree;
use ac_library::{Dsu, Min, SccGraph};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::ops::{Add, Sub};

// region: StableMatching
/// 安定マッチング(Gale–Shapley)。グループ 1 にとって最も良い安定マッチングを返す。
/// 組にできる (v1, v2) だけを `add` する(全部の組でなくてよい)。O((N + M) log M)。
pub struct StableMatching {
    n2: usize,
    dat: Vec<Vec<(usize, i64, i64)>>,
    pub match_1: Vec<Option<usize>>,
    pub match_2: Vec<Option<usize>>,
}

impl StableMatching {
    pub fn new(n1: usize, n2: usize) -> Self {
        StableMatching {
            n2,
            dat: vec![vec![]; n1],
            match_1: vec![],
            match_2: vec![],
        }
    }

    /// v1 にとっての v2 の価値が x1、v2 にとっての v1 の価値が x2。大きいほうが好ましい。
    pub fn add(&mut self, v1: usize, v2: usize, x1: i64, x2: i64) {
        self.dat[v1].push((v2, x1, x2));
    }

    /// (v1, v2) の組の一覧。
    pub fn calc(&mut self) -> Vec<(usize, usize)> {
        let n1 = self.dat.len();
        for d in &mut self.dat {
            d.sort_by_key(|t| t.1);
        }
        let mut match_1 = vec![None; n1];
        let mut match_2: Vec<Option<usize>> = vec![None; self.n2];
        let mut val_2 = vec![i64::MIN; self.n2];
        let mut que: Vec<usize> = (0..n1).collect();
        while let Some(v1) = que.pop() {
            match_1[v1] = None;
            let Some((v2, _, x2)) = self.dat[v1].pop() else {
                continue;
            };
            if match_2[v2].is_some() && val_2[v2] >= x2 {
                que.push(v1);
                continue;
            }
            if let Some(old) = match_2[v2] {
                que.push(old);
            }
            match_1[v1] = Some(v2);
            match_2[v2] = Some(v1);
            val_2[v2] = x2;
        }
        let res = (0..n1).filter_map(|v| match_1[v].map(|w| (v, w))).collect();
        self.match_1 = match_1;
        self.match_2 = match_2;
        res
    }
}
// endregion

// region: StableRoommates
/// 安定ルームメイト問題(Irving のアルゴリズム)。`prefer[i]` は i 以外の全員を好ましい順に並べた列。
/// 全員を 2 人組に分ける安定な組分けがあればそれを、無ければ `None` を返す。O(N^2)。
pub fn stable_roommates(prefer: &[Vec<usize>]) -> Option<Vec<(usize, usize)>> {
    let n = prefer.len();
    if n % 2 == 1 {
        return None;
    }
    let mut a: Vec<Vec<usize>> = prefer.to_vec();
    assert!(a.iter().all(|p| p.len() == n - 1));
    let mut rank = vec![vec![0usize; n]; n];
    for i in 0..n {
        for j in 0..n - 1 {
            rank[i][a[i][j]] = j;
        }
    }
    let mut exist = vec![vec![true; n]; n];
    for i in 0..n {
        exist[i][i] = false;
    }
    // まだ申し込んでいない人
    let mut que: Vec<usize> = (0..n).collect();
    let mut l = vec![0usize; n];
    let mut r = vec![n - 1; n];
    let mut to: Vec<Option<usize>> = vec![None; n];
    let mut frm: Vec<Option<usize>> = vec![None; n];

    fn clip(i: usize, a: &[Vec<usize>], exist: &[Vec<bool>], l: &mut [usize], r: &mut [usize]) {
        while l[i] < r[i] && !exist[i][a[i][l[i]]] {
            l[i] += 1;
        }
        while l[i] < r[i] && !exist[i][a[i][r[i] - 1]] {
            r[i] -= 1;
        }
    }
    loop {
        while let Some(x) = que.pop() {
            loop {
                clip(x, &a, &exist, &mut l, &mut r);
                if l[x] == r[x] {
                    return None;
                }
                let y = a[x][l[x]];
                if let Some(f) = frm[y] {
                    if rank[y][x] > rank[y][f] {
                        exist[x][y] = false;
                        exist[y][x] = false;
                        l[x] += 1;
                        continue;
                    }
                    que.push(f);
                    exist[f][y] = false;
                    exist[y][f] = false;
                    to[f] = None;
                }
                to[x] = Some(y);
                frm[y] = Some(x);
                while a[y][r[y] - 1] != x {
                    r[y] -= 1;
                    let z = a[y][r[y]];
                    exist[y][z] = false;
                    exist[z][y] = false;
                }
                break;
            }
        }
        let mut s = None;
        for i in 0..n {
            clip(i, &a, &exist, &mut l, &mut r);
            if r[i] - l[i] > 1 {
                s = Some(i);
                break;
            }
        }
        let Some(s) = s else { break };
        // i の 2 番目の候補に、いま申し込んでいる人
        let nxt = |i: usize, a: &mut Vec<Vec<usize>>, l: &mut Vec<usize>, r: &mut Vec<usize>| -> usize {
            clip(i, a, &exist, l, r);
            let first = a[i][l[i]];
            l[i] += 1;
            clip(i, a, &exist, l, r);
            l[i] -= 1;
            a[i][l[i]] = first;
            frm[a[i][l[i] + 1]].unwrap()
        };
        let (mut x, mut y) = (s, s);
        loop {
            x = nxt(x, &mut a, &mut l, &mut r);
            y = nxt(y, &mut a, &mut l, &mut r);
            y = nxt(y, &mut a, &mut l, &mut r);
            if x == y {
                break;
            }
        }
        let mut cyc = vec![];
        loop {
            cyc.push(y);
            y = nxt(y, &mut a, &mut l, &mut r);
            if x == y {
                break;
            }
        }
        for x in cyc {
            let y = to[x].unwrap();
            frm[y] = None;
            to[x] = None;
            exist[x][y] = false;
            exist[y][x] = false;
            que.push(x);
        }
    }
    let mut ans = vec![];
    for i in 0..n {
        let j = to[i]?;
        if to[j] != Some(i) {
            return None;
        }
        if i < j {
            ans.push((i, j));
        }
    }
    Some(ans)
}
// endregion

// region: Top2Dijkstra requires=Graph
/// 多始点 Dijkstra で、各頂点について「近い始点」を、始点が異なる上位 2 つまで求める。
/// 戻り値は頂点ごとの [(距離, 始点); 2](無ければ `None`)。
pub fn top2_dijkstra<T, const D: bool>(g: &Graph<T, D>, vs: &[usize]) -> Vec<[Option<(T, usize)>; 2]>
where
    T: Copy + Ord + Default + Add<Output = T>,
{
    let n = g.n();
    let mut dist: Vec<[Option<(T, usize)>; 2]> = vec![[None, None]; n];
    let mut que: BinaryHeap<Reverse<(T, usize, usize)>> = BinaryHeap::new();
    // (x, c) を v の候補に入れる。入ったら true
    fn add<T: Copy + Ord>(d: &mut [Option<(T, usize)>; 2], x: T, c: usize) -> bool {
        match d[0] {
            None => d[0] = Some((x, c)),
            Some((m1, k1)) if k1 == c => {
                if x >= m1 {
                    return false;
                }
                d[0] = Some((x, c));
            }
            Some((m1, _)) if x < m1 => {
                d[1] = d[0];
                d[0] = Some((x, c));
            }
            Some(_) => match d[1] {
                Some((m2, _)) if x >= m2 => return false,
                _ => d[1] = Some((x, c)),
            },
        }
        true
    }
    for &v in vs {
        if add(&mut dist[v], T::default(), v) {
            que.push(Reverse((T::default(), v, v)));
        }
    }
    while let Some(Reverse((dv, v, c))) = que.pop() {
        if dist[v][0] != Some((dv, c)) && dist[v][1] != Some((dv, c)) {
            continue;
        }
        for e in &g[v] {
            let x = dv + e.cost;
            if add(&mut dist[e.to], x, c) {
                que.push(Reverse((x, e.to, c)));
            }
        }
    }
    dist
}
// endregion

// region: FastLca requires=Tree,SparseTable
/// LCA を O(1) で答える(Euler tour と sparse table)。構築 O(N log N)。
/// LCA を大量に聞くときに、HLD の O(log N) を消す。
pub struct FastLca<'a, T> {
    tree: &'a Tree<T>,
    seg: SparseTable<Min<usize>>,
    pos: Vec<usize>,
}

impl<'a, T> FastLca<'a, T>
where
    T: Copy + Default + Add<Output = T> + Sub<Output = T>,
{
    pub fn new(tree: &'a Tree<T>) -> Self {
        let n = tree.n;
        let mut pos = vec![0; n];
        let mut dat = vec![0usize; 2 * n];
        for v in 0..n {
            let (a, b) = (tree.elid(v), tree.erid(v));
            pos[v] = a;
            dat[a] = tree.lid[v];
            // 根の出口はどの区間にも入らない
            dat[b] = tree.parent[v].map_or(0, |p| tree.lid[p]);
        }
        FastLca {
            tree,
            seg: dat.into(),
            pos,
        }
    }

    pub fn lca(&self, a: usize, b: usize) -> usize {
        let (p, q) = (self.pos[a].min(self.pos[b]), self.pos[a].max(self.pos[b]));
        self.tree.order[self.seg.prod(p, q + 1)]
    }

    pub fn dist(&self, a: usize, b: usize) -> usize {
        let c = self.lca(a, b);
        self.tree.depth[a] + self.tree.depth[b] - 2 * self.tree.depth[c]
    }

    pub fn dist_weighted(&self, a: usize, b: usize) -> T {
        let c = self.lca(a, b);
        let d = &self.tree.depth_weighted;
        d[a] + d[b] - d[c] - d[c]
    }
}
// endregion

// region: BipartiteVertexColoringNg1 requires=Graph
/// 辺を 1 本まで無視してよいとして、無向グラフを 2 色で塗る。
/// 両端が同じ色の辺が高々 1 本になる塗り方を返す。無理なら `None`。O(N + M)。
pub fn bipartite_vertex_coloring_ng1<T: Copy>(g: &Graph<T, false>) -> Option<Vec<usize>> {
    let (n, m) = (g.n(), g.m());
    let mut order = Vec::with_capacity(n);
    let mut par = vec![usize::MAX; n];
    let mut color = vec![usize::MAX; n];
    // dp_0 / dp_1: 木の辺 (v, 親) をまたぐ後退辺のうち、偶閉路 / 奇閉路を作るものの本数
    let (mut dp_0, mut dp_1) = (vec![0i64; n], vec![0i64; n]);
    let mut done = vec![false; m];
    let mut odd = 0i64;
    for root in 0..n {
        if color[root] != usize::MAX {
            continue;
        }
        color[root] = 0;
        order.push(root);
        let mut st = vec![(root, 0usize)];
        while let Some(top) = st.last_mut() {
            let v = top.0;
            if top.1 == g[v].len() {
                st.pop();
                continue;
            }
            let e = g[v][top.1];
            top.1 += 1;
            if done[e.id] {
                continue;
            }
            done[e.id] = true;
            if color[e.to] == usize::MAX {
                par[e.to] = v;
                color[e.to] = color[v] ^ 1;
                order.push(e.to);
                st.push((e.to, 0));
            } else if color[v] != color[e.to] {
                dp_0[v] += 1;
                dp_0[e.to] -= 1;
            } else {
                dp_1[v] += 1;
                dp_1[e.to] -= 1;
                odd += 1;
            }
        }
    }
    for &v in order.iter().rev() {
        if par[v] != usize::MAX {
            dp_0[par[v]] += dp_0[v];
            dp_1[par[v]] += dp_1[v];
        }
    }
    if odd <= 1 {
        return Some(color);
    }
    // 木の辺 (v, 親) を無視する: 奇閉路が全部そこを通り、偶閉路は 1 つも通らないこと
    for v in 0..n {
        if par[v] == usize::MAX || dp_1[v] != odd || dp_0[v] != 0 {
            continue;
        }
        for &w in &order {
            if par[w] != usize::MAX {
                color[w] = color[par[w]] ^ usize::from(w != v);
            }
        }
        return Some(color);
    }
    None
}
// endregion

// region: IncrementalScc requires=Graph
/// 有向グラフに辺を番号順に足していくとき、各辺について「その辺が閉路に入る(両端が同じ強連結成分になる)
/// のは、辺を何本足したときか」を求める。最後まで入らなければ `None`。O(M log M)。
/// この値を重みにして最小全域木を作り、パスの max を取ると、2 頂点が同じ成分になる時刻がわかる。
pub fn incremental_scc<T: Copy>(g: &Graph<T, true>) -> Vec<Option<usize>> {
    fn dfs(
        dat: Vec<(usize, usize, usize)>,
        l: usize,
        r: usize,
        new_idx: &mut [usize],
        merge_time: &mut [Option<usize>],
    ) {
        if dat.is_empty() || r == l + 1 {
            return;
        }
        let mid = (l + r) / 2;
        let mut n = 0;
        for &(_, a, b) in &dat {
            for v in [a, b] {
                if new_idx[v] == usize::MAX {
                    new_idx[v] = n;
                    n += 1;
                }
            }
        }
        let mut scc = SccGraph::new(n);
        for &(i, a, b) in &dat {
            if i < mid {
                scc.add_edge(new_idx[a], new_idx[b]);
            }
        }
        let mut comp = vec![0; n];
        for (c, grp) in scc.scc().iter().enumerate() {
            for &v in grp {
                comp[v] = c;
            }
        }
        let (mut dat1, mut dat2) = (vec![], vec![]);
        for &(i, a, b) in &dat {
            let (a, b) = (new_idx[a], new_idx[b]);
            if i < mid && comp[a] == comp[b] {
                merge_time[i] = Some(merge_time[i].map_or(mid, |t| t.min(mid)));
                dat1.push((i, a, b));
            } else {
                dat2.push((i, comp[a], comp[b]));
            }
        }
        for &(_, a, b) in &dat {
            new_idx[a] = usize::MAX;
            new_idx[b] = usize::MAX;
        }
        drop(dat);
        dfs(dat1, l, mid, new_idx, merge_time);
        dfs(dat2, mid, r, new_idx, merge_time);
    }
    let m = g.m();
    let mut merge_time = vec![None; m];
    let dat: Vec<(usize, usize, usize)> = g.edges().iter().enumerate().map(|(i, e)| (i, e.frm, e.to)).collect();
    let mut new_idx = vec![usize::MAX; g.n()];
    dfs(dat, 0, m + 1, &mut new_idx, &mut merge_time);
    merge_time
}
// endregion

// region: BlackboxScc
/// `blackbox_scc` がグラフに聞くこと。`rev` は逆向きのグラフについての問い。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BlackboxSccOp {
    /// v を訪問済みにする
    SetUsed { v: usize, rev: bool },
    /// v から辺で行ける未訪問の頂点を 1 つ返す(無ければ `None`)
    FindUnused { v: usize, rev: bool },
}

/// 辺を陽に持たないグラフの強連結成分分解。「v から行ける未訪問の頂点を 1 つ」をデータ構造で答えられれば、
/// 辺数によらず O(N) 回の問い合わせで済む。`f` は `SetUsed` には何を返してもよい。
/// まず元のグラフで全頂点を回り(rev = false)、そのあと逆向きのグラフで回る(rev = true)ので、
/// 訪問済みの印は向きごとに別に持つ。戻り値は (成分数, 各頂点の成分番号)で、番号はトポロジカル順。
pub fn blackbox_scc(n: usize, mut f: impl FnMut(BlackboxSccOp) -> Option<usize>) -> (usize, Vec<usize>) {
    let mut ord = vec![0; n];
    let mut nxt = n;
    let mut vis = vec![false; n];
    let mut st = vec![];
    for root in 0..n {
        if vis[root] {
            continue;
        }
        vis[root] = true;
        f(BlackboxSccOp::SetUsed { v: root, rev: false });
        st.push(root);
        while let Some(&v) = st.last() {
            match f(BlackboxSccOp::FindUnused { v, rev: false }) {
                Some(to) => {
                    assert!(to < n && !vis[to]);
                    vis[to] = true;
                    f(BlackboxSccOp::SetUsed { v: to, rev: false });
                    st.push(to);
                }
                None => {
                    st.pop();
                    nxt -= 1;
                    ord[nxt] = v;
                }
            }
        }
    }
    let mut comp = vec![0; n];
    let mut nc = 0;
    let mut vis = vec![false; n];
    for &root in &ord {
        if vis[root] {
            continue;
        }
        vis[root] = true;
        comp[root] = nc;
        f(BlackboxSccOp::SetUsed { v: root, rev: true });
        st.push(root);
        while let Some(&v) = st.last() {
            match f(BlackboxSccOp::FindUnused { v, rev: true }) {
                Some(to) => {
                    assert!(to < n && !vis[to]);
                    vis[to] = true;
                    comp[to] = nc;
                    f(BlackboxSccOp::SetUsed { v: to, rev: true });
                    st.push(to);
                }
                None => {
                    st.pop();
                }
            }
        }
        nc += 1;
    }
    (nc, comp)
}
// endregion

// region: VertexEdgeMatching requires=Graph
/// 各辺を、その端点のどちらかに割り当てる(1 頂点に 1 辺まで)最大マッチング。
/// 戻り値は (頂点, 辺の id) の一覧。連結成分ごとに、木なら頂点数 - 1、閉路があれば頂点数だけ取れる。O(N + M)。
pub fn maximum_matching_between_vertex_edge<T: Copy>(g: &Graph<T, false>) -> Vec<(usize, usize)> {
    let (n, m) = (g.n(), g.m());
    let mut mt = vec![usize::MAX; m];
    let mut par = vec![usize::MAX; n];
    let mut used = vec![false; m];
    let mut vis = vec![false; n];
    for root in 0..n {
        if vis[root] {
            continue;
        }
        vis[root] = true;
        // 木の辺は子に割り当てる。後退辺が 1 本あれば、根まで 1 つずつずらして根にも割り当てる
        let mut back: Option<(usize, usize)> = None;
        let mut st = vec![(root, 0usize)];
        while let Some(top) = st.last_mut() {
            let v = top.0;
            if top.1 == g[v].len() {
                st.pop();
                continue;
            }
            let e = g[v][top.1];
            top.1 += 1;
            if used[e.id] {
                continue;
            }
            used[e.id] = true;
            if vis[e.to] {
                back = Some((e.id, e.to));
            } else {
                mt[e.id] = e.to;
                vis[e.to] = true;
                par[e.to] = e.id;
                st.push((e.to, 0));
            }
        }
        let Some((eid, to)) = back else { continue };
        mt[eid] = to;
        let mut x = to;
        while x != root {
            let eid = par[x];
            x = g.edges()[eid].frm + g.edges()[eid].to - x;
            mt[eid] = x;
        }
    }
    (0..m).filter(|&i| mt[i] != usize::MAX).map(|i| (mt[i], i)).collect()
}

/// 端点を共有する 2 辺を組にする最大マッチング(線グラフの最大マッチング)。
/// 戻り値は辺の id の組の一覧。連結成分ごとに floor(辺数 / 2) 組取れる。O(N + M)。
pub fn maximum_matching_of_line_graph<T: Copy>(g: &Graph<T, false>) -> Vec<(usize, usize)> {
    let (n, m) = (g.n(), g.m());
    let mut ans = vec![];
    let mut order = Vec::with_capacity(n);
    let mut par = vec![usize::MAX; n];
    let mut seen = vec![false; n];
    for root in 0..n {
        if seen[root] {
            continue;
        }
        seen[root] = true;
        order.push(root);
        let mut st = vec![(root, 0usize)];
        while let Some(top) = st.last_mut() {
            let v = top.0;
            if top.1 == g[v].len() {
                st.pop();
                continue;
            }
            let e = g[v][top.1];
            top.1 += 1;
            if seen[e.to] {
                continue;
            }
            seen[e.to] = true;
            par[e.to] = v;
            order.push(e.to);
            st.push((e.to, 0));
        }
    }
    let mut ord = vec![0; n];
    for (i, &v) in order.iter().enumerate() {
        ord[v] = i;
    }
    let mut done = vec![false; m];
    // 深いほうから、下向きの辺を 2 本ずつ組にする。余った 1 本は親への辺と組にする
    for &v in order.iter().rev() {
        let mut down = vec![];
        let mut up = None;
        for e in &g[v] {
            if done[e.id] {
                continue;
            }
            if up.is_none() && e.to == par[v] {
                up = Some(e.id);
            }
            // 自己ループは隣接リストに 2 回続けて出るので、1 回だけ下向きの辺として数える
            if ord[e.to] > ord[v] || (e.to == v && down.last() != Some(&e.id)) {
                down.push(e.id);
            }
        }
        while down.len() >= 2 {
            let (i, j) = (down.pop().unwrap(), down.pop().unwrap());
            ans.push((i, j));
            done[i] = true;
            done[j] = true;
        }
        if let (Some(&y), Some(x)) = (down.first(), up) {
            done[x] = true;
            done[y] = true;
            ans.push((x, y));
        }
    }
    ans
}
// endregion

// region: UnicyclicGraph requires=Graph,Tree
/// 連結で辺数 = 頂点数の無向グラフ(閉路がちょうど 1 つ)。閉路の辺を 1 本外して木にし、距離を答える。
pub struct UnicyclicGraph<T> {
    n: usize,
    /// 外した辺の端点の一方。木の根にする
    pub root: usize,
    /// 外した辺の id と重み
    pub out_eid: usize,
    pub out_cost: T,
    /// 根へ向かう次の頂点。`to[root]` だけは外した辺のもう一方の端点
    pub to: Vec<usize>,
    /// 閉路の頂点列(`to[root]` から根へ向かう順)
    pub cycle: Vec<usize>,
    pub in_cycle: Vec<bool>,
    edges: Vec<(usize, usize, T, usize)>,
}

impl<T> UnicyclicGraph<T>
where
    T: Copy + Default + PartialOrd + Add<Output = T> + Sub<Output = T>,
{
    pub fn new(g: &Graph<T, false>) -> Self {
        let n = g.n();
        assert!(n == g.m());
        let mut uf = Dsu::new(n);
        let mut out = None;
        for e in g.edges() {
            if uf.same(e.frm, e.to) {
                out = Some(*e);
                break;
            }
            uf.merge(e.frm, e.to);
        }
        let out = out.unwrap();
        let root = out.frm;
        let mut to = vec![usize::MAX; n];
        let mut done = vec![false; n];
        let mut que = vec![root];
        done[root] = true;
        while let Some(v) = que.pop() {
            for e in &g[v] {
                if done[e.to] || e.id == out.id {
                    continue;
                }
                done[e.to] = true;
                to[e.to] = v;
                que.push(e.to);
            }
        }
        to[root] = out.to;
        let mut cycle = vec![to[root]];
        while *cycle.last().unwrap() != root {
            cycle.push(to[*cycle.last().unwrap()]);
        }
        let mut in_cycle = vec![false; n];
        for &v in &cycle {
            in_cycle[v] = true;
        }
        let edges = g.edges().iter().map(|e| (e.frm, e.to, e.cost, e.id)).collect();
        UnicyclicGraph {
            n,
            root,
            out_eid: out.id,
            out_cost: out.cost,
            to,
            cycle,
            in_cycle,
            edges,
        }
    }

    /// 外した辺を除いた木(親から子への有向グラフ)と、根を `root` にした `Tree`。
    /// `keep_eid` なら辺の id を元のまま残す(`Tree` の辺番号は詰め直したもの)。
    pub fn build(&self, keep_eid: bool) -> (Graph<T, true>, Tree<T>) {
        let mut g = Graph::new(self.n);
        let mut ug = Graph::new(self.n);
        for &(a, b, cost, id) in &self.edges {
            if id == self.out_eid {
                continue;
            }
            let (a, b) = if self.to[a] == b && a != self.root {
                (b, a)
            } else {
                (a, b)
            };
            if keep_eid {
                g.add_with_id(a, b, cost, id);
            } else {
                g.add(a, b, cost);
            }
            ug.add(a, b, cost);
        }
        g.build();
        ug.build();
        let tree = Tree::new(&ug, self.root);
        (g, tree)
    }

    /// a と b の距離(辺数)。`tree` は `build` で作ったもの。
    pub fn dist(&self, tree: &Tree<T>, a: usize, b: usize) -> usize {
        let btm = self.to[self.root];
        let (ra, rb) = (tree.lca(a, btm), tree.lca(b, btm));
        if ra == rb {
            // 閉路の同じ頂点からぶら下がる木の中
            return tree.dist(a, b);
        }
        let d = tree.depth[ra].abs_diff(tree.depth[rb]);
        let d = d.min(self.cycle.len() - d);
        d + tree.depth[a] + tree.depth[b] - tree.depth[ra] - tree.depth[rb]
    }

    /// a と b の重みつきの距離。
    pub fn dist_weighted(&self, tree: &Tree<T>, a: usize, b: usize) -> T {
        let btm = self.to[self.root];
        let (ra, rb) = (tree.lca(a, btm), tree.lca(b, btm));
        if ra == rb {
            return tree.dist_weighted(a, b);
        }
        let dw = &tree.depth_weighted;
        let d = if dw[ra] > dw[rb] {
            dw[ra] - dw[rb]
        } else {
            dw[rb] - dw[ra]
        };
        let other = dw[btm] + self.out_cost - d;
        let d = if other < d { other } else { d };
        d + dw[a] + dw[b] - dw[ra] - dw[rb]
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    fn rand_graph<const D: bool>(n: usize, m: usize, simple: bool) -> Graph<i64, D> {
        let mut g = Graph::new(n);
        let mut seen = std::collections::BTreeSet::new();
        for _ in 0..m {
            let (a, b) = (rng(n as u64) as usize, rng(n as u64) as usize);
            if simple && (a == b || !seen.insert((a.min(b), a.max(b)))) {
                continue;
            }
            g.add(a, b, 1 + rng(9) as i64);
        }
        g.build();
        g
    }

    #[test]
    fn stable_matching_is_stable() {
        for _ in 0..500 {
            let (n1, n2) = (1 + rng(6) as usize, 1 + rng(6) as usize);
            let mut sm = StableMatching::new(n1, n2);
            // 値は相異なる(同順位なし)
            let mut v1 = vec![vec![None; n2]; n1];
            let mut v2 = vec![vec![None; n1]; n2];
            let mut cnt = 0;
            for a in 0..n1 {
                for b in 0..n2 {
                    if rng(3) > 0 {
                        cnt += 1;
                        let (x1, x2) = (cnt * 7919 % 1009, cnt * 104729 % 1013);
                        v1[a][b] = Some(x1);
                        v2[b][a] = Some(x2);
                        sm.add(a, b, x1, x2);
                    }
                }
            }
            let res = sm.calc();
            let stable = |m1: &[Option<usize>]| -> bool {
                let mut m2 = vec![None; n2];
                for a in 0..n1 {
                    if let Some(b) = m1[a] {
                        if v1[a][b].is_none() || m2[b].is_some() {
                            return false;
                        }
                        m2[b] = Some(a);
                    }
                }
                for a in 0..n1 {
                    for b in 0..n2 {
                        let Some(x1) = v1[a][b] else { continue };
                        let x2 = v2[b][a].unwrap();
                        let a_wants = m1[a].is_none_or(|c| v1[a][c].unwrap() < x1);
                        let b_wants = m2[b].is_none_or(|c: usize| v2[b][c].unwrap() < x2);
                        if a_wants && b_wants {
                            return false;
                        }
                    }
                }
                true
            };
            assert!(stable(&sm.match_1));
            assert_eq!(res.len(), sm.match_1.iter().flatten().count());
            for &(a, b) in &res {
                assert_eq!(sm.match_2[b], Some(a));
            }
            // グループ 1 にとって最良: 全部の安定マッチングの中で、各 v1 の相手の価値が最大
            let mut best = vec![i64::MIN; n1];
            let mut cur = vec![None; n1];
            fn rec(a: usize, n1: usize, n2: usize, cur: &mut Vec<Option<usize>>, f: &mut dyn FnMut(&[Option<usize>])) {
                if a == n1 {
                    f(cur);
                    return;
                }
                for b in std::iter::once(None).chain((0..n2).map(Some)) {
                    cur[a] = b;
                    rec(a + 1, n1, n2, cur, f);
                }
            }
            rec(0, n1, n2, &mut cur, &mut |m1| {
                if stable(m1) {
                    for a in 0..n1 {
                        best[a] = best[a].max(m1[a].map_or(-1, |b| v1[a][b].unwrap()));
                    }
                }
            });
            for a in 0..n1 {
                assert_eq!(sm.match_1[a].map_or(-1, |b| v1[a][b].unwrap()), best[a]);
            }
        }
    }

    #[test]
    fn stable_roommates_matches_naive() {
        for _ in 0..3000 {
            let n = 2 * (1 + rng(4) as usize);
            let prefer: Vec<Vec<usize>> = (0..n)
                .map(|i| {
                    let mut p: Vec<usize> = (0..n).filter(|&j| j != i).collect();
                    for k in (1..p.len()).rev() {
                        p.swap(k, rng(k as u64 + 1) as usize);
                    }
                    p
                })
                .collect();
            let rank = |i: usize, j: usize| prefer[i].iter().position(|&x| x == j).unwrap();
            let stable = |mt: &[usize]| {
                (0..n).all(|a| {
                    (0..n)
                        .all(|b| a == b || mt[a] == b || !(rank(a, b) < rank(a, mt[a]) && rank(b, a) < rank(b, mt[b])))
                })
            };
            // 全部の完全マッチングを調べる
            let mut exists = false;
            let mut mt = vec![usize::MAX; n];
            fn rec(mt: &mut Vec<usize>, f: &mut dyn FnMut(&[usize])) {
                let Some(a) = mt.iter().position(|&x| x == usize::MAX) else {
                    f(mt);
                    return;
                };
                for b in a + 1..mt.len() {
                    if mt[b] == usize::MAX {
                        mt[a] = b;
                        mt[b] = a;
                        rec(mt, f);
                        mt[a] = usize::MAX;
                        mt[b] = usize::MAX;
                    }
                }
            }
            rec(&mut mt, &mut |m| exists |= stable(m));
            match stable_roommates(&prefer) {
                None => assert!(!exists),
                Some(pairs) => {
                    let mut m = vec![usize::MAX; n];
                    for &(a, b) in &pairs {
                        assert!(m[a] == usize::MAX && m[b] == usize::MAX && a != b);
                        m[a] = b;
                        m[b] = a;
                    }
                    assert!(m.iter().all(|&x| x != usize::MAX) && stable(&m));
                }
            }
        }
    }

    #[test]
    fn top2_dijkstra_matches_naive() {
        for _ in 0..500 {
            let n = 1 + rng(8) as usize;
            let g = rand_graph::<false>(n, rng(14) as usize, false);
            let mut d = vec![vec![i64::MAX / 2; n]; n];
            for v in 0..n {
                d[v][v] = 0;
            }
            for e in g.edges() {
                d[e.frm][e.to] = d[e.frm][e.to].min(e.cost);
                d[e.to][e.frm] = d[e.to][e.frm].min(e.cost);
            }
            for k in 0..n {
                for i in 0..n {
                    for j in 0..n {
                        d[i][j] = d[i][j].min(d[i][k] + d[k][j]);
                    }
                }
            }
            let mut vs: Vec<usize> = (0..n).filter(|_| rng(3) == 0).collect();
            if rng(2) == 0 && !vs.is_empty() {
                vs.push(vs[0]);
            }
            let res = top2_dijkstra(&g, &vs);
            for v in 0..n {
                let mut cand: Vec<(i64, usize)> = vs
                    .iter()
                    .filter(|&&s| d[s][v] < i64::MAX / 2)
                    .map(|&s| (d[s][v], s))
                    .collect();
                cand.sort();
                cand.dedup();
                assert_eq!(res[v][0].map(|x| x.0), cand.first().map(|x| x.0));
                assert_eq!(res[v][1].map(|x| x.0), cand.get(1).map(|x| x.0));
                for x in res[v].iter().flatten() {
                    assert!(cand.contains(x));
                }
                if let [Some(a), Some(b)] = res[v] {
                    assert!(a.1 != b.1);
                }
            }
        }
    }

    #[test]
    fn fast_lca_matches_tree() {
        for _ in 0..300 {
            let n = 1 + rng(30) as usize;
            let mut g: Graph<i64, false> = Graph::new(n);
            for v in 1..n {
                g.add(rng(v as u64) as usize, v, rng(10) as i64);
            }
            g.build();
            let tree = Tree::new(&g, rng(n as u64) as usize);
            let f = FastLca::new(&tree);
            for _ in 0..50 {
                let (a, b) = (rng(n as u64) as usize, rng(n as u64) as usize);
                assert_eq!(f.lca(a, b), tree.lca(a, b));
                assert_eq!(f.dist(a, b), tree.dist(a, b));
                assert_eq!(f.dist_weighted(a, b), tree.dist_weighted(a, b));
            }
        }
    }

    fn mono_edges(g: &Graph<i64, false>, c: &[usize]) -> usize {
        g.edges().iter().filter(|e| c[e.frm] == c[e.to]).count()
    }

    #[test]
    fn bipartite_ng1_matches_naive() {
        for _ in 0..3000 {
            let n = 1 + rng(8) as usize;
            let g = rand_graph::<false>(n, rng(12) as usize, true);
            let best = (0..1usize << n)
                .map(|mask| {
                    g.edges()
                        .iter()
                        .filter(|e| (mask & (1 << e.frm) != 0) == (mask & (1 << e.to) != 0))
                        .count()
                })
                .min()
                .unwrap();
            match bipartite_vertex_coloring_ng1(&g) {
                None => assert!(best >= 2),
                Some(c) => {
                    assert!(best <= 1 && c.iter().all(|&x| x <= 1));
                    assert!(mono_edges(&g, &c) <= 1);
                }
            }
        }
    }

    #[test]
    fn incremental_scc_matches_naive() {
        for _ in 0..500 {
            let n = 1 + rng(7) as usize;
            let g = rand_graph::<true>(n, rng(16) as usize, false);
            let m = g.m();
            let mut want = vec![None; m];
            for t in 1..=m {
                let mut reach = vec![vec![false; n]; n];
                for v in 0..n {
                    reach[v][v] = true;
                }
                for e in &g.edges()[..t] {
                    reach[e.frm][e.to] = true;
                }
                for k in 0..n {
                    for i in 0..n {
                        for j in 0..n {
                            reach[i][j] |= reach[i][k] && reach[k][j];
                        }
                    }
                }
                for i in 0..t {
                    let e = &g.edges()[i];
                    if want[i].is_none() && reach[e.to][e.frm] {
                        want[i] = Some(t);
                    }
                }
            }
            assert_eq!(incremental_scc(&g), want);
        }
    }

    #[test]
    fn blackbox_scc_matches_acl() {
        for _ in 0..500 {
            let n = 1 + rng(9) as usize;
            let g = rand_graph::<true>(n, rng(18) as usize, false);
            let mut out = vec![vec![]; n];
            let mut inn = vec![vec![]; n];
            for e in g.edges() {
                out[e.frm].push(e.to);
                inn[e.to].push(e.frm);
            }
            let mut used = [vec![false; n], vec![false; n]];
            let (nc, comp) = blackbox_scc(n, |op| match op {
                BlackboxSccOp::SetUsed { v, rev } => {
                    used[rev as usize][v] = true;
                    None
                }
                BlackboxSccOp::FindUnused { v, rev } => {
                    let adj = if rev { &inn[v] } else { &out[v] };
                    adj.iter().copied().find(|&w| !used[rev as usize][w])
                }
            });
            let mut scc = SccGraph::new(n);
            for e in g.edges() {
                scc.add_edge(e.frm, e.to);
            }
            let groups = scc.scc();
            assert_eq!(nc, groups.len());
            for grp in &groups {
                assert!(grp.iter().all(|&v| comp[v] == comp[grp[0]]));
            }
            // トポロジカル順
            for e in g.edges() {
                assert!(comp[e.frm] <= comp[e.to]);
            }
        }
    }

    #[test]
    fn vertex_edge_and_line_graph_matching() {
        for _ in 0..1000 {
            let n = 1 + rng(9) as usize;
            let g = rand_graph::<false>(n, rng(14) as usize, rng(2) == 0);
            let mut uf = Dsu::new(n);
            for e in g.edges() {
                uf.merge(e.frm, e.to);
            }
            let mut ecnt = vec![0usize; n];
            for e in g.edges() {
                ecnt[uf.leader(e.frm)] += 1;
            }
            let groups = uf.groups();
            // 頂点と辺
            let res = maximum_matching_between_vertex_edge(&g);
            let want: usize = groups.iter().map(|grp| grp.len().min(ecnt[uf.leader(grp[0])])).sum();
            assert_eq!(res.len(), want);
            let (mut vs, mut es) = (vec![false; n], vec![false; g.m()]);
            for &(v, e) in &res {
                assert!(!vs[v] && !es[e]);
                vs[v] = true;
                es[e] = true;
                assert!(g.edges()[e].frm == v || g.edges()[e].to == v);
            }
            // 線グラフ
            let res = maximum_matching_of_line_graph(&g);
            let want: usize = groups.iter().map(|grp| ecnt[uf.leader(grp[0])] / 2).sum();
            assert_eq!(res.len(), want);
            let mut es = vec![false; g.m()];
            for &(a, b) in &res {
                assert!(a != b && !es[a] && !es[b]);
                es[a] = true;
                es[b] = true;
                let (x, y) = (&g.edges()[a], &g.edges()[b]);
                assert!([x.frm, x.to].iter().any(|v| *v == y.frm || *v == y.to));
            }
        }
    }

    #[test]
    fn unicyclic_matches_naive() {
        for _ in 0..500 {
            let n = 3 + rng(10) as usize;
            // 木に 1 辺足す
            let mut g: Graph<i64, false> = Graph::new(n);
            let mut es = vec![];
            for v in 1..n {
                es.push((rng(v as u64) as usize, v));
            }
            loop {
                let (a, b) = (rng(n as u64) as usize, rng(n as u64) as usize);
                if a != b && !es.contains(&(a.min(b), a.max(b))) {
                    es.insert(rng(es.len() as u64 + 1) as usize, (a, b));
                    break;
                }
            }
            for &(a, b) in &es {
                g.add(a, b, 1 + rng(9) as i64);
            }
            g.build();
            let ug = UnicyclicGraph::new(&g);
            let (dg, tree) = ug.build(true);
            assert_eq!(dg.m(), n - 1);
            let (mut d, mut dw) = (vec![vec![usize::MAX / 2; n]; n], vec![vec![i64::MAX / 2; n]; n]);
            for v in 0..n {
                d[v][v] = 0;
                dw[v][v] = 0;
            }
            for e in g.edges() {
                d[e.frm][e.to] = 1;
                d[e.to][e.frm] = 1;
                dw[e.frm][e.to] = dw[e.frm][e.to].min(e.cost);
                dw[e.to][e.frm] = dw[e.to][e.frm].min(e.cost);
            }
            for k in 0..n {
                for i in 0..n {
                    for j in 0..n {
                        d[i][j] = d[i][j].min(d[i][k] + d[k][j]);
                        dw[i][j] = dw[i][j].min(dw[i][k] + dw[k][j]);
                    }
                }
            }
            for a in 0..n {
                for b in 0..n {
                    assert_eq!(ug.dist(&tree, a, b), d[a][b]);
                    assert_eq!(ug.dist_weighted(&tree, a, b), dw[a][b]);
                }
            }
            // 閉路の確認
            let c = &ug.cycle;
            assert!(c.len() >= 3 && *c.last().unwrap() == ug.root);
            for i in 0..c.len() {
                assert_eq!(d[c[i]][c[(i + 1) % c.len()]], 1);
            }
            assert_eq!(ug.in_cycle.iter().filter(|&&b| b).count(), c.len());
        }
    }
}
