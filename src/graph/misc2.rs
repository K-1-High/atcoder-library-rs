//! 移植元: https://maspypy.github.io/library/graph/ の
//! bitset/{bfs_bitset, scc_bitset, transitive_closure, transitive_reduction},
//! blackbox/{complement_graph_bfs, complement_graph_distance, complement_graph_unionfind, interval_graph_unionfind},
//! cactus, is_cactus, dag_path_cover, maximum_antichain, maximum_weighted_antichain, find_centroid,
//! tree_of_unionfind, scc_tournament_by_indegrees, tournament

use crate::ds::bit_array::BitArray;
use crate::flow::bipartite_matching::BipartiteMatching;
use crate::flow::cut::IncrementalMaxFlow;
use crate::graph::base::Graph;
use crate::graph::lowlink::{BlockCut, two_edge_component};
use ac_library::Dsu;

// region: BitsetGraph requires=BitArray
/// 密なグラフ(隣接行列の行が `BitArray`)での BFS。到達できない頂点は `None`。$O(N^2 / 64)$。
pub fn bfs_bitset(g: &[BitArray], s: usize) -> Vec<Option<usize>> {
    let n = g.len();
    assert!(s < n);
    let mut dist = vec![None; n];
    let mut unused = BitArray::new(n, true);
    let mut que = BitArray::new(n, false);
    que.set(s, true);
    let mut d = 0;
    while que.any() {
        let mut nxt = BitArray::new(n, false);
        for p in que.ones(0, n) {
            dist[p] = Some(d);
            unused.set(p, false);
            nxt.or_with(&g[p]);
        }
        nxt.and_with(&unused);
        que = nxt;
        d += 1;
    }
    dist
}

/// 密なグラフの強連結成分分解。(成分の数, 各頂点の成分番号)。番号はトポロジカル順。$O(N^2 / 64)$。
/// https://codeforces.com/contest/641/problem/F
pub fn scc_bitset(g: &[BitArray]) -> (usize, Vec<usize>) {
    let n = g.len();
    let mut rg = vec![BitArray::new(n, false); n];
    for i in 0..n {
        for j in g[i].ones(0, n) {
            rg[j].set(i, true);
        }
    }
    // unused と隣接行の共通部分から 1 つ取る DFS(未訪問の頂点だけを O(N/64) で探す)
    let dfs = |g: &[BitArray], root: usize, unused: &mut BitArray, mut on_leave: Box<dyn FnMut(usize) + '_>| {
        let mut st = vec![root];
        unused.set(root, false);
        while let Some(&v) = st.last() {
            let nx = g[v].intersection_ones(unused).next();
            match nx {
                Some(to) => {
                    unused.set(to, false);
                    st.push(to);
                }
                None => {
                    on_leave(v);
                    st.pop();
                }
            }
        }
    };
    let mut ord = Vec::with_capacity(n);
    let mut unused = BitArray::new(n, true);
    for v in 0..n {
        if unused.get(v) {
            dfs(g, v, &mut unused, Box::new(|v| ord.push(v)));
        }
    }
    let mut comp = vec![0; n];
    let mut nc = 0;
    let mut unused = BitArray::new(n, true);
    for &v in ord.iter().rev() {
        if unused.get(v) {
            dfs(&rg, v, &mut unused, Box::new(|v| comp[v] = nc));
            nc += 1;
        }
    }
    (nc, comp)
}

/// 推移閉包。i から j へ(0 本以上の辺で)行けるとき [i][j] が立つ。$O(N^3 / 64)$。
pub fn transitive_closure(g: &[BitArray]) -> Vec<BitArray> {
    let n = g.len();
    let mut g = g.to_vec();
    for (i, row) in g.iter_mut().enumerate() {
        row.set(i, true);
    }
    for k in 0..n {
        let gk = g[k].clone();
        for row in g.iter_mut() {
            if row.get(k) {
                row.or_with(&gk);
            }
        }
    }
    g
}

/// DAG の推移簡約。到達可能性を変えない最小の辺集合を残す。$O(N^3 / 64)$。
/// https://codeforces.com/problemset/problem/1835/F
pub fn transitive_reduction(g: &[BitArray]) -> Vec<BitArray> {
    let n = g.len();
    let mut h = transitive_closure(g);
    for (v, row) in h.iter_mut().enumerate() {
        row.set(v, false);
    }
    let mut g = g.to_vec();
    for i in 0..n {
        // 2 本以上の辺で行ける先への辺は要らない
        let mut hh = BitArray::new(n, false);
        for j in h[i].ones(0, n) {
            hh.or_with(&h[j]);
        }
        g[i].set_minus_with(&hh);
    }
    g
}
// endregion

// region: ComplementGraph
/// 補グラフ(辺のないところに辺があるグラフ)での BFS。`adj` は元のグラフの隣接リスト。(距離, 親)。$O(N + M)$。
pub fn complement_graph_bfs(adj: &[Vec<usize>], s: usize) -> (Vec<Option<usize>>, Vec<Option<usize>>) {
    let n = adj.len();
    let (mut dist, mut par) = (vec![None; n], vec![None; n]);
    let mut ng = vec![false; n];
    let mut yet: Vec<usize> = (0..n).filter(|&v| v != s).collect();
    let mut que = vec![s];
    dist[s] = Some(0);
    let mut ql = 0;
    while ql < que.len() {
        let v = que[ql];
        ql += 1;
        adj[v].iter().for_each(|&u| ng[u] = true);
        // 未訪問の頂点のうち、v と隣接していないものが全部つながる。隣接しているものだけが残るので合計 O(N + M)
        let mut i = yet.len();
        while i > 0 {
            i -= 1;
            let to = yet[i];
            if !ng[to] {
                dist[to] = dist[v].map(|d| d + 1);
                par[to] = Some(v);
                que.push(to);
                yet.swap_remove(i);
            }
        }
        adj[v].iter().for_each(|&u| ng[u] = false);
    }
    (dist, par)
}

/// 補グラフで距離が 2 以上(または到達不能 = `None`)の 2 点の組をすべて列挙する。(v, w, 距離)。
/// 元のグラフの辺の数だけしかないので、次数最小の頂点の近傍からだけ BFS すれば足りる。$O(N + M \sqrt{M})$ 程度。
pub fn complement_graph_all_distances(n: usize, edges: &[(usize, usize)]) -> Vec<(usize, usize, Option<usize>)> {
    let mut adj = vec![vec![]; n];
    for &(a, b) in edges {
        adj[a].push(b);
        adj[b].push(a);
    }
    let mut res = vec![];
    if n == 0 {
        return res;
    }
    let s = (0..n).min_by_key(|&v| adj[v].len()).unwrap();
    let mut nbd = vec![false; n];
    adj[s].iter().for_each(|&u| nbd[u] = true);
    for &(a, b) in edges {
        // 両方とも s と(元のグラフで)隣接していなければ、補グラフで a - s - b
        if !nbd[a] && !nbd[b] && a != s && b != s {
            res.push((a, b, Some(2)));
        }
    }
    let mut seen = vec![false; n];
    for &a in &adj[s] {
        if std::mem::replace(&mut seen[a], true) {
            continue;
        }
        let dist = complement_graph_bfs(&adj, a).0;
        for b in 0..n {
            if matches!(dist[b], Some(0) | Some(1)) || (nbd[b] && a >= b) {
                continue;
            }
            res.push((a, b, dist[b]));
        }
    }
    res
}

/// 補グラフの連結成分。$O(N + M)$。
pub fn complement_graph_unionfind(adj: &[Vec<usize>]) -> Dsu {
    let n = adj.len();
    let mut uf = Dsu::new(n);
    let mut ng = vec![false; n];
    let mut yet: Vec<usize> = (0..n).collect();
    while let Some(root) = yet.pop() {
        let mut que = vec![root];
        while let Some(v) = que.pop() {
            adj[v].iter().for_each(|&u| ng[u] = true);
            let mut i = yet.len();
            while i > 0 {
                i -= 1;
                let to = yet[i];
                if !ng[to] {
                    que.push(to);
                    yet.swap_remove(i);
                    uf.merge(v, to);
                }
            }
            adj[v].iter().for_each(|&u| ng[u] = false);
        }
    }
    uf
}
// endregion

// region: IntervalGraphUnionfind
/// 区間 [l_i, r_i)(空でない)を頂点とし、交わるものどうしをつないだグラフの連結成分。$O(N \log N)$。
/// https://codeforces.com/contest/1209/problem/G1
pub fn interval_graph_unionfind(l: &[i64], r: &[i64]) -> Dsu {
    let n = l.len();
    assert!(r.len() == n && (0..n).all(|i| l[i] < r[i]));
    let mut ord: Vec<usize> = (0..n).collect();
    ord.sort_by_key(|&i| (l[i], std::cmp::Reverse(r[i])));
    let mut uf = Dsu::new(n);
    // 含まれている区間は含んでいる区間にまとめて捨てる。残りは隣どうしだけ見ればよい
    let mut keep: Vec<usize> = vec![];
    for &j in &ord {
        if let Some(&i) = keep.last() {
            if r[j] <= r[i] && r[j] - l[j] < r[i] - l[i] {
                uf.merge(i, j);
                continue;
            }
        }
        keep.push(j);
    }
    for w in keep.windows(2) {
        if l[w[0]].max(l[w[1]]) < r[w[0]].min(r[w[1]]) {
            uf.merge(w[0], w[1]);
        }
    }
    uf
}
// endregion

// region: Cactus requires=BlockCut,TwoEdgeComponent
/// カクタスかどうか。`edge = true`: どの辺も高々 1 つの閉路に含まれる(ブロックが辺か閉路)。
/// `edge = false`: どの頂点も高々 1 つの閉路に含まれる(2 辺連結成分が 1 点か閉路)。単純グラフであること。
pub fn is_cactus<T: Copy>(g: &Graph<T, false>, edge: bool) -> bool {
    let n = g.n();
    if edge {
        let bc = BlockCut::new(g);
        // ブロックの中の 頂点数 >= 辺数 なら閉路
        (0..bc.blocks.len()).all(|k| bc.blocks[k].len() == 1 || bc.tree[n + k].len() >= bc.blocks[k].len())
    } else {
        let (nc, comp) = two_edge_component(g);
        let (mut nv, mut ne) = (vec![0usize; nc], vec![0usize; nc]);
        (0..n).for_each(|v| nv[comp[v]] += 1);
        for e in g.edges() {
            if comp[e.frm] == comp[e.to] {
                ne[comp[e.frm]] += 1;
            }
        }
        (0..nc).all(|i| nv[i] >= ne[i])
    }
}

/// (辺)カクタスの各ブロックについて、閉路の頂点を回る順に並べたもの。辺 1 本のブロックは空。
/// 添字は `BlockCut` のブロック番号。
pub fn get_cactus_cycles<T: Copy>(g: &Graph<T, false>, bc: &BlockCut) -> Vec<Vec<usize>> {
    let n = g.n();
    // 閉路上では、両隣の和 - 来た側 = 次の頂点
    let mut sm = vec![0usize; n];
    bc.blocks
        .iter()
        .map(|es| {
            if es.len() == 1 {
                return vec![];
            }
            let ends = |&i: &usize| (g.edges()[i].frm, g.edges()[i].to);
            for (a, b) in es.iter().map(ends) {
                sm[a] += b;
                sm[b] += a;
            }
            let (a0, b0) = ends(&es[0]);
            let mut c = vec![a0, b0];
            while c[c.len() - 1] != c[0] {
                let (a, b) = (c[c.len() - 2], c[c.len() - 1]);
                c.push(sm[b] - a);
            }
            c.pop();
            for (a, b) in es.iter().map(ends) {
                sm[a] -= b;
                sm[b] -= a;
            }
            c
        })
        .collect()
}
// endregion

// region: DagChainAntichain requires=IncrementalMaxFlow,BipartiteMatching
/// DAG の頂点を、できるだけ少ない本数の道で覆う(道どうしは頂点を共有してよい)。各頂点に道の番号をつけて返す。
/// 同じ番号の頂点は、1 本の道の上にある。辺は frm < to であること。本数は最大反鎖の大きさに等しい(Dilworth)。
pub fn dag_path_cover(n: usize, edges: &[(usize, usize)]) -> Vec<usize> {
    assert!(edges.iter().all(|&(a, b)| a < b));
    const INF: i64 = 1 << 60;
    let (source, sink) = (2 * n, 2 * n + 1);
    let mut f = IncrementalMaxFlow::new(2 * n + 2, source, sink);
    for v in 0..n {
        f.add(source, 2 * v + 1, 1, 0);
        f.add(2 * v, sink, 1, 0);
        f.add(2 * v, 2 * v + 1, INF, 0);
    }
    for &(a, b) in edges {
        f.add(2 * a + 1, 2 * b, INF, 0);
    }
    f.flow();
    // 流れ 1 本が「a の次に(途中を経由して)b を通る」を表す
    let mut uf = Dsu::new(n.max(1));
    for (_, p) in f.path_decomposition() {
        uf.merge(p[1] / 2, p[p.len() - 2] / 2);
    }
    let mut id = vec![usize::MAX; n];
    let mut k = 0;
    (0..n)
        .map(|v| {
            let r = uf.leader(v);
            if id[r] == usize::MAX {
                id[r] = k;
                k += 1;
            }
            id[r]
        })
        .collect()
}

/// 最大反鎖(どの 2 つも比較できない頂点集合で最大のもの)。`edges` は比較可能な組すべて
/// (推移的に閉じた DAG)であること。DAG の辺だけでは足りない。
pub fn maximum_antichain(n: usize, edges: &[(usize, usize)]) -> Vec<usize> {
    let bm = BipartiteMatching::new(n, n, edges);
    let (cl, cr) = bm.vertex_cover();
    let mut ok = vec![true; n];
    cl.iter().chain(&cr).for_each(|&v| ok[v] = false);
    debug_assert!(edges.iter().all(|&(a, b)| !ok[a] || !ok[b]));
    (0..n).filter(|&v| ok[v]).collect()
}

/// 重みの和が最大の反鎖。(重みの和, 頂点)。`edges` は比較可能な組すべてであること。
pub fn maximum_weighted_antichain(n: usize, edges: &[(usize, usize)], wt: &[i64]) -> (i64, Vec<usize>) {
    const INF: i64 = 1 << 60;
    let (s, t) = (2 * n, 2 * n + 1);
    let mut f = IncrementalMaxFlow::new(2 * n + 2, s, t);
    for i in 0..n {
        f.add(s, 2 * i, wt[i], 0);
        f.add(2 * i + 1, t, wt[i], 0);
    }
    for &(a, b) in edges {
        f.add(2 * a, 2 * b + 1, INF, 0);
    }
    let (val, cut) = f.cut();
    let antichain: Vec<usize> = (0..n).filter(|&v| cut[2 * v] && !cut[2 * v + 1]).collect();
    (wt.iter().sum::<i64>() - val, antichain)
}
// endregion

// region: FindCentroids
/// 木の重心(重みつき)。重心は 1 つか 2 つ。`adj` は隣接リスト、`weight` が `None` なら全部 1。
pub fn find_centroids(adj: &[Vec<usize>], weight: Option<&[i64]>) -> (usize, Option<usize>) {
    let n = adj.len();
    let w = |v: usize| weight.map_or(1, |x| x[v]);
    let mut par = vec![usize::MAX; n];
    let mut order = vec![0];
    let mut i = 0;
    while i < order.len() {
        let v = order[i];
        i += 1;
        for &u in &adj[v] {
            if u != par[v] {
                par[u] = v;
                order.push(u);
            }
        }
    }
    let mut sz = vec![0i64; n];
    for &v in order.iter().rev() {
        sz[v] += w(v);
        if par[v] != usize::MAX {
            sz[par[v]] += sz[v];
        }
    }
    let full: i64 = (0..n).map(w).sum();
    let half = full / 2;
    let mut it = (0..n).filter(|&v| full - sz[v] <= half && adj[v].iter().all(|&u| u == par[v] || sz[u] <= half));
    (it.next().unwrap(), it.next())
}
// endregion

// region: TreeOfUnionfind
/// union-find の併合の過程を木にする。q 回目の併合でできる成分が頂点 n + q で、その子が併合前の 2 つの成分。
/// `add_root` なら最後に全部の成分を子に持つ根 n + Q を足す。(親, 子) の辺の一覧を返す。
pub fn tree_of_unionfind(n: usize, query: &[(usize, usize)], add_root: bool) -> Vec<(usize, usize)> {
    let mut uf = Dsu::new(n.max(1));
    let mut root: Vec<usize> = (0..n).collect();
    let mut edges = vec![];
    for (q, &(a, b)) in query.iter().enumerate() {
        let v = n + q;
        let (a, b) = (uf.leader(a), uf.leader(b));
        edges.push((v, root[a]));
        if a != b {
            edges.push((v, root[b]));
        }
        let r = uf.merge(a, b);
        root[r] = v;
    }
    if add_root {
        let r = n + query.len();
        for v in 0..n {
            if uf.leader(v) == v {
                edges.push((r, root[v]));
            }
        }
    }
    edges
}
// endregion

// region: Tournament
/// トーナメントの強連結成分分解を、各頂点の入次数だけから求める。(成分の数, 成分番号)。番号はトポロジカル順。
pub fn scc_tournament_by_indegrees(indeg: &[usize]) -> (usize, Vec<usize>) {
    let n = indeg.len();
    let mut ord: Vec<usize> = (0..n).collect();
    ord.sort_by_key(|&v| indeg[v]);
    let mut ans = vec![0; n];
    let (mut sm, mut nxt) = (0, 0);
    for (i, &v) in ord.iter().enumerate() {
        ans[v] = nxt;
        // 入次数の小さい i + 1 個の和が C(i + 1, 2) なら、そこまでで外から辺が入ってこない
        sm += indeg[v];
        if sm == (i + 1) * i / 2 {
            nxt += 1;
        }
    }
    (nxt, ans)
}

/// トーナメントのハミルトン路。`check(a, b)` は辺 a → b があるか。マージソートと同じで $O(N \log N)$ 回の比較。
/// https://yukicoder.me/problems/no/2085
pub fn hamiltonian_path_in_tournament(n: usize, mut check: impl FnMut(usize, usize) -> bool) -> Vec<usize> {
    let mut p: Vec<usize> = (0..n).collect();
    let mut buf = p.clone();
    let mut w = 1;
    while w < n {
        for l in (0..n).step_by(2 * w) {
            let (m, r) = ((l + w).min(n), (l + 2 * w).min(n));
            let (mut i, mut j) = (l, m);
            for k in l..r {
                if j == r || (i < m && check(p[i], p[j])) {
                    buf[k] = p[i];
                    i += 1;
                } else {
                    buf[k] = p[j];
                    j += 1;
                }
            }
        }
        std::mem::swap(&mut p, &mut buf);
        w *= 2;
    }
    p
}

/// 各頂点の出次数(勝ち数)から、その次数列を持つトーナメントを 1 つ作る。`res[i][j]` が `b'1'` なら i → j、
/// `b'0'` なら j → i、対角は `b'-'`。次数列が実現できるものであること(Landau の条件)。$O(N^2)$。
/// https://atcoder.jp/contests/joisp2024/tasks/joisp2024_l
pub fn tournament_from_outdegrees(a: &[usize]) -> Vec<Vec<u8>> {
    let n = a.len();
    let mut a = a.to_vec();
    let mut f = vec![0usize; n + 1];
    a.iter().for_each(|&x| f[x] += 1);
    let mut ans = vec![vec![b'-'; n]; n];
    for i in 0..n {
        let mut lose = n - 1 - i - a[i];
        f[a[i]] -= 1;
        for j in i + 1..n {
            ans[i][j] = b'1';
            ans[j][i] = b'0';
        }
        // 残りの頂点は出次数の昇順に並んでいる。出次数の大きい相手から順に負ける(同じ出次数の中では前から)
        let mut p = n;
        for x in (0..n).rev() {
            let k = lose.min(f[x]);
            p -= f[x];
            for j in p..p + k {
                ans[i][j] = b'0';
                ans[j][i] = b'1';
            }
            lose -= k;
        }
        for j in i + 1..n {
            if ans[i][j] == b'0' {
                f[a[j]] -= 1;
                a[j] -= 1;
                f[a[j]] += 1;
            }
        }
    }
    ans
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::randgen::{random_cactus, random_connected_graph, random_graph, random_tree};
    use crate::random::rng;

    fn to_bits(n: usize, edges: &[(usize, usize)]) -> Vec<BitArray> {
        let mut g = vec![BitArray::new(n, false); n];
        for &(a, b) in edges {
            g[a].set(b, true);
        }
        g
    }

    fn reach(n: usize, edges: &[(usize, usize)]) -> Vec<Vec<bool>> {
        let mut r = vec![vec![false; n]; n];
        for i in 0..n {
            r[i][i] = true;
        }
        for &(a, b) in edges {
            r[a][b] = true;
        }
        for k in 0..n {
            for i in 0..n {
                for j in 0..n {
                    r[i][j] |= r[i][k] && r[k][j];
                }
            }
        }
        r
    }

    #[test]
    fn bitset_graph() {
        for it in 0..300 {
            let n = 1 + it % 12 + if it % 30 == 0 { 70 } else { 0 };
            let edges: Vec<(usize, usize)> = (0..rng(2 * n as u64 + 1))
                .map(|_| (rng(n as u64) as usize, rng(n as u64) as usize))
                .collect();
            let g = to_bits(n, &edges);
            let r = reach(n, &edges);
            // BFS
            let s = rng(n as u64) as usize;
            let mut want = vec![None; n];
            want[s] = Some(0);
            let mut que = std::collections::VecDeque::from([s]);
            while let Some(v) = que.pop_front() {
                for &(a, b) in &edges {
                    if a == v && want[b].is_none() {
                        want[b] = want[v].map(|d: usize| d + 1);
                        que.push_back(b);
                    }
                }
            }
            assert_eq!(bfs_bitset(&g, s), want);
            let (nc, comp) = scc_bitset(&g);
            assert!(comp.iter().all(|&c| c < nc) && (0..nc).all(|c| comp.contains(&c)));
            for i in 0..n {
                for j in 0..n {
                    assert_eq!(comp[i] == comp[j], r[i][j] && r[j][i]);
                    if r[i][j] {
                        assert!(comp[i] <= comp[j], "トポロジカル順");
                    }
                }
            }
            let tc = transitive_closure(&g);
            for i in 0..n {
                for j in 0..n {
                    assert_eq!(tc[i].get(j), r[i][j]);
                }
            }
            // DAG の推移簡約(番号はトポロジカル順とは限らない)
            let mut label: Vec<usize> = (0..n).collect();
            crate::randgen::shuffle(&mut label);
            let dag: Vec<(usize, usize)> = edges
                .iter()
                .filter(|e| e.0 != e.1)
                .map(|&(a, b)| (label[a.min(b)], label[a.max(b)]))
                .collect();
            let red = transitive_reduction(&to_bits(n, &dag));
            let red_edges: Vec<(usize, usize)> = (0..n)
                .flat_map(|i| red[i].ones(0, n).map(move |j| (i, j)).collect::<Vec<_>>())
                .collect();
            let rd = reach(n, &dag);
            assert_eq!(reach(n, &red_edges), rd);
            // どの辺も外せない
            for k in 0..red_edges.len() {
                let rest: Vec<(usize, usize)> = red_edges
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| i != k)
                    .map(|(_, &e)| e)
                    .collect();
                assert_ne!(reach(n, &rest), rd);
            }
        }
    }

    #[test]
    fn complement_and_interval() {
        for it in 0..300 {
            let n = 1 + it % 10;
            let edges = random_graph(n, false, true);
            let mut adj = vec![vec![]; n];
            let mut has = vec![vec![false; n]; n];
            for &(a, b) in &edges {
                adj[a].push(b);
                adj[b].push(a);
                has[a][b] = true;
                has[b][a] = true;
            }
            let comp_edges: Vec<(usize, usize)> = (0..n)
                .flat_map(|a| (0..n).map(move |b| (a, b)))
                .filter(|&(a, b)| a != b && !has[a][b])
                .collect();
            // 補グラフでの全点対距離
            let mut d = vec![vec![usize::MAX; n]; n];
            for i in 0..n {
                d[i][i] = 0;
            }
            for &(a, b) in &comp_edges {
                d[a][b] = 1;
            }
            for k in 0..n {
                for i in 0..n {
                    for j in 0..n {
                        d[i][j] = d[i][j].min(d[i][k].saturating_add(d[k][j]));
                    }
                }
            }
            let opt = |x: usize| (x != usize::MAX).then_some(x);
            for s in 0..n {
                let (dist, par) = complement_graph_bfs(&adj, s);
                for v in 0..n {
                    assert_eq!(dist[v], opt(d[s][v]));
                    match par[v] {
                        None => assert!(v == s || dist[v].is_none()),
                        Some(p) => assert!(!has[p][v] && dist[p].unwrap() + 1 == dist[v].unwrap()),
                    }
                }
            }
            let mut uf = complement_graph_unionfind(&adj);
            for a in 0..n {
                for b in 0..n {
                    assert_eq!(uf.same(a, b), d[a][b] != usize::MAX);
                }
            }
            let mut got: Vec<(usize, usize, Option<usize>)> = complement_graph_all_distances(n, &edges)
                .into_iter()
                .map(|(a, b, x)| (a.min(b), a.max(b), x))
                .collect();
            got.sort();
            let mut want = vec![];
            for a in 0..n {
                for b in a + 1..n {
                    if d[a][b] >= 2 {
                        want.push((a, b, opt(d[a][b])));
                    }
                }
            }
            assert_eq!(got, want);
        }
        for _ in 0..500 {
            let n = rng(9) as usize;
            let l: Vec<i64> = (0..n).map(|_| rng(15) as i64).collect();
            let r: Vec<i64> = l.iter().map(|&x| x + 1 + rng(5) as i64).collect();
            let mut uf = interval_graph_unionfind(&l, &r);
            let mut want = Dsu::new(n.max(1));
            for i in 0..n {
                for j in 0..n {
                    if l[i].max(l[j]) < r[i].min(r[j]) {
                        want.merge(i, j);
                    }
                }
            }
            for i in 0..n {
                for j in 0..n {
                    assert_eq!(uf.same(i, j), want.same(i, j));
                }
            }
        }
    }

    fn build(n: usize, edges: &[(usize, usize)]) -> Graph<i64, false> {
        let mut g = Graph::new(n);
        for &(a, b) in edges {
            g.add(a, b, 1);
        }
        g.build();
        g
    }

    #[test]
    fn cactus() {
        for it in 0..400 {
            let n = 1 + it % 10;
            for edge in [true, false] {
                let g = build(n, &random_cactus(n, edge));
                assert!(is_cactus(&g, edge));
                if !edge {
                    // 頂点カクタスは辺カクタスでもある
                    assert!(is_cactus(&g, true));
                }
            }
            // 一般のグラフ: 全域木を取って、木にない辺が覆う木の辺の重なりで判定する
            let edges = random_connected_graph(n, false, true);
            let g = build(n, &edges);
            let mut adj = vec![vec![]; n];
            for (i, &(a, b)) in edges.iter().enumerate() {
                adj[a].push((b, i));
                adj[b].push((a, i));
            }
            let (mut par, mut dep, mut tree_edge) =
                (vec![usize::MAX; n], vec![usize::MAX; n], vec![false; edges.len()]);
            dep[0] = 0;
            let mut st = vec![0];
            while let Some(v) = st.pop() {
                for &(u, i) in &adj[v] {
                    if dep[u] == usize::MAX {
                        dep[u] = dep[v] + 1;
                        par[u] = v;
                        tree_edge[i] = true;
                        st.push(u);
                    }
                }
            }
            let mut cover_e = vec![0; n];
            for (i, &(a, b)) in edges.iter().enumerate() {
                if tree_edge[i] {
                    continue;
                }
                let (mut a, mut b) = (a, b);
                while a != b {
                    if dep[a] < dep[b] {
                        std::mem::swap(&mut a, &mut b);
                    }
                    cover_e[a] += 1;
                    a = par[a];
                }
            }
            let edge_cactus = cover_e.iter().all(|&c| c <= 1);
            assert_eq!(is_cactus(&g, true), edge_cactus, "{edges:?}");
            if edge_cactus {
                let bc = BlockCut::new(&g);
                let cycles = get_cactus_cycles(&g, &bc);
                let has = |a: usize, b: usize| edges.iter().any(|&(x, y)| (x, y) == (a, b) || (x, y) == (b, a));
                for (k, c) in cycles.iter().enumerate() {
                    if bc.blocks[k].len() == 1 {
                        assert!(c.is_empty());
                        continue;
                    }
                    assert_eq!(c.len(), bc.blocks[k].len());
                    assert!((0..c.len()).all(|i| has(c[i], c[(i + 1) % c.len()])));
                    let mut s = c.clone();
                    s.sort();
                    s.dedup();
                    assert_eq!(s.len(), c.len());
                }
            }
        }
        // 頂点カクタスでない例: 頂点 0 を共有する 2 つの三角形(辺カクタスではある)
        let g = build(5, &[(0, 1), (1, 2), (2, 0), (0, 3), (3, 4), (4, 0)]);
        assert!(is_cactus(&g, true) && !is_cactus(&g, false));
        // 辺を共有する 2 つの三角形はどちらでもない
        let g = build(4, &[(0, 1), (1, 2), (2, 0), (1, 3), (3, 2)]);
        assert!(!is_cactus(&g, true) && !is_cactus(&g, false));
    }

    #[test]
    fn chain_and_antichain() {
        for it in 0..300 {
            let n = 1 + it % 9;
            let edges: Vec<(usize, usize)> = (0..rng(12))
                .map(|_| (rng(n as u64) as usize, rng(n as u64) as usize))
                .filter(|e| e.0 != e.1)
                .map(|(a, b)| (a.min(b), a.max(b)))
                .collect();
            let r = reach(n, &edges);
            let closure: Vec<(usize, usize)> = (0..n)
                .flat_map(|a| (0..n).map(move |b| (a, b)))
                .filter(|&(a, b)| a != b && r[a][b])
                .collect();
            let wt: Vec<i64> = (0..n).map(|_| 1 + rng(9) as i64).collect();
            // 反鎖を全探索
            let (mut best, mut best_w) = (0, 0);
            for s in 0..1usize << n {
                let vs: Vec<usize> = (0..n).filter(|v| s & (1 << v) != 0).collect();
                if vs.iter().all(|&a| vs.iter().all(|&b| a == b || !r[a][b])) {
                    best = best.max(vs.len());
                    best_w = best_w.max(vs.iter().map(|&v| wt[v]).sum());
                }
            }
            let anti = |vs: &[usize]| vs.iter().all(|&a| vs.iter().all(|&b| a == b || !r[a][b]));
            let a = maximum_antichain(n, &closure);
            assert!(anti(&a) && a.len() == best);
            let (w, a) = maximum_weighted_antichain(n, &closure, &wt);
            assert!(anti(&a) && w == best_w && a.iter().map(|&v| wt[v]).sum::<i64>() == w);
            let col = dag_path_cover(n, &edges);
            let k = col.iter().max().unwrap() + 1;
            assert_eq!(k, best, "Dilworth: {edges:?}");
            // 同じ色の頂点は互いに比較可能(1 本の道に乗る)
            for a in 0..n {
                for b in 0..n {
                    if col[a] == col[b] {
                        assert!(r[a][b] || r[b][a]);
                    }
                }
            }
        }
    }

    #[test]
    fn tree_misc() {
        for it in 0..300 {
            let n = 1 + it % 10;
            let edges = random_tree(n);
            let mut adj = vec![vec![]; n];
            for &(a, b) in &edges {
                adj[a].push(b);
                adj[b].push(a);
            }
            for weighted in [false, true] {
                let wt: Vec<i64> = (0..n).map(|_| if weighted { rng(5) as i64 } else { 1 }).collect();
                let full: i64 = wt.iter().sum();
                // v を除いたときの最大の成分の重みが全体の半分以下
                let ok = |v: usize| {
                    adj[v].iter().all(|&u| {
                        let (mut st, mut seen, mut s) = (vec![u], vec![false; n], 0);
                        seen[v] = true;
                        seen[u] = true;
                        while let Some(x) = st.pop() {
                            s += wt[x];
                            for &y in &adj[x] {
                                if !std::mem::replace(&mut seen[y], true) {
                                    st.push(y);
                                }
                            }
                        }
                        s <= full / 2
                    })
                };
                let want: Vec<usize> = (0..n).filter(|&v| ok(v)).collect();
                let (a, b) = find_centroids(&adj, weighted.then_some(&wt[..]));
                if !weighted {
                    assert_eq!([Some(a), b].into_iter().flatten().collect::<Vec<_>>(), want);
                } else {
                    // 重み 0 があると候補が 3 つ以上になりうる。返るのは最初の 2 つ
                    assert_eq!(
                        [Some(a), b].into_iter().flatten().collect::<Vec<_>>(),
                        want[..want.len().min(2)]
                    );
                }
            }
            let q = rng(8) as usize;
            let query: Vec<(usize, usize)> = (0..q)
                .map(|_| (rng(n as u64) as usize, rng(n as u64) as usize))
                .collect();
            for add_root in [false, true] {
                let es = tree_of_unionfind(n, &query, add_root);
                let m = n + q + add_root as usize;
                // 森になっていて、頂点 n + i の下の葉が、i 回目の併合後の成分に一致する
                let mut ch = vec![vec![]; m];
                let mut indeg = vec![0; m];
                for &(p, c) in &es {
                    ch[p].push(c);
                    indeg[c] += 1;
                }
                assert!(indeg.iter().all(|&d| d <= 1));
                let leaves = |v: usize| {
                    let (mut st, mut res) = (vec![v], vec![]);
                    while let Some(x) = st.pop() {
                        if x < n {
                            res.push(x);
                        }
                        st.extend(&ch[x]);
                    }
                    res.sort();
                    res
                };
                let mut uf = Dsu::new(n);
                for (i, &(a, b)) in query.iter().enumerate() {
                    uf.merge(a, b);
                    let mut want: Vec<usize> = (0..n).filter(|&v| uf.same(v, a)).collect();
                    want.sort();
                    assert_eq!(leaves(n + i), want);
                }
                if add_root {
                    assert_eq!(leaves(n + q), (0..n).collect::<Vec<_>>());
                    assert_eq!(indeg.iter().filter(|&&d| d == 0).count(), 1);
                }
            }
        }
    }

    #[test]
    fn tournament() {
        for it in 0..300 {
            let n = it % 9;
            let mut win = vec![vec![false; n]; n];
            for a in 0..n {
                for b in a + 1..n {
                    if rng(2) == 0 {
                        win[a][b] = true;
                    } else {
                        win[b][a] = true;
                    }
                }
            }
            let edges: Vec<(usize, usize)> = (0..n)
                .flat_map(|a| (0..n).map(move |b| (a, b)))
                .filter(|&(a, b)| win[a][b])
                .collect();
            let r = reach(n, &edges);
            let indeg: Vec<usize> = (0..n).map(|v| (0..n).filter(|&u| win[u][v]).count()).collect();
            let (nc, comp) = scc_tournament_by_indegrees(&indeg);
            assert!(comp.iter().all(|&c| c < nc));
            for a in 0..n {
                for b in 0..n {
                    assert_eq!(comp[a] == comp[b], r[a][b] && r[b][a]);
                    if r[a][b] {
                        assert!(comp[a] <= comp[b]);
                    }
                }
            }
            let p = hamiltonian_path_in_tournament(n, |a, b| win[a][b]);
            let mut s = p.clone();
            s.sort();
            assert_eq!(s, (0..n).collect::<Vec<_>>());
            assert!(p.windows(2).all(|w| win[w[0]][w[1]]));
            // 出次数を昇順にしたものから復元する
            let mut out: Vec<usize> = (0..n).map(|v| (0..n).filter(|&u| win[v][u]).count()).collect();
            out.sort();
            let t = tournament_from_outdegrees(&out);
            for a in 0..n {
                assert_eq!(t[a][a], b'-');
                assert_eq!(t[a].iter().filter(|&&c| c == b'1').count(), out[a], "{out:?}");
                for b in 0..n {
                    if a != b {
                        assert!(t[a][b] != b'-' && t[a][b] != t[b][a]);
                    }
                }
            }
        }
    }
}
