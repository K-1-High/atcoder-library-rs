//! 移植元: https://maspypy.github.io/library/graph/bipartite_edge_coloring.hpp
//! ほか bipartite_balanced_edge_coloring.hpp, minimum_cost_cycle.hpp, st_numbering.hpp,
//! shortest_path/K_shortest_walk.hpp, shortest_path/nonzero_group_product_shortest_path.hpp,
//! grid_hamiltonian_path.hpp, restore_euler_tour.hpp

use crate::alg::group::Group;
use crate::ds::meldable_heap::MeldableHeap;
use crate::ds::misc2::DecrementalFastSet;
use crate::flow::bipartite_matching::BipartiteMatching;
use crate::graph::base::Graph;
use crate::graph::shortest_path::dijkstra;
use ac_library::Dsu;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

// region: BipartiteEdgeColoring requires=Graph,BipartiteMatching
/// 両側 n 頂点ずつの k-正則二部グラフ(左 0..n、右 n..2n)の辺を、k 個の完全マッチングに分ける。
struct RegularBipartiteColoring {
    n: usize,
    edges: Vec<(usize, usize)>,
}

impl RegularBipartiteColoring {
    fn solve(n: usize, edges: Vec<(usize, usize)>) -> Vec<Vec<usize>> {
        let m = edges.len();
        let s = RegularBipartiteColoring { n, edges };
        s.solve_inner(m / n, (0..m).collect())
    }

    fn solve_inner(&self, k: usize, a: Vec<usize>) -> Vec<Vec<usize>> {
        if k.is_multiple_of(2) {
            self.solve_even(k, a)
        } else {
            self.solve_odd(k, a)
        }
    }

    fn solve_even(&self, mut k: usize, mut a: Vec<usize>) -> Vec<Vec<usize>> {
        if k == 0 {
            return vec![];
        }
        // 2^m <= k < 2^(m+1)
        let m = k.ilog2();
        let mut res = vec![];
        if k != 1 << m {
            // 半分に割り、片方から色を k - 2^m 個だけ取って、残りをもう片方に足すと 2^m-正則になる
            let (mut b, c) = self.split(a);
            let dat = self.solve_inner(k / 2, c);
            let take = k - (1 << m);
            for (j, d) in dat.into_iter().enumerate() {
                if j < take {
                    res.push(d);
                } else {
                    b.extend(d);
                }
            }
            k = 1 << m;
            a = b;
        }
        // 2 冪なら半分ずつに割っていくだけ
        let mut st = vec![(k, a)];
        while let Some((kk, a)) = st.pop() {
            if kk == 1 {
                res.push(a);
                continue;
            }
            let (b, c) = self.split(a);
            st.push((kk / 2, c));
            st.push((kk / 2, b));
        }
        res
    }

    fn solve_odd(&self, k: usize, a: Vec<usize>) -> Vec<Vec<usize>> {
        if k == 1 {
            return vec![a];
        }
        // 完全マッチングを 1 つ抜いて偶数にする
        let es: Vec<(usize, usize)> = a.iter().map(|&i| (self.edges[i].0, self.edges[i].1 - self.n)).collect();
        let mut bm = BipartiteMatching::new(self.n, self.n, &es);
        let (mut matched, mut rest) = (vec![], Vec::with_capacity(a.len() - self.n));
        for (i, &idx) in a.iter().enumerate() {
            if bm.match_l[es[i].0] == Some(es[i].1) {
                bm.match_l[es[i].0] = None;
                matched.push(idx);
            } else {
                rest.push(idx);
            }
        }
        let mut res = self.solve_inner(k - 1, rest);
        res.push(matched);
        res
    }

    /// 次数が全部偶数の辺集合を、閉路を交互に塗って 2 つに割る(どちらも次数が半分)。
    fn split(&self, a: Vec<usize>) -> (Vec<usize>, Vec<usize>) {
        let m = a.len();
        let mut rest = vec![true; m];
        let (mut a0, mut a1) = (Vec::with_capacity(m / 2), Vec::with_capacity(m / 2));
        let mut g: Vec<Vec<(usize, usize)>> = vec![vec![]; 2 * self.n];
        for (i, &e) in a.iter().enumerate() {
            let (x, y) = self.edges[e];
            g[x].push((i, y));
            g[y].push((i, x));
        }
        let mut st: Vec<(usize, bool)> = vec![];
        for v in 0..self.n {
            st.push((v, false));
            while let Some(&(v, color)) = st.last() {
                let mut moved = false;
                while let Some((i, to)) = g[v].pop() {
                    if !rest[i] {
                        continue;
                    }
                    rest[i] = false;
                    if color {
                        a1.push(a[i]);
                    } else {
                        a0.push(a[i]);
                    }
                    st.push((to, !color));
                    moved = true;
                    break;
                }
                if !moved {
                    st.pop();
                }
            }
        }
        (a0, a1)
    }
}

/// 二部グラフの辺彩色。最大次数 D 色で、同じ頂点に集まる辺が全部違う色になるように塗る。
/// 戻り値は (D, 辺ごとの色)。二部グラフでなければ `None`。O(M log M) ほど(奇数次数のたびにマッチングを 1 回)。
pub fn bipartite_edge_coloring<T: Copy>(g: &Graph<T, false>) -> Option<(usize, Vec<usize>)> {
    let n = g.n();
    if g.m() == 0 {
        return Some((0, vec![]));
    }
    // 2 色に塗る
    let mut vcolor = vec![u8::MAX; n];
    for s in 0..n {
        if vcolor[s] != u8::MAX {
            continue;
        }
        vcolor[s] = 0;
        let mut st = vec![s];
        while let Some(v) = st.pop() {
            for e in &g[v] {
                if vcolor[e.to] == u8::MAX {
                    vcolor[e.to] = vcolor[v] ^ 1;
                    st.push(e.to);
                } else if vcolor[e.to] == vcolor[v] {
                    return None;
                }
            }
        }
    }
    let deg = g.deg_array();
    let d = *deg.iter().max().unwrap();
    // 同じ側の、次数の和が D 以下の頂点をまとめて、頂点数を減らす
    let mut uf = Dsu::new(n);
    for c in 0..2u8 {
        let mut que: BinaryHeap<Reverse<(usize, usize)>> = (0..n)
            .filter(|&v| vcolor[v] == c)
            .map(|v| Reverse((deg[v], v)))
            .collect();
        while que.len() > 1 {
            let Reverse((d1, v1)) = que.pop().unwrap();
            let Reverse((d2, v2)) = que.pop().unwrap();
            if d1 + d2 > d {
                break;
            }
            let r = uf.merge(v1, v2);
            que.push(Reverse((d1 + d2, r)));
        }
    }
    let lv: Vec<usize> = (0..n).filter(|&v| uf.leader(v) == v && vcolor[v] == 0).collect();
    let rv: Vec<usize> = (0..n).filter(|&v| uf.leader(v) == v && vcolor[v] == 1).collect();
    let x = lv.len().max(rv.len());
    let (mut deg_l, mut deg_r) = (vec![0; x], vec![0; x]);
    let mut edges = Vec::with_capacity(x * d);
    for e in g.edges() {
        let (a, b) = if vcolor[e.frm] == 1 {
            (e.to, e.frm)
        } else {
            (e.frm, e.to)
        };
        let a = lv.binary_search(&uf.leader(a)).unwrap();
        let b = rv.binary_search(&uf.leader(b)).unwrap();
        deg_l[a] += 1;
        deg_r[b] += 1;
        edges.push((a, x + b));
    }
    // 辺を足して D-正則にする
    let (mut p, mut q) = (0, 0);
    while p < x && q < x {
        if deg_l[p] == d {
            p += 1;
        } else if deg_r[q] == d {
            q += 1;
        } else {
            edges.push((p, x + q));
            deg_l[p] += 1;
            deg_r[q] += 1;
        }
    }
    let res = RegularBipartiteColoring::solve(x, edges);
    let mut ecolor = vec![0; g.m()];
    for (c, es) in res.iter().enumerate() {
        for &j in es {
            if j < g.m() {
                ecolor[j] = c;
            }
        }
    }
    Some((d, ecolor))
}

/// 二部グラフの辺を k 色で塗り、どの頂点でも「集まる辺の色ごとの本数」の最大と最小の差が 1 以下になるようにする。
pub fn bipartite_balanced_edge_coloring<T: Copy>(g: &Graph<T, false>, k: usize) -> Option<Vec<usize>> {
    let n = g.n();
    // 各頂点を、辺 k 本ごとの頂点に割る
    let (mut cnt, mut now) = (vec![0usize; n], vec![0usize; n]);
    let mut nxt = 0;
    let mut get = |v: usize| -> usize {
        if cnt[v] % k == 0 {
            now[v] = nxt;
            nxt += 1;
        }
        cnt[v] += 1;
        now[v]
    };
    let es: Vec<(usize, usize)> = g.edges().iter().map(|e| (get(e.frm), get(e.to))).collect();
    let mut h: Graph<i64, false> = Graph::new(nxt);
    for &(a, b) in &es {
        h.add(a, b, 1);
    }
    h.build();
    bipartite_edge_coloring(&h).map(|x| x.1)
}
// endregion

// region: MinimumCostCycle requires=Graph
/// 重み最小の閉路。辺の重みは 0 以上。戻り値は (重み, 頂点列, 辺の列)で、頂点列は始点に戻るところまで入る。
/// 閉路が無ければ `None`。各頂点 r について「r 以上の頂点だけを通る r からの最短路」を求める。O(N × 最短路)。
pub fn minimum_cost_cycle<const D: bool>(g: &Graph<i64, D>) -> Option<(i64, Vec<usize>, Vec<usize>)> {
    assert!(g.edges().iter().all(|e| e.cost >= 0));
    if D {
        minimum_cost_cycle_directed(g)
    } else {
        minimum_cost_cycle_undirected(g)
    }
}

fn minimum_cost_cycle_directed<const D: bool>(g: &Graph<i64, D>) -> Option<(i64, Vec<usize>, Vec<usize>)> {
    const INF: i64 = 1 << 60;
    const NIL: usize = usize::MAX;
    let n = g.n();
    let ma = g.edges().iter().map(|e| e.cost).max().unwrap_or(0);
    let mut ans = INF;
    let mut dist = vec![INF; n];
    let (mut vs, mut es) = (vec![], vec![]);
    let mut par_e = vec![NIL; n];
    let mut que: BinaryHeap<Reverse<(i64, usize)>> = BinaryHeap::new();
    let mut deq: VecDeque<usize> = VecDeque::new();
    for r in 0..n {
        dist[r..].fill(INF);
        if ma <= 1 {
            // 重みが 0 / 1 だけなら 01-BFS
            for e in &g[r] {
                if r <= e.to && e.cost < dist[e.to] {
                    dist[e.to] = e.cost;
                    par_e[e.to] = e.id;
                    if e.cost == 1 {
                        deq.push_back(e.to);
                    } else {
                        deq.push_front(e.to);
                    }
                }
            }
            while let Some(v) = deq.pop_front() {
                for e in &g[v] {
                    if r <= e.to && dist[v] + e.cost < dist[e.to] {
                        dist[e.to] = dist[v] + e.cost;
                        par_e[e.to] = e.id;
                        if e.cost == 1 {
                            deq.push_back(e.to);
                        } else {
                            deq.push_front(e.to);
                        }
                    }
                }
            }
        } else {
            for e in &g[r] {
                if r <= e.to && e.cost < dist[e.to] {
                    dist[e.to] = e.cost;
                    par_e[e.to] = e.id;
                    que.push(Reverse((e.cost, e.to)));
                }
            }
            while let Some(Reverse((dv, v))) = que.pop() {
                if dist[v] != dv {
                    continue;
                }
                for e in &g[v] {
                    let x = dv + e.cost;
                    if r <= e.to && x < dist[e.to] {
                        dist[e.to] = x;
                        par_e[e.to] = e.id;
                        que.push(Reverse((x, e.to)));
                    }
                }
            }
        }
        if dist[r] < ans {
            ans = dist[r];
            vs.clear();
            es.clear();
            vs.push(r);
            loop {
                let eid = par_e[*vs.last().unwrap()];
                es.push(eid);
                vs.push(g.edges()[eid].frm);
                if *vs.last().unwrap() == r {
                    break;
                }
            }
            vs.reverse();
            es.reverse();
        }
    }
    (ans < INF).then_some((ans, vs, es))
}

fn minimum_cost_cycle_undirected<const D: bool>(g: &Graph<i64, D>) -> Option<(i64, Vec<usize>, Vec<usize>)> {
    const INF: i64 = 1 << 60;
    const NIL: usize = usize::MAX;
    let n = g.n();
    let mut ans = INF;
    let mut dist = vec![INF; n];
    let mut par_e = vec![NIL; n];
    let (mut vs, mut es) = (vec![], vec![]);
    for r in 0..n {
        dist[r..].fill(INF);
        par_e[r..].fill(NIL);
        let mut que = BinaryHeap::new();
        dist[r] = 0;
        que.push(Reverse((0i64, r)));
        while let Some(Reverse((dv, v))) = que.pop() {
            if dist[v] != dv {
                continue;
            }
            for e in &g[v] {
                if e.to < r {
                    continue;
                }
                let x = dv + e.cost;
                if x < dist[e.to] {
                    dist[e.to] = x;
                    par_e[e.to] = e.id;
                    que.push(Reverse((x, e.to)));
                }
            }
        }
        // 最短路木に入らなかった辺 (a, b) が、r を通る閉じた歩道 r - a - b - r を作る
        let mut best_e = NIL;
        for e in g.edges() {
            let (a, b) = (e.frm, e.to);
            if a < r || b < r || dist[a] == INF || dist[b] == INF || par_e[a] == e.id || par_e[b] == e.id {
                continue;
            }
            if dist[a] + dist[b] + e.cost < ans {
                ans = dist[a] + dist[b] + e.cost;
                best_e = e.id;
            }
        }
        if best_e == NIL {
            continue;
        }
        // r から a, b への木の道。重み 0 の辺があると途中まで同じ道を通ることがあるので、共通部分は捨てる
        let e = g.edges()[best_e];
        let walk = |mut v: usize| -> (Vec<usize>, Vec<usize>) {
            let (mut pv, mut pe) = (vec![], vec![]);
            while v != r {
                let eid = par_e[v];
                pv.push(v);
                pe.push(eid);
                v ^= g.edges()[eid].frm ^ g.edges()[eid].to;
            }
            pv.push(r);
            pv.reverse();
            pe.reverse();
            (pv, pe)
        };
        let ((va, ea), (vb, eb)) = (walk(e.frm), walk(e.to));
        let c = ea.iter().zip(&eb).take_while(|(x, y)| x == y).count();
        vs = va[c..].to_vec();
        vs.extend(vb[c..].iter().rev());
        es = ea[c..].to_vec();
        es.push(best_e);
        es.extend(eb[c..].iter().rev());
    }
    (ans < INF).then_some((ans, vs, es))
}
// endregion

// region: StNumbering requires=Graph
/// st-numbering(双極的な向き付け)。頂点の番号 p で、p[s] = 0、p[t] = n - 1、それ以外の各頂点が
/// 自分より小さい番号の隣接頂点と大きい番号の隣接頂点を両方持つものを求める。
/// 辺を番号の小さいほうから大きいほうへ向けると、どの頂点 v にも s → v → t の道がある。存在しなければ `None`。O(N + M)。
pub fn st_numbering<T: Copy>(g: &Graph<T, false>, s: usize, t: usize) -> Option<Vec<usize>> {
    const NIL: usize = usize::MAX;
    let n = g.n();
    if n == 1 {
        return Some(vec![0]);
    }
    if s == t {
        return None;
    }
    let (mut par, mut pre, mut low) = (vec![NIL; n], vec![NIL; n], vec![NIL; n]);
    let mut order = vec![s];
    pre[s] = 0;
    // s を訪問済みにして、t から DFS する。low[v] = v の部分木から後退辺 1 本で届く、最も早く訪れた頂点
    pre[t] = 1;
    order.push(t);
    low[t] = t;
    let mut st = vec![(t, 0usize)];
    while let Some(top) = st.last_mut() {
        let v = top.0;
        if top.1 == g[v].len() {
            st.pop();
            if let Some(&(p, _)) = st.last() {
                par[v] = p;
                if pre[low[v]] < pre[low[p]] {
                    low[p] = low[v];
                }
            }
            continue;
        }
        let w = g[v][top.1].to;
        top.1 += 1;
        if v == w {
            continue;
        }
        if pre[w] == NIL {
            pre[w] = order.len();
            order.push(w);
            low[w] = w;
            st.push((w, 0));
        } else if pre[w] < pre[low[v]] {
            low[v] = w;
        }
    }
    if order.len() != n {
        return None;
    }
    // s - t の列に、DFS 順に頂点を差し込む。親の前か後ろかは low の側で決める
    let (mut nxt, mut prev) = (vec![NIL; n], vec![NIL; n]);
    nxt[s] = t;
    prev[t] = s;
    let mut minus = vec![false; n];
    minus[s] = true;
    for &v in &order[2..] {
        let p = par[v];
        if minus[low[v]] {
            let q = prev[p];
            if q == NIL {
                return None;
            }
            nxt[q] = v;
            nxt[v] = p;
            prev[v] = q;
            prev[p] = v;
            minus[p] = false;
        } else {
            let q = nxt[p];
            if q == NIL {
                return None;
            }
            nxt[p] = v;
            nxt[v] = q;
            prev[v] = p;
            prev[q] = v;
            minus[p] = true;
        }
    }
    let mut a = vec![s];
    while *a.last().unwrap() != t {
        let x = nxt[*a.last().unwrap()];
        if x == NIL || a.len() > n {
            return None;
        }
        a.push(x);
    }
    if a.len() < n {
        return None;
    }
    let mut rk = vec![0; n];
    for (i, &v) in a.iter().enumerate() {
        rk[v] = i;
    }
    // 条件を満たしているか確かめる
    for (i, &v) in a.iter().enumerate() {
        let lower = g[v].iter().any(|e| rk[e.to] < rk[v]);
        let upper = g[v].iter().any(|e| rk[v] < rk[e.to]);
        if (i > 0 && !lower) || (i + 1 < n && !upper) {
            return None;
        }
    }
    Some(rk)
}
// endregion

// region: KShortestWalk requires=Graph,Dijkstra,MeldableHeap
/// 有向グラフの s から t への歩道(同じ頂点・辺を何度通ってもよい)を、短い順に k 本。
/// 長さの列を返す。k 本に足りないぶんは `None`。辺の重みは 0 以上。O((N + M) log M + K log K)。
/// t への最短路木から外れる辺の「遠回りぶん」を、頂点ごとの永続ヒープにまとめて持つ(Eppstein)。
pub fn k_shortest_walk(g: &Graph<i64, true>, s: usize, t: usize, k: usize) -> Vec<Option<i64>> {
    let n = g.n();
    let mut rg: Graph<i64, true> = Graph::new(n);
    for e in g.edges() {
        rg.add(e.to, e.frm, e.cost);
    }
    rg.build();
    // dist[v] = v から t への距離、par[v] = 最短路で v の次に行く頂点
    let (dist, par) = dijkstra(&rg, t);
    let Some(base) = dist[s] else { return vec![None; k] };
    let mut heap: MeldableHeap<(i64, usize), true> = MeldableHeap::new();
    let mut nodes: Vec<Option<usize>> = vec![None; n];
    let mut vis = vec![false; n];
    let mut st = vec![t];
    vis[t] = true;
    while let Some(v) = st.pop() {
        let dv = dist[v].unwrap();
        let mut done = false;
        for e in &g[v] {
            let Some(dto) = dist[e.to] else { continue };
            // 最短路木の辺は 1 本だけ外す
            if !done && par[v] == Some(e.to) && dv == dto + e.cost {
                done = true;
                continue;
            }
            nodes[v] = heap.push(nodes[v], (e.cost + dto - dv, e.to));
        }
        for e in &rg[v] {
            if !vis[e.to] && par[e.to] == Some(v) {
                // 子は、親のヒープを引き継ぐ(自分の辺はあとで足す)
                nodes[e.to] = heap.meld(nodes[e.to], nodes[v]);
                vis[e.to] = true;
                st.push(e.to);
            }
        }
    }
    let mut ans = vec![Some(base)];
    if let Some(root) = nodes[s] {
        let mut que: BinaryHeap<Reverse<(i64, usize)>> = BinaryHeap::new();
        que.push(Reverse((base + heap.node(root).0.0, root)));
        while ans.len() < k {
            let Some(Reverse((d, x))) = que.pop() else { break };
            ans.push(Some(d));
            let (&(cost, to), l, r) = heap.node(x);
            // 同じヒープの次の候補に替えるか、この辺を使った先でさらに遠回りする
            for c in [l, r].into_iter().flatten() {
                que.push(Reverse((d + heap.node(c).0.0 - cost, c)));
            }
            if let Some(m) = nodes[to] {
                que.push(Reverse((d + heap.node(m).0.0, m)));
            }
        }
    }
    ans.truncate(k);
    ans.resize(k, None);
    ans
}
// endregion

// region: NonzeroGroupProductShortestPath requires=Graph,Group
/// 無向グラフの各辺に群の元のラベルがある(逆向きにたどると逆元)。s から各頂点 v への単純な道のうち、
/// ラベルの積が単位元でないものの最短の長さを求める。無ければ `None`。O(M log M)。
/// 「奇数長の最短路」「ある辺集合を奇数回通る最短路」などが、ラベルを Z/2 にすると得られる。
/// `edge_label[i]` は辺 i を frm → to の向きにたどったときのラベル。
pub fn nonzero_group_product_shortest_path<G: Group>(
    g: &Graph<i64, false>,
    edge_label: &[G::S],
    s: usize,
) -> Vec<Option<i64>>
where
    G::S: PartialEq,
{
    const INF: i64 = 1 << 60;
    let (n, m) = (g.n(), g.m());
    let get = |eid: usize, frm: usize| -> G::S {
        if g.edges()[eid].frm == frm {
            edge_label[eid].clone()
        } else {
            G::inverse(&edge_label[eid])
        }
    };
    // 最短路木と、木の上での s からのラベルの積 phi
    let mut dist = vec![INF; n];
    let mut phi = vec![G::identity(); n];
    let mut par = vec![usize::MAX; n];
    let mut depth = vec![0usize; n];
    dist[s] = 0;
    let mut que: BinaryHeap<Reverse<(i64, usize)>> = BinaryHeap::new();
    que.push(Reverse((0, s)));
    while let Some(Reverse((dv, v))) = que.pop() {
        if dv != dist[v] {
            continue;
        }
        for e in &g[v] {
            if dv + e.cost < dist[e.to] {
                dist[e.to] = dv + e.cost;
                phi[e.to] = G::binary_operation(&phi[v], &get(e.id, v));
                que.push(Reverse((dist[e.to], e.to)));
                par[e.to] = v;
                depth[e.to] = depth[v] + 1;
            }
        }
    }
    // 辺が phi と整合している(その辺を通っても積が変わらない)か
    let cons: Vec<bool> = (0..m)
        .map(|i| {
            let e = &g.edges()[i];
            G::binary_operation(&phi[e.frm], &edge_label[i]) == phi[e.to]
        })
        .collect();
    let mut h = vec![INF; m];
    let mut q = vec![INF; n];
    for e in g.edges() {
        if dist[e.frm] == INF {
            continue;
        }
        let x = dist[e.frm] + dist[e.to] + e.cost;
        if !cons[e.id] && x < h[e.id] {
            h[e.id] = x;
            que.push(Reverse((x, e.id)));
        }
    }
    let mut root: Vec<usize> = (0..n).collect();
    fn get_root(root: &mut [usize], mut v: usize) -> usize {
        while root[v] != v {
            root[v] = root[root[v]];
            v = root[v];
        }
        v
    }
    // 整合しない辺を軽い順に見て、木の上のパスにある頂点を縮めていく
    while let Some(Reverse((x, eid))) = que.pop() {
        if x != h[eid] {
            continue;
        }
        let (mut a, mut b) = (
            get_root(&mut root, g.edges()[eid].frm),
            get_root(&mut root, g.edges()[eid].to),
        );
        let mut blossom = vec![];
        while a != b {
            if depth[a] < depth[b] {
                std::mem::swap(&mut a, &mut b);
            }
            blossom.push(a);
            a = get_root(&mut root, par[a]);
        }
        for &w in &blossom {
            root[w] = a;
            q[w] = x - dist[w];
            for e in &g[w] {
                let y = q[w] + dist[e.to] + e.cost;
                if cons[e.id] && y < h[e.id] {
                    h[e.id] = y;
                    que.push(Reverse((y, e.id)));
                }
            }
        }
    }
    (0..n)
        .map(|v| {
            let x = if phi[v] == G::identity() { q[v] } else { dist[v] };
            (x < INF).then_some(x)
        })
        .collect()
}
// endregion

// region: GridHamiltonianPath
/// H × W のマス目で、(sx, sy) から始めて全マスを 1 回ずつ通る道。マス数が偶数(かつ H, W >= 2)なら、
/// 終点が始点の隣になる(閉路にできる)。作れなければ `None`。
pub fn grid_hamiltonian_path(h: usize, w: usize, sx: usize, sy: usize) -> Option<Vec<(usize, usize)>> {
    let swap_xy = |p: Vec<(usize, usize)>| -> Vec<(usize, usize)> { p.into_iter().map(|(x, y)| (y, x)).collect() };
    if h == 1 {
        return if sy == 0 {
            Some((0..w).map(|y| (0, y)).collect())
        } else if sy == w - 1 {
            Some((0..w).rev().map(|y| (0, y)).collect())
        } else {
            None
        };
    }
    if w == 1 {
        return grid_hamiltonian_path(w, h, sy, sx).map(swap_xy);
    }
    if h.is_multiple_of(2) && w % 2 == 1 {
        return grid_hamiltonian_path(w, h, sy, sx).map(swap_xy);
    }
    let mut path = Vec::with_capacity(h * w);
    if w.is_multiple_of(2) {
        // 上の行を右へ進み、残りを蛇行して戻る閉路を、始点が先頭になるように回す
        for j in 0..w {
            path.push((0, j));
        }
        for j in (0..w).rev() {
            if j % 2 == 1 {
                (1..h).for_each(|i| path.push((i, j)));
            } else {
                (1..h).rev().for_each(|i| path.push((i, j)));
            }
        }
        let idx = path.iter().position(|&p| p == (sx, sy)).unwrap();
        path.rotate_left(idx);
        return Some(path);
    }
    // H, W とも奇数。市松模様で多いほうの色からしか始められない
    if (sx + sy) % 2 == 1 {
        return None;
    }
    if sx % 2 == 1 {
        for i in (0..=sx).rev() {
            if i % 2 == 1 {
                (0..=sy).rev().for_each(|j| path.push((i, j)));
            } else {
                (0..=sy).for_each(|j| path.push((i, j)));
            }
        }
        for j in sy + 1..w {
            if j % 2 == 0 {
                (0..=sx).for_each(|i| path.push((i, j)));
            } else {
                (0..=sx).rev().for_each(|i| path.push((i, j)));
            }
        }
        for j in (0..w).rev() {
            if j % 2 == 0 {
                (sx + 1..h).for_each(|i| path.push((i, j)));
            } else {
                (sx + 1..h).rev().for_each(|i| path.push((i, j)));
            }
        }
        return Some(path);
    }
    if sx == h - 1 {
        return grid_hamiltonian_path(h, w, 0, sy).map(|p| p.into_iter().map(|(x, y)| (h - 1 - x, y)).collect());
    }
    if sy == w - 1 {
        return grid_hamiltonian_path(h, w, sx, 0).map(|p| p.into_iter().map(|(x, y)| (x, w - 1 - y)).collect());
    }
    if sx != 0 && sy == 0 {
        return grid_hamiltonian_path(w, h, sy, sx).map(swap_xy);
    }
    if sx == 0 {
        for j in (0..=sy).rev() {
            if j % 2 == 0 {
                (0..h - 1).for_each(|i| path.push((i, j)));
            } else {
                (0..h - 1).rev().for_each(|i| path.push((i, j)));
            }
        }
        for j in 0..w {
            path.push((h - 1, j));
        }
        for j in (sy + 1..w).rev() {
            if j % 2 == 0 {
                (0..h - 1).rev().for_each(|i| path.push((i, j)));
            } else {
                (0..h - 1).for_each(|i| path.push((i, j)));
            }
        }
        return Some(path);
    }
    // 内側の、行も列も偶数番のマス
    for j in (0..=sy).rev() {
        path.push((sx, j));
    }
    for j in 0..=sy {
        if j % 2 == 0 {
            (0..sx).rev().for_each(|i| path.push((i, j)));
        } else {
            (0..sx).for_each(|i| path.push((i, j)));
        }
    }
    for i in 0..=sx {
        if i % 2 == 0 {
            (sy + 1..w).for_each(|j| path.push((i, j)));
        } else {
            (sy + 1..w).rev().for_each(|j| path.push((i, j)));
        }
    }
    for j in (0..w).rev() {
        if j % 2 == 0 {
            (sx + 1..h).for_each(|i| path.push((i, j)));
        } else {
            (sx + 1..h).rev().for_each(|i| path.push((i, j)));
        }
    }
    Some(path)
}
// endregion

// region: RestoreEulerTour requires=DecrementalFastSet
/// 木の Euler tour(根から DFS して、頂点に来るたびに書いた長さ 2N - 1 の列)の一部が欠けている。
/// 欠けた所(`None`)を埋めて、ある木の Euler tour になる列を 1 つ返す。無理なら `None`。根は 0 とは限らない。
pub fn restore_euler_tour(n: usize, a: &[Option<usize>]) -> Option<Vec<usize>> {
    if n == 1 {
        return Some(vec![0]);
    }
    let len = 2 * n - 1;
    assert!(a.len() == len);
    let mut a: Vec<i64> = a.iter().map(|x| x.map_or(-1, |v| v as i64)).collect();
    if a[0] == -1 {
        a[0] = a[len - 1];
    }
    if a[len - 1] == -1 {
        a[len - 1] = a[0];
    }
    if a[0] != a[len - 1] {
        return None;
    }
    // まだ使っていない頂点番号(小さい順に使う)。尽きたら n(不正の印)が出てくる
    let mut exist = vec![false; n];
    for &x in &a {
        if x >= 0 {
            exist[x as usize] = true;
        }
    }
    let mut other: Vec<i64> = (0..n).filter(|&x| !exist[x]).map(|x| x as i64).collect();
    other.extend(std::iter::repeat_n(n as i64, len));
    other.reverse();

    const NIL: usize = usize::MAX;
    // 同じ値の、前と次の出現位置
    let (mut nxt, mut pre) = (vec![NIL; len], vec![NIL; len]);
    {
        let mut pos = vec![NIL; n];
        for i in 0..len {
            if a[i] < 0 {
                continue;
            }
            let x = a[i] as usize;
            if pos[x] != NIL {
                nxt[pos[x]] = i;
                pre[i] = pos[x];
            }
            pos[x] = i;
        }
    }
    // (間隔, 左, 右): 同じ値どうしの対を、間隔の短い順に処理する
    let mut que: BinaryHeap<Reverse<(usize, usize, usize)>> = (0..len)
        .filter(|&i| nxt[i] != NIL)
        .map(|i| Reverse((nxt[i] - i, i, nxt[i])))
        .collect();
    let mut fs = DecrementalFastSet::new(len);

    // 両端が同じ値 r の列。中は相異なる値と欠けだけ
    fn fill_between(a: &mut [i64], other: &mut Vec<i64>) {
        let m = a.len();
        let mut cnt = (1..m - 1).filter(|&i| a[i] != -1).count();
        if cnt > m / 2 {
            return;
        }
        for i in 1..m - 1 {
            if a[i] == -1 && cnt < m / 2 {
                a[i] = other.pop().unwrap();
                cnt += 1;
            }
        }
        reduce(a);
        if a.iter().all(|&x| x >= 0) {
            return;
        }
        let r = a[0];
        a.iter_mut().filter(|x| **x == -1).for_each(|x| *x = r);
    }

    /// 「? x y」を「y x y」に、「x y ?」を「x y x」にして畳んでいく。残った添字を返す
    fn reduce(a: &mut [i64]) -> Vec<usize> {
        let m = a.len();
        let mut idx: Vec<usize> = vec![];
        for i in 1..m - 1 {
            idx.push(i);
            while idx.len() >= 3 {
                let k = idx.len();
                let (x, y, z) = (idx[k - 3], idx[k - 2], idx[k - 1]);
                if a[x] == -1 && a[y] != -1 && a[z] != -1 {
                    a[x] = a[z];
                } else if a[x] != -1 && a[y] != -1 && a[z] == -1 {
                    a[z] = a[x];
                } else {
                    break;
                }
                idx.pop();
                idx.pop();
            }
        }
        idx
    }

    while let Some(Reverse((_, l, r))) = que.pop() {
        if !fs.contains(l) || !fs.contains(r) {
            continue;
        }
        let mut idx = vec![l];
        let mut x = fs.next(l + 1);
        while let Some(i) = x {
            if i >= r {
                break;
            }
            idx.push(i);
            x = fs.next(i + 1);
        }
        idx.push(r);
        if idx.len() % 2 == 0 {
            return None;
        }
        let mut b: Vec<i64> = idx.iter().map(|&i| a[i]).collect();
        fill_between(&mut b, &mut other);
        for (k, &i) in idx.iter().enumerate() {
            a[i] = b[k];
        }
        // l 以上 r 未満を取り除き、r を次の対の端として残す
        for &i in &idx[..idx.len() - 1] {
            fs.remove(i);
            let (p, q) = (pre[i], nxt[i]);
            if p != NIL {
                nxt[p] = q;
            }
            if q != NIL {
                pre[q] = p;
            }
            if p != NIL && q != NIL {
                que.push(Reverse((q - p, p, q)));
            }
        }
    }

    if a[0] == -1 {
        // 両端が欠けたまま残った列
        let mut idx = vec![];
        let mut x = fs.next(0);
        while let Some(i) = x {
            idx.push(i);
            x = fs.next(i + 1);
        }
        let mut b: Vec<i64> = idx.iter().map(|&i| a[i]).collect();
        let m = b.len();
        let cnt = (1..m.saturating_sub(1)).filter(|&i| b[i] != -1).count();
        if m == 3 || cnt <= m / 2 {
            let r = other.pop().unwrap();
            b[0] = r;
            b[m - 1] = r;
            fill_between(&mut b, &mut other);
        } else if cnt == 1 + m / 2 {
            // 中に全種類が出ている。畳んで残った 3 つの真ん中が根
            let rest = reduce(&mut b);
            if rest.len() == 3 {
                b[0] = b[rest[1]];
                b[m - 1] = b[rest[1]];
            }
        }
        for (k, &i) in idx.iter().enumerate() {
            a[i] = b[k];
        }
    }

    // 本当に Euler tour になっているか確かめる
    if a.iter().any(|&x| x < 0 || x >= n as i64) {
        return None;
    }
    let a: Vec<usize> = a.iter().map(|&x| x as usize).collect();
    let mut vis = vec![false; n];
    let mut path = vec![a[0]];
    vis[a[0]] = true;
    for &v in &a[1..] {
        if path.len() >= 2 && path[path.len() - 2] == v {
            path.pop();
        } else {
            if vis[v] {
                return None;
            }
            path.push(v);
            vis[v] = true;
        }
    }
    (path.len() == 1).then_some(a)
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;
    use ac_library::Additive;

    #[test]
    fn bipartite_edge_coloring_is_valid() {
        for _ in 0..500 {
            let (nl, nr) = (1 + rng(7) as usize, 1 + rng(7) as usize);
            let mut g: Graph<i64, false> = Graph::new(nl + nr);
            // 左右の番号を混ぜる
            let mut perm: Vec<usize> = (0..nl + nr).collect();
            for i in (1..nl + nr).rev() {
                perm.swap(i, rng(i as u64 + 1) as usize);
            }
            for _ in 0..rng(30) {
                g.add(perm[rng(nl as u64) as usize], perm[nl + rng(nr as u64) as usize], 1);
            }
            g.build();
            let (d, color) = bipartite_edge_coloring(&g).unwrap();
            let deg = g.deg_array();
            assert_eq!(d, deg.iter().copied().max().unwrap());
            assert_eq!(color.len(), g.m());
            let mut seen = std::collections::BTreeSet::new();
            for (i, e) in g.edges().iter().enumerate() {
                assert!(color[i] < d);
                assert!(seen.insert((e.frm, color[i])) && seen.insert((e.to, color[i])));
            }
            // 均等な k 色塗り
            let k = 1 + rng(4) as usize;
            let color = bipartite_balanced_edge_coloring(&g, k).unwrap();
            let mut cnt = vec![vec![0usize; k]; nl + nr];
            for (i, e) in g.edges().iter().enumerate() {
                assert!(color[i] < k);
                cnt[e.frm][color[i]] += 1;
                cnt[e.to][color[i]] += 1;
            }
            for c in &cnt {
                assert!(c.iter().max().unwrap() - c.iter().min().unwrap() <= 1);
            }
        }
        // 三角形は二部でない
        let mut g: Graph<i64, false> = Graph::new(3);
        for (a, b) in [(0, 1), (1, 2), (2, 0)] {
            g.add(a, b, 1);
        }
        g.build();
        assert!(bipartite_edge_coloring(&g).is_none());
    }

    fn check_cycle<const D: bool>(g: &Graph<i64, D>, wt: i64, vs: &[usize], es: &[usize], positive: bool) {
        assert_eq!(vs.len(), es.len() + 1);
        assert_eq!(vs[0], *vs.last().unwrap());
        let mut sum = 0;
        for (i, &e) in es.iter().enumerate() {
            let ed = &g.edges()[e];
            sum += ed.cost;
            assert!((ed.frm, ed.to) == (vs[i], vs[i + 1]) || (!D && (ed.to, ed.frm) == (vs[i], vs[i + 1])));
        }
        assert_eq!(sum, wt);
        let mut ee = es.to_vec();
        ee.sort();
        ee.dedup();
        assert_eq!(ee.len(), es.len());
        if positive {
            let mut vv = vs[..es.len()].to_vec();
            vv.sort();
            vv.dedup();
            assert_eq!(vv.len(), es.len());
        }
    }

    #[test]
    fn minimum_cost_cycle_matches_naive() {
        for it in 0..1500 {
            let n = 1 + rng(7) as usize;
            let wmax = [1, 2, 10][it % 3];
            let lo = (it / 3 % 2) as i64;
            let m = rng(12) as usize;
            let es: Vec<(usize, usize, i64)> = (0..m)
                .map(|_| (rng(n as u64) as usize, rng(n as u64) as usize, lo + rng(wmax) as i64))
                .collect();
            // 有向: 頂点の部分集合の DP で単純閉路を全部調べる
            let mut dg: Graph<i64, true> = Graph::new(n);
            let mut ug: Graph<i64, false> = Graph::new(n);
            for &(a, b, c) in &es {
                dg.add(a, b, c);
                ug.add(a, b, c);
            }
            dg.build();
            ug.build();
            const INF: i64 = 1 << 60;
            let mut best_d = INF;
            for s in 0..n {
                let mut dp = vec![vec![INF; n]; 1 << n];
                dp[1 << s][s] = 0;
                for mask in 0..1usize << n {
                    for v in 0..n {
                        if dp[mask][v] == INF {
                            continue;
                        }
                        for e in &dg[v] {
                            if e.to == s {
                                best_d = best_d.min(dp[mask][v] + e.cost);
                            } else if e.to > s && mask & (1 << e.to) == 0 {
                                let nm = mask | 1 << e.to;
                                dp[nm][e.to] = dp[nm][e.to].min(dp[mask][v] + e.cost);
                            }
                        }
                    }
                }
            }
            match minimum_cost_cycle(&dg) {
                None => assert_eq!(best_d, INF),
                Some((wt, vs, es)) => {
                    assert_eq!(wt, best_d);
                    check_cycle(&dg, wt, &vs, &es, lo > 0);
                }
            }
            // 無向: 同じ辺を続けて戻らない単純閉路(辺の番号も状態に持つ)
            let mut best_u = INF;
            for s in 0..n {
                // dp[mask][v][最後に使った辺]
                let mut dp: Vec<Vec<std::collections::BTreeMap<usize, i64>>> =
                    vec![vec![Default::default(); n]; 1 << n];
                dp[1 << s][s].insert(usize::MAX, 0);
                for mask in 0..1usize << n {
                    for v in 0..n {
                        let cur: Vec<(usize, i64)> = dp[mask][v].iter().map(|(&k, &d)| (k, d)).collect();
                        for (last, d) in cur {
                            for e in &ug[v] {
                                if e.id == last {
                                    continue;
                                }
                                if e.to == s {
                                    best_u = best_u.min(d + e.cost);
                                } else if e.to > s && mask & (1 << e.to) == 0 {
                                    let ent = dp[mask | 1 << e.to][e.to].entry(e.id).or_insert(INF);
                                    *ent = (*ent).min(d + e.cost);
                                }
                            }
                        }
                    }
                }
            }
            match minimum_cost_cycle(&ug) {
                None => assert_eq!(best_u, INF),
                Some((wt, vs, es)) => {
                    assert_eq!(wt, best_u);
                    check_cycle(&ug, wt, &vs, &es, lo > 0);
                }
            }
        }
    }

    #[test]
    fn st_numbering_matches_naive() {
        for _ in 0..3000 {
            let n = 1 + rng(7) as usize;
            let mut g: Graph<i64, false> = Graph::new(n);
            for _ in 0..rng(12) {
                g.add(rng(n as u64) as usize, rng(n as u64) as usize, 1);
            }
            g.build();
            let (s, t) = (rng(n as u64) as usize, rng(n as u64) as usize);
            let valid = |p: &[usize]| -> bool {
                if n == 1 {
                    return p == [0];
                }
                p[s] == 0
                    && p[t] == n - 1
                    && (0..n).all(|v| {
                        (v == s || g[v].iter().any(|e| p[e.to] < p[v]))
                            && (v == t || g[v].iter().any(|e| p[v] < p[e.to]))
                    })
            };
            // 全部の順列を調べる
            let mut exists = false;
            let mut p: Vec<usize> = (0..n).collect();
            loop {
                exists |= valid(&p);
                // 次の順列
                let Some(i) = (0..n.saturating_sub(1)).rev().find(|&i| p[i] < p[i + 1]) else {
                    break;
                };
                let j = (i + 1..n).rev().find(|&j| p[j] > p[i]).unwrap();
                p.swap(i, j);
                p[i + 1..].reverse();
            }
            match st_numbering(&g, s, t) {
                None => assert!(!exists, "{n} {s} {t}"),
                Some(p) => assert!(valid(&p)),
            }
        }
    }

    #[test]
    fn k_shortest_walk_matches_naive() {
        for _ in 0..1000 {
            let n = 1 + rng(6) as usize;
            let mut g: Graph<i64, true> = Graph::new(n);
            for _ in 0..rng(12) {
                g.add(
                    rng(n as u64) as usize,
                    rng(n as u64) as usize,
                    rng(5) as i64 + if rng(4) == 0 { 0 } else { 1 },
                );
            }
            g.build();
            let (s, t) = (rng(n as u64) as usize, rng(n as u64) as usize);
            let k = 1 + rng(12) as usize;
            // 各頂点から高々 k 回取り出すダイクストラ
            let mut cnt = vec![0; n];
            let mut want = vec![];
            let mut que = BinaryHeap::new();
            que.push(Reverse((0i64, s)));
            let mut steps = 0;
            while let Some(Reverse((d, v))) = que.pop() {
                steps += 1;
                if cnt[v] >= k || steps > 200_000 {
                    continue;
                }
                cnt[v] += 1;
                if v == t {
                    want.push(Some(d));
                }
                for e in &g[v] {
                    que.push(Reverse((d + e.cost, e.to)));
                }
            }
            want.resize(k, None);
            assert_eq!(k_shortest_walk(&g, s, t, k), want);
        }
    }

    #[test]
    fn nonzero_group_product_matches_naive() {
        for _ in 0..2000 {
            let n = 1 + rng(7) as usize;
            let mut g: Graph<i64, false> = Graph::new(n);
            let mut label = vec![];
            for _ in 0..rng(11) {
                let (a, b) = (rng(n as u64) as usize, rng(n as u64) as usize);
                g.add(a, b, 1 + rng(5) as i64);
                label.push(rng(3) as i64 - 1);
            }
            g.build();
            let s = rng(n as u64) as usize;
            // 単純な道を全部たどる
            const INF: i64 = 1 << 60;
            let mut best = vec![INF; n];
            let mut st = vec![(s, 1usize << s, 0i64, 0i64)];
            while let Some((v, mask, len, sum)) = st.pop() {
                if sum != 0 {
                    best[v] = best[v].min(len);
                }
                for e in &g[v] {
                    if mask & (1 << e.to) == 0 {
                        let l = if g.edges()[e.id].frm == v {
                            label[e.id]
                        } else {
                            -label[e.id]
                        };
                        st.push((e.to, mask | 1 << e.to, len + e.cost, sum + l));
                    }
                }
            }
            let want: Vec<Option<i64>> = best.iter().map(|&x| (x < INF).then_some(x)).collect();
            assert_eq!(
                nonzero_group_product_shortest_path::<Additive<i64>>(&g, &label, s),
                want
            );
        }
    }

    #[test]
    fn grid_hamiltonian_path_is_valid() {
        for h in 1..=6usize {
            for w in 1..=6usize {
                for sx in 0..h {
                    for sy in 0..w {
                        // 作れるのは、細い盤面なら端から、奇数 × 奇数なら多いほうの色から
                        let possible = if h == 1 {
                            sy == 0 || sy == w - 1
                        } else if w == 1 {
                            sx == 0 || sx == h - 1
                        } else {
                            h * w % 2 == 0 || (sx + sy) % 2 == 0
                        };
                        let res = grid_hamiltonian_path(h, w, sx, sy);
                        assert_eq!(res.is_some(), possible, "{h} {w} {sx} {sy}");
                        let Some(p) = res else { continue };
                        assert_eq!(p.len(), h * w);
                        assert_eq!(p[0], (sx, sy));
                        let mut seen = vec![false; h * w];
                        for &(x, y) in &p {
                            assert!(x < h && y < w && !seen[x * w + y]);
                            seen[x * w + y] = true;
                        }
                        let adj = |a: (usize, usize), b: (usize, usize)| a.0.abs_diff(b.0) + a.1.abs_diff(b.1) == 1;
                        assert!(p.windows(2).all(|q| adj(q[0], q[1])));
                        if h >= 2 && w >= 2 && h * w % 2 == 0 {
                            assert!(adj(p[0], p[h * w - 1]));
                        }
                    }
                }
            }
        }
    }

    fn is_euler_tour(n: usize, a: &[usize]) -> bool {
        if a.len() != 2 * n - 1 || a.iter().any(|&x| x >= n) {
            return false;
        }
        let mut vis = vec![false; n];
        let mut path = vec![a[0]];
        vis[a[0]] = true;
        for &v in &a[1..] {
            if path.len() >= 2 && path[path.len() - 2] == v {
                path.pop();
            } else {
                if vis[v] {
                    return false;
                }
                path.push(v);
                vis[v] = true;
            }
        }
        path.len() == 1
    }

    #[test]
    fn restore_euler_tour_matches_naive() {
        // 小さい n: 全部の列と突き合わせて、作れるかどうかを比べる
        for n in 1..=4usize {
            let len = 2 * n - 1;
            let mut tours: Vec<Vec<usize>> = vec![];
            let total = n.pow(len as u32);
            for code in 0..total {
                let mut c = code;
                let a: Vec<usize> = (0..len)
                    .map(|_| {
                        let x = c % n;
                        c /= n;
                        x
                    })
                    .collect();
                if is_euler_tour(n, &a) {
                    tours.push(a);
                }
            }
            for _ in 0..3000 {
                let a: Vec<Option<usize>> = (0..len)
                    .map(|_| {
                        if rng(2) == 0 {
                            None
                        } else {
                            Some(rng(n as u64) as usize)
                        }
                    })
                    .collect();
                let fits = |t: &[usize]| (0..len).all(|i| a[i].is_none_or(|x| x == t[i]));
                let exists = tours.iter().any(|t| fits(t));
                match restore_euler_tour(n, &a) {
                    None => assert!(!exists, "{n} {a:?}"),
                    Some(t) => assert!(is_euler_tour(n, &t) && fits(&t), "{n} {a:?} {t:?}"),
                }
            }
        }
        // 大きい n: 本物の Euler tour を隠して、戻せることを確かめる
        for _ in 0..1000 {
            let n = 1 + rng(30) as usize;
            let mut ch: Vec<Vec<usize>> = vec![vec![]; n];
            let mut perm: Vec<usize> = (0..n).collect();
            for i in (1..n).rev() {
                perm.swap(i, rng(i as u64 + 1) as usize);
            }
            for v in 1..n {
                ch[perm[rng(v as u64) as usize]].push(perm[v]);
            }
            let mut tour = vec![];
            let mut st = vec![(perm[0], 0usize)];
            tour.push(perm[0]);
            while let Some(top) = st.last_mut() {
                let v = top.0;
                if top.1 == ch[v].len() {
                    st.pop();
                    if let Some(&(p, _)) = st.last() {
                        tour.push(p);
                    }
                    continue;
                }
                let c = ch[v][top.1];
                top.1 += 1;
                tour.push(c);
                st.push((c, 0));
            }
            let rate = 1 + rng(5);
            let a: Vec<Option<usize>> = tour
                .iter()
                .map(|&x| if rng(rate) == 0 { Some(x) } else { None })
                .collect();
            let t = restore_euler_tour(n, &a).unwrap_or_else(|| panic!("{n} {a:?}"));
            assert!(is_euler_tour(n, &t));
            assert!((0..t.len()).all(|i| a[i].is_none_or(|x| x == t[i])));
        }
    }
}
