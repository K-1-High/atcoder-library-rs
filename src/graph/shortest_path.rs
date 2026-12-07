//! 移植元: https://maspypy.github.io/library/graph/shortest_path/dijkstra.hpp ほか
//! (bfs_01, bellman_ford, warshall_floyd, restore_path)

use crate::graph::base::Graph;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

// region: Dijkstra requires=Graph,RestorePath
/// 多点スタートのダイクストラ。辺のコストは非負。
/// 返り値は (距離, 直前の頂点, どの始点から来たか)。届かない頂点は `None`。
pub fn dijkstra_multi<const D: bool>(g: &Graph<i64, D>, starts: &[usize]) -> (Dists, Parents, Parents) {
    let n = g.n();
    let (mut dist, mut par, mut root) = (vec![None; n], vec![None; n], vec![None; n]);
    let mut que = BinaryHeap::new();
    for &s in starts {
        dist[s] = Some(0);
        root[s] = Some(s);
        que.push(Reverse((0, s)));
    }
    while let Some(Reverse((d, v))) = que.pop() {
        if dist[v] != Some(d) {
            continue;
        }
        for e in &g[v] {
            let nd = d + e.cost;
            if dist[e.to].is_none_or(|x| nd < x) {
                dist[e.to] = Some(nd);
                par[e.to] = Some(v);
                root[e.to] = root[v];
                que.push(Reverse((nd, e.to)));
            }
        }
    }
    (dist, par, root)
}

/// 密グラフ向けのダイクストラ O(N^2)。ヒープを使わず、未確定の頂点から距離最小を毎回探す。
/// M が N^2 に近いとき、ヒープ版の O(M log N) より計算量が小さい。
pub fn dijkstra_dense<const D: bool>(g: &Graph<i64, D>, s: usize) -> (Dists, Parents) {
    let n = g.n();
    let (mut dist, mut par) = (vec![None::<i64>; n], vec![None; n]);
    let mut done = vec![false; n];
    dist[s] = Some(0);
    loop {
        let Some((d, v)) = (0..n)
            .filter(|&i| !done[i])
            .filter_map(|i| dist[i].map(|d| (d, i)))
            .min()
        else {
            break;
        };
        done[v] = true;
        for e in &g[v] {
            if dist[e.to].is_none_or(|x| d + e.cost < x) {
                dist[e.to] = Some(d + e.cost);
                par[e.to] = Some(v);
            }
        }
    }
    (dist, par)
}

/// 1点スタートのダイクストラ。(距離, 直前の頂点)。
pub fn dijkstra<const D: bool>(g: &Graph<i64, D>, s: usize) -> (Dists, Parents) {
    let (dist, par, _) = dijkstra_multi(g, &[s]);
    (dist, par)
}
// endregion

// region: Bfs01 requires=Graph,RestorePath
/// 辺のコストが 0 か 1 のグラフの最短路(多点スタート)。(距離, 直前の頂点, 始点)。
pub fn bfs_01<const D: bool>(g: &Graph<i64, D>, starts: &[usize]) -> (Dists, Parents, Parents) {
    let n = g.n();
    let (mut dist, mut par, mut root) = (vec![None; n], vec![None; n], vec![None; n]);
    let mut que = VecDeque::new();
    for &s in starts {
        dist[s] = Some(0);
        root[s] = Some(s);
        que.push_back(s);
    }
    while let Some(v) = que.pop_front() {
        let d = dist[v].unwrap();
        for e in &g[v] {
            debug_assert!(e.cost == 0 || e.cost == 1);
            let nd = d + e.cost;
            if dist[e.to].is_none_or(|x| nd < x) {
                dist[e.to] = Some(nd);
                par[e.to] = Some(v);
                root[e.to] = root[v];
                if e.cost == 0 {
                    que.push_front(e.to);
                } else {
                    que.push_back(e.to);
                }
            }
        }
    }
    (dist, par, root)
}
// endregion

// region: BellmanFord requires=Graph,RestorePath
/// ベルマンフォードの距離。C++ の ±infty の番兵を enum にした。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dist {
    Unreachable,
    Finite(i64),
    /// 負閉路を通ればいくらでも小さくできる
    NegInf,
}

/// 負辺ありの単一始点最短路 O(NM)。負閉路の先も `NegInf` として全点の距離を返す。
/// (負閉路があるかだけ知りたいなら、結果に `NegInf` があるかを見る)
pub fn bellman_ford<const D: bool>(g: &Graph<i64, D>, s: usize) -> (Vec<Dist>, Parents) {
    let n = g.n();
    let mut dist = vec![Dist::Unreachable; n];
    let mut par = vec![None; n];
    dist[s] = Dist::Finite(0);
    for lp in 0.. {
        let mut upd = false;
        for v in 0..n {
            let dv = dist[v];
            if dv == Dist::Unreachable {
                continue;
            }
            for e in &g[v] {
                let after = match dv {
                    Dist::Finite(d) => Dist::Finite(d + e.cost),
                    _ => Dist::NegInf,
                };
                let better = match (dist[e.to], after) {
                    (Dist::NegInf, _) => false,
                    (_, Dist::NegInf) => true,
                    (Dist::Unreachable, _) => true,
                    (Dist::Finite(b), Dist::Finite(a)) => a < b,
                    _ => false,
                };
                // n 周目以降もまだ縮むなら負閉路の先
                let after = if better && lp >= n { Dist::NegInf } else { after };
                if better {
                    dist[e.to] = after;
                    par[e.to] = Some(v);
                    upd = true;
                }
            }
        }
        if !upd {
            break;
        }
    }
    (dist, par)
}
// endregion

// region: WarshallFloyd requires=Graph
/// 全点対最短路 O(N^3)。負辺可。`d[v][v] < 0` の v があれば負閉路がある。
pub fn warshall_floyd<const D: bool>(g: &Graph<i64, D>) -> Vec<Vec<Option<i64>>> {
    let n = g.n();
    let mut d = vec![vec![None; n]; n];
    for v in 0..n {
        d[v][v] = Some(0);
        for e in &g[v] {
            if d[v][e.to].is_none_or(|x| e.cost < x) {
                d[v][e.to] = Some(e.cost);
            }
        }
    }
    for k in 0..n {
        for i in 0..n {
            let Some(ik) = d[i][k] else { continue };
            for j in 0..n {
                if let Some(kj) = d[k][j] {
                    if d[i][j].is_none_or(|x| ik + kj < x) {
                        d[i][j] = Some(ik + kj);
                    }
                }
            }
        }
    }
    d
}
// endregion

// region: RestorePath
/// 最短路関数が返す距離の列と直前の頂点の列。届かない頂点は `None`。
pub type Dists = Vec<Option<i64>>;
pub type Parents = Vec<Option<usize>>;

/// `par`(直前の頂点)をたどって、始点から t までの頂点列を返す。
pub fn restore_path(par: &[Option<usize>], t: usize) -> Vec<usize> {
    let mut path = vec![t];
    while let Some(p) = par[*path.last().unwrap()] {
        path.push(p);
    }
    path.reverse();
    path
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    fn random_graph(n: usize, m: usize, lo: i64, hi: i64) -> Graph<i64, true> {
        let mut g = Graph::new(n);
        for _ in 0..m {
            g.add(
                rng(n as u64) as usize,
                rng(n as u64) as usize,
                lo + rng((hi - lo + 1) as u64) as i64,
            );
        }
        g.build();
        g
    }

    fn check_path(g: &Graph<i64, true>, dist: &[Option<i64>], par: &[Option<usize>], s: usize) {
        for t in 0..g.n() {
            if let Some(dt) = dist[t] {
                let p = restore_path(par, t);
                assert_eq!(p[0], s);
                let mut sum = 0;
                for w in p.windows(2) {
                    sum += g[w[0]].iter().filter(|e| e.to == w[1]).map(|e| e.cost).min().unwrap();
                }
                assert_eq!(sum, dt);
            }
        }
    }

    #[test]
    fn nonneg() {
        for _ in 0..50 {
            let g = random_graph(15, 40, 0, 9);
            let wf = warshall_floyd(&g);
            let g01 = random_graph(15, 40, 0, 1);
            let wf01 = warshall_floyd(&g01);
            for s in 0..15 {
                let (d, p) = dijkstra(&g, s);
                assert_eq!(d, wf[s]);
                assert_eq!(dijkstra_dense(&g, s).0, wf[s]);
                check_path(&g, &d, &p, s);
                let (bd, _) = bellman_ford(&g, s);
                let bd: Vec<Option<i64>> = bd
                    .iter()
                    .map(|x| match x {
                        Dist::Finite(v) => Some(*v),
                        _ => None,
                    })
                    .collect();
                assert_eq!(bd, wf[s]);
                let (d01, p01, _) = bfs_01(&g01, &[s]);
                assert_eq!(d01, wf01[s]);
                check_path(&g01, &d01, &p01, s);
            }
            let (d, _, root) = dijkstra_multi(&g, &[0, 1]);
            for v in 0..15 {
                let best = [wf[0][v], wf[1][v]].into_iter().flatten().min();
                assert_eq!(d[v], best);
                if let Some(r) = root[v] {
                    assert_eq!(wf[r][v], d[v]);
                }
            }
        }
    }

    #[test]
    fn negative() {
        for _ in 0..200 {
            let n = 8;
            let g = random_graph(n, 12, -3, 9);
            let wf = warshall_floyd(&g);
            let neg: Vec<bool> = (0..n).map(|v| wf[v][v].unwrap() < 0).collect();
            for s in 0..n {
                let (bd, _) = bellman_ford(&g, s);
                for t in 0..n {
                    // s から負閉路上の頂点 c を経由して t に行けるなら NegInf
                    let inf = (0..n).any(|c| neg[c] && wf[s][c].is_some() && wf[c][t].is_some());
                    let want = if inf {
                        Dist::NegInf
                    } else {
                        wf[s][t].map_or(Dist::Unreachable, Dist::Finite)
                    };
                    assert_eq!(bd[t], want);
                }
            }
        }
    }
}
