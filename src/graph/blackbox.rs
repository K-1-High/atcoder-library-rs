//! 移植元: https://maspypy.github.io/library/graph/blackbox/bfs.hpp
//!         https://maspypy.github.io/library/graph/blackbox/unionfind.hpp
//!         https://maspypy.github.io/library/graph/blackbox/mst.hpp

use ac_library::Dsu;
use std::collections::VecDeque;

// region: BlackboxBfs
/// 辺を陽に持たないグラフの探索で、呼び出し側のデータ構造に頼む操作。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlackboxOp {
    /// 頂点を訪問済みにする(以後 `FindUnused` で返さない)
    SetUsed(usize),
    /// v と辺で結ばれた未訪問の頂点を 1 つ返す(無ければ `None`)
    FindUnused(usize),
}

/// 辺を陽に持たないグラフの幅優先探索(辺の重みは全部 1)。
/// 「v の隣の未訪問の頂点を 1 つ」をデータ構造で答えられれば、辺数によらず O(n) 回の問い合わせで済む。
/// `f` は `SetUsed` には何を返してもよい。`(距離, 親)` を返す。届かない頂点は `None`。
pub fn blackbox_bfs(
    n: usize,
    s: usize,
    mut f: impl FnMut(BlackboxOp) -> Option<usize>,
) -> (Vec<Option<usize>>, Vec<Option<usize>>) {
    let mut dist = vec![None; n];
    let mut par = vec![None; n];
    let mut que = Vec::with_capacity(n);
    dist[s] = Some(0);
    f(BlackboxOp::SetUsed(s));
    que.push(s);
    let mut l = 0;
    while l < que.len() {
        let v = que[l];
        l += 1;
        while let Some(to) = f(BlackboxOp::FindUnused(v)) {
            dist[to] = dist[v].map(|d| d + 1);
            par[to] = Some(v);
            f(BlackboxOp::SetUsed(to));
            que.push(to);
        }
    }
    (dist, par)
}

/// 辺を陽に持たないグラフの連結成分。`blackbox_bfs` を全頂点から行い、結果を `Dsu` で返す。
pub fn blackbox_unionfind(n: usize, mut f: impl FnMut(BlackboxOp) -> Option<usize>) -> Dsu {
    let mut uf = Dsu::new(n);
    let mut done = vec![false; n];
    let mut que = VecDeque::new();
    for v in 0..n {
        if done[v] {
            continue;
        }
        que.push_back(v);
        done[v] = true;
        f(BlackboxOp::SetUsed(v));
        while let Some(x) = que.pop_front() {
            while let Some(to) = f(BlackboxOp::FindUnused(x)) {
                uf.merge(v, to);
                que.push_back(to);
                done[to] = true;
                f(BlackboxOp::SetUsed(to));
            }
        }
    }
    uf
}
// endregion

// region: BlackboxMst
/// `blackbox_mst` が呼び出し側のデータ構造に頼む操作。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlackboxMstOp {
    /// 頂点を探索の対象から外す
    SetUsed(usize),
    /// 頂点を探索の対象に戻す
    SetUnused(usize),
    /// 対象になっている頂点のうち、v と最小コストで結べるものを `(頂点, コスト)` で返す(無ければ `None`)
    FindUnused(usize),
}

/// 辺を陽に持たないグラフの最小全域森(Borůvka 法)。
/// 各ラウンドで、成分ごとに自分の頂点を対象から外し、成分の外への最小の辺を探す。ラウンドは O(log n) 回。
/// `f` は `SetUsed` / `SetUnused` には何を返してもよい。辺 `(a, b, コスト)` の一覧を返す。
pub fn blackbox_mst<C: Ord + Copy>(
    n: usize,
    mut f: impl FnMut(BlackboxMstOp) -> Option<(usize, C)>,
) -> Vec<(usize, usize, C)> {
    let mut uf = Dsu::new(n);
    let mut res = vec![];
    loop {
        let mut comp = vec![vec![]; n];
        for v in 0..n {
            comp[uf.leader(v)].push(v);
        }
        let mut cand: Vec<Option<(usize, usize, C)>> = vec![None; n];
        for v in 0..n {
            for &x in &comp[v] {
                f(BlackboxMstOp::SetUsed(x));
            }
            for &x in &comp[v] {
                if let Some((y, cost)) = f(BlackboxMstOp::FindUnused(x)) {
                    if cand[v].is_none_or(|(_, _, c)| cost < c) {
                        cand[v] = Some((x, y, cost));
                    }
                }
            }
            for &x in &comp[v] {
                f(BlackboxMstOp::SetUnused(x));
            }
        }
        let mut upd = false;
        for (a, b, c) in cand.into_iter().flatten() {
            upd = true;
            if !uf.same(a, b) {
                uf.merge(a, b);
                res.push((a, b, c));
            }
        }
        if !upd {
            break;
        }
    }
    res
}

/// `blackbox_mst_incremental` が呼び出し側のデータ構造に頼む操作。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlackboxMstIncOp {
    /// データ構造を空にする(1 ラウンドに 2 回呼ばれる)
    Init,
    /// 頂点を探索の対象に足す
    Add(usize),
    /// 足してある頂点のうち、v と最小コストで結べるものを `(頂点, コスト)` で返す(無ければ `None`)
    Find(usize),
}

/// Borůvka 法の、追加しかできないデータ構造で済ませる版。
/// 成分を番号の順に「問い合わせてから追加」し、次に逆順でもう一度行うと、どの成分も自分以外の全部を相手に探せる。
pub fn blackbox_mst_incremental<C: Ord + Copy>(
    n: usize,
    mut f: impl FnMut(BlackboxMstIncOp) -> Option<(usize, C)>,
) -> Vec<(usize, usize, C)> {
    let mut uf = Dsu::new(n);
    let mut n_comp = n;
    let mut res = vec![];
    while n_comp > 1 {
        let mut comp = vec![vec![]; n];
        for v in 0..n {
            comp[uf.leader(v)].push(v);
        }
        let mut best: Vec<Option<(C, usize, usize)>> = vec![None; n];
        for rev in [false, true] {
            f(BlackboxMstIncOp::Init);
            for k in 0..n {
                let i = if rev { n - 1 - k } else { k };
                for &v in &comp[i] {
                    if let Some((w, x)) = f(BlackboxMstIncOp::Find(v)) {
                        if best[i].is_none_or(|(c, _, _)| x < c) {
                            best[i] = Some((x, v, w));
                        }
                    }
                }
                for &v in &comp[i] {
                    f(BlackboxMstIncOp::Add(v));
                }
            }
        }
        let mut upd = false;
        for (c, a, b) in best.into_iter().flatten() {
            if !uf.same(a, b) {
                uf.merge(a, b);
                n_comp -= 1;
                upd = true;
                res.push((a, b, c));
            }
        }
        if !upd {
            break;
        }
    }
    res
}

/// 完全グラフの最小全域木(Prim 法)。`cost(u, v)` を O(n²) 回呼ぶ。辺 `(親, 子, コスト)` を n - 1 本返す。
pub fn mst_prim(n: usize, mut cost: impl FnMut(usize, usize) -> i64) -> Vec<(usize, usize, i64)> {
    const INF: i64 = 1 << 60;
    let mut res = vec![];
    if n == 0 {
        return res;
    }
    let mut wt = vec![INF; n];
    // 木に入れた頂点は None
    let mut to: Vec<Option<usize>> = vec![Some(0); n];
    let mut add = |v: usize, wt: &mut Vec<i64>, to: &mut Vec<Option<usize>>| {
        for w in 0..n {
            if to[w].is_some() && w != v {
                let c = cost(v, w);
                if c < wt[w] {
                    wt[w] = c;
                    to[w] = Some(v);
                }
            }
        }
        wt[v] = INF;
        to[v] = None;
    };
    add(0, &mut wt, &mut to);
    for _ in 1..n {
        let v = (0..n).filter(|&v| to[v].is_some()).min_by_key(|&v| wt[v]).unwrap();
        res.push((to[v].unwrap(), v, wt[v]));
        add(v, &mut wt, &mut to);
    }
    res
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    #[test]
    fn bfs_and_unionfind_match_naive() {
        for _ in 0..1000 {
            let n = 1 + rng(12) as usize;
            let mut adj = vec![vec![false; n]; n];
            for i in 0..n {
                for j in 0..i {
                    if rng(4) == 0 {
                        adj[i][j] = true;
                        adj[j][i] = true;
                    }
                }
            }
            let s = rng(n as u64) as usize;
            let mut used = vec![false; n];
            let (dist, par) = blackbox_bfs(n, s, |op| match op {
                BlackboxOp::SetUsed(v) => {
                    used[v] = true;
                    None
                }
                BlackboxOp::FindUnused(v) => (0..n).find(|&w| adj[v][w] && !used[w]),
            });
            let mut want = vec![None; n];
            want[s] = Some(0);
            let mut que = vec![s];
            let mut l = 0;
            while l < que.len() {
                let v = que[l];
                l += 1;
                for w in 0..n {
                    if adj[v][w] && want[w].is_none() {
                        want[w] = Some(want[v].unwrap() + 1);
                        que.push(w);
                    }
                }
            }
            assert_eq!(dist, want);
            for v in 0..n {
                match par[v] {
                    Some(p) => assert!(adj[p][v] && dist[p].unwrap() + 1 == dist[v].unwrap()),
                    None => assert!(v == s || dist[v].is_none()),
                }
            }
            let mut used = vec![false; n];
            let mut uf = blackbox_unionfind(n, |op| match op {
                BlackboxOp::SetUsed(v) => {
                    used[v] = true;
                    None
                }
                BlackboxOp::FindUnused(v) => (0..n).find(|&w| adj[v][w] && !used[w]),
            });
            let mut naive = Dsu::new(n);
            for i in 0..n {
                for j in 0..i {
                    if adj[i][j] {
                        naive.merge(i, j);
                    }
                }
            }
            for i in 0..n {
                for j in 0..n {
                    assert_eq!(uf.same(i, j), naive.same(i, j));
                }
            }
        }
    }

    fn kruskal(n: usize, cost: &[Vec<Option<i64>>]) -> (i64, usize) {
        let mut es = vec![];
        for i in 0..n {
            for j in 0..i {
                if let Some(c) = cost[i][j] {
                    es.push((c, i, j));
                }
            }
        }
        es.sort();
        let mut uf = Dsu::new(n);
        let (mut sum, mut cnt) = (0, 0);
        for (c, i, j) in es {
            if !uf.same(i, j) {
                uf.merge(i, j);
                sum += c;
                cnt += 1;
            }
        }
        (sum, cnt)
    }

    #[test]
    fn mst_matches_kruskal() {
        for iter in 0..1500 {
            let n = 1 + rng(12) as usize;
            let mut cost = vec![vec![None; n]; n];
            for i in 0..n {
                for j in 0..i {
                    if iter % 2 == 0 || rng(3) > 0 {
                        let c = rng(10) as i64;
                        cost[i][j] = Some(c);
                        cost[j][i] = Some(c);
                    }
                }
            }
            let want = kruskal(n, &cost);
            let mut used = vec![false; n];
            let es = blackbox_mst(n, |op| match op {
                BlackboxMstOp::SetUsed(v) => {
                    used[v] = true;
                    None
                }
                BlackboxMstOp::SetUnused(v) => {
                    used[v] = false;
                    None
                }
                BlackboxMstOp::FindUnused(v) => (0..n)
                    .filter(|&w| !used[w])
                    .filter_map(|w| cost[v][w].map(|c| (w, c)))
                    .min_by_key(|&(_, c)| c),
            });
            assert!(es.iter().all(|&(a, b, c)| cost[a][b] == Some(c)));
            assert_eq!((es.iter().map(|e| e.2).sum::<i64>(), es.len()), want, "{cost:?}");
            let mut added: Vec<usize> = vec![];
            let es = blackbox_mst_incremental(n, |op| match op {
                BlackboxMstIncOp::Init => {
                    added.clear();
                    None
                }
                BlackboxMstIncOp::Add(v) => {
                    added.push(v);
                    None
                }
                BlackboxMstIncOp::Find(v) => added
                    .iter()
                    .filter_map(|&w| cost[v][w].map(|c| (w, c)))
                    .min_by_key(|&(_, c)| c),
            });
            assert!(es.iter().all(|&(a, b, c)| cost[a][b] == Some(c)));
            assert_eq!((es.iter().map(|e| e.2).sum::<i64>(), es.len()), want, "{cost:?}");
            if iter % 2 == 0 {
                let es = mst_prim(n, |u, v| cost[u][v].unwrap());
                assert_eq!((es.iter().map(|e| e.2).sum::<i64>(), es.len()), want);
            }
        }
        assert!(mst_prim(0, |_, _| 0).is_empty());
    }
}
