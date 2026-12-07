//! 移植元: https://github.com/kth-competitive-programming/kactl/blob/main/content/graph/GlobalMinCut.h
//! (アルゴリズムは Stoer-Wagner。移植元は隣接行列の O(N^3) なので、隣接リストと二分ヒープで書き直した)

use crate::graph::base::Graph;
use std::collections::BinaryHeap;

// region: GlobalMinCut requires=Graph
/// 無向グラフの全域最小カット。頂点を 2 つに分けたとき、間をまたぐ辺の重みの和の最小値と、片側の頂点を返す。
/// 頂点が 2 個未満なら分けられないので `None`。重みは 0 以上(多重辺・自己ループは可)。
/// O(N (N + M) log M)。
pub fn global_min_cut(g: &Graph<i64, false>) -> Option<(i64, Vec<usize>)> {
    let n = g.n();
    if n < 2 {
        return None;
    }
    // 縮約した頂点を「まとまり」と呼ぶ。group[v] は元の頂点 v が今いるまとまり、members[a] はその中身
    let mut group: Vec<usize> = (0..n).collect();
    let mut members: Vec<Vec<usize>> = (0..n).map(|v| vec![v]).collect();
    let mut alive: Vec<usize> = (0..n).collect();
    let mut best: Option<(i64, Vec<usize>)> = None;
    let mut w = vec![0i64; n];
    let mut added = vec![false; n];
    while alive.len() > 1 {
        // 最大隣接順序: 「もう足したまとまりとの辺の重みの和」が最大のまとまりを順に足す
        for &a in &alive {
            w[a] = 0;
            added[a] = false;
        }
        let mut heap = BinaryHeap::from([(0i64, alive[0])]);
        let mut order = Vec::with_capacity(alive.len());
        while let Some((d, a)) = heap.pop() {
            if added[a] || d != w[a] {
                continue; // 古い記録
            }
            added[a] = true;
            order.push(a);
            for &v in &members[a] {
                for e in &g[v] {
                    let b = group[e.to];
                    if !added[b] {
                        w[b] += e.cost;
                        heap.push((w[b], b));
                    }
                }
            }
        }
        // つながっていないまとまりがあれば、それだけで重み 0 のカットになる
        if order.len() < alive.len() {
            let side = order.iter().flat_map(|&a| members[a].iter().copied()).collect();
            return Some((0, side));
        }
        // 最後に足した t と、その直前の s: t を s から切り離す最小カットは w[t]
        let (s, t) = (order[order.len() - 2], order[order.len() - 1]);
        if best.as_ref().is_none_or(|(c, _)| w[t] < *c) {
            best = Some((w[t], members[t].clone()));
        }
        // t を s に縮約する
        let moved = std::mem::take(&mut members[t]);
        for &v in &moved {
            group[v] = s;
        }
        members[s].extend(moved);
        alive.retain(|&a| a != t);
    }
    best
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    #[test]
    fn random_small() {
        for _ in 0..3000 {
            let n = rng(10) as usize;
            let m = rng(25) as usize;
            let edges: Vec<(usize, usize, i64)> = if n == 0 {
                vec![]
            } else {
                (0..m)
                    .map(|_| (rng(n as u64) as usize, rng(n as u64) as usize, rng(10) as i64))
                    .collect()
            };
            let mut g: Graph<i64, false> = Graph::new(n);
            for &(a, b, c) in &edges {
                g.add(a, b, c);
            }
            g.build();
            let cut = |side: &[bool]| {
                edges
                    .iter()
                    .filter(|&&(a, b, _)| side[a] != side[b])
                    .map(|e| e.2)
                    .sum::<i64>()
            };
            // 頂点 0 を含む側を全部試す
            let want = (0u32..1 << n)
                .filter(|&s| s & 1 == 1 && s != (1 << n) - 1)
                .map(|s| cut(&(0..n).map(|i| s & (1 << i) != 0).collect::<Vec<_>>()))
                .min();
            let got = global_min_cut(&g);
            assert_eq!(got.as_ref().map(|x| x.0), want, "{} {:?}", n, edges);
            if let Some((c, side)) = got {
                let mut in_side = vec![false; n];
                for &v in &side {
                    in_side[v] = true;
                }
                assert!(!side.is_empty() && side.len() < n);
                assert_eq!(cut(&in_side), c);
            }
        }
    }

    #[test]
    fn large() {
        // 2 つの完全グラフを重み 1 の辺 3 本でつなぐ。最小カットは 3
        let k = 40;
        let mut g: Graph<i64, false> = Graph::new(2 * k);
        for half in 0..2 {
            for a in 0..k {
                for b in a + 1..k {
                    g.add(half * k + a, half * k + b, 100);
                }
            }
        }
        for i in 0..3 {
            g.add(i, k + i, 1);
        }
        g.build();
        let (c, mut side) = global_min_cut(&g).unwrap();
        side.sort();
        assert_eq!(c, 3);
        assert!(side == (0..k).collect::<Vec<_>>() || side == (k..2 * k).collect::<Vec<_>>());
    }
}
