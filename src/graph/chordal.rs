//! 移植元: https://github.com/NachiaVivias/cp-library/blob/main/Cpp/Include/nachia/graph/chordal-graph-recognizer.hpp
//! (アルゴリズムは最大濃度探索 + Tarjan-Yannakakis の検査。コードは Rust 向けに書き直した)

use crate::graph::base::Graph;
use crate::graph::shortest_path::restore_path;
use std::collections::VecDeque;

// region: ChordalGraph requires=Graph,RestorePath
/// 単純無向グラフが弦グラフか判定する。
/// 弦グラフなら `Ok(完全消去順序)`、そうでなければ `Err(長さ 4 以上の誘導閉路)` を返す。
///
/// 完全消去順序 `ord` では、どの頂点 `v` についても「`v` と、`ord` で `v` より後ろにある `v` の隣」が
/// クリークになる。誘導閉路は閉路をたどる順に頂点を並べたもの(弦を持たない)。
pub fn chordal_graph<T: Copy>(g: &Graph<T, false>) -> Result<Vec<usize>, Vec<usize>> {
    let n = g.n();
    // 最大濃度探索: 「訪問済みの隣の数」が最大の未訪問頂点を次に訪れる。
    // bucket[c] に隣の数が c になった時点の頂点を積み、取り出すときに古い記録を読み飛ばす
    let mut cnt = vec![0usize; n];
    let mut visited = vec![false; n];
    let mut bucket: Vec<Vec<usize>> = vec![(0..n).collect()];
    let mut top = 0;
    let mut visit = Vec::with_capacity(n); // 訪れた順
    while visit.len() < n {
        let Some(v) = bucket[top].pop() else {
            top -= 1;
            continue;
        };
        if visited[v] || cnt[v] != top {
            continue;
        }
        visited[v] = true;
        visit.push(v);
        for e in &g[v] {
            if !visited[e.to] {
                cnt[e.to] += 1;
                if bucket.len() <= cnt[e.to] {
                    bucket.push(vec![]);
                }
                bucket[cnt[e.to]].push(e.to);
                top = top.max(cnt[e.to]);
            }
        }
    }
    // 訪れた順の逆が、完全消去順序の候補
    let mut pos = vec![0; n];
    for (i, &v) in visit.iter().enumerate() {
        pos[v] = i;
    }
    // 各 v について、先に訪れた隣のうち最後に訪れたもの p を親とし、
    // 「先に訪れた残りの隣が全部 p の隣か」を確かめる。p ごとにまとめて印を付けて O(N + M)
    let mut need: Vec<Vec<(usize, usize)>> = vec![vec![]; n]; // need[p] = (v, w): w は p の隣のはず
    for &v in &visit {
        let parent = g[v]
            .iter()
            .map(|e| e.to)
            .filter(|&u| pos[u] < pos[v])
            .max_by_key(|&u| pos[u]);
        if let Some(p) = parent {
            for e in &g[v] {
                if e.to != p && pos[e.to] < pos[v] {
                    need[p].push((v, e.to));
                }
            }
        }
    }
    let mut mark = vec![usize::MAX; n];
    for p in 0..n {
        for e in &g[p] {
            mark[e.to] = p;
        }
        if let Some(&(v, w)) = need[p].iter().find(|&&(_, w)| mark[w] != p) {
            return Err(induced_cycle(g, v, p, w));
        }
    }
    visit.reverse();
    Ok(visit)
}

/// v の隣 p と w が隣り合わないとき、v と「v の他の隣を通らない p から w への最短路」で誘導閉路を作る。
fn induced_cycle<T: Copy>(g: &Graph<T, false>, v: usize, p: usize, w: usize) -> Vec<usize> {
    let n = g.n();
    let mut blocked = vec![false; n];
    blocked[v] = true;
    for e in &g[v] {
        blocked[e.to] = e.to != p && e.to != w;
    }
    let mut prev: Vec<Option<usize>> = vec![None; n];
    let mut seen = vec![false; n];
    seen[p] = true;
    let mut que = VecDeque::from([p]);
    while let Some(x) = que.pop_front() {
        for e in &g[x] {
            if !blocked[e.to] && !seen[e.to] {
                seen[e.to] = true;
                prev[e.to] = Some(x);
                que.push_back(e.to);
            }
        }
    }
    // 最大濃度探索の性質から w には必ず届く。最短路なので途中に弦は無い
    let mut cycle = restore_path(&prev, w);
    cycle.push(v);
    cycle
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    fn build(n: usize, edges: &[(usize, usize)]) -> Graph<i64, false> {
        let mut g = Graph::new(n);
        for &(a, b) in edges {
            g.add(a, b, 1);
        }
        g.build();
        g
    }

    /// 長さ 4 以上の誘導閉路があるか(頂点の部分集合を全部試す)
    fn has_hole(n: usize, adj: &[Vec<bool>]) -> bool {
        (0u32..1 << n).any(|s| {
            let vs: Vec<usize> = (0..n).filter(|&i| s & (1 << i) != 0).collect();
            // 誘導部分グラフが長さ 4 以上の閉路そのもの: 全頂点の次数が 2 で連結
            vs.len() >= 4 && vs.iter().all(|&a| vs.iter().filter(|&&b| adj[a][b]).count() == 2) && {
                let mut seen = vec![vs[0]];
                let mut i = 0;
                while i < seen.len() {
                    let a = seen[i];
                    i += 1;
                    for &b in &vs {
                        if adj[a][b] && !seen.contains(&b) {
                            seen.push(b);
                        }
                    }
                }
                seen.len() == vs.len()
            }
        })
    }

    #[test]
    fn large() {
        let n = 200_000;
        // 木は弦グラフ
        let tree: Vec<(usize, usize)> = (1..n).map(|v| (rng(v as u64) as usize, v)).collect();
        assert_eq!(chordal_graph(&build(n, &tree)).map(|o| o.len()), Ok(n));
        // 長い閉路は、全体が誘導閉路
        let cycle: Vec<(usize, usize)> = (0..n).map(|v| (v, (v + 1) % n)).collect();
        assert_eq!(chordal_graph(&build(n, &cycle)).map_err(|c| c.len()), Err(n));
    }

    #[test]
    fn random_small() {
        for _ in 0..3000 {
            let n = 1 + rng(9) as usize;
            let p = rng(100);
            let mut edges = vec![];
            let mut adj = vec![vec![false; n]; n];
            for a in 0..n {
                for b in a + 1..n {
                    if rng(100) < p {
                        edges.push((a, b));
                        adj[a][b] = true;
                        adj[b][a] = true;
                    }
                }
            }
            let g = build(n, &edges);
            match chordal_graph(&g) {
                Ok(ord) => {
                    assert!(!has_hole(n, &adj), "{:?}", edges);
                    let mut sorted = ord.clone();
                    sorted.sort();
                    assert_eq!(sorted, (0..n).collect::<Vec<_>>());
                    // v と後ろにある隣がクリーク
                    for (i, &v) in ord.iter().enumerate() {
                        let later: Vec<usize> = ord[i + 1..].iter().copied().filter(|&u| adj[v][u]).collect();
                        for &a in &later {
                            for &b in &later {
                                assert!(a == b || adj[a][b]);
                            }
                        }
                    }
                }
                Err(c) => {
                    assert!(has_hole(n, &adj), "{:?}", edges);
                    let k = c.len();
                    assert!(k >= 4);
                    // c が誘導閉路: 隣り合う番だけが辺で結ばれている
                    for i in 0..k {
                        for j in i + 1..k {
                            let next = j == i + 1 || (i == 0 && j == k - 1);
                            assert_eq!(adj[c[i]][c[j]], next, "{:?} {:?}", edges, c);
                        }
                    }
                }
            }
        }
    }
}
