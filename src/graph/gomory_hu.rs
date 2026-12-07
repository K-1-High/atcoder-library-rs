//! 移植元: https://github.com/kth-competitive-programming/kactl/blob/main/content/graph/GomoryHu.h
//! (アルゴリズムは Gusfield の方法。最大流は ACL の MfGraph を使う)

use crate::graph::base::Graph;
use ac_library::MfGraph;

// region: GomoryHuTree requires=Graph
/// 重み 0 以上の無向グラフの Gomory-Hu 木を作る。`(u, v, 重み)` の辺 N - 1 本を返す。
/// どの 2 頂点 s, t についても、「s と t を分ける最小カットの重み」が、木の上の s-t パスにある辺の重みの最小値に等しい。
/// 最大流を N - 1 回流すので O(N × 最大流)。
pub fn gomory_hu_tree(g: &Graph<i64, false>) -> Vec<(usize, usize, i64)> {
    let n = g.n();
    let mut parent = vec![0; n];
    let mut tree = Vec::with_capacity(n.saturating_sub(1));
    for s in 1..n {
        let t = parent[s];
        // 容量を初めの状態に戻すため、毎回作り直す(O(M) なので計算量は増えない)
        let mut mf = MfGraph::<i64>::new(n);
        for e in g.edges() {
            mf.add_edge(e.frm, e.to, e.cost);
            mf.add_edge(e.to, e.frm, e.cost);
        }
        let f = mf.flow(s, t);
        tree.push((s, t, f));
        // s 側に残った頂点のうち、親が t だったものは s の下に付け替える
        let s_side = mf.min_cut(s);
        for v in s + 1..n {
            if s_side[v] && parent[v] == t {
                parent[v] = s;
            }
        }
    }
    tree
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    /// 木の上の s-t パスにある辺の重みの最小値
    fn path_min(n: usize, tree: &[(usize, usize, i64)], s: usize, t: usize) -> i64 {
        let mut adj = vec![vec![]; n];
        for &(a, b, w) in tree {
            adj[a].push((b, w));
            adj[b].push((a, w));
        }
        // s から DFS し、各頂点までのパスの最小値を記録する
        let mut best: Vec<Option<i64>> = vec![None; n];
        let mut stack = vec![(s, i64::MAX)];
        let mut seen = vec![false; n];
        seen[s] = true;
        while let Some((v, m)) = stack.pop() {
            best[v] = Some(m);
            for &(to, w) in &adj[v] {
                if !seen[to] {
                    seen[to] = true;
                    stack.push((to, m.min(w)));
                }
            }
        }
        best[t].unwrap_or(0)
    }

    #[test]
    fn random_small() {
        for _ in 0..1500 {
            let n = 1 + rng(8) as usize;
            let m = rng(20) as usize;
            let edges: Vec<(usize, usize, i64)> = (0..m)
                .map(|_| (rng(n as u64) as usize, rng(n as u64) as usize, rng(10) as i64))
                .collect();
            let mut g: Graph<i64, false> = Graph::new(n);
            for &(a, b, c) in &edges {
                g.add(a, b, c);
            }
            g.build();
            let tree = gomory_hu_tree(&g);
            assert_eq!(tree.len(), n - 1);
            for s in 0..n {
                for t in s + 1..n {
                    // s を含み t を含まない側を全部試す
                    let want = (0u32..1 << n)
                        .filter(|&x| x & (1 << s) != 0 && x & (1 << t) == 0)
                        .map(|x| {
                            edges
                                .iter()
                                .filter(|&&(a, b, _)| (x & (1 << a) != 0) != (x & (1 << b) != 0))
                                .map(|e| e.2)
                                .sum::<i64>()
                        })
                        .min()
                        .unwrap();
                    assert_eq!(path_min(n, &tree, s, t), want, "{} {:?} {} {}", n, edges, s, t);
                }
            }
        }
    }
}
