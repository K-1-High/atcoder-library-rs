//! 移植元: https://maspypy.github.io/library/graph/two_edge_component.hpp
//! https://maspypy.github.io/library/graph/block_cut.hpp

use crate::graph::base::Graph;

// region: TwoEdgeComponent requires=Graph
/// 二重辺連結成分分解。(成分数, 頂点ごとの成分番号)。非連結でもよい。
/// 橋は「両端の成分番号が違う辺」。DFS は非再帰。
pub fn two_edge_component<T: Copy>(g: &Graph<T, false>) -> (usize, Vec<usize>) {
    let n = g.n();
    let mut par = vec![None; n];
    let mut seen = vec![false; n];
    let mut used = vec![false; g.m()];
    // dp[v]: v の部分木から v の上へ伸びる後退辺の本数(0 なら v と親の間が橋)
    let mut dp = vec![0i64; n];
    let mut order = Vec::with_capacity(n);
    for s in 0..n {
        if seen[s] {
            continue;
        }
        seen[s] = true;
        order.push(s);
        let mut st = vec![(s, 0)];
        while let Some(&mut (v, ref mut i)) = st.last_mut() {
            let Some(e) = g[v].get(*i) else {
                st.pop();
                continue;
            };
            *i += 1;
            if used[e.id] {
                continue;
            }
            used[e.id] = true;
            if seen[e.to] {
                dp[v] += 1;
                dp[e.to] -= 1;
            } else {
                seen[e.to] = true;
                par[e.to] = Some(v);
                order.push(e.to);
                st.push((e.to, 0));
            }
        }
    }
    for &v in order.iter().rev() {
        if let Some(p) = par[v] {
            dp[p] += dp[v];
        }
    }
    let mut comp = vec![0; n];
    let mut k = 0;
    for &v in &order {
        comp[v] = match par[v] {
            Some(p) if dp[v] != 0 => comp[p],
            _ => {
                k += 1;
                k - 1
            }
        };
    }
    (k, comp)
}

/// 橋(取ると連結成分が増える辺)の辺 id を昇順に返す。$O(N + M)$。
pub fn bridges<T: Copy>(g: &Graph<T, false>) -> Vec<usize> {
    let (_, comp) = two_edge_component(g);
    (0..g.m()).filter(|&i| comp[g.edges()[i].frm] != comp[g.edges()[i].to]).collect()
}
// endregion

// region: BlockCut requires=Graph
/// 二重頂点連結成分(ブロック)分解と関節点。ブロックは辺の同値類で、
/// 自己ループは1辺だけのブロック、孤立点はどのブロックにも入らない。
/// ブロック・カット木は頂点 0..n が元の頂点、n + k がブロック k の森。
pub struct BlockCut {
    /// ブロックごとの辺 id
    pub blocks: Vec<Vec<usize>>,
    /// 辺 id -> ブロック番号
    pub edge_block: Vec<usize>,
    pub is_art: Vec<bool>,
    /// ブロック・カット木の隣接リスト(n + ブロック数 頂点)
    pub tree: Vec<Vec<usize>>,
}

impl BlockCut {
    pub fn new<T: Copy>(g: &Graph<T, false>) -> Self {
        let (n, m) = (g.n(), g.m());
        let (mut low, mut ord) = (vec![0; n], vec![usize::MAX; n]);
        let mut used_e = vec![false; m];
        let mut is_art = vec![false; n];
        let mut st: Vec<usize> = vec![];
        let mut blocks: Vec<Vec<usize>> = vec![];
        let mut k = 0;
        for r in 0..n {
            if ord[r] != usize::MAX {
                continue;
            }
            ord[r] = k;
            low[r] = k;
            k += 1;
            let mut root_ch = 0;
            // (頂点, 次に見る辺, 入ってきたときの st の長さ)
            let mut fr = vec![(r, 0, 0)];
            while let Some(&mut (v, ref mut i, _)) = fr.last_mut() {
                if let Some(e) = g[v].get(*i) {
                    *i += 1;
                    if used_e[e.id] {
                        continue;
                    }
                    used_e[e.id] = true;
                    if e.to == v {
                        blocks.push(vec![e.id]);
                    } else if ord[e.to] == usize::MAX {
                        if v == r {
                            root_ch += 1;
                        }
                        let s = st.len();
                        st.push(e.id);
                        ord[e.to] = k;
                        low[e.to] = k;
                        k += 1;
                        fr.push((e.to, 0, s));
                    } else {
                        st.push(e.id);
                        low[v] = low[v].min(ord[e.to]);
                    }
                    continue;
                }
                let (c, _, s) = fr.pop().unwrap();
                let Some(&(p, _, _)) = fr.last() else { break };
                low[p] = low[p].min(low[c]);
                if low[c] >= ord[p] {
                    if p != r {
                        is_art[p] = true;
                    }
                    blocks.push(st.split_off(s));
                }
            }
            is_art[r] = root_ch >= 2;
        }
        let nb = blocks.len();
        let mut edge_block = vec![0; m];
        let mut tree = vec![vec![]; n + nb];
        let mut mark = vec![usize::MAX; n];
        for (b, es) in blocks.iter().enumerate() {
            for &id in es {
                edge_block[id] = b;
                let e = g.edges()[id];
                for v in [e.frm, e.to] {
                    if mark[v] != b {
                        mark[v] = b;
                        tree[n + b].push(v);
                        tree[v].push(n + b);
                    }
                }
            }
        }
        Self {
            blocks,
            edge_block,
            is_art,
            tree,
        }
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;
    use ac_library::Dsu;

    fn comps(n: usize, es: &[(usize, usize)], skip_e: Option<usize>, skip_v: Option<usize>) -> usize {
        let mut d = Dsu::new(n);
        for (i, &(a, b)) in es.iter().enumerate() {
            if Some(i) != skip_e && Some(a) != skip_v && Some(b) != skip_v {
                d.merge(a, b);
            }
        }
        d.groups().len() - skip_v.is_some() as usize
    }

    #[test]
    fn naive() {
        for _ in 0..500 {
            let n = 1 + rng(8) as usize;
            let es: Vec<(usize, usize)> = (0..rng(12))
                .map(|_| (rng(n as u64) as usize, rng(n as u64) as usize))
                .collect();
            let mut g = Graph::<i64, false>::new(n);
            es.iter().for_each(|&(a, b)| g.add(a, b, 1));
            g.build();
            let base = comps(n, &es, None, None);
            // 橋 = 取ると成分が増える辺
            let (_, comp) = two_edge_component(&g);
            let want: Vec<usize> = (0..es.len()).filter(|&i| comps(n, &es, Some(i), None) > base).collect();
            assert_eq!(bridges(&g), want);
            for (i, &(a, b)) in es.iter().enumerate() {
                assert_eq!(comp[a] != comp[b], comps(n, &es, Some(i), None) > base);
            }
            // 2辺連結: 同じ成分 ⇔ どの1辺を取っても連結のまま
            for u in 0..n {
                for v in 0..n {
                    let same = (0..=es.len()).all(|i| {
                        let mut d = Dsu::new(n);
                        es.iter().enumerate().filter(|&(j, _)| j != i).for_each(|(_, &(a, b))| {
                            d.merge(a, b);
                        });
                        d.same(u, v)
                    });
                    assert_eq!(comp[u] == comp[v], same);
                }
            }
            let bc = BlockCut::new(&g);
            for v in 0..n {
                let isolated = !es.iter().any(|&(a, b)| (a == v || b == v) && a != b);
                let want = !isolated && comps(n, &es, None, Some(v)) > base;
                assert_eq!(bc.is_art[v], want, "{:?} {}", es, v);
            }
            // 2辺が同じブロック ⇔ 同じ単純閉路に乗る(自己ループ以外)。ここでは辺数の合計だけ確認
            assert_eq!(bc.blocks.iter().map(|b| b.len()).sum::<usize>(), es.len());
        }
    }
}
