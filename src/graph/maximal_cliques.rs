//! 移植元: https://github.com/kth-competitive-programming/kactl/blob/main/content/graph/MaximalCliques.h
//! (アルゴリズムはピボット付きの Bron-Kerbosch。コードは Rust 向けに書き直した)

use crate::graph::base::Graph;

// region: MaximalCliques requires=Graph
/// 単純無向グラフの極大クリーク(もう頂点を足せないクリーク)を全部列挙し、1 つずつ `f` に渡す(頂点数 128 まで)。
/// 渡す頂点の並びは昇順とは限らない。極大クリークは最悪 3^(N/3) 個あり、計算量もそれに比例する。
pub fn maximal_cliques<T: Copy>(g: &Graph<T, false>, mut f: impl FnMut(&[usize])) {
    let n = g.n();
    assert!(n <= 128, "頂点数は 128 まで");
    let mut adj = vec![0u128; n];
    for v in 0..n {
        for e in &g[v] {
            if e.to != v {
                adj[v] |= 1 << e.to;
            }
        }
    }
    let all = if n == 128 { u128::MAX } else { (1u128 << n) - 1 };
    if n > 0 {
        bron_kerbosch(&adj, &mut vec![], all, 0, &mut f);
    }
}

/// r: 今のクリーク、p: r に足せる頂点、x: 足せるが、それを含む極大クリークは列挙済みの頂点
fn bron_kerbosch(adj: &[u128], r: &mut Vec<usize>, mut p: u128, mut x: u128, f: &mut dyn FnMut(&[usize])) {
    if p == 0 {
        if x == 0 {
            f(r);
        }
        return;
    }
    // ピボット u: p ∪ x のうち p 側の隣が最多の頂点。u の隣はあとで u と一緒に試せるので、ここでは飛ばす
    let mut u = 0;
    let mut best = None;
    let mut rest = p | x;
    while rest != 0 {
        let v = rest.trailing_zeros() as usize;
        rest &= rest - 1;
        let d = (p & adj[v]).count_ones();
        if best.is_none_or(|b| d > b) {
            best = Some(d);
            u = v;
        }
    }
    let mut cand = p & !adj[u];
    while cand != 0 {
        let v = cand.trailing_zeros() as usize;
        cand &= cand - 1;
        r.push(v);
        bron_kerbosch(adj, r, p & adj[v], x & adj[v], f);
        r.pop();
        p &= !(1 << v);
        x |= 1 << v;
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    #[test]
    fn random_small() {
        for _ in 0..2000 {
            let n = rng(11) as usize;
            let prob = rng(101);
            let mut g = Graph::new(n);
            let mut adj = vec![vec![false; n]; n];
            for a in 0..n {
                for b in a + 1..n {
                    if rng(100) < prob {
                        g.add(a, b, 1i64);
                        adj[a][b] = true;
                        adj[b][a] = true;
                    }
                }
            }
            g.build();
            let mut got = vec![];
            maximal_cliques(&g, |c| {
                let mut c = c.to_vec();
                c.sort();
                got.push(c);
            });
            got.sort();
            // 全部の部分集合から、クリークで、どの頂点も足せないものを選ぶ
            let is_clique = |vs: &[usize]| vs.iter().all(|&a| vs.iter().all(|&b| a == b || adj[a][b]));
            let mut want = vec![];
            for s in 0u32..1 << n {
                let vs: Vec<usize> = (0..n).filter(|&i| s & (1 << i) != 0).collect();
                if n > 0 && is_clique(&vs) && (0..n).all(|w| vs.contains(&w) || !vs.iter().all(|&a| adj[a][w])) {
                    want.push(vs);
                }
            }
            want.sort();
            assert_eq!(got, want);
        }
    }

    #[test]
    fn worst_case_count() {
        // 3 頂点ずつの独立集合を 10 組並べた補グラフ(完全 10 部グラフ)は、極大クリークが 3^10 個
        let n = 30;
        let mut g = Graph::new(n);
        for a in 0..n {
            for b in a + 1..n {
                if a / 3 != b / 3 {
                    g.add(a, b, 1i64);
                }
            }
        }
        g.build();
        let mut cnt = 0;
        maximal_cliques(&g, |c| {
            assert_eq!(c.len(), 10);
            cnt += 1;
        });
        assert_eq!(cnt, 59049);
    }
}
