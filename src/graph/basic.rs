//! 移植元: https://maspypy.github.io/library/graph/toposort.hpp ほか
//! (minimum_spanning_tree, find_cycle, bipartite_vertex_coloring)

use crate::ds::fastset::FastSet;
use crate::graph::base::Graph;
use crate::graph::dual_tree_monoid::DualTreeMonoid;
use crate::graph::tree::Tree;
use crate::graph::tree_monoid::TreeMonoid;
use ac_library::{Dsu, Max, Monoid};

// region: Toposort requires=Graph,FastSet
/// 辞書順最小のトポロジカル順。閉路があれば `None`。
/// 入次数 0 の頂点を `FastSet` に入れ、最小のものから取り出す。O((N + M) log_64 N)。
pub fn toposort<T: Copy>(g: &Graph<T, true>) -> Option<Vec<usize>> {
    let n = g.n();
    let mut indeg = vec![0; n];
    for e in g.edges() {
        indeg[e.to] += 1;
    }
    let mut que = FastSet::new(n);
    (0..n).filter(|&v| indeg[v] == 0).for_each(|v| que.insert(v));
    let mut order = Vec::with_capacity(n);
    while let Some(v) = que.next(0) {
        que.remove(v);
        order.push(v);
        for e in &g[v] {
            indeg[e.to] -= 1;
            if indeg[e.to] == 0 {
                que.insert(e.to);
            }
        }
    }
    (order.len() == n).then_some(order)
}
/// 「各頂点が何番目に現れるか」の列(逆順列)が辞書順最小になるトポロジカル順。閉路があれば `None`。
/// 頂点 0 をできるだけ早く、次に頂点 1 を…と置いた順になる。
pub fn toposort_inv_lex_min<T: Copy>(g: &Graph<T, true>) -> Option<Vec<usize>> {
    let n = g.n();
    // 辺の向きと番号を逆にしたグラフで辞書順最小を取り、それを逆に読む
    let mut h = Graph::<T, true>::new(n);
    for e in g.edges() {
        h.add(n - 1 - e.to, n - 1 - e.frm, e.cost);
    }
    h.build();
    let mut order = toposort(&h)?;
    order.reverse();
    order.iter_mut().for_each(|x| *x = n - 1 - *x);
    Some(order)
}
// endregion

// region: MinimumSpanningTree requires=Graph,TreeMonoid,DualTreeMonoid
/// クラスカル法。(最小全域森の重み, 辺 id ごとに使ったか)。O(M log M)。
pub fn minimum_spanning_tree<const D: bool>(g: &Graph<i64, D>) -> (i64, Vec<bool>) {
    let mut ids: Vec<usize> = (0..g.m()).collect();
    ids.sort_by_key(|&i| g.edges()[i].cost);
    let mut uf = Dsu::new(g.n());
    let mut used = vec![false; g.m()];
    let mut cost = 0;
    for i in ids {
        let e = g.edges()[i];
        if !uf.same(e.frm, e.to) {
            uf.merge(e.frm, e.to);
            used[i] = true;
            cost += e.cost;
        }
    }
    (cost, used)
}
/// 最小全域木と、辺ごとの「他の辺の重みを変えないとき、その辺が最小全域木に入れる最大の重み」。
/// (全域木の重み, 辺が木に入るか, 辺ごとのその値)。木の辺で、代わりになる辺がなければ `None`(いくら重くしても入る)。
/// https://codeforces.com/contest/828/problem/F
pub fn minimum_spanning_tree_cycle_data(g: &Graph<i64, false>) -> (i64, Vec<bool>, Vec<Option<i64>>) {
    struct Chmin;
    impl Monoid for Chmin {
        type S = i64;
        fn identity() -> i64 {
            i64::MAX
        }
        fn binary_operation(a: &i64, b: &i64) -> i64 {
            *a.min(b)
        }
    }
    let (cost, in_mst) = minimum_spanning_tree(g);
    let mut mst = Graph::<i64, false>::new(g.n());
    let mut dat = Vec::new();
    for (i, e) in g.edges().iter().enumerate() {
        if in_mst[i] {
            mst.add(e.frm, e.to, e.cost);
            dat.push(e.cost);
        }
    }
    mst.build();
    let tree = Tree::new(&mst, 0);
    // 木の辺: それを通る木以外の辺の最小。木以外の辺: 木の上のパスの最大
    let tm1 = TreeMonoid::<i64, Max<i64>, true>::new(&tree, |i| dat[i]);
    let mut tm2 = DualTreeMonoid::<i64, Chmin, true>::new(&tree);
    for (i, e) in g.edges().iter().enumerate() {
        if !in_mst[i] {
            tm2.apply_path(e.frm, e.to, e.cost);
        }
    }
    let mut k = 0;
    let ans = (0..g.m())
        .map(|i| {
            let e = g.edges()[i];
            if in_mst[i] {
                k += 1;
                Some(tm2.get(k - 1)).filter(|&v| v != i64::MAX)
            } else {
                Some(tm1.prod_path(e.frm, e.to))
            }
        })
        .collect();
    (cost, in_mst, ans)
}
// endregion

// region: FindCycle requires=Graph
/// 有向グラフの閉路を1つ。(頂点列, 辺 id 列)。辺 es[i] は vs[i] -> vs[i+1](最後は先頭へ戻る)。
/// 返す閉路は「弦がない」(閉路の頂点の間に、閉路を近道する辺がない)。閉路がなければ `None`。
pub fn find_cycle_directed<T: Copy>(g: &Graph<T, true>) -> Option<(Vec<usize>, Vec<usize>)> {
    let n = g.n();
    // 0: 未訪問, 1: 探索中, 2: 完了
    let mut state = vec![0u8; n];
    let mut par_e = vec![usize::MAX; n];
    let mut es = vec![];
    'outer: for s in 0..n {
        if state[s] != 0 {
            continue;
        }
        let mut st = vec![(s, 0)];
        state[s] = 1;
        while let Some(&mut (v, ref mut i)) = st.last_mut() {
            let Some(e) = g[v].get(*i) else {
                state[v] = 2;
                st.pop();
                continue;
            };
            *i += 1;
            match state[e.to] {
                0 => {
                    state[e.to] = 1;
                    par_e[e.to] = e.id;
                    st.push((e.to, 0));
                }
                1 => {
                    es.push(e.id);
                    let mut cur = v;
                    while cur != e.to {
                        es.push(par_e[cur]);
                        cur = g.edges()[par_e[cur]].frm;
                    }
                    es.reverse();
                    break 'outer;
                }
                _ => {}
            }
        }
    }
    if es.is_empty() {
        return None;
    }
    // 閉路を近道する辺があれば、その辺で置き換えて短くしていく
    let edges = g.edges();
    let mut nxt = vec![usize::MAX; n];
    for &id in &es {
        nxt[edges[id].frm] = id;
    }
    for e in edges {
        let (a, b) = (e.frm, e.to);
        if nxt[a] == usize::MAX || nxt[b] == usize::MAX || edges[nxt[a]].to == b {
            continue;
        }
        // a の次から b の手前までを閉路から外す(自己ループなら a 以外すべて)
        let mut x = edges[nxt[a]].to;
        while x != b {
            let t = edges[nxt[x]].to;
            nxt[x] = usize::MAX;
            x = t;
        }
        nxt[a] = e.id;
    }
    let s = (0..n).find(|&v| nxt[v] != usize::MAX).unwrap();
    let (mut vs, mut es) = (vec![], vec![]);
    let mut x = s;
    loop {
        vs.push(x);
        es.push(nxt[x]);
        x = edges[nxt[x]].to;
        if x == s {
            break;
        }
    }
    Some((vs, es))
}

/// 無向グラフの閉路を1つ(DFS 木の後退辺のうち、深さの差が最小のもの)。閉路がなければ `None`。
pub fn find_cycle_undirected<T: Copy>(g: &Graph<T, false>) -> Option<(Vec<usize>, Vec<usize>)> {
    let n = g.n();
    let mut dep = vec![usize::MAX; n];
    let mut par_e = vec![usize::MAX; n];
    let mut tree = vec![false; g.m()];
    for s in 0..n {
        if dep[s] != usize::MAX {
            continue;
        }
        dep[s] = 0;
        let mut st = vec![(s, 0)];
        while let Some(&mut (v, ref mut i)) = st.last_mut() {
            let Some(e) = g[v].get(*i) else {
                st.pop();
                continue;
            };
            *i += 1;
            if dep[e.to] == usize::MAX {
                dep[e.to] = dep[v] + 1;
                par_e[e.to] = e.id;
                tree[e.id] = true;
                st.push((e.to, 0));
            }
        }
    }
    let back = g
        .edges()
        .iter()
        .filter(|e| !tree[e.id])
        .min_by_key(|e| dep[e.frm].abs_diff(dep[e.to]))?;
    let (a, b) = if dep[back.frm] <= dep[back.to] {
        (back.frm, back.to)
    } else {
        (back.to, back.frm)
    };
    if a == b {
        return Some((vec![a], vec![back.id]));
    }
    // b から木を上って a まで
    let (mut vs, mut es) = (vec![a, b], vec![back.id]);
    let mut x = b;
    while x != a {
        let id = par_e[x];
        es.push(id);
        let e = g.edges()[id];
        x = e.frm + e.to - x;
        if x != a {
            vs.push(x);
        }
    }
    Some((vs, es))
}
// endregion

// region: BipartiteColoring requires=Graph
/// 無向グラフを2色(0 / 1)に塗り分ける。辺のコストが奇数なら両端は違う色、偶数なら同じ色。
/// 普通の二部グラフ判定は、コストをすべて 1 にして呼ぶ。塗れなければ `None`。
pub fn bipartite_coloring(g: &Graph<i64, false>) -> Option<Vec<usize>> {
    let n = g.n();
    let mut uf = Dsu::new(2 * n);
    for e in g.edges() {
        let (u, v) = (e.frm, e.to);
        if e.cost % 2 == 0 {
            uf.merge(u, v);
            uf.merge(u + n, v + n);
        } else {
            uf.merge(u + n, v);
            uf.merge(u, v + n);
        }
    }
    if (0..n).any(|v| uf.same(v, v + n)) {
        return None;
    }
    let mut color = vec![usize::MAX; 2 * n];
    let mut res = vec![0; n];
    for v in 0..n {
        let r = uf.leader(v);
        if color[r] == usize::MAX {
            color[r] = 0;
            color[uf.leader(v + n)] = 1;
        }
        res[v] = color[r];
    }
    Some(res)
}
// endregion

#[cfg(test)]
mod tests {
    #[test]
    fn deferred_toposort_inv_and_mst_cycle_data() {
        use crate::random::rng;
        for _ in 0..300 {
            let n = 1 + rng(6) as usize;
            let mut g = Graph::<i64, true>::new(n);
            let mut pos: Vec<usize> = (0..n).collect();
            for i in (1..n).rev() {
                pos.swap(i, rng(i as u64 + 1) as usize);
            }
            let mut es = Vec::new();
            for _ in 0..rng(8) {
                let (a, b) = (rng(n as u64) as usize, rng(n as u64) as usize);
                if pos[a] < pos[b] {
                    g.add(a, b, 0);
                    es.push((a, b));
                }
            }
            g.build();
            // 全部の順列を試し、「頂点 v が現れる位置」の列が辞書順最小のものを探す
            let mut perm: Vec<usize> = (0..n).collect();
            let mut best: Option<Vec<usize>> = None;
            loop {
                let mut at = vec![0; n];
                perm.iter().enumerate().for_each(|(i, &v)| at[v] = i);
                if es.iter().all(|&(a, b)| at[a] < at[b]) && best.as_ref().map_or(true, |b| at < *b) {
                    best = Some(at);
                }
                let Some(i) = (0..n.saturating_sub(1)).rev().find(|&i| perm[i] < perm[i + 1]) else {
                    break;
                };
                let j = (i + 1..n).rev().find(|&j| perm[j] > perm[i]).unwrap();
                perm.swap(i, j);
                perm[i + 1..].reverse();
            }
            let got = toposort_inv_lex_min(&g).unwrap();
            let mut at = vec![0; n];
            got.iter().enumerate().for_each(|(i, &v)| at[v] = i);
            assert_eq!(Some(at), best);
        }
        for _ in 0..300 {
            let n = 2 + rng(6) as usize;
            let mut g = Graph::<i64, false>::new(n);
            for v in 1..n {
                g.add(rng(v as u64) as usize, v, rng(6) as i64);
            }
            for _ in 0..rng(8) {
                let (a, b) = (rng(n as u64) as usize, rng(n as u64) as usize);
                if a != b {
                    g.add(a, b, rng(6) as i64);
                }
            }
            g.build();
            let (cost, in_mst, dat) = minimum_spanning_tree_cycle_data(&g);
            assert_eq!(
                (cost, &in_mst),
                (minimum_spanning_tree(&g).0, &minimum_spanning_tree(&g).1)
            );
            const INF: i64 = 1 << 60;
            for (i, e) in g.edges().iter().enumerate() {
                // 辺 i を除いたグラフで、両端を結ぶ道の「最大辺」の最小
                let mut d = vec![vec![INF; n]; n];
                (0..n).for_each(|v| d[v][v] = 0);
                for (j, f) in g.edges().iter().enumerate() {
                    if j != i {
                        d[f.frm][f.to] = d[f.frm][f.to].min(f.cost);
                        d[f.to][f.frm] = d[f.to][f.frm].min(f.cost);
                    }
                }
                for k in 0..n {
                    for a in 0..n {
                        for b in 0..n {
                            d[a][b] = d[a][b].min(d[a][k].max(d[k][b]));
                        }
                    }
                }
                let want = Some(d[e.frm][e.to]).filter(|&v| v < INF);
                assert_eq!(dat[i], want, "edge {} in_mst {}", i, in_mst[i]);
            }
        }
    }
    use super::*;
    use crate::random::rng;

    fn rand_edges(n: usize, m: usize) -> Vec<(usize, usize)> {
        (0..m)
            .map(|_| (rng(n as u64) as usize, rng(n as u64) as usize))
            .collect()
    }

    #[test]
    fn topo_and_cycle() {
        for _ in 0..300 {
            let n = 1 + rng(8) as usize;
            let es = rand_edges(n, rng(12) as usize);
            let mut g = Graph::<i64, true>::new(n);
            es.iter().for_each(|&(a, b)| g.add(a, b, 1));
            g.build();
            let topo = toposort(&g);
            let cyc = find_cycle_directed(&g);
            assert_eq!(topo.is_some(), cyc.is_none());
            if let Some(t) = topo {
                let mut pos = vec![0; n];
                t.iter().enumerate().for_each(|(i, &v)| pos[v] = i);
                assert!(es.iter().all(|&(a, b)| pos[a] < pos[b]));
                // 辞書順最小: 全順列のうち条件を満たす最小と一致(n は小さい)
                let mut p: Vec<usize> = (0..n).collect();
                let best = loop {
                    let mut q = vec![0; n];
                    p.iter().enumerate().for_each(|(i, &v)| q[v] = i);
                    if es.iter().all(|&(a, b)| q[a] < q[b]) {
                        break p.clone();
                    }
                    // 次の順列
                    let i = (0..n - 1).rev().find(|&i| p[i] < p[i + 1]).unwrap();
                    let j = (i + 1..n).rev().find(|&j| p[i] < p[j]).unwrap();
                    p.swap(i, j);
                    p[i + 1..].reverse();
                };
                assert_eq!(t, best);
            }
            if let Some((vs, ids)) = cyc {
                assert_eq!(vs.len(), ids.len());
                for i in 0..vs.len() {
                    let e = g.edges()[ids[i]];
                    assert_eq!((e.frm, e.to), (vs[i], vs[(i + 1) % vs.len()]));
                }
                let mut s = vs.clone();
                s.sort();
                s.dedup();
                assert_eq!(s.len(), vs.len());
                // 弦がない
                let on: Vec<Option<usize>> = (0..n).map(|v| vs.iter().position(|&x| x == v)).collect();
                for &(a, b) in &es {
                    if let (Some(i), Some(j)) = (on[a], on[b]) {
                        assert!(j == (i + 1) % vs.len() || (i == j && vs.len() == 1));
                    }
                }
            }
        }
    }

    #[test]
    fn undirected() {
        for _ in 0..300 {
            let n = 1 + rng(8) as usize;
            let es = rand_edges(n, rng(10) as usize);
            let mut g = Graph::<i64, false>::new(n);
            es.iter().for_each(|&(a, b)| g.add(a, b, 1));
            g.build();
            let mut d = Dsu::new(n);
            let acyclic = es.iter().all(|&(a, b)| {
                let ok = !d.same(a, b);
                d.merge(a, b);
                ok
            });
            let cyc = find_cycle_undirected(&g);
            assert_eq!(cyc.is_none(), acyclic);
            if let Some((vs, ids)) = cyc {
                assert_eq!(vs.len(), ids.len());
                for i in 0..vs.len() {
                    let e = g.edges()[ids[i]];
                    let (x, y) = (vs[i], vs[(i + 1) % vs.len()]);
                    assert!((e.frm, e.to) == (x, y) || (e.frm, e.to) == (y, x));
                }
            }
            // 二部判定: 奇閉路がないこと = 2色で全探索
            let col = bipartite_coloring(&g);
            let brute = (0..1u32 << n).any(|m| es.iter().all(|&(a, b)| (m & (1 << a) != 0) != (m & (1 << b) != 0)));
            assert_eq!(col.is_some(), brute);
            if let Some(c) = col {
                assert!(es.iter().all(|&(a, b)| c[a] != c[b]));
            }
            // MST
            let mut w = Graph::<i64, false>::new(n);
            let ws: Vec<i64> = es.iter().map(|_| rng(10) as i64).collect();
            es.iter().zip(&ws).for_each(|(&(a, b), &c)| w.add(a, b, c));
            w.build();
            let (cost, used) = minimum_spanning_tree(&w);
            assert_eq!(
                used.iter().zip(&ws).filter(|(u, _)| **u).map(|(_, c)| c).sum::<i64>(),
                cost
            );
            // 全部分集合で、全域森(同じ連結成分数・閉路なし)の最小重みと比較
            let m = es.len();
            let comps = |mask: u32| {
                let mut d = Dsu::new(n);
                (0..m).filter(|&i| mask & (1 << i) != 0).for_each(|i| {
                    d.merge(es[i].0, es[i].1);
                });
                d.groups().len()
            };
            let full = comps((1 << m) - 1);
            let best = (0..1u32 << m)
                .filter(|&mask| mask.count_ones() as usize == n - full && comps(mask) == full)
                .map(|mask| (0..m).filter(|&i| mask & (1 << i) != 0).map(|i| ws[i]).sum::<i64>())
                .min()
                .unwrap();
            assert_eq!(cost, best);
        }
    }
}
