//! 移植元: https://maspypy.github.io/library/graph/euler_walk.hpp

use crate::graph::base::Graph;

// region: EulerWalk requires=Graph
/// すべての辺をちょうど1回ずつ通る路(オイラー路)。(頂点列, 辺 id 列)。なければ `None`。
/// s = `None` なら始点を自動で選ぶ(有向: 出次数 - 入次数 が最大の頂点、無向: 次数が奇数の頂点)。
/// 辺がなければ `([s], [])`。Hierholzer 法を非再帰で。
pub fn euler_walk<T: Copy, const D: bool>(g: &Graph<T, D>, s: Option<usize>) -> Option<(Vec<usize>, Vec<usize>)> {
    let (n, m) = (g.n(), g.m());
    assert!(n > 0);
    let s = s.unwrap_or_else(|| {
        let mut deg = vec![0i64; n];
        for e in g.edges() {
            deg[e.frm] += 1;
            deg[e.to] += if D { -1 } else { 1 };
        }
        let first = g.edges().first().map_or(0, |e| e.frm);
        if D {
            let v = (0..n).max_by_key(|&v| (deg[v], std::cmp::Reverse(v))).unwrap();
            if deg[v] == 0 { first } else { v }
        } else {
            (0..n).find(|&v| deg[v] % 2 == 1).unwrap_or(first)
        }
    });
    if m == 0 {
        return Some((vec![s], vec![]));
    }
    let mut it = vec![0; n];
    let mut used = vec![false; m];
    // (頂点, そこへ来た辺)
    let mut st = vec![(s, usize::MAX)];
    let (mut vs, mut es) = (vec![], vec![]);
    while let Some(&(x, via)) = st.last() {
        match g[x].get(it[x]) {
            Some(e) => {
                it[x] += 1;
                if !used[e.id] {
                    used[e.id] = true;
                    st.push((e.to, e.id));
                }
            }
            None => {
                vs.push(x);
                if via != usize::MAX {
                    es.push(via);
                }
                st.pop();
            }
        }
    }
    if vs.len() != m + 1 {
        return None;
    }
    vs.reverse();
    es.reverse();
    // 奇数次数の頂点が多いなどでオイラー路がないと、取り出した列が途中でつながらなくなる
    let ok = es.iter().enumerate().all(|(i, &id)| {
        let e = g.edges()[id];
        (e.frm, e.to) == (vs[i], vs[i + 1]) || (!D && (e.to, e.frm) == (vs[i], vs[i + 1]))
    });
    if !ok {
        return None;
    }
    Some((vs, es))
}
/// オイラー路があるか。s を渡すと、s から始まるものがあるか。
pub fn has_euler_walk<T: Copy, const D: bool>(g: &Graph<T, D>, s: Option<usize>) -> bool {
    let (n, m) = (g.n(), g.m());
    if m == 0 {
        return true;
    }
    if D {
        let mut diff = vec![0i64; n];
        for e in g.edges() {
            diff[e.frm] += 1;
            diff[e.to] -= 1;
        }
        let ng: i64 = diff.iter().map(|d| d.abs()).sum();
        if ng >= 4 || s.is_some_and(|s| ng == 2 && diff[s] != 1) {
            return false;
        }
    } else {
        let mut odd = vec![false; n];
        for e in g.edges() {
            odd[e.frm] ^= true;
            odd[e.to] ^= true;
        }
        let n_odd = odd.iter().filter(|&&x| x).count();
        if n_odd >= 4 || s.is_some_and(|s| n_odd == 2 && !odd[s]) {
            return false;
        }
    }
    // 辺のある連結成分が1つで、s がそこに入っていること
    let mut uf = ac_library::Dsu::new(n);
    for e in g.edges() {
        uf.merge(e.frm, e.to);
    }
    let mut cnt_edge = vec![0usize; n];
    for e in g.edges() {
        cnt_edge[uf.leader(e.frm)] += 1;
    }
    if s.is_some_and(|s| cnt_edge[uf.leader(s)] == 0) {
        return false;
    }
    (0..n).filter(|&v| cnt_edge[v] >= 1).count() <= 1
}
// endregion

#[cfg(test)]
mod tests {
    fn run_has<const D: bool>() {
        use crate::random::rng;
        for _ in 0..3000 {
            let n = 1 + rng(5) as usize;
            let mut g = Graph::<i64, D>::new(n);
            for _ in 0..rng(7) {
                g.add(rng(n as u64) as usize, rng(n as u64) as usize, 0);
            }
            g.build();
            assert_eq!(has_euler_walk(&g, None), euler_walk(&g, None).is_some());
            for s in 0..n {
                assert_eq!(has_euler_walk(&g, Some(s)), euler_walk(&g, Some(s)).is_some());
            }
        }
    }

    #[test]
    fn has_walk() {
        run_has::<true>();
        run_has::<false>();
    }
    use super::*;
    use crate::random::rng;

    fn check<const D: bool>(n: usize, es: &[(usize, usize)]) {
        let mut g = Graph::<i64, D>::new(n);
        es.iter().for_each(|&(a, b)| g.add(a, b, 1));
        g.build();
        let res = euler_walk(&g, None);
        // 全探索: 辺の順番と向きを全部試す
        let m = es.len();
        fn dfs<const D: bool>(v: usize, es: &[(usize, usize)], used: &mut Vec<bool>, k: usize) -> bool {
            if k == es.len() {
                return true;
            }
            for i in 0..es.len() {
                if used[i] {
                    continue;
                }
                let (a, b) = es[i];
                let to = if a == v {
                    Some(b)
                } else if !D && b == v {
                    Some(a)
                } else {
                    None
                };
                if let Some(t) = to {
                    used[i] = true;
                    if dfs::<D>(t, es, used, k + 1) {
                        return true;
                    }
                    used[i] = false;
                }
            }
            false
        }
        let exists = m == 0 || (0..n).any(|s| dfs::<D>(s, es, &mut vec![false; m], 0));
        assert_eq!(res.is_some(), exists, "{:?}", es);
        if let Some((vs, ids)) = res {
            assert_eq!(ids.len(), m);
            let mut sorted = ids.clone();
            sorted.sort();
            assert_eq!(sorted, (0..m).collect::<Vec<_>>());
            for i in 0..m {
                let (a, b) = es[ids[i]];
                assert!((a, b) == (vs[i], vs[i + 1]) || (!D && (b, a) == (vs[i], vs[i + 1])));
            }
        }
    }

    #[test]
    fn naive() {
        for _ in 0..500 {
            let n = 1 + rng(5) as usize;
            let es: Vec<(usize, usize)> = (0..rng(7))
                .map(|_| (rng(n as u64) as usize, rng(n as u64) as usize))
                .collect();
            check::<true>(n, &es);
            check::<false>(n, &es);
        }
    }
}
