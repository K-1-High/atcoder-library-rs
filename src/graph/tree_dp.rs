//! 移植元: https://maspypy.github.io/library/graph/tree_dp/rerooting_dp.hpp
//! https://maspypy.github.io/library/graph/tree_diameter.hpp

use crate::graph::base::Graph;
use crate::graph::tree::Tree;
use std::ops::{Add, Sub};

// region: RerootingDp requires=Tree
/// 全方位木 DP。すべての頂点を根にしたときの木 DP の値を O(N) で求める。
/// - `merge(a, b)`: 子たちの値をまとめる(結合的・可換、単位元 `id`)
/// - `add_root(x, v)`: 子をまとめた値 x に頂点 v を足して「v を根とする部分木の値」にする
/// - `lift(x, c, p)`: 子 c の部分木の値 x を、親 p から見た辺 p-c 越しの値にする
pub struct RerootingDp<D> {
    /// v を根にした木全体の値
    pub dp: Vec<D>,
    /// 元の根で見た v の部分木の値
    pub dp_subtree: Vec<D>,
    /// 辺 parent[v]-v を切ったときの、parent[v] 側の成分を parent[v] を根に見た値
    pub dp_parent: Vec<D>,
}

impl<D: Clone> RerootingDp<D> {
    pub fn new<T>(
        tree: &Tree<T>,
        merge: impl Fn(&D, &D) -> D,
        add_root: impl Fn(&D, usize) -> D,
        lift: impl Fn(&D, usize, usize) -> D,
        id: D,
    ) -> Self
    where
        T: Copy + Default + Add<Output = T> + Sub<Output = T>,
    {
        let n = tree.n;
        let (mut dp, mut dp_subtree, mut dp_parent) = (vec![id.clone(); n], vec![id.clone(); n], vec![id.clone(); n]);
        // 葉から: dp[c] には「c より前の兄弟の累積」を一時的に置く
        for &v in tree.order.iter().rev() {
            let mut x = id.clone();
            for c in tree.collect_child(v) {
                dp[c] = x.clone();
                dp_parent[c] = lift(&dp_subtree[c], c, v);
                x = merge(&x, &dp_parent[c]);
            }
            dp_subtree[v] = add_root(&x, v);
        }
        // 根から: 後ろの兄弟と親側をまとめて、子の dp_parent を作る
        for &v in tree.order.iter() {
            let ch = tree.collect_child(v);
            let mut x = match tree.parent[v] {
                Some(p) => lift(&dp_parent[v], p, v),
                None => id.clone(),
            };
            for &c in ch.iter().rev() {
                let y = merge(&dp[c], &x);
                x = merge(&dp_parent[c], &x);
                dp_parent[c] = add_root(&y, v);
            }
            dp[v] = add_root(&x, v);
        }
        Self {
            dp,
            dp_subtree,
            dp_parent,
        }
    }

    /// 木を root で根付けたときの、v の部分木の値。`tree` は `new` に渡したもの。
    pub fn get<T>(&self, tree: &Tree<T>, v: usize, root: usize) -> D
    where
        T: Copy + Default + Add<Output = T> + Sub<Output = T>,
    {
        if root == v {
            return self.dp[v].clone();
        }
        if !tree.in_subtree(root, v) {
            return self.dp_subtree[v].clone();
        }
        // root は v の下にある。v から root へ1歩進んだ子 w を切り離した残り
        let w = tree.jump(v, root, 1).unwrap();
        self.dp_parent[w].clone()
    }
}
// endregion

// region: TreeDiameter requires=Graph
/// 木の直径 (長さ, 端から端への頂点列)。辺の重みは非負。2回の探索で O(N)。
pub fn tree_diameter(g: &Graph<i64, false>) -> (i64, Vec<usize>) {
    let far = |s: usize| {
        let n = g.n();
        let (mut dist, mut par) = (vec![None; n], vec![None; n]);
        dist[s] = Some(0);
        let mut st = vec![s];
        while let Some(v) = st.pop() {
            for e in &g[v] {
                if dist[e.to].is_none() {
                    dist[e.to] = Some(dist[v].unwrap() + e.cost);
                    par[e.to] = Some(v);
                    st.push(e.to);
                }
            }
        }
        let t = (0..n).max_by_key(|&v| dist[v]).unwrap();
        (t, dist[t].unwrap(), par)
    };
    let (a, _, _) = far(0);
    let (b, d, par) = far(a);
    let mut path = vec![b];
    while let Some(p) = par[*path.last().unwrap()] {
        path.push(p);
    }
    (d, path)
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    #[test]
    fn rerooting_height_and_size() {
        for _ in 0..100 {
            let n = 1 + rng(30) as usize;
            let mut g = Graph::<i64, false>::new(n);
            for v in 1..n {
                g.add(rng(v as u64) as usize, v, 1 + rng(5) as i64);
            }
            g.build();
            let tree = Tree::new(&g, rng(n as u64) as usize);
            // 各頂点から最も遠い頂点までの距離(重み付き)。値 = (高さ)
            let w = |c: usize, p: usize| g[c].iter().find(|e| e.to == p).unwrap().cost;
            let r = RerootingDp::new(&tree, |a: &i64, b: &i64| *a.max(b), |x, _| *x, |x, c, p| x + w(c, p), 0);
            for v in 0..n {
                let t2 = Tree::new(&g, v);
                let best = (0..n).map(|u| t2.depth_weighted[u]).max().unwrap();
                assert_eq!(r.dp[v], best);
            }
            // 部分木の大きさ: 根を変えたときの値を get で引く
            let sz = RerootingDp::new(&tree, |a: &usize, b: &usize| a + b, |x, _| x + 1, |x, _, _| *x, 0);
            for root in 0..n {
                let t2 = Tree::new(&g, root);
                for v in 0..n {
                    assert_eq!(sz.get(&tree, v, root), t2.subtree_size(v));
                }
            }
            let (d, path) = tree_diameter(&g);
            let all = (0..n).flat_map(|v| {
                let t2 = Tree::new(&g, v);
                (0..n).map(move |u| t2.depth_weighted[u])
            });
            assert_eq!(d, all.max().unwrap());
            let t0 = Tree::new(&g, path[0]);
            assert_eq!(t0.depth_weighted[*path.last().unwrap()], d);
            assert_eq!(t0.restore_path(path[0], *path.last().unwrap()), path);
        }
    }
}
