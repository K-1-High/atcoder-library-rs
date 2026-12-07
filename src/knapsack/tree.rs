//! 移植元: https://maspypy.github.io/library/knapsack/ の
//! ancestor_closed_set_knapsack, connected_set_knapsack, independent_set_knapsack, knapsack_branch_bound

use crate::graph::tree::Tree;

// region: TreeKnapsack requires=Tree
const TK_NEG: i64 = -(1 << 60);

fn tk_take(dst: &mut [i64], src: &[i64], w: usize, v: i64) {
    for i in 0..src.len().saturating_sub(w) {
        if src[i] > TK_NEG {
            dst[i + w] = dst[i + w].max(src[i] + v);
        }
    }
}

fn tk_finish(ans: Vec<i64>) -> Vec<Option<i64>> {
    ans.into_iter().map(|x| (x >= 0).then_some(x)).collect()
}

// 頂点 v の部分木について「v を選ぶなら親も選んである」形で、入力の表 x に品物を足した表を返す。
// 重い子は v を選ばなくても同じ入力から計算できるので先に済ませ、軽い子だけ再帰する。
// `on_take(v, 表)` は「v を選んだ」直前の表を受け取る(connected_set_knapsack 用)。
fn tk_ancestor_closed(
    tree: &Tree<i64>,
    weight: &[usize],
    val: &[i64],
    top: usize,
    x: &[i64],
    on_take: &mut dyn FnMut(usize, &[i64]),
) -> Vec<i64> {
    let path = tree.heavy_path_at(top);
    // 鎖の下から。z = 重い子の結果
    let mut z: Option<Vec<i64>> = None;
    for &v in path.iter().rev() {
        let mut y = x.to_vec();
        let cur = match z.take() {
            None => x.to_vec(),
            Some(mut cur) => {
                for w in tree.collect_light(v) {
                    cur = tk_ancestor_closed(tree, weight, val, w, &cur, &mut |_, _| {});
                }
                cur
            }
        };
        on_take(v, &cur);
        tk_take(&mut y, &cur, weight[v], val[v]);
        z = Some(y);
    }
    z.unwrap()
}

/// 根つき木の頂点を「選ぶなら親も選ぶ」(根を含む連結な集合、または空)という条件で選ぶナップサック。
/// 重さの合計 0..=lim ごとの価値の最大(作れない重さは `None`)。価値は非負。$O(\text{lim} \cdot N)$。
/// https://arxiv.org/pdf/1807.04942 Example 2
pub fn ancestor_closed_set_knapsack(tree: &Tree<i64>, weight: &[usize], val: &[i64], lim: usize) -> Vec<Option<i64>> {
    let mut x = vec![TK_NEG; lim + 1];
    x[0] = 0;
    let root = tree.order[0];
    tk_finish(tk_ancestor_closed(tree, weight, val, root, &x, &mut |_, _| {}))
}

/// 木の連結な頂点集合(空でない)を選ぶナップサック。重さの合計ごとの価値の最大。$O(\text{lim} \cdot N \log N)$。
/// https://arxiv.org/pdf/1807.04942 Example 5
pub fn connected_set_knapsack(tree: &Tree<i64>, weight: &[usize], val: &[i64], lim: usize) -> Vec<Option<i64>> {
    // 連結集合の一番上の頂点 v ごとに「v の部分木で、v を含み祖先に閉じた集合」を解く。
    // 重い鎖の先頭から始めれば、鎖の上の全頂点ぶんが 1 回で済む
    let mut ans = vec![TK_NEG; lim + 1];
    let mut x = vec![TK_NEG; lim + 1];
    x[0] = 0;
    for v in 0..tree.n {
        if tree.head[v] == v {
            tk_ancestor_closed(tree, weight, val, v, &x, &mut |u, cur| {
                tk_take(&mut ans, cur, weight[u], val[u])
            });
        }
    }
    tk_finish(ans)
}

// 返り値: [v を選んでいない表, 制限なしの表]
fn tk_independent(tree: &Tree<i64>, weight: &[usize], val: &[i64], top: usize, x: &[i64]) -> [Vec<i64>; 2] {
    let path = tree.heavy_path_at(top);
    let mut z: Option<[Vec<i64>; 2]> = None;
    for &v in path.iter().rev() {
        let (mut y0, mut y1) = (x.to_vec(), x.to_vec());
        match z.take() {
            None => tk_take(&mut y1, x, weight[v], val[v]),
            Some([z0, z1]) => {
                let ch = tree.collect_light(v);
                // v を選ばない: 子は自由
                let mut cur = z1;
                for &w in &ch {
                    cur = tk_independent(tree, weight, val, w, &cur)[1].clone();
                }
                for i in 0..x.len() {
                    y0[i] = y0[i].max(cur[i]);
                    y1[i] = y1[i].max(cur[i]);
                }
                // v を選ぶ: 子は選べない
                let mut cur = z0;
                for &w in &ch {
                    cur = tk_independent(tree, weight, val, w, &cur)[0].clone();
                }
                tk_take(&mut y1, &cur, weight[v], val[v]);
            }
        }
        z = Some([y0, y1]);
    }
    z.unwrap()
}

/// 木の独立集合(隣り合う 2 頂点を両方は選ばない)を選ぶナップサック。重さの合計ごとの価値の最大。
/// $O(\text{lim} \cdot N^{1.59})$。https://arxiv.org/pdf/1807.04942 Example 1
pub fn independent_set_knapsack(tree: &Tree<i64>, weight: &[usize], val: &[i64], lim: usize) -> Vec<Option<i64>> {
    let mut x = vec![TK_NEG; lim + 1];
    x[0] = 0;
    let root = tree.order[0];
    let [_, y1] = tk_independent(tree, weight, val, root, &x);
    tk_finish(y1)
}
// endregion

// region: KnapsackBranchBound
/// 0-1 ナップサックの分枝限定法。価値 / 重さ の大きい順に試し、残りを分割して詰めた上界で枝を刈る。
/// 最悪は指数時間だが、乱数に近い入力では速い。重さは正。yukicoder 626
pub fn knapsack_branch_bound(wt: &[i64], val: &[i64], lim: i64) -> i64 {
    let n = wt.len();
    let mut ord: Vec<usize> = (0..n).collect();
    ord.sort_by(|&a, &b| (val[b] as f64 / wt[b] as f64).total_cmp(&(val[a] as f64 / wt[a] as f64)));
    let wt: Vec<i64> = ord.iter().map(|&i| wt[i]).collect();
    let val: Vec<i64> = ord.iter().map(|&i| val[i]).collect();
    fn dfs(wt: &[i64], val: &[i64], lim: i64, nxt: usize, now_wt: i64, now_val: i64, ans: &mut i64) {
        if now_wt > lim {
            return;
        }
        *ans = (*ans).max(now_val);
        if nxt == wt.len() {
            return;
        }
        let mut bd = now_val as f64;
        let mut rest = lim - now_wt;
        for i in nxt..wt.len() {
            if rest >= wt[i] {
                rest -= wt[i];
                bd += val[i] as f64;
            } else {
                bd += rest as f64 / wt[i] as f64 * val[i] as f64;
                break;
            }
        }
        if bd <= *ans as f64 {
            return;
        }
        dfs(wt, val, lim, nxt + 1, now_wt + wt[nxt], now_val + val[nxt], ans);
        dfs(wt, val, lim, nxt + 1, now_wt, now_val, ans);
    }
    let mut ans = 0;
    dfs(&wt, &val, lim, 0, 0, 0, &mut ans);
    ans
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::base::Graph;
    use crate::randgen::random_tree;
    use crate::random::rng;

    #[test]
    fn tree_knapsacks() {
        for it in 0..400 {
            let n = 1 + it % 11;
            let lim = rng(15) as usize;
            let weight: Vec<usize> = (0..n).map(|_| rng(5) as usize).collect();
            let val: Vec<i64> = (0..n).map(|_| rng(10) as i64).collect();
            let edges = if it % 3 == 0 {
                (1..n).map(|i| (i - 1, i)).collect()
            } else {
                random_tree(n)
            };
            let mut g = Graph::<i64, false>::new(n);
            edges.iter().for_each(|&(a, b)| g.add(a, b, 1));
            g.build();
            let root = rng(n as u64) as usize;
            let tree = Tree::new(&g, root);
            let mut adj = vec![0usize; n];
            for &(a, b) in &edges {
                adj[a] |= 1 << b;
                adj[b] |= 1 << a;
            }
            let (mut anc, mut conn, mut ind) = (vec![None; lim + 1], vec![None; lim + 1], vec![None; lim + 1]);
            let upd = |t: &mut Vec<Option<i64>>, w: usize, v: i64| {
                if w <= lim {
                    t[w] = Some(t[w].map_or(v, |x: i64| x.max(v)));
                }
            };
            for s in 0..1usize << n {
                let vs: Vec<usize> = (0..n).filter(|v| s & (1 << v) != 0).collect();
                let (w, v) = (
                    vs.iter().map(|&u| weight[u]).sum::<usize>(),
                    vs.iter().map(|&u| val[u]).sum::<i64>(),
                );
                if vs.iter().all(|&u| tree.parent[u].is_none_or(|p| s & (1 << p) != 0)) {
                    upd(&mut anc, w, v);
                }
                if vs.iter().all(|&u| adj[u] & s == 0) {
                    upd(&mut ind, w, v);
                }
                if s != 0 {
                    // 連結か
                    let mut seen = 1usize << vs[0];
                    let mut st = vec![vs[0]];
                    while let Some(u) = st.pop() {
                        let nx = adj[u] & s & !seen;
                        seen |= nx;
                        st.extend((0..n).filter(|&x| nx & (1 << x) != 0));
                    }
                    if seen == s {
                        upd(&mut conn, w, v);
                    }
                }
            }
            assert_eq!(ancestor_closed_set_knapsack(&tree, &weight, &val, lim), anc);
            assert_eq!(connected_set_knapsack(&tree, &weight, &val, lim), conn);
            assert_eq!(independent_set_knapsack(&tree, &weight, &val, lim), ind);
        }
    }

    #[test]
    fn branch_bound() {
        for _ in 0..500 {
            let n = rng(14) as usize;
            let wt: Vec<i64> = (0..n).map(|_| 1 + rng(20) as i64).collect();
            let val: Vec<i64> = (0..n).map(|_| rng(30) as i64).collect();
            let lim = rng(80) as i64;
            let want = (0..1usize << n)
                .filter(|s| (0..n).filter(|i| s & (1 << i) != 0).map(|i| wt[i]).sum::<i64>() <= lim)
                .map(|s| (0..n).filter(|i| s & (1 << i) != 0).map(|i| val[i]).sum::<i64>())
                .max()
                .unwrap();
            assert_eq!(knapsack_branch_bound(&wt, &val, lim), want);
        }
    }
}
