//! 移植元: https://maspypy.github.io/library/graph/count/ の
//! count_C3_C4, count_K4, count_P3_P4_P5, count_connected_subgraph, count_biconnected_subgraph,
//! count_bridgeless_subgraph, count_tree_subgraph, count_cycle, count_connected_intervals,
//! count_independent_set, count_clique

use crate::alg::acted_monoid::MinMinCntAdd;
use crate::poly::ntt::{convolution, convolution_naive};
use crate::setfunc::sps::{sps_exp, sps_log};
use crate::setfunc::transform::subset_convolution;
use ac_library::{LazySegtree, Modulus, StaticModInt};

type Mi<M> = StaticModInt<M>;

// region: CountSmallSubgraph
// 次数の大きい順に番号を付け直し、隣接リストを降順に並べる。自己ループは捨てる
fn csg_ranked_adj(n: usize, edges: &[(usize, usize)]) -> (Vec<usize>, Vec<Vec<usize>>) {
    let mut deg = vec![0usize; n];
    for &(a, b) in edges {
        deg[a] += 1;
        deg[b] += 1;
    }
    let mut ord: Vec<usize> = (0..n).collect();
    ord.sort_by_key(|&v| std::cmp::Reverse((deg[v], v)));
    let mut rk = vec![0; n];
    ord.iter().enumerate().for_each(|(i, &v)| rk[v] = i);
    let mut to = vec![vec![]; n];
    for &(a, b) in edges {
        let (a, b) = (rk[a], rk[b]);
        if a != b {
            to[a].push(b);
            to[b].push(a);
        }
    }
    to.iter_mut().for_each(|t| t.sort_unstable_by(|x, y| y.cmp(x)));
    (rk, to)
}

/// 単純な無向グラフの三角形(C3)と長さ 4 の閉路(C4)の個数。$O(M \sqrt{M})$。(2e5, 5e5) で 500 ms。
/// https://codeforces.com/gym/104053/problem/K
pub fn count_c3_c4(n: usize, edges: &[(usize, usize)]) -> (usize, usize) {
    let (_, mut to) = csg_ranked_adj(n, edges);
    let (mut x3, mut x4) = (0u64, 0u64);
    let mut cnt = vec![0u64; n];
    for a in 0..n {
        // a を、まだ残っている頂点の中で次数最大のものとして処理し、相手の隣接リストから a を外す
        let ta = std::mem::take(&mut to[a]);
        for &b in &ta {
            to[b].pop();
        }
        for &b in &ta {
            for &c in &to[b] {
                x4 += cnt[c];
                cnt[c] += 1;
            }
        }
        for &b in &ta {
            x3 += cnt[b];
        }
        for &b in &ta {
            for &c in &to[b] {
                cnt[c] = 0;
            }
        }
    }
    ((x3 / 2) as usize, x4 as usize)
}

/// 各頂点について、その頂点を含む三角形と長さ 4 の閉路の個数。単純グラフであること。$O(M \sqrt{M})$。
pub fn count_c3_c4_pointwise(n: usize, edges: &[(usize, usize)]) -> (Vec<usize>, Vec<usize>) {
    let (rk, mut to) = csg_ranked_adj(n, edges);
    let (mut c3, mut c4) = (vec![0u64; n], vec![0u64; n]);
    let mut cnt = vec![0u64; n];
    for a in 0..n {
        let ta = std::mem::take(&mut to[a]);
        for &b in &ta {
            to[b].pop();
        }
        for &b in &ta {
            for &c in &to[b] {
                c4[a] += cnt[c];
                c4[c] += cnt[c];
                cnt[c] += 1;
            }
        }
        for &b in &ta {
            c3[a] += cnt[b];
            c3[b] += 2 * cnt[b];
            for &c in &to[b] {
                c4[b] += cnt[c] - 1;
            }
        }
        for &b in &ta {
            for &c in &to[b] {
                cnt[c] = 0;
            }
        }
    }
    (
        (0..n).map(|v| (c3[rk[v]] / 2) as usize).collect(),
        (0..n).map(|v| c4[rk[v]] as usize).collect(),
    )
}

/// 単純な無向グラフの K4(4 頂点の完全グラフ)の個数。$O(M^{1.5} + M^2 / 64)$。
pub fn count_k4(n: usize, edges: &[(usize, usize)]) -> usize {
    let mut deg = vec![0usize; n];
    for &(a, b) in edges {
        deg[a] += 1;
        deg[b] += 1;
    }
    // 次数の小さいほうから大きいほうへ辺を向けると、出次数が O(√M) になる
    let mut dag = vec![vec![]; n];
    for &(a, b) in edges {
        let (a, b) = if (deg[a], a) < (deg[b], b) { (a, b) } else { (b, a) };
        dag[a].push(b);
    }
    let mut new_idx = vec![usize::MAX; n];
    let mut ans = 0u64;
    for a in 0..n {
        let vs = &dag[a];
        let k = vs.len();
        for (i, &v) in vs.iter().enumerate() {
            new_idx[v] = i;
        }
        // a の出近傍が作るグラフの三角形を数える
        let h: Vec<(usize, usize)> = (0..k)
            .flat_map(|i| dag[vs[i]].iter().map(move |&w| (i, w)))
            .filter(|&(_, w)| new_idx[w] != usize::MAX)
            .map(|(i, w)| (i, new_idx[w]))
            .collect();
        for l in (0..k).step_by(64) {
            let r = (l + 64).min(k);
            let mut dp = vec![0u64; k];
            for &(i, j) in &h {
                if l <= i && i < r {
                    dp[j] |= 1 << (i - l);
                }
            }
            for &(i, j) in &h {
                ans += (dp[i] & dp[j]).count_ones() as u64;
            }
        }
        for &v in vs {
            new_idx[v] = usize::MAX;
        }
    }
    ans as usize
}

/// 各頂点 v について、v を端点とする単純な道(頂点数 3, 4, 5)の個数。単純グラフであること。$O(M \sqrt{M})$。
pub fn count_p3_p4_p5_pointwise(n: usize, edges: &[(usize, usize)]) -> (Vec<i64>, Vec<i64>, Vec<i64>) {
    let mut adj = vec![vec![]; n];
    for &(a, b) in edges {
        adj[a].push(b);
        adj[b].push(a);
    }
    let deg: Vec<i64> = adj.iter().map(|a| a.len() as i64).collect();
    let (c3, c4) = count_c3_c4_pointwise(n, edges);
    let (mut p3, mut p4, mut p5) = (vec![0i64; n], vec![0i64; n], vec![0i64; n]);
    // 歩道の数から、同じ頂点を 2 回通るもの(三角形や 4 閉路を回るもの、引き返すもの)を引く
    for v in 0..n {
        p3[v] = adj[v].iter().map(|&u| deg[u] - 1).sum();
    }
    for v in 0..n {
        p4[v] = adj[v].iter().map(|&u| p3[u] - (deg[v] - 1)).sum::<i64>() - 2 * c3[v] as i64;
    }
    for v in 0..n {
        p5[v] = adj[v].iter().map(|&u| p4[u]).sum::<i64>()
            - 2 * c4[v] as i64
            - 2 * c3[v] as i64 * (deg[v] - 3)
            - p3[v] * (deg[v] - 1);
    }
    (p3, p4, p5)
}
// endregion

// region: CountSubgraphBySps requires=Sps,Ntt
/// 頂点集合 s ごとに、s の誘導部分グラフの辺の部分集合で s 全体が連結になるものの個数。$O(N^2 2^N)$。
/// 多重辺は別々に数える。K は N + 1 以上。
pub fn count_connected_subgraph<M: Modulus, const K: usize>(n: usize, edges: &[(usize, usize)]) -> Vec<Mi<M>> {
    let mut e = vec![0usize; 1 << n];
    for &(a, b) in edges {
        e[1 << a | 1 << b] += 1;
    }
    for i in 0..n {
        for s in 0..1usize << n {
            if s & (1 << i) == 0 {
                e[s | 1 << i] += e[s];
            }
        }
    }
    let mut pw = vec![Mi::<M>::raw(1); edges.len() + 1];
    for i in 0..edges.len() {
        pw[i + 1] = pw[i] + pw[i];
    }
    let dp: Vec<Mi<M>> = e.iter().map(|&k| pw[k]).collect();
    sps_log::<Mi<M>, K>(&dp)
}

/// 頂点集合 s ごとに、s が 2 連結(関節点なし。1 頂点は 1)になる辺の部分集合の個数。$O(N^3 2^N)$。
/// 単純グラフであること。https://loj.ac/s/2318552
pub fn count_biconnected_subgraph<M: Modulus, const K: usize>(n: usize, edges: &[(usize, usize)]) -> Vec<Mi<M>> {
    let mut dp = count_connected_subgraph::<M, K>(n, edges);
    for r in 0..n {
        // r を含む集合について、「r で貼り合わせたブロックの集まり」の log を取り、r が関節点でないものにする
        let idx = |l: usize, h: usize| l | (h << (1 + r)) | (1 << r);
        let mut f = vec![Mi::<M>::raw(0); 1 << (n - 1)];
        for l in 0..1usize << r {
            for h in 0..1usize << (n - 1 - r) {
                f[l | h << r] = dp[idx(l, h)];
            }
        }
        let f = sps_log::<Mi<M>, K>(&f);
        for l in 0..1usize << r {
            for h in 0..1usize << (n - 1 - r) {
                dp[idx(l, h)] = f[l | h << r];
            }
        }
    }
    for v in 0..n {
        dp[1 << v] = Mi::<M>::raw(1);
    }
    dp
}

/// 頂点集合 s ごとに、s が連結で橋を持たない辺の部分集合の個数(`connected = false` なら、各連結成分が橋を持たないもの)。
/// $O(N^3 2^N)$。単純グラフであること。https://loj.ac/p/6730
pub fn count_bridgeless_subgraph<M: Modulus, const K: usize>(
    n: usize,
    edges: &[(usize, usize)],
    connected: bool,
) -> Vec<Mi<M>> {
    let mut dp = count_connected_subgraph::<M, K>(n, edges);
    let mut nbd = vec![0usize; n];
    for &(a, b) in edges {
        nbd[a.max(b)] |= 1 << a.min(b);
    }
    for r in 1..n {
        // 前: [0, r) の中に橋がない。後: [0, r] の中に橋がない。r から橋で下がる成分を包除で外す
        let (mut f, mut g) = (vec![Mi::<M>::raw(0); 1 << (n - 1)], vec![Mi::<M>::raw(0); 1 << (n - 1)]);
        for l in 0..1usize << r {
            for h in 0..1usize << (n - 1 - r) {
                f[l | h << r] = -dp[l | h << (1 + r)] * Mi::<M>::new((l & nbd[r]).count_ones());
                g[l | h << r] = dp[l | h << (1 + r) | 1 << r];
            }
        }
        let f = sps_exp::<Mi<M>, K>(&f, Mi::<M>::raw(1));
        let g = subset_convolution::<Mi<M>, K>(&f, &g);
        for l in 0..1usize << r {
            for h in 0..1usize << (n - 1 - r) {
                dp[l | h << (1 + r) | 1 << r] = g[l | h << r];
            }
        }
    }
    if !connected {
        dp = sps_exp::<Mi<M>, K>(&dp, Mi::<M>::raw(1));
    }
    dp
}

/// 頂点集合 s ごとに、s を張る木(s の誘導部分グラフの全域木)の個数。$O(N^2 2^N)$。単純グラフであること。
/// https://atcoder.jp/contests/abc253/tasks/abc253_h
pub fn count_tree_subgraph<M: Modulus, const K: usize>(n: usize, edges: &[(usize, usize)]) -> Vec<Mi<M>> {
    let mut nbd = vec![0usize; n];
    for &(a, b) in edges {
        nbd[a.max(b)] |= 1 << a.min(b);
    }
    let mut dp = vec![Mi::<M>::raw(0); 1 << n];
    for r in 0..n {
        // 最大の頂点 r に、[0, r) の木をいくつか、それぞれ 1 本の辺でつなぐ
        let f: Vec<Mi<M>> = (0..1usize << r)
            .map(|s| dp[s] * Mi::<M>::new((nbd[r] & s).count_ones()))
            .collect();
        let f = sps_exp::<Mi<M>, K>(&f, Mi::<M>::raw(1));
        dp[1 << r..2 << r].copy_from_slice(&f);
    }
    dp
}

/// 頂点集合 s ごとに、s の全頂点をちょうど通る閉路(長さ 3 以上)の個数。$O(N^2 2^N)$。単純グラフであること。
pub fn count_cycle<M: Modulus>(n: usize, edges: &[(usize, usize)]) -> Vec<Mi<M>> {
    let mut nbd = vec![0usize; n];
    for &(a, b) in edges {
        nbd[a] |= 1 << b;
        nbd[b] |= 1 << a;
    }
    let zero = Mi::<M>::raw(0);
    let mut cyc = vec![zero; 1 << n];
    for v in 0..n {
        // 最大の頂点 v から出て戻る。dp[s][a]: v から s を通って a にいる道の数
        let mut dp = vec![zero; v << v];
        for w in 0..v {
            if nbd[v] & (1 << w) != 0 {
                dp[(v << w) + w] = Mi::<M>::raw(1);
            }
        }
        let mask = (1usize << v) - 1;
        for s in 0..1usize << v {
            let mut rest = s;
            while rest != 0 {
                let a = rest.trailing_zeros() as usize;
                rest &= rest - 1;
                let x = dp[v * s + a];
                if x == zero {
                    continue;
                }
                let mut nx = nbd[a] & mask & !s;
                while nx != 0 {
                    let b = nx.trailing_zeros() as usize;
                    nx &= nx - 1;
                    dp[v * (s | 1 << b) + b] += x;
                }
                if s.count_ones() >= 2 && nbd[a] & (1 << v) != 0 {
                    cyc[s | 1 << v] += x;
                }
            }
        }
    }
    // 向きで 2 回数えている
    let inv2 = Mi::<M>::raw(2).inv();
    cyc.iter_mut().for_each(|x| *x *= inv2);
    cyc
}
// endregion

// region: CountConnectedIntervals requires=ActedIdx
/// 木(森)の頂点番号の区間 [l, r] で、その頂点たちが連結になるものの個数。$O(N \log N)$。
/// 区間の中の「頂点数 - 辺数」が 1 のものを、右端を動かしながら遅延セグ木で数える。
/// https://qoj.ac/contest/1277/problem/6674
pub fn count_connected_intervals(n: usize, edges: &[(usize, usize)]) -> usize {
    let mut lower = vec![vec![]; n];
    for &(a, b) in edges {
        lower[a.max(b)].push(a.min(b));
    }
    let mut seg: LazySegtree<MinMinCntAdd<i64>> = vec![Some((0i64, 1usize)); n].into();
    let mut ans = 0u64;
    for r in 0..n {
        seg.apply_range(0..=r, 1);
        for &l in &lower[r] {
            seg.apply_range(0..=l, -1);
        }
        if let Some((1, c)) = seg.prod(0..=r) {
            ans += c as u64;
        }
    }
    ans as usize
}
// endregion

// region: CountIndependentSet requires=Ntt
// 次数 2 以下のグラフ(頂点集合 s)を、道と閉路の頂点列に分ける
fn cis_path_cycle(nbd: &[u64], s: u64) -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
    let n = nbd.len();
    let mut done = 0u64;
    let walk = |v: usize, done: &mut u64| -> Vec<usize> {
        let mut p = vec![v];
        *done |= 1 << v;
        loop {
            let nx = nbd[*p.last().unwrap()] & s & !*done;
            if nx == 0 {
                return p;
            }
            let u = nx.trailing_zeros() as usize;
            *done |= 1 << u;
            p.push(u);
        }
    };
    let (mut paths, mut cycs) = (vec![], vec![]);
    for v in 0..n {
        if s & (1 << v) != 0 && done & (1 << v) == 0 && (nbd[v] & s).count_ones() <= 1 {
            paths.push(walk(v, &mut done));
        }
    }
    for v in 0..n {
        if s & (1 << v) != 0 && done & (1 << v) == 0 {
            cycs.push(walk(v, &mut done));
        }
    }
    (paths, cycs)
}

fn cis_nbd(n: usize, edges: &[(usize, usize)]) -> Vec<u64> {
    assert!(n < 64);
    let mut nbd = vec![0u64; n];
    for &(a, b) in edges {
        if a != b {
            nbd[a] |= 1 << b;
            nbd[b] |= 1 << a;
        }
    }
    nbd
}

// 頂点集合 s の中で、(次数最大の頂点, その次数) と孤立点の集合
fn cis_scan(nbd: &[u64], s: u64) -> (usize, u32, u64) {
    let (mut best, mut iso) = ((usize::MAX, 0), 0u64);
    for v in 0..nbd.len() {
        if s & (1 << v) != 0 {
            let d = (nbd[v] & s).count_ones();
            if best.0 == usize::MAX || d > best.1 {
                best = (v, d);
            }
            if d == 0 {
                iso |= 1 << v;
            }
        }
    }
    (best.0, best.1, iso)
}

/// 独立集合の個数(空集合を含む)。N < 64。次数 3 以上の頂点で「使う / 使わない」に分岐し、
/// 残りが道と閉路だけになったら閉じた式で数える。$O(1.381^N N)$ 程度。
pub fn count_independent_set(n: usize, edges: &[(usize, usize)]) -> usize {
    let nbd = cis_nbd(n, edges);
    if n == 0 {
        return 1;
    }
    let (mut dp_path, mut dp_cyc) = (vec![0u64; n + 1], vec![0u64; n + 1]);
    dp_path[0] = 1;
    dp_path[1] = 2;
    for i in 2..=n {
        dp_path[i] = dp_path[i - 1] + dp_path[i - 2];
    }
    for i in 3..=n {
        dp_cyc[i] = dp_path[i - 1] + dp_path[i - 3];
    }
    fn dfs(nbd: &[u64], dp_path: &[u64], dp_cyc: &[u64], s: u64) -> u64 {
        let (v, d, iso) = cis_scan(nbd, s);
        let s = s & !iso;
        let k = iso.count_ones();
        if s == 0 {
            return 1 << k;
        }
        if d >= 3 {
            let s = s & !(1 << v);
            return (dfs(nbd, dp_path, dp_cyc, s) + dfs(nbd, dp_path, dp_cyc, s & !nbd[v])) << k;
        }
        let (paths, cycs) = cis_path_cycle(nbd, s);
        let res = paths.iter().fold(1u64, |r, p| r * dp_path[p.len()]);
        cycs.iter().fold(res, |r, c| r * dp_cyc[c.len()]) << k
    }
    dfs(&nbd, &dp_path, &dp_cyc, (1 << n) - 1) as usize
}

fn cis_mul(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut c = vec![0u64; a.len() + b.len() - 1];
    for (i, &x) in a.iter().enumerate() {
        for (j, &y) in b.iter().enumerate() {
            c[i + j] += x * y;
        }
    }
    c
}

/// 大きさごとの独立集合の個数(長さ N + 1)。N < 64。
pub fn count_independent_set_by_size(n: usize, edges: &[(usize, usize)]) -> Vec<usize> {
    let nbd = cis_nbd(n, edges);
    if n == 0 {
        return vec![1];
    }
    let mut dp_path: Vec<Vec<u64>> = vec![vec![1], vec![1, 1]];
    for i in 2..=n {
        let mut f = dp_path[i - 1].clone();
        f.resize(i.div_ceil(2) + 1, 0);
        for (k, &x) in dp_path[i - 2].iter().enumerate() {
            f[k + 1] += x;
        }
        dp_path.push(f);
    }
    let mut dp_cyc: Vec<Vec<u64>> = vec![vec![]; n + 1];
    for i in 3..=n {
        let mut f = dp_path[i - 1].clone();
        f.resize(f.len().max(dp_path[i - 3].len() + 1), 0);
        for (k, &x) in dp_path[i - 3].iter().enumerate() {
            f[k + 1] += x;
        }
        dp_cyc[i] = f;
    }
    fn dfs(nbd: &[u64], dp_path: &[Vec<u64>], dp_cyc: &[Vec<u64>], s: u64) -> Vec<u64> {
        let (v, d, iso) = cis_scan(nbd, s);
        let s = s & !iso;
        // 孤立点 1 つごとに (1 + x) を掛ける
        let mut res = vec![1u64];
        for _ in 0..iso.count_ones() {
            res.push(0);
            for i in (0..res.len() - 1).rev() {
                res[i + 1] += res[i];
            }
        }
        if s == 0 {
            return res;
        }
        if d >= 3 {
            let s = s & !(1 << v);
            let (mut f, g) = (dfs(nbd, dp_path, dp_cyc, s), dfs(nbd, dp_path, dp_cyc, s & !nbd[v]));
            f.resize(f.len().max(g.len() + 1), 0);
            for (i, &x) in g.iter().enumerate() {
                f[i + 1] += x;
            }
            return cis_mul(&f, &res);
        }
        let (paths, cycs) = cis_path_cycle(nbd, s);
        for p in &paths {
            res = cis_mul(&res, &dp_path[p.len()]);
        }
        for c in &cycs {
            res = cis_mul(&res, &dp_cyc[c.len()]);
        }
        res
    }
    let mut res = dfs(&nbd, &dp_path, &dp_cyc, (1 << n) - 1);
    res.resize(n + 1, 0);
    res.into_iter().map(|x| x as usize).collect()
}

/// 大きさごとの、独立集合の重み(頂点の重みの積)の和(長さ N + 1)。N < 64。
/// https://codeforces.com/contest/468/problem/E
pub fn count_independent_set_by_size_weighted<M: Modulus>(
    n: usize,
    edges: &[(usize, usize)],
    wt: &[Mi<M>],
) -> Vec<Mi<M>> {
    let nbd = cis_nbd(n, edges);
    let zero = Mi::<M>::raw(0);
    let one = Mi::<M>::raw(1);
    if n == 0 {
        return vec![one];
    }
    // 道: (最後を使っていない, 使った) の 2 状態。閉路: 先頭を使ったかどうかも持つ
    fn step<M: Modulus>(dp: &mut [Vec<Mi<M>>; 2], x: Mi<M>, i: usize) {
        for j in (0..=i.div_ceil(2)).rev() {
            let (a, b) = (dp[0][j], dp[1][j]);
            dp[0][j] = a + b;
            dp[1][j] = Mi::<M>::raw(0);
            dp[1][j + 1] += a * x;
        }
    }
    let solve_path = |a: &[Mi<M>]| -> Vec<Mi<M>> {
        let m = a.len();
        let mut dp = [vec![zero; m.div_ceil(2) + 2], vec![zero; m.div_ceil(2) + 2]];
        dp[0][0] = one;
        for (i, &x) in a.iter().enumerate() {
            step(&mut dp, x, i);
        }
        (0..=m.div_ceil(2)).map(|j| dp[0][j] + dp[1][j]).collect()
    };
    let solve_cycle = |a: &[Mi<M>]| -> Vec<Mi<M>> {
        let m = a.len();
        let mut d0 = [vec![zero; m.div_ceil(2) + 2], vec![zero; m.div_ceil(2) + 2]];
        let mut d1 = d0.clone();
        d0[0][0] = one;
        d1[1][1] = a[0];
        for (i, &x) in a.iter().enumerate().skip(1) {
            step(&mut d0, x, i);
            step(&mut d1, x, i);
        }
        (0..=m / 2).map(|k| d0[0][k] + d0[1][k] + d1[0][k]).collect()
    };
    type Solve<'a, M> = &'a dyn Fn(&[Mi<M>]) -> Vec<Mi<M>>;
    struct Ctx<'a, M: Modulus> {
        nbd: &'a [u64],
        wt: &'a [Mi<M>],
        solve_path: Solve<'a, M>,
        solve_cycle: Solve<'a, M>,
    }
    fn dfs<M: Modulus>(c: &Ctx<M>, s: u64) -> Vec<Mi<M>> {
        let (v, d, iso) = cis_scan(c.nbd, s);
        let s = s & !iso;
        let mut res = vec![Mi::<M>::raw(1)];
        for u in 0..c.nbd.len() {
            if iso & (1 << u) != 0 {
                res.push(Mi::<M>::raw(0));
                for i in (0..res.len() - 1).rev() {
                    let t = res[i] * c.wt[u];
                    res[i + 1] += t;
                }
            }
        }
        if s == 0 {
            return res;
        }
        if d >= 3 {
            let s = s & !(1 << v);
            let (mut f, g) = (dfs(c, s), dfs(c, s & !c.nbd[v]));
            f.resize(f.len().max(g.len() + 1), Mi::<M>::raw(0));
            for (i, &x) in g.iter().enumerate() {
                f[i + 1] += x * c.wt[v];
            }
            return convolution(&f, &res);
        }
        let (paths, cycs) = cis_path_cycle(c.nbd, s);
        for p in &paths {
            let a: Vec<Mi<M>> = p.iter().map(|&u| c.wt[u]).collect();
            res = convolution_naive(&res, &(c.solve_path)(&a));
        }
        for p in &cycs {
            let a: Vec<Mi<M>> = p.iter().map(|&u| c.wt[u]).collect();
            res = convolution_naive(&res, &(c.solve_cycle)(&a));
        }
        res
    }
    let ctx = Ctx {
        nbd: &nbd,
        wt,
        solve_path: &solve_path,
        solve_cycle: &solve_cycle,
    };
    let mut res = dfs(&ctx, (1 << n) - 1);
    res.resize(n + 1, zero);
    res
}

/// クリークの個数(空集合を含む)。次数最小の頂点を 1 つずつ除きながら、その頂点を含むクリークを
/// 「近傍の補グラフの独立集合」として数える。最小次数が常に 64 未満であること(M が小さいとき速い)。
/// (n, m) = (1000, 1000) で 24 ms。https://contest.ucup.ac/contest/1358/problem/7514
pub fn count_clique(n: usize, edges: &[(usize, usize)]) -> usize {
    let mut adj = vec![vec![]; n];
    for &(a, b) in edges {
        if a != b {
            adj[a].push(b);
            adj[b].push(a);
        }
    }
    for a in adj.iter_mut() {
        a.sort_unstable();
        a.dedup();
    }
    let mut deg: Vec<usize> = adj.iter().map(|a| a.len()).collect();
    let mut alive = vec![true; n];
    let mut new_idx = vec![usize::MAX; n];
    let mut ans = 1u64;
    for _ in 0..n {
        let p = (0..n).filter(|&v| alive[v]).min_by_key(|&v| deg[v]).unwrap();
        let nb: Vec<usize> = adj[p].iter().copied().filter(|&u| alive[u]).collect();
        let k = nb.len();
        for (i, &u) in nb.iter().enumerate() {
            new_idx[u] = i;
        }
        let mut has = vec![0u64; k];
        for (i, &u) in nb.iter().enumerate() {
            for &w in &adj[u] {
                if alive[w] && new_idx[w] != usize::MAX {
                    has[i] |= 1 << new_idx[w];
                }
            }
        }
        // 近傍の補グラフ
        let comp: Vec<(usize, usize)> = (0..k)
            .flat_map(|i| (0..i).map(move |j| (i, j)))
            .filter(|&(i, j)| has[i] & (1 << j) == 0)
            .collect();
        ans += count_independent_set(k, &comp) as u64;
        for &u in &nb {
            new_idx[u] = usize::MAX;
            deg[u] -= 1;
        }
        alive[p] = false;
    }
    ans as usize
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;
    use ac_library::{Dsu, Mod998244353};

    type Mint = Mi<Mod998244353>;

    fn rand_simple(n: usize, p: u64) -> Vec<(usize, usize)> {
        let mut e = vec![];
        for a in 0..n {
            for b in a + 1..n {
                if rng(100) < p {
                    e.push(if rng(2) == 0 { (a, b) } else { (b, a) });
                }
            }
        }
        e
    }

    fn adj_mat(n: usize, edges: &[(usize, usize)]) -> Vec<Vec<bool>> {
        let mut g = vec![vec![false; n]; n];
        for &(a, b) in edges {
            g[a][b] = true;
            g[b][a] = true;
        }
        g
    }

    #[test]
    fn small_subgraphs() {
        for it in 0..300 {
            let n = it % 10;
            let edges = rand_simple(n, [20, 50, 90][it % 3]);
            let g = adj_mat(n, &edges);
            let (mut c3, mut c4, mut k4) = (vec![0usize; n], vec![0usize; n], 0usize);
            for a in 0..n {
                for b in a + 1..n {
                    for c in b + 1..n {
                        if g[a][b] && g[b][c] && g[a][c] {
                            for v in [a, b, c] {
                                c3[v] += 1;
                            }
                        }
                        for d in c + 1..n {
                            // 4 頂点の上の 4 閉路は 3 通りの並べ方
                            for (w, x, y, z) in [(a, b, c, d), (a, b, d, c), (a, c, b, d)] {
                                if g[w][x] && g[x][y] && g[y][z] && g[z][w] {
                                    for v in [a, b, c, d] {
                                        c4[v] += 1;
                                    }
                                }
                            }
                            if [(a, b), (a, c), (a, d), (b, c), (b, d), (c, d)]
                                .iter()
                                .all(|&(x, y)| g[x][y])
                            {
                                k4 += 1;
                            }
                        }
                    }
                }
            }
            assert_eq!(count_c3_c4_pointwise(n, &edges), (c3.clone(), c4.clone()));
            assert_eq!(
                count_c3_c4(n, &edges),
                (c3.iter().sum::<usize>() / 3, c4.iter().sum::<usize>() / 4)
            );
            assert_eq!(count_k4(n, &edges), k4);
            // v から始まる単純な道
            fn paths(g: &[Vec<bool>], v: usize, used: usize, left: usize) -> i64 {
                if left == 0 {
                    return 1;
                }
                (0..g.len())
                    .filter(|&u| g[v][u] && used & (1 << u) == 0)
                    .map(|u| paths(g, u, used | 1 << u, left - 1))
                    .sum()
            }
            let (p3, p4, p5) = count_p3_p4_p5_pointwise(n, &edges);
            for v in 0..n {
                assert_eq!(
                    (p3[v], p4[v], p5[v]),
                    (
                        paths(&g, v, 1 << v, 2),
                        paths(&g, v, 1 << v, 3),
                        paths(&g, v, 1 << v, 4)
                    )
                );
            }
        }
        // 大きめ(64 を超える近傍を持つ頂点がある)
        let n = 90;
        let edges = rand_simple(n, 80);
        let g = adj_mat(n, &edges);
        let mut k4 = 0usize;
        for a in 0..n {
            for b in a + 1..n {
                if !g[a][b] {
                    continue;
                }
                for c in b + 1..n {
                    if !(g[a][c] && g[b][c]) {
                        continue;
                    }
                    k4 += (c + 1..n).filter(|&d| g[a][d] && g[b][d] && g[c][d]).count();
                }
            }
        }
        assert_eq!(count_k4(n, &edges), k4);
    }

    #[test]
    fn by_subset() {
        for it in 0..120 {
            let n = it % 6;
            let edges = rand_simple(n, [30, 60, 100][it % 3]);
            let m = edges.len();
            let full = 1usize << n;
            let (mut conn, mut bic, mut brl, mut brl_any, mut tree, mut cyc) = (
                vec![0u32; full],
                vec![0u32; full],
                vec![0u32; full],
                vec![0u32; full],
                vec![0u32; full],
                vec![0u32; full],
            );
            for mask in 0..1usize << m {
                let sel: Vec<(usize, usize)> = (0..m).filter(|i| mask & (1 << i) != 0).map(|i| edges[i]).collect();
                let touched = sel.iter().fold(0usize, |s, &(a, b)| s | 1 << a | 1 << b);
                let comps = |vs: usize, es: &[(usize, usize)]| {
                    let mut uf = Dsu::new(n.max(1));
                    es.iter().for_each(|&(a, b)| {
                        uf.merge(a, b);
                    });
                    (0..n).filter(|&v| vs & (1 << v) != 0 && uf.leader(v) == v).count()
                };
                // 頂点集合 s: 辺の端点を全部含む集合すべて
                for s in 0..full {
                    if s & touched != touched {
                        continue;
                    }
                    let k = s.count_ones() as usize;
                    let c = comps(s, &sel);
                    let no_bridge = (0..sel.len()).all(|i| {
                        let rest: Vec<(usize, usize)> = sel
                            .iter()
                            .enumerate()
                            .filter(|&(j, _)| j != i)
                            .map(|(_, &e)| e)
                            .collect();
                        comps(s, &rest) == c
                    });
                    if no_bridge {
                        brl_any[s] += 1;
                    }
                    if c != 1 {
                        continue;
                    }
                    conn[s] += 1;
                    if no_bridge {
                        brl[s] += 1;
                    }
                    if sel.len() + 1 == k {
                        tree[s] += 1;
                    }
                    let no_art = (0..n).filter(|&v| s & (1 << v) != 0).all(|v| {
                        let rest: Vec<(usize, usize)> =
                            sel.iter().copied().filter(|&(a, b)| a != v && b != v).collect();
                        k == 1 || comps(s & !(1 << v), &rest) == 1
                    });
                    if no_art {
                        bic[s] += 1;
                    }
                    let mut deg = vec![0; n];
                    sel.iter().for_each(|&(a, b)| {
                        deg[a] += 1;
                        deg[b] += 1;
                    });
                    if k >= 3 && sel.len() == k && (0..n).all(|v| s & (1 << v) == 0 || deg[v] == 2) {
                        cyc[s] += 1;
                    }
                }
            }
            let v = |f: Vec<Mint>| f.iter().map(|x| x.val()).collect::<Vec<_>>();
            assert_eq!(v(count_connected_subgraph::<_, 7>(n, &edges))[1..], conn[1..]);
            assert_eq!(v(count_biconnected_subgraph::<_, 7>(n, &edges))[1..], bic[1..]);
            assert_eq!(v(count_bridgeless_subgraph::<_, 7>(n, &edges, true))[1..], brl[1..]);
            assert_eq!(v(count_bridgeless_subgraph::<_, 7>(n, &edges, false)), brl_any);
            assert_eq!(v(count_tree_subgraph::<_, 7>(n, &edges))[1..], tree[1..]);
            assert_eq!(v(count_cycle(n, &edges)), cyc);
        }
    }

    #[test]
    fn intervals_and_independent_sets() {
        for it in 0..300 {
            let n = 1 + it % 12;
            // 森(木から辺をいくつか落とす)
            let mut edges: Vec<(usize, usize)> = (1..n)
                .map(|i| (rng(i as u64) as usize, i))
                .filter(|_| rng(5) != 0)
                .collect();
            let mut label: Vec<usize> = (0..n).collect();
            crate::randgen::shuffle(&mut label);
            edges.iter_mut().for_each(|e| *e = (label[e.0], label[e.1]));
            let mut want = 0;
            for l in 0..n {
                for r in l..n {
                    let mut uf = Dsu::new(n);
                    let merged = edges
                        .iter()
                        .filter(|&&(a, b)| {
                            l <= a.min(b) && a.max(b) <= r && !uf.same(a, b) && {
                                uf.merge(a, b);
                                true
                            }
                        })
                        .count();
                    want += (merged == r - l) as usize;
                }
            }
            assert_eq!(count_connected_intervals(n, &edges), want);
        }
        for it in 0..300 {
            let n = it % 14;
            let edges = rand_simple(n, [10, 25, 50, 80][it % 4]);
            let g = adj_mat(n, &edges);
            let wt: Vec<Mint> = (0..n).map(|_| Mint::new(rng(5))).collect();
            let (mut ind, mut ind_w, mut clique) = (vec![0usize; n + 1], vec![Mint::new(0); n + 1], 0usize);
            for s in 0..1usize << n {
                let vs: Vec<usize> = (0..n).filter(|v| s & (1 << v) != 0).collect();
                let pairs = || {
                    vs.iter()
                        .flat_map(|&a| vs.iter().map(move |&b| (a, b)))
                        .filter(|&(a, b)| a < b)
                };
                if pairs().all(|(a, b)| !g[a][b]) {
                    ind[vs.len()] += 1;
                    ind_w[vs.len()] += vs.iter().fold(Mint::new(1), |p, &v| p * wt[v]);
                }
                if pairs().all(|(a, b)| g[a][b]) {
                    clique += 1;
                }
            }
            assert_eq!(count_independent_set(n, &edges), ind.iter().sum::<usize>());
            assert_eq!(count_independent_set_by_size(n, &edges), ind);
            assert_eq!(count_independent_set_by_size_weighted(n, &edges, &wt), ind_w);
            assert_eq!(count_clique(n, &edges), clique);
        }
        // 道と閉路(分岐なしの経路)
        for n in 1..=20usize {
            let path: Vec<(usize, usize)> = (1..n).map(|i| (i - 1, i)).collect();
            let fib = |k: usize| (0..k).fold((1usize, 2usize), |(a, b), _| (b, a + b)).0;
            assert_eq!(count_independent_set(n, &path), fib(n));
            if n >= 3 {
                let mut cyc = path.clone();
                cyc.push((n - 1, 0));
                assert_eq!(count_independent_set(n, &cyc), fib(n - 1) + fib(n - 3));
            }
        }
    }
}
