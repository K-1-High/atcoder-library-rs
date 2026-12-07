//! 移植元: https://maspypy.github.io/library/graph/count/ の
//! count_labeled_undirected, count_labeled_connected, count_labeled_biconnected, count_labeled_bridgeless,
//! count_labeled_bipartite, count_labeled_eulerian, count_labeled_tree, count_labeled_forest, count_labeled_unicyclic,
//! count_labeled_dag, count_labeled_strong_digraph, count_labeled_strong_tournament, count_tree_by_root_degree,
//! count_unlabeled_tree, BEST, count_spanning_tree

use crate::linalg::blackbox::blackbox_det;
use crate::linalg::matrix::det;
use crate::poly::composition::{composition, compositional_inverse};
use crate::poly::fps::{differentiate, fact_table, fps_exp, fps_inv, fps_log, fps_pow_1, integrate};
use crate::poly::misc2::fps_sqrt;
use crate::poly::ntt::convolution;
use crate::poly::ntt::ntt_info;
use crate::poly::online::{OnlineExp, OnlineExpGarner};
use ac_library::{Modulus, StaticModInt};

type Mi<M> = StaticModInt<M>;

// region: CountLabeledGraph requires=Composition,CompositionalInverse,FpsSqrt
// EGF の係数 <-> 個数
fn clg_to_egf<M: Modulus>(f: &mut [Mi<M>]) {
    let (_, ifact) = fact_table::<M>(f.len().max(1));
    f.iter_mut().zip(&ifact).for_each(|(x, &c)| *x *= c);
}
fn clg_from_egf<M: Modulus>(f: &mut [Mi<M>]) {
    let (fact, _) = fact_table::<M>(f.len().max(1));
    f.iter_mut().zip(&fact).for_each(|(x, &c)| *x *= c);
}

/// ラベルつき無向グラフ(単純)の個数 2^{C(n,2)} を n = 0..=N について。https://oeis.org/A006125
pub fn count_labeled_undirected<M: Modulus>(n: usize) -> Vec<Mi<M>> {
    let mut f = vec![Mi::<M>::raw(1); n + 1];
    let mut pw = Mi::<M>::raw(1);
    for i in 1..=n {
        f[i] = f[i - 1] * pw;
        pw += pw;
    }
    f
}

/// 連結なラベルつきグラフの個数。全体の EGF の log。$O(N \log N)$。https://oeis.org/A001187
pub fn count_labeled_connected<M: Modulus>(n: usize) -> Vec<Mi<M>> {
    let mut f = count_labeled_undirected::<M>(n);
    clg_to_egf(&mut f);
    let mut f = fps_log(&f);
    clg_from_egf(&mut f);
    f
}

/// 2 連結(関節点がない、頂点数 2 以上)なラベルつきグラフの個数。$O(N \log^2 N)$。https://oeis.org/A013922
pub fn count_labeled_biconnected<M: Modulus>(n: usize) -> Vec<Mi<M>> {
    if n == 0 {
        return vec![Mi::<M>::raw(0)];
    }
    let mut c = count_labeled_connected::<M>(n);
    clg_to_egf(&mut c);
    // 根つき連結グラフ E = x C' について、B'(E(x)) = log(C'(x))
    let d: Vec<Mi<M>> = (0..n).map(|i| c[i + 1] * Mi::<M>::new(i + 1)).collect();
    let e: Vec<Mi<M>> = (0..n).map(|i| c[i] * Mi::<M>::new(i)).collect();
    let b = composition(&fps_log(&d), &compositional_inverse(&e));
    let mut a = integrate(&b);
    clg_from_egf(&mut a);
    a
}

/// 2 連結なラベルつきグラフの、頂点数 N のものだけの個数。ラグランジュ反転で $O(N \log N)$。
pub fn count_labeled_biconnected_single<M: Modulus>(n: usize) -> Mi<M> {
    if n < 2 {
        return Mi::<M>::raw(0);
    }
    let mut c = count_labeled_connected::<M>(n);
    clg_to_egf(&mut c);
    let d: Vec<Mi<M>> = (0..n).map(|i| c[i + 1] * Mi::<M>::new(i + 1)).collect();
    let e: Vec<Mi<M>> = (1..n).map(|i| c[i] * Mi::<M>::new(i)).collect();
    // (N-1) [x^{N-1}] G(E^{-1}(x)) = [x^{N-2}] G'(x) (E(x)/x)^{-(N-1)}
    let g = differentiate(&fps_log(&d));
    let e = fps_pow_1(&e, -Mi::<M>::new(n - 1));
    let s = (0..n - 1).fold(Mi::<M>::raw(0), |s, i| s + g[i] * e[n - 2 - i]);
    let (fact, _) = fact_table::<M>(n);
    s / Mi::<M>::new(n - 1) / Mi::<M>::new(n) * fact[n]
}

/// 橋のない連結なラベルつきグラフの個数(1 頂点は 1)。$O(N \log^2 N)$。
/// https://oeis.org/A095983 , https://atcoder.jp/contests/ttpc2023/tasks/ttpc2023_p
pub fn count_labeled_bridgeless<M: Modulus>(n: usize) -> Vec<Mi<M>> {
    let mut c = count_labeled_connected::<M>(n);
    clg_to_egf(&mut c);
    let d: Vec<Mi<M>> = (0..=n).map(|i| Mi::<M>::new(i) * c[i]).collect();
    // D(x) = B(x exp(D(x)))
    let mut e = fps_exp(&d);
    e.insert(0, Mi::<M>::raw(0));
    e.pop();
    let b = composition(&d, &compositional_inverse(&e));
    let mut a = vec![Mi::<M>::raw(0); n + 1];
    for i in 1..=n {
        a[i] = b[i] / Mi::<M>::new(i);
    }
    clg_from_egf(&mut a);
    a
}

/// 橋のない連結なラベルつきグラフの、頂点数 N のものだけの個数。$O(N \log N)$。
pub fn count_labeled_bridgeless_single<M: Modulus>(n: usize) -> Mi<M> {
    if n == 0 {
        return Mi::<M>::raw(0);
    }
    let mut c = count_labeled_connected::<M>(n);
    clg_to_egf(&mut c);
    let d: Vec<Mi<M>> = (0..=n).map(|i| Mi::<M>::new(i) * c[i]).collect();
    // N [x^N] D(E^{-1}(x)) = [x^{N-1}] D'(x) (E(x)/x)^{-N}、E(x)/x = exp(D)
    let mut e = fps_exp(&d);
    e.pop();
    let e = fps_pow_1(&e, -Mi::<M>::new(n));
    let dd = differentiate(&d);
    let s = (0..n).fold(Mi::<M>::raw(0), |s, i| s + dd[i] * e[n - 1 - i]);
    let (fact, _) = fact_table::<M>(n);
    s / Mi::<M>::new(n) / Mi::<M>::new(n) * fact[n]
}

/// 二部グラフであるラベルつきグラフの個数(`connected` なら連結なものだけ)。$O(N \log N)$。
/// https://oeis.org/A047864 , https://oeis.org/A001832
pub fn count_labeled_bipartite<M: Modulus>(n: usize, connected: bool) -> Vec<Mi<M>> {
    // 2 色に塗り分けたものを数える: Σ C(n, k) 2^{k(n-k)}。k(n-k) = C(n,2) - C(k,2) - C(n-k,2) で畳み込みにする
    let inv2 = Mi::<M>::raw(2).inv();
    let mut f = vec![Mi::<M>::raw(1); n + 1];
    let mut ipow = Mi::<M>::raw(1);
    for i in 1..=n {
        f[i] = f[i - 1] * ipow;
        ipow *= inv2;
    }
    clg_to_egf(&mut f);
    let mut f = convolution(&f, &f);
    f.truncate(n + 1);
    let (mut pw, mut c) = (Mi::<M>::raw(1), Mi::<M>::raw(1));
    for x in f.iter_mut() {
        *x *= c;
        c *= pw;
        pw += pw;
    }
    // 連結成分ごとに塗り方が 2 通りある
    let mut f = if connected {
        fps_log(&f).iter().map(|&x| x * inv2).collect()
    } else {
        fps_sqrt(&f)
    };
    clg_from_egf(&mut f);
    f
}

/// 連結で全頂点の次数が偶数(オイラー閉路を持つ)なラベルつきグラフの個数。$O(N \log N)$。https://oeis.org/A033678
pub fn count_labeled_eulerian<M: Modulus>(n: usize) -> Vec<Mi<M>> {
    if n == 0 {
        return vec![Mi::<M>::raw(0)];
    }
    // 全頂点の次数が偶数のグラフは、n - 1 頂点のグラフと 1 対 1(残りの 1 頂点で偶奇を合わせる)
    let mut f = count_labeled_undirected::<M>(n - 1);
    f.insert(0, Mi::<M>::raw(1));
    clg_to_egf(&mut f);
    let mut f = fps_log(&f);
    clg_from_egf(&mut f);
    f
}

/// ラベルつき木の個数 n^{n-2}(ケイリーの公式)。https://oeis.org/A000272
pub fn count_labeled_tree<M: Modulus>(n: usize) -> Vec<Mi<M>> {
    (0..=n)
        .map(|i| match i {
            0 => Mi::<M>::raw(0),
            1 => Mi::<M>::raw(1),
            _ => Mi::<M>::new(i).pow(i as u64 - 2),
        })
        .collect()
}

/// ラベルつき森の個数。木の EGF の exp。$O(N \log N)$。https://oeis.org/A001858
pub fn count_labeled_forest<M: Modulus>(n: usize) -> Vec<Mi<M>> {
    let mut f = count_labeled_tree::<M>(n);
    clg_to_egf(&mut f);
    let mut f = fps_exp(&f);
    clg_from_egf(&mut f);
    f
}

/// 連結で閉路がちょうど 1 つ(辺数 = 頂点数)なラベルつきグラフの個数。$O(N \log N)$。https://oeis.org/A057500
pub fn count_labeled_unicyclic<M: Modulus>(n: usize) -> Vec<Mi<M>> {
    // 閉路の長さが k のもの: 根つき木 k 本の列を 2k で割る。Σ_k f^k / (2k) は log で書ける
    let (fact, ifact) = fact_table::<M>(n.max(1));
    let zero = Mi::<M>::raw(0);
    let mut f = vec![zero; n + 1];
    for i in 1..=n {
        f[i] = Mi::<M>::new(i).pow(i as u64 - 1) * ifact[i];
    }
    let mut g: Vec<Mi<M>> = f.iter().map(|&x| -x).collect();
    g[0] = Mi::<M>::raw(1);
    let mut res: Vec<Mi<M>> = fps_log(&g).iter().map(|&x| -x).collect();
    // k = 1, 2 は閉路にならないので除く
    let ff = convolution(&f, &f);
    let inv2 = Mi::<M>::raw(2).inv();
    for i in 0..=n {
        res[i] -= f[i] + ff[i] * inv2;
        res[i] *= fact[i] * inv2;
    }
    res
}

/// ラベルつき DAG の個数。$O(N \log N)$。https://oeis.org/A003024
pub fn count_labeled_dag<M: Modulus>(n: usize) -> Vec<Mi<M>> {
    // 2^{C(n,2)} で割った「グラフ的」母関数で 1 / Σ (-1)^n x^n / (n! 2^{C(n,2)})
    let inv2 = Mi::<M>::raw(2).inv();
    let mut f = vec![Mi::<M>::raw(1); n + 1];
    let mut pw = Mi::<M>::raw(1);
    for i in 1..=n {
        f[i] = f[i - 1] * pw;
        pw *= inv2;
    }
    clg_to_egf(&mut f);
    f.iter_mut().skip(1).step_by(2).for_each(|x| *x = -*x);
    let mut f = fps_inv(&f);
    clg_from_egf(&mut f);
    let (mut c, mut pw) = (Mi::<M>::raw(1), Mi::<M>::raw(1));
    for x in f.iter_mut() {
        *x *= c;
        c *= pw;
        pw += pw;
    }
    f
}

/// 強連結なラベルつき有向グラフ(単純)の個数。$O(N \log N)$。https://oeis.org/A003030
pub fn count_labeled_strong_digraph<M: Modulus>(n: usize) -> Vec<Mi<M>> {
    let mut f = vec![Mi::<M>::raw(1); n + 1];
    let mut pw = Mi::<M>::raw(1);
    for i in 1..=n {
        f[i] = f[i - 1] * pw;
        pw += pw;
    }
    clg_to_egf(&mut f);
    let mut f = fps_inv(&f);
    // 2^{n(n-1)} を掛けて 2^{C(n,2)} で割る
    let (mut c, mut pw) = (Mi::<M>::raw(1), Mi::<M>::raw(1));
    for x in f.iter_mut() {
        *x *= c;
        c *= pw;
        pw += pw;
    }
    let mut f: Vec<Mi<M>> = fps_log(&f).iter().map(|&x| -x).collect();
    clg_from_egf(&mut f);
    f
}

/// 強連結なラベルつきトーナメントの個数。$O(N \log N)$。https://oeis.org/A054946
pub fn count_labeled_strong_tournament<M: Modulus>(n: usize) -> Vec<Mi<M>> {
    // トーナメントは強連結成分が一列に並ぶので、全体 = 1 / (1 - 強連結)
    let mut f = count_labeled_undirected::<M>(n);
    clg_to_egf(&mut f);
    let mut f: Vec<Mi<M>> = fps_inv(&f).iter().map(|&x| -x).collect();
    f[0] = Mi::<M>::raw(0);
    clg_from_egf(&mut f);
    f
}

/// n 頂点のラベルつき木で、決めた 1 頂点(根)の次数が `root_degree` であるものの個数。
/// C(n-2, d-1) (n-1)^{n-1-d}。
pub fn count_tree_by_root_degree<M: Modulus>(n: usize, root_degree: usize) -> Mi<M> {
    if root_degree == 0 || root_degree >= n {
        return Mi::<M>::raw(0);
    }
    let d = root_degree - 1;
    let (fact, ifact) = fact_table::<M>(n);
    fact[n - 2] * ifact[d] * ifact[n - 2 - d] * Mi::<M>::new(n - 1).pow((n - 2 - d) as u64)
}
// endregion

// region: CountUnlabeledTree requires=OnlineFps,Fps
/// ラベルなしの木の個数を頂点数 0..=N について(`rooted` なら根つき木)。$O(N \log^2 N)$。
/// https://oeis.org/A000081 (根つき), https://oeis.org/A000055 (根なし)
pub fn count_unlabeled_tree<M: Modulus>(n: usize, rooted: bool) -> Vec<Mi<M>> {
    // 根つき木 f について f(x) = x ∏ (1 - x^n)^{-f_n}。g = f / x の log を、f[n] が決まるたびに足していく
    let zero = Mi::<M>::raw(0);
    let mut f = vec![zero; n + 1];
    if n == 0 {
        return f;
    }
    let mut log_g = vec![zero; n];
    let (mut x1, mut x2) = (OnlineExp::<M>::new(), OnlineExpGarner::<M>::new());
    let use_ntt = ntt_info(M::VALUE).is_some();
    let (fact, ifact) = fact_table::<M>(n);
    for i in 1..=n {
        f[i] = if use_ntt {
            x1.query(log_g[i - 1])
        } else {
            x2.query(log_g[i - 1])
        };
        // -log(1 - x^i) = Σ_k x^{ik} / k
        for k in 1..=(n - 1) / i {
            log_g[i * k] += f[i] * ifact[k] * fact[k - 1];
        }
    }
    if rooted {
        return f;
    }
    // 根なし: f(x) - (f(x)^2 - f(x^2)) / 2(重心で根を決めると、辺の両側で二重に数えた分が引かれる)
    let ff = convolution(&f, &f);
    let inv2 = Mi::<M>::raw(2).inv();
    let mut ans = f.clone();
    for i in 0..=n {
        ans[i] -= inv2 * ff[i];
        if 2 * i <= n {
            ans[2 * i] += inv2 * f[i];
        }
    }
    ans
}
// endregion

// region: CountSpanningTree requires=Matrix,BlackboxLinear
// 行列木定理の余因子。sparse なら疎行列の行列式(Wiedemann)
fn cst_det<M: Modulus>(k: usize, entries: &[(usize, usize, Mi<M>)], sparse: bool) -> Mi<M> {
    if k == 0 {
        return Mi::<M>::raw(1);
    }
    if sparse {
        return blackbox_det(k, |a: Vec<Mi<M>>| {
            let mut b = vec![Mi::<M>::raw(0); k];
            for &(i, j, c) in entries {
                b[i] += a[j] * c;
            }
            b
        });
    }
    let mut mat = vec![vec![Mi::<M>::raw(0); k]; k];
    for &(i, j, c) in entries {
        mat[i][j] += c;
    }
    det(&mat)
}

/// 無向グラフの全域木の個数(行列木定理)。多重辺は別の辺として数える。
/// `sparse = false` なら $O(N^3)$、`true` なら $O(N (N + M))$(乱択)。
pub fn count_spanning_tree_undirected<M: Modulus>(n: usize, edges: &[(usize, usize)], sparse: bool) -> Mi<M> {
    if n == 0 {
        return Mi::<M>::raw(0);
    }
    // 頂点 n - 1 の行と列を除いたラプラシアン
    let one = Mi::<M>::raw(1);
    let mut ent = vec![];
    for &(a, b) in edges {
        for (i, j, c) in [(a, a, one), (b, b, one), (a, b, -one), (b, a, -one)] {
            if i < n - 1 && j < n - 1 {
                ent.push((i, j, c));
            }
        }
    }
    cst_det(n - 1, &ent, sparse)
}

/// 有向グラフで、r を根として根から葉へ向かう全域木(out-tree)の個数。
pub fn count_spanning_tree_directed<M: Modulus>(n: usize, edges: &[(usize, usize)], r: usize, sparse: bool) -> Mi<M> {
    let one = Mi::<M>::raw(1);
    let idx = |v: usize| {
        if v < r {
            Some(v)
        } else if v == r {
            None
        } else {
            Some(v - 1)
        }
    };
    let mut ent = vec![];
    for &(a, b) in edges {
        if let Some(bi) = idx(b) {
            ent.push((bi, bi, one));
            if let Some(ai) = idx(a) {
                ent.push((ai, bi, -one));
            }
        }
    }
    cst_det(n - 1, &ent, sparse)
}

/// BEST 定理。有向グラフで、決めた 1 本の辺から始めて全部の辺をちょうど 1 回ずつ通って戻る閉路(オイラー閉路)の個数。
/// 辺は区別する(`mult` で多重度を渡した場合も、多重辺を別々の辺として数える)。孤立点は無視する。
/// 根つき全域木の個数 × ∏ (outdeg(v) - 1)!。
pub fn best_theorem<M: Modulus>(n: usize, edges: &[(usize, usize)], mult: Option<&[usize]>, sparse: bool) -> Mi<M> {
    let zero = Mi::<M>::raw(0);
    let m = edges.len();
    let mult: Vec<u64> = mult.map_or(vec![1; m], |x| x.iter().map(|&c| c as u64).collect());
    assert_eq!(mult.len(), m);
    // 辺のある頂点だけに番号を付け直す
    let mut id = vec![usize::MAX; n];
    let mut k = 0;
    for (i, &(a, b)) in edges.iter().enumerate() {
        if mult[i] > 0 {
            for v in [a, b] {
                if id[v] == usize::MAX {
                    id[v] = k;
                    k += 1;
                }
            }
        }
    }
    if k == 0 {
        return zero;
    }
    let (mut indeg, mut outdeg) = (vec![0u64; k], vec![0u64; k]);
    let mut ent = vec![];
    for (i, &(a, b)) in edges.iter().enumerate() {
        if mult[i] == 0 {
            continue;
        }
        let (a, b, x) = (id[a], id[b], Mi::<M>::new(mult[i]));
        outdeg[a] += mult[i];
        indeg[b] += mult[i];
        if a < k - 1 {
            ent.push((a, a, x));
            if b < k - 1 {
                ent.push((a, b, -x));
            }
        }
    }
    if indeg != outdeg {
        return zero;
    }
    let mut d = cst_det(k - 1, &ent, sparse);
    let mx = *outdeg.iter().max().unwrap();
    let mut fact = vec![Mi::<M>::raw(1); mx as usize];
    for i in 1..mx as usize {
        fact[i] = fact[i - 1] * Mi::<M>::new(i);
    }
    for &x in &outdeg {
        d *= fact[x as usize - 1];
    }
    d
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unicyclic_tiny_n() {
        use ac_library::Mod998244353 as M;
        let v: Vec<u32> = count_labeled_unicyclic::<M>(3).iter().map(|x| x.val()).collect();
        assert_eq!(v, [0, 0, 0, 1]);
        assert_eq!(count_labeled_unicyclic::<M>(0).len(), 1);
        assert_eq!(count_labeled_unicyclic::<M>(1).len(), 2);
    }

    use crate::random::rng;
    use ac_library::{Dsu, Mod998244353, Mod1000000007};
    use std::collections::BTreeSet;

    fn connected(n: usize, adj: &[u32]) -> bool {
        if n == 0 {
            return true;
        }
        let (mut seen, mut st) = (1u32, vec![0usize]);
        while let Some(v) = st.pop() {
            let nx = adj[v] & !seen;
            seen |= nx;
            st.extend((0..n).filter(|&u| nx & (1 << u) != 0));
        }
        seen == (1 << n) - 1
    }

    // 頂点の部分集合 keep だけで連結か
    fn connected_on(n: usize, adj: &[u32], keep: u32) -> bool {
        let Some(s) = (0..n).find(|&v| keep & (1 << v) != 0) else {
            return true;
        };
        let (mut seen, mut st) = (1u32 << s, vec![s]);
        while let Some(v) = st.pop() {
            let nx = adj[v] & keep & !seen;
            seen |= nx;
            st.extend((0..n).filter(|&u| nx & (1 << u) != 0));
        }
        seen == keep
    }

    #[derive(Default, Clone)]
    struct Cnt {
        connected: u64,
        biconnected: u64,
        bridgeless: u64,
        bipartite: u64,
        bipartite_conn: u64,
        eulerian: u64,
        forest: u64,
        tree: u64,
        unicyclic: u64,
    }

    fn brute_undirected(n: usize) -> Cnt {
        let pairs: Vec<(usize, usize)> = (0..n).flat_map(|a| (a + 1..n).map(move |b| (a, b))).collect();
        let mut c = Cnt::default();
        for mask in 0..1u32 << pairs.len() {
            let mut adj = vec![0u32; n];
            let es: Vec<(usize, usize)> = pairs
                .iter()
                .enumerate()
                .filter(|&(i, _)| mask & (1 << i) != 0)
                .map(|(_, &e)| e)
                .collect();
            for &(a, b) in &es {
                adj[a] |= 1 << b;
                adj[b] |= 1 << a;
            }
            let conn = connected(n, &adj);
            let mut uf = Dsu::new(n.max(1));
            let acyclic = es.iter().all(|&(a, b)| {
                !uf.same(a, b) && {
                    uf.merge(a, b);
                    true
                }
            });
            let all = (1u32 << n) - 1;
            // 2 色に塗れるか
            let bip = (0..1u32 << n).any(|col| es.iter().all(|&(a, b)| (col & (1 << a) != 0) != (col & (1 << b) != 0)));
            c.forest += acyclic as u64;
            c.bipartite += bip as u64;
            if !conn {
                continue;
            }
            c.connected += 1;
            c.bipartite_conn += bip as u64;
            c.tree += acyclic as u64;
            c.unicyclic += (es.len() == n && n >= 3) as u64;
            c.eulerian += adj.iter().all(|a| a.count_ones() % 2 == 0) as u64;
            if n >= 2 && (0..n).all(|v| connected_on(n, &adj, all & !(1 << v))) {
                c.biconnected += 1;
            }
            let bridge = |i: usize| {
                let mut adj2 = adj.clone();
                let (a, b) = es[i];
                adj2[a] &= !(1 << b);
                adj2[b] &= !(1 << a);
                !connected(n, &adj2)
            };
            if (0..es.len()).all(|i| !bridge(i)) {
                c.bridgeless += 1;
            }
        }
        c
    }

    fn check_undirected<M: Modulus>() {
        let nmax = 6;
        let v = |f: Vec<Mi<M>>| f.iter().map(|x| x.val() as u64).collect::<Vec<_>>();
        let conn = v(count_labeled_connected::<M>(nmax));
        let bic = v(count_labeled_biconnected::<M>(nmax));
        let brl = v(count_labeled_bridgeless::<M>(nmax));
        let bip = v(count_labeled_bipartite::<M>(nmax, false));
        let bipc = v(count_labeled_bipartite::<M>(nmax, true));
        let eul = v(count_labeled_eulerian::<M>(nmax));
        let forest = v(count_labeled_forest::<M>(nmax));
        let tree = v(count_labeled_tree::<M>(nmax));
        let uni = v(count_labeled_unicyclic::<M>(nmax));
        for n in 0..=nmax {
            let c = brute_undirected(n);
            assert_eq!(
                count_labeled_undirected::<M>(n)[n].val() as u64,
                1 << (n * n.saturating_sub(1) / 2)
            );
            if n >= 1 {
                assert_eq!(conn[n], c.connected, "connected {n}");
                assert_eq!(brl[n], c.bridgeless, "bridgeless {n}");
                assert_eq!(bipc[n], c.bipartite_conn, "bipartite connected {n}");
                assert_eq!(eul[n], c.eulerian, "eulerian {n}");
                assert_eq!(tree[n], c.tree, "tree {n}");
                assert_eq!(count_labeled_bridgeless_single::<M>(n).val() as u64, c.bridgeless);
            }
            assert_eq!(bic[n], c.biconnected, "biconnected {n}");
            assert_eq!(count_labeled_biconnected_single::<M>(n).val() as u64, c.biconnected);
            assert_eq!(bip[n], c.bipartite, "bipartite {n}");
            assert_eq!(forest[n], c.forest, "forest {n}");
            assert_eq!(uni[n], c.unicyclic, "unicyclic {n}");
            // 列全体を求める関数は、N を変えても同じ値を返す
            assert_eq!(v(count_labeled_biconnected::<M>(n)), bic[..=n]);
            assert_eq!(v(count_labeled_bridgeless::<M>(n)), brl[..=n]);
            assert_eq!(v(count_labeled_unicyclic::<M>(n)), uni[..=n]);
            assert_eq!(v(count_labeled_eulerian::<M>(n)), eul[..=n]);
        }
        // 大きい N でも、単独の値と列が一致する
        for n in [30, 64, 65] {
            assert_eq!(
                count_labeled_biconnected::<M>(n)[n],
                count_labeled_biconnected_single::<M>(n)
            );
            assert_eq!(
                count_labeled_bridgeless::<M>(n)[n],
                count_labeled_bridgeless_single::<M>(n)
            );
        }
    }

    fn check_directed<M: Modulus>(nmax: usize) {
        let v = |f: Vec<Mi<M>>| f.iter().map(|x| x.val() as u64).collect::<Vec<_>>();
        let (dag, strong, tour) = (
            v(count_labeled_dag::<M>(nmax)),
            v(count_labeled_strong_digraph::<M>(nmax)),
            v(count_labeled_strong_tournament::<M>(nmax)),
        );
        for n in 0..=nmax {
            let pairs: Vec<(usize, usize)> = (0..n)
                .flat_map(|a| (0..n).filter(move |&b| a != b).map(move |b| (a, b)))
                .collect();
            let (mut c_dag, mut c_strong, mut c_tour) = (0u64, 0u64, 0u64);
            for mask in 0..1u32 << pairs.len() {
                let mut adj = vec![0u32; n];
                for (i, &(a, b)) in pairs.iter().enumerate() {
                    if mask & (1 << i) != 0 {
                        adj[a] |= 1 << b;
                    }
                }
                // 到達可能性(推移閉包)
                let mut reach: Vec<u32> = (0..n).map(|v| adj[v] | 1 << v).collect();
                for k in 0..n {
                    for i in 0..n {
                        if reach[i] & (1 << k) != 0 {
                            reach[i] |= reach[k];
                        }
                    }
                }
                let strong_conn = n >= 1 && reach.iter().all(|&r| r == (1 << n) - 1);
                let acyclic =
                    (0..n).all(|a| (0..n).all(|b| a == b || !(reach[a] & (1 << b) != 0 && reach[b] & (1 << a) != 0)));
                let is_tour = (0..n).all(|a| (a + 1..n).all(|b| (adj[a] & (1 << b) != 0) != (adj[b] & (1 << a) != 0)));
                c_dag += acyclic as u64;
                c_strong += strong_conn as u64;
                c_tour += (strong_conn && is_tour) as u64;
            }
            assert_eq!(dag[n], c_dag, "dag {n}");
            if n >= 1 {
                assert_eq!(strong[n], c_strong, "strong {n}");
                assert_eq!(tour[n], c_tour, "tournament {n}");
            }
        }
    }

    // Prüfer 列を全部回してラベルつき木を列挙する
    fn all_labeled_trees(n: usize) -> Vec<Vec<(usize, usize)>> {
        if n == 1 {
            return vec![vec![]];
        }
        if n == 2 {
            return vec![vec![(0, 1)]];
        }
        (0..n.pow(n as u32 - 2))
            .map(|code| {
                let mut seq: Vec<usize> = (0..n - 2).map(|i| code / n.pow(i as u32) % n).collect();
                seq.push(n - 1);
                crate::graph::misc::from_prufer_code(&seq)
            })
            .collect()
    }

    // 根つき木の正規形(子の正規形をソートしてつなぐ)
    fn canon(adj: &[Vec<usize>], v: usize, p: usize) -> String {
        let mut cs: Vec<String> = adj[v].iter().filter(|&&u| u != p).map(|&u| canon(adj, u, v)).collect();
        cs.sort();
        format!("({})", cs.concat())
    }

    fn check_trees<M: Modulus>() {
        let nmax = 7;
        let rooted = count_unlabeled_tree::<M>(nmax, true);
        let unrooted = count_unlabeled_tree::<M>(nmax, false);
        assert_eq!((rooted[0].val(), unrooted[0].val()), (0, 0));
        for n in 1..=nmax {
            let trees = all_labeled_trees(n);
            assert_eq!(trees.len() as u32, count_labeled_tree::<M>(n)[n].val());
            let (mut r_set, mut u_set) = (BTreeSet::new(), BTreeSet::new());
            let mut by_deg = vec![0u32; n + 1];
            for t in &trees {
                let mut adj = vec![vec![]; n];
                for &(a, b) in t {
                    adj[a].push(b);
                    adj[b].push(a);
                }
                by_deg[adj[0].len()] += 1;
                let forms: Vec<String> = (0..n).map(|r| canon(&adj, r, usize::MAX)).collect();
                r_set.extend(forms.iter().cloned());
                u_set.insert(forms.into_iter().min().unwrap());
            }
            assert_eq!(rooted[n].val() as usize, r_set.len(), "rooted {n}");
            assert_eq!(unrooted[n].val() as usize, u_set.len(), "unrooted {n}");
            for d in 0..=n {
                assert_eq!(
                    count_tree_by_root_degree::<M>(n, d).val(),
                    if n == 1 { 0 } else { by_deg[d] },
                    "n = {n}, d = {d}"
                );
            }
        }
        // N を変えても同じ列
        let big = count_unlabeled_tree::<M>(40, false);
        assert_eq!(big[..=nmax], unrooted[..]);
    }

    fn check_matrix_tree<M: Modulus>() {
        for it in 0..300 {
            let n = 1 + it % 6;
            let m = rng(9) as usize;
            let edges: Vec<(usize, usize)> = (0..m)
                .map(|_| (rng(n as u64) as usize, rng(n as u64) as usize))
                .collect();
            // 辺の部分集合を全部試す
            let (mut und, mut dir) = (0u32, vec![0u32; n]);
            for mask in 0..1u32 << m {
                if mask.count_ones() as usize != n - 1 {
                    continue;
                }
                let sel: Vec<(usize, usize)> = (0..m).filter(|i| mask & (1 << i) != 0).map(|i| edges[i]).collect();
                let mut uf = Dsu::new(n);
                if !sel.iter().all(|&(a, b)| {
                    !uf.same(a, b) && {
                        uf.merge(a, b);
                        true
                    }
                }) {
                    continue;
                }
                und += 1;
                // 木になっていて、根以外の入次数がちょうど 1 なら out-tree
                let mut indeg = vec![0; n];
                sel.iter().for_each(|&(_, b)| indeg[b] += 1);
                for r in 0..n {
                    if (0..n).all(|v| indeg[v] == (v != r) as usize) {
                        dir[r] += 1;
                    }
                }
            }
            for sparse in [false, true] {
                assert_eq!(count_spanning_tree_undirected::<M>(n, &edges, sparse).val(), und);
                for r in 0..n {
                    assert_eq!(
                        count_spanning_tree_directed::<M>(n, &edges, r, sparse).val(),
                        dir[r],
                        "{edges:?} r = {r}"
                    );
                }
            }
        }
        for it in 0..300 {
            let n = 1 + it % 5;
            let m = rng(7) as usize;
            let mut edges: Vec<(usize, usize)> = (0..m)
                .map(|_| (rng(n as u64) as usize, rng(n as u64) as usize))
                .collect();
            if it % 2 == 0 && m >= 2 {
                // オイラー閉路ができやすいよう、閉路の形にする
                for i in 0..m {
                    edges[i].0 = edges[(i + m - 1) % m].1;
                }
            }
            let mult: Vec<usize> = (0..m).map(|_| rng(3) as usize).collect();
            for use_mult in [false, true] {
                // 多重度のぶんだけ辺を複製して、最初の辺から始まるオイラー閉路を全探索
                let es: Vec<(usize, usize)> = edges
                    .iter()
                    .enumerate()
                    .flat_map(|(i, &e)| std::iter::repeat_n(e, if use_mult { mult[i] } else { 1 }))
                    .collect();
                fn dfs(es: &[(usize, usize)], used: u32, at: usize, start: usize) -> u32 {
                    if used == (1 << es.len()) - 1 {
                        return (at == start) as u32;
                    }
                    (0..es.len())
                        .filter(|&i| used & (1 << i) == 0 && es[i].0 == at)
                        .map(|i| dfs(es, used | 1 << i, es[i].1, start))
                        .sum()
                }
                let want = if es.is_empty() {
                    0
                } else {
                    dfs(&es, 1, es[0].1, es[0].0)
                };
                for sparse in [false, true] {
                    let got = best_theorem::<M>(n, &edges, use_mult.then_some(&mult[..]), sparse);
                    assert_eq!(got.val(), want, "{edges:?} {mult:?} {use_mult}");
                }
            }
        }
    }

    #[test]
    fn labeled_graphs() {
        check_undirected::<Mod998244353>();
        check_undirected::<Mod1000000007>();
        check_directed::<Mod998244353>(5);
        check_directed::<Mod1000000007>(4);
    }

    #[test]
    fn trees_and_matrix_tree() {
        check_trees::<Mod998244353>();
        check_trees::<Mod1000000007>();
        check_matrix_tree::<Mod998244353>();
        check_matrix_tree::<Mod1000000007>();
    }
}
