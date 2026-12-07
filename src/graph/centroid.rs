//! 移植元: https://maspypy.github.io/library/graph/centroid_decomposition.hpp

use crate::graph::base::Graph;

// region: CentroidDecomposition requires=Graph
// 部分木は「頂点を BFS 順に 0..n と付け直し、par[i] < i(i >= 1)」の親配列で持つ。
// 根は 0 で、par[0] は使わない(0 を入れておく)。vs[i] が元の頂点番号。
// 重心は「後ろから部分木の大きさを足していき、初めて半分以上になった頂点」。

fn find_centroid(par: &[usize]) -> (usize, Vec<usize>) {
    let n = par.len();
    let mut sz = vec![1; n];
    for i in (0..n).rev() {
        if sz[i] >= n.div_ceil(2) {
            return (i, sz);
        }
        sz[par[i]] += sz[i];
    }
    unreachable!()
}

fn cd0(par: &[usize], vs: &[usize], f: &mut impl FnMut(&[usize], &[usize], &[usize])) {
    let n = par.len();
    let (c, _) = find_centroid(par);
    // 色: 重心が 0、重心の子の部分木ごとに 1, 2, ...、重心の親側が最後の色
    let mut color = vec![0; n];
    let mut v_list = vec![c];
    let mut nc = 1;
    for v in 1..n {
        if par[v] == c {
            v_list.push(v);
            color[v] = nc;
            nc += 1;
        }
    }
    if c > 0 {
        let mut a = par[c];
        loop {
            color[a] = nc;
            v_list.push(a);
            if a == 0 {
                break;
            }
            a = par[a];
        }
        nc += 1;
    }
    for i in 0..n {
        if i != c && color[i] == 0 {
            color[i] = color[par[i]];
            v_list.push(i);
        }
    }
    let mut indptr = vec![0; nc + 1];
    for i in 0..n {
        indptr[1 + color[i]] += 1;
    }
    for i in 0..nc {
        indptr[i + 1] += indptr[i];
    }
    let mut counter = indptr.clone();
    let mut ord = vec![0; n];
    for &v in &v_list {
        ord[counter[color[v]]] = v;
        counter[color[v]] += 1;
    }
    let mut new_idx = vec![0; n];
    for i in 0..n {
        new_idx[ord[i]] = i;
    }
    let mut name = vec![0; n];
    for i in 0..n {
        name[new_idx[i]] = vs[i];
    }
    let mut np = vec![0; n];
    for i in 1..n {
        let (a, b) = (new_idx[i], new_idx[par[i]]);
        np[a.max(b)] = a.min(b);
    }
    f(&np, &name, &indptr);
    for k in 1..nc {
        let (l, r) = (indptr[k], indptr[k + 1]);
        let par1: Vec<usize> = (l..r).map(|i| np[i].saturating_sub(l)).collect();
        cd0(&par1, &name[l..r], f);
    }
}

/// 重心で 2 色に分ける準備(1/3 重心分解)。重心の子の部分木を、合計が (n-1)/2 以下になるまで色 0 に入れ、
/// 残りを色 1 にする。どちらも (n-1)/3 以上 2(n-1)/3 以下になる。
/// 返り値: (新しい番号 ord, 色, n0)。新しい番号は 重心 0、色 0 が 1..=n0、色 1 がその後。
fn split2(par: &[usize]) -> (Vec<usize>, Vec<i8>, usize) {
    let n = par.len();
    let (c, sz) = find_centroid(par);
    let mut color = vec![-1i8; n];
    let mut ord = vec![usize::MAX; n];
    ord[c] = 0;
    let (mut take, mut p) = (0, 1);
    for v in 1..n {
        if par[v] == c && take + sz[v] <= (n - 1) / 2 {
            color[v] = 0;
            ord[v] = p;
            p += 1;
            take += sz[v];
        }
    }
    for i in 1..n {
        if color[par[i]] == 0 {
            color[i] = 0;
            ord[i] = p;
            p += 1;
        }
    }
    let n0 = p - 1;
    if c > 0 {
        let mut a = par[c];
        loop {
            color[a] = 1;
            ord[a] = p;
            p += 1;
            if a == 0 {
                break;
            }
            a = par[a];
        }
    }
    for i in 0..n {
        if i != c && color[i] == -1 {
            color[i] = 1;
            ord[i] = p;
            p += 1;
        }
    }
    (ord, color, n0)
}

/// split2 の番号で、全体・色 0 側・色 1 側(どちらも重心つき)の親配列と対応表を作る。
fn rebuild<T: Copy + Default>(
    par: &[usize],
    vs: &[T],
    ord: &[usize],
    color: &[i8],
    n0: usize,
) -> ([Vec<usize>; 3], [Vec<T>; 3]) {
    let n = par.len();
    let n1 = n - 1 - n0;
    let (mut par0, mut par1, mut par2) = (vec![0; n0 + 1], vec![0; n1 + 1], vec![0; n]);
    let (mut v0, mut v1, mut v2) = (
        vec![T::default(); n0 + 1],
        vec![T::default(); n1 + 1],
        vec![T::default(); n],
    );
    for v in 0..n {
        let i = ord[v];
        v2[i] = vs[v];
        if color[v] != 1 {
            v0[i] = vs[v];
        }
        if color[v] != 0 {
            v1[i.saturating_sub(n0)] = vs[v];
        }
    }
    for v in 1..n {
        let (a, b) = (ord[v].min(ord[par[v]]), ord[v].max(ord[par[v]]));
        par2[b] = a;
        if color[v] != 1 && color[par[v]] != 1 {
            par0[b] = a;
        }
        if color[v] != 0 && color[par[v]] != 0 {
            par1[b.saturating_sub(n0)] = a.saturating_sub(n0);
        }
    }
    ([par0, par1, par2], [v0, v1, v2])
}

fn cd1(par: &[usize], vs: &[usize], f: &mut impl FnMut(&[usize], &[usize], usize, usize, usize, usize)) {
    let n = par.len();
    if n == 2 {
        f(&[0, 0], vs, 0, 1, 1, 2);
        return;
    }
    let (ord, color, n0) = split2(par);
    let ([par0, par1, par2], [v0, v1, v2]) = rebuild(par, vs, &ord, &color, n0);
    f(&par2, &v2, 1, 1 + n0, 1 + n0, n);
    cd1(&par0, &v0, f);
    cd1(&par1, &v1, f);
}

fn cd2(par: &[usize], vs: &[usize], real: &[bool], f: &mut impl FnMut(&[usize], &[usize], &[i8])) {
    let n = par.len();
    if n == 2 {
        if real[0] && real[1] {
            f(par, vs, &[0, 1]);
        }
        return;
    }
    let (ord, color, n0) = split2(par);
    let ([par0, par1, par2], [v0, v1, v2]) = rebuild(par, vs, &ord, &color, n0);
    let (_, [mut rea0, mut rea1, rea2]) = rebuild(par, real, &ord, &color, n0);
    let mut col: Vec<i8> = (0..n)
        .map(|i| {
            if i >= 1 && rea2[i] {
                if i <= n0 { 0 } else { 1 }
            } else {
                -1
            }
        })
        .collect();
    if rea2[0] {
        // 重心は色 2。以後は仮の頂点として両側に残す
        col[0] = 2;
        rea0[0] = false;
        rea1[0] = false;
    }
    f(&par2, &v2, &col);
    cd2(&par0, &v0, &rea0, f);
    cd2(&par1, &v1, &rea1, f);
}

/// 木を BFS 順に付け直した (親配列, 元の頂点番号)
fn bfs_tree<T: Copy>(g: &Graph<T, false>) -> (Vec<usize>, Vec<usize>) {
    let n = g.n();
    let mut vs = Vec::with_capacity(n);
    let mut par = vec![usize::MAX; n];
    vs.push(0);
    let mut l = 0;
    while l < vs.len() {
        let v = vs[l];
        l += 1;
        for e in &g[v] {
            if e.to != par[v] {
                par[e.to] = v;
                vs.push(e.to);
            }
        }
    }
    assert_eq!(vs.len(), n, "木であること");
    let mut new_idx = vec![0; n];
    vs.iter().enumerate().for_each(|(i, &v)| new_idx[v] = i);
    let np: Vec<usize> = (0..n).map(|i| if i == 0 { 0 } else { new_idx[par[vs[i]]] }).collect();
    (np, vs)
}

/// 重心分解(頂点で分ける版)。各成分について `f(par, vs, indptr)` を呼ぶ。
/// - 成分の頂点を付け直した番号 0..n で、`vs[i]` が元の頂点、`par[i]`(i >= 1)が親(par[i] < i)。0 が重心
/// - 番号 [indptr[k], indptr[k+1]) が、重心を除いたときの k 番目の部分木(k = 0 は重心だけ)
/// 異なる部分木(と重心)にまたがる頂点の組が、全体でちょうど1回ずつ現れる。
pub fn centroid_decomposition_0<T: Copy>(g: &Graph<T, false>, mut f: impl FnMut(&[usize], &[usize], &[usize])) {
    let (par, vs) = bfs_tree(g);
    cd0(&par, &vs, &mut f);
}

/// 1/3 重心分解。`f(par, vs, l1, r1, l2, r2)` を呼ぶ。番号 [l1, r1) が色 1、[l2, r2) が色 2 で、
/// 「色 1 の頂点と色 2 の頂点の組」が、長さ 1 以上のパス全体をちょうど1回ずつ覆う。
/// 重心 0 は両側の再帰に残るので、分割が常に 2 つで済む(畳み込みを2色の1回にできる)。
pub fn centroid_decomposition_1<T: Copy>(
    g: &Graph<T, false>,
    mut f: impl FnMut(&[usize], &[usize], usize, usize, usize, usize),
) {
    if g.n() == 1 {
        return;
    }
    let (par, vs) = bfs_tree(g);
    cd1(&par, &vs, &mut f);
}

/// 1/3 重心分解で、重心を「仮の頂点」として残す版。`f(par, vs, color)` を呼ぶ。
/// color は -1(仮の頂点)、0 / 1(2つの側)、2(重心。本物のときだけ)。
/// 色が異なる本物の頂点の組(0-1、2-0、2-1)が、頂点の組全体をちょうど1回ずつ覆う。
pub fn centroid_decomposition_2<T: Copy>(g: &Graph<T, false>, mut f: impl FnMut(&[usize], &[usize], &[i8])) {
    if g.n() == 1 {
        return;
    }
    let (par, vs) = bfs_tree(g);
    cd2(&par, &vs, &vec![true; g.n()], &mut f);
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::tree::Tree;
    use crate::random::rng;

    /// 付け直した木での 2 点間距離
    fn local_dist(par: &[usize], mut a: usize, mut b: usize) -> usize {
        let mut d = 0;
        while a != b {
            if a < b {
                std::mem::swap(&mut a, &mut b);
            }
            a = par[a];
            d += 1;
        }
        d
    }

    #[test]
    fn naive() {
        for it in 0..300 {
            let n = 1 + rng(if it < 250 { 25 } else { 300 }) as usize;
            let mut g = Graph::<i64, false>::new(n);
            for v in 1..n {
                // 半分はパスに近い木にして深い再帰も試す
                let p = if rng(2) == 0 { v - 1 } else { rng(v as u64) as usize };
                g.add(p, v, 1);
            }
            g.build();
            let tree = Tree::new(&g, 0);
            let mut cnt = vec![vec![0u8; n]; n];
            let hit = |cnt: &mut Vec<Vec<u8>>, par: &[usize], vs: &[usize], a: usize, b: usize| {
                assert_eq!(local_dist(par, a, b), tree.dist(vs[a], vs[b]));
                cnt[vs[a].min(vs[b])][vs[a].max(vs[b])] += 1;
            };
            let all_once = |cnt: &Vec<Vec<u8>>| (0..n).all(|a| (a + 1..n).all(|b| cnt[a][b] == 1));

            let mut total = 0;
            centroid_decomposition_0(&g, |par, vs, indptr| {
                total += vs.len();
                assert!(indptr[1] == 1 && (1..par.len()).all(|i| par[i] < i));
                // 重心を除いた各部分木は半分以下
                assert!(indptr.windows(2).skip(1).all(|w| (w[1] - w[0]) * 2 <= vs.len()));
                for k in 0..indptr.len() - 1 {
                    for a in indptr[k]..indptr[k + 1] {
                        for b in indptr[k + 1]..vs.len() {
                            hit(&mut cnt, par, vs, a, b);
                        }
                    }
                }
            });
            assert!(all_once(&cnt));
            // 各頂点は O(log n) 個の成分にしか入らない
            assert!(total <= n * (n.ilog2() as usize + 1));

            cnt = vec![vec![0u8; n]; n];
            centroid_decomposition_1(&g, |par, vs, l1, r1, l2, r2| {
                assert!(r1 == l2 && r2 == vs.len() && (l1 == 1 || vs.len() == 2));
                for a in l1..r1 {
                    for b in l2..r2 {
                        hit(&mut cnt, par, vs, a, b);
                    }
                }
            });
            assert!(n == 1 || all_once(&cnt));

            cnt = vec![vec![0u8; n]; n];
            centroid_decomposition_2(&g, |par, vs, color| {
                for a in 0..vs.len() {
                    for b in a + 1..vs.len() {
                        if color[a] >= 0 && color[b] >= 0 && color[a] != color[b] {
                            hit(&mut cnt, par, vs, a, b);
                        }
                    }
                }
            });
            assert!(n == 1 || all_once(&cnt));
        }
    }
}
