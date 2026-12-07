//! 移植元: https://maspypy.github.io/library/random/ の
//! shuffle, hash_pair, hash_vector, random_bracket, random_graph, random_matrix, random_monge, random_real

use crate::linalg::matrix::{det, matrix_mul};
use crate::modint::modint61::ModInt61;
use crate::random::{rng, rng_64};
use ac_library::{Dsu, Modulus, StaticModInt};
use std::cell::RefCell;
use std::collections::BTreeSet;

// region: Shuffle requires=Rng
/// 一様にシャッフルする(Fisher–Yates)。
pub fn shuffle<T>(a: &mut [T]) {
    for i in 0..a.len() {
        let j = rng(i as u64 + 1) as usize;
        a.swap(i, j);
    }
}

/// [a, b) の一様な実数。
pub fn random_real(a: f64, b: f64) -> f64 {
    a + (b - a) * (rng(1 << 30) as f64 / (1u64 << 30) as f64)
}
// endregion

// region: HashVector requires=Rng,ModInt61
thread_local! {
    static HASH_PAIR_BASE: u64 = rng_64() | 1;
    static HASH_VECTOR_BASE: RefCell<Vec<ModInt61>> = const { RefCell::new(Vec::new()) };
}

/// 2 つ組のハッシュ(実行ごとに変わる基数を掛けて足す)。
pub fn hash_pair(x: (u64, u64)) -> u64 {
    HASH_PAIR_BASE.with(|b| b.wrapping_mul(x.0).wrapping_add(x.1))
}

/// 列のハッシュ(位置ごとの乱数との内積 mod 2^61 - 1)。長さが違えば別の値になる。
/// 位置ごとに独立な乱数を掛けるので、多重集合のハッシュと違い順序も区別する。
pub fn hash_vector(x: &[u64]) -> u64 {
    let n = x.len();
    HASH_VECTOR_BASE.with_borrow_mut(|base| {
        while base.len() <= n {
            base.push(ModInt61::new(rng(ModInt61::MOD)));
        }
        let mut h = base[n];
        for i in 0..n {
            h += base[i] * ModInt61::new(x[i] % ModInt61::MOD);
        }
        h.val()
    })
}
// endregion

// region: RandomGraph requires=Shuffle
/// 長さ 2N + 1 の ±1 の列で、どの接頭辞の和も正になるものを一様に作る(+1 が N + 1 個)。
/// 先頭の +1 を除くと、一様ランダムな釣り合った括弧列(Dyck 路)になる。cycle lemma による。
pub fn random_bracket(n: usize) -> Vec<i64> {
    let mut a = vec![1; 2 * n + 1];
    a[n + 1..].fill(-1);
    shuffle(&mut a);
    let mut b = vec![0; 2 * n + 2];
    for i in 0..2 * n + 1 {
        b[i + 1] = b[i] + a[i];
    }
    let mut k = 0;
    for i in 0..2 * n + 1 {
        if b[k] >= b[i] {
            k = i;
        }
    }
    a.rotate_left(k);
    a
}

/// 辺の順番と頂点の番号をランダムに付け替える。
pub fn random_relabel(n: usize, g: &mut [(usize, usize)]) {
    shuffle(g);
    let mut a: Vec<usize> = (0..n).collect();
    shuffle(&mut a);
    for e in g.iter_mut() {
        *e = (a[e.0], a[e.1]);
    }
}

fn random_edges(n: usize, directed: bool, simple: bool) -> Vec<(usize, usize)> {
    let mut cand = vec![];
    for a in 0..n {
        for b in 0..n {
            if (simple && a == b) || (!directed && a > b) {
                continue;
            }
            cand.push((a, b));
        }
    }
    let m = rng(cand.len() as u64 + 1) as usize;
    let mut used = BTreeSet::new();
    let mut g = vec![];
    while g.len() < m {
        let i = rng(cand.len() as u64) as usize;
        if simple && !used.insert(i) {
            continue;
        }
        g.push(cand[i]);
    }
    g
}

/// n 頂点のランダムなグラフ(辺の一覧)。`simple` なら自己ループ・多重辺なし。小さい n のテスト用。
pub fn random_graph(n: usize, directed: bool, simple: bool) -> Vec<(usize, usize)> {
    let mut g = random_edges(n, directed, simple);
    random_relabel(n, &mut g);
    g
}

/// 連結な(有向なら弱連結な)ランダムなグラフ。連結になるまで引き直す。n >= 1。
pub fn random_connected_graph(n: usize, directed: bool, simple: bool) -> Vec<(usize, usize)> {
    assert!(n >= 1);
    loop {
        let mut g = random_edges(n, directed, simple);
        let mut uf = Dsu::new(n);
        let merged = g
            .iter()
            .filter(|&&(a, b)| {
                let is_new = !uf.same(a, b);
                uf.merge(a, b);
                is_new
            })
            .count();
        if merged + 1 == n {
            random_relabel(n, &mut g);
            return g;
        }
    }
}

/// ランダムな木(頂点 i の親を 0..i から選び、番号を付け替える)。
pub fn random_tree(n: usize) -> Vec<(usize, usize)> {
    let mut g: Vec<(usize, usize)> = (1..n).map(|i| (rng(i as u64) as usize, i)).collect();
    random_relabel(n, &mut g);
    g
}

/// ランダムなカクタス。`edge = true`: どの辺も高々 1 つの閉路に含まれる(閉路どうしは関節点を共有してよい)。
/// `edge = false`: どの頂点も高々 1 つの閉路に含まれる(閉路どうしは橋でつながる)。
pub fn random_cactus(n_all: usize, edge: bool) -> Vec<(usize, usize)> {
    let pick = |v: &[usize]| v[rng(v.len() as u64) as usize];
    let blocks = |s: &[usize]| -> Vec<Vec<usize>> {
        let mut p = 0;
        s.iter()
            .map(|&k| {
                p += k;
                (p - k..p).collect()
            })
            .collect()
    };
    if !edge {
        // 頂点を、大きさ 1 または 3 以上の組に分ける
        let n = 1 + rng(n_all as u64) as usize;
        let mut s = vec![1usize; n];
        let mut rest = n_all - n;
        while rest > 0 {
            let k = rng(n as u64) as usize;
            if s[k] == 1 {
                if rest == 1 {
                    s.push(1);
                    rest = 0;
                } else {
                    s[k] += 2;
                    rest -= 2;
                }
            } else {
                s[k] += 1;
                rest -= 1;
            }
        }
        let a = blocks(&s);
        let mut g = vec![];
        for v in &a {
            if v.len() > 1 {
                for k in 0..v.len() {
                    g.push((v[k], v[(k + 1) % v.len()]));
                }
            }
        }
        for (c1, c2) in random_tree(a.len()) {
            g.push((pick(&a[c1]), pick(&a[c2])));
        }
        random_relabel(n_all, &mut g);
        return g;
    }
    if n_all <= 1 {
        return vec![];
    }
    // 大きさ 2 以上のブロックを木の形に、頂点を 1 つずつ貼り合わせる
    let n = 1 + rng(n_all as u64 - 1) as usize;
    let mut s = vec![2usize; n];
    for _ in 0..n_all - 1 - n {
        s[rng(n as u64) as usize] += 1;
    }
    let mut a = blocks(&s);
    let p = n_all + n - 1;
    let mut uf = Dsu::new(p);
    for (c1, c2) in random_tree(n) {
        uf.merge(pick(&a[c1]), pick(&a[c2]));
    }
    let mut new_idx = vec![0; p];
    let mut x = 0;
    for i in 0..p {
        if uf.leader(i) == i {
            new_idx[i] = x;
            x += 1;
        }
    }
    debug_assert_eq!(x, n_all);
    let mut g = vec![];
    for v in a.iter_mut() {
        v.iter_mut().for_each(|t| *t = new_idx[uf.leader(*t)]);
        if v.len() == 2 {
            g.push((v[0], v[1]));
        } else {
            for k in 0..v.len() {
                g.push((v[k], v[(k + 1) % v.len()]));
            }
        }
    }
    random_relabel(n_all, &mut g);
    g
}

/// ランダムな二分木の (左の子, 右の子)。根は 0 で、子の番号は親より大きい。
/// `can_1 = false` なら子の数は 0 か 2(n は奇数)、`true` なら 1 も許す。
pub fn random_binary_tree(n: usize, can_1: bool) -> (Vec<Option<usize>>, Vec<Option<usize>>) {
    let (mut lch, mut rch) = (vec![None; n], vec![None; n]);
    if can_1 {
        // 空いている (親, 左右) の枠を一様に選ぶ
        let mut s = vec![(0, false), (0, true)];
        for v in 1..n {
            let k = rng(s.len() as u64) as usize;
            let (r, right) = s.swap_remove(k);
            if right {
                rch[r] = Some(v);
            } else {
                lch[r] = Some(v);
            }
            s.push((v, false));
            s.push((v, true));
        }
        return (lch, rch);
    }
    assert!(n % 2 == 1);
    let mut s: Vec<usize> = (n / 2..n).collect();
    let mut nxt = n / 2;
    while s.len() >= 2 {
        shuffle(&mut s);
        let (a, b) = (s.pop().unwrap(), s.pop().unwrap());
        nxt -= 1;
        lch[nxt] = Some(a);
        rch[nxt] = Some(b);
        s.push(nxt);
    }
    (lch, rch)
}

/// ランダムな外平面グラフ(n >= 3、2 連結)。長さ n の閉路に、交差しない対角線を足す。
pub fn random_outerplanar(n: usize) -> Vec<(usize, usize)> {
    assert!(n >= 3);
    let mut e: Vec<(usize, usize)> = vec![];
    for _ in 0..rng(n as u64 - 2) {
        let (a, b) = (rng(n as u64) as usize, rng(n as u64) as usize);
        if a == b {
            continue;
        }
        let (a, b) = (a.min(b), a.max(b));
        if b == a + 1 || b == a + n - 1 {
            continue;
        }
        let ok = e.iter().all(|&(c, d)| {
            if (a, b) == (c, d) {
                return false;
            }
            if a == c || a == d || b == c || b == d {
                return true;
            }
            !((a < c && c < b && b < d) || (c < a && a < d && d < b))
        });
        if ok {
            e.push((a, b));
        }
    }
    let mut label: Vec<usize> = (0..n).collect();
    shuffle(&mut label);
    e.extend((0..n).map(|i| (i, (i + 1) % n)));
    for x in e.iter_mut() {
        *x = (label[x.0], label[x.1]);
        if rng(2) == 1 {
            *x = (x.1, x.0);
        }
    }
    shuffle(&mut e);
    e
}
// endregion

// region: RandomMatrix requires=Rng,Matrix
/// 階数がちょうど rk の n×m のランダムな行列(正則な L, R で階数 rk の対角行列を挟む)。
pub fn random_matrix<M: Modulus>(n: usize, m: usize, rk: usize) -> Vec<Vec<StaticModInt<M>>> {
    assert!(rk <= n.min(m));
    let zero = StaticModInt::<M>::raw(0);
    if n == 0 || m == 0 {
        return vec![vec![]; n];
    }
    let regular = |k: usize| loop {
        let a: Vec<Vec<StaticModInt<M>>> = (0..k)
            .map(|_| (0..k).map(|_| StaticModInt::new(rng(M::VALUE as u64))).collect())
            .collect();
        if det(&a) != zero {
            return a;
        }
    };
    if n == m && m == rk {
        return regular(n);
    }
    let mut a = vec![vec![zero; m]; n];
    for (i, row) in a.iter_mut().enumerate().take(rk) {
        row[i] = StaticModInt::raw(1);
    }
    matrix_mul(&matrix_mul(&regular(n), &a), &regular(m))
}

/// ランダムな Monge 行列(i1 < i2, j1 < j2 で A[i1][j1] + A[i2][j2] <= A[i1][j2] + A[i2][j1])。
pub fn random_monge_matrix(h: usize, w: usize) -> Vec<Vec<i64>> {
    const LIM: u64 = 10;
    let signed = |r: u64| rng(2 * r + 1) as i64 - r as i64;
    let mut a = vec![vec![0i64; w]; h];
    // 非負の「密度」の 2 次元累積和の符号を反転し、行・列ごとの定数を足す
    for i in 0..h {
        for j in 0..w {
            let mut x = rng(LIM + 1) as i64;
            if i > 0 {
                x += a[i - 1][j];
            }
            if j > 0 {
                x += a[i][j - 1];
            }
            if i > 0 && j > 0 {
                x -= a[i - 1][j - 1];
            }
            a[i][j] = x;
        }
    }
    let row: Vec<i64> = (0..h).map(|_| signed(LIM * w as u64)).collect();
    let col: Vec<i64> = (0..w).map(|_| signed(LIM * h as u64)).collect();
    for i in 0..h {
        for j in 0..w {
            a[i][j] = -a[i][j] + row[i] + col[j];
        }
    }
    a
}
// endregion

// region: RandomUtil requires=Shuffle,HashVector
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::matrix::matrix_rank;
    use ac_library::Mod998244353;

    fn connected(n: usize, g: &[(usize, usize)]) -> bool {
        let mut uf = Dsu::new(n.max(1));
        g.iter().for_each(|&(a, b)| {
            uf.merge(a, b);
        });
        n == 0 || uf.size(0) == n
    }

    #[test]
    fn basics() {
        let mut cnt = [0; 6];
        for _ in 0..6000 {
            let mut a = [0, 1, 2];
            shuffle(&mut a);
            cnt[a[0] * 2 + (a[1] > a[2]) as usize] += 1;
            let x = random_real(-2.0, 3.0);
            assert!((-2.0..3.0).contains(&x));
        }
        // 6 通りがほぼ均等
        assert!(cnt.iter().all(|&c| (800..1200).contains(&c)), "{cnt:?}");
        assert_eq!(hash_vector(&[1, 2, 3]), hash_vector(&[1, 2, 3]));
        assert_ne!(hash_vector(&[1, 2, 3]), hash_vector(&[3, 2, 1]));
        assert_ne!(hash_vector(&[0]), hash_vector(&[0, 0]));
        assert_ne!(hash_vector(&[]), hash_vector(&[0]));
        assert_eq!(hash_pair((3, 4)), hash_pair((3, 4)));
        assert_ne!(hash_pair((3, 4)), hash_pair((4, 3)));
        for n in 0..30 {
            let a = random_bracket(n);
            assert_eq!(a.len(), 2 * n + 1);
            let mut s = 0;
            for &x in &a {
                s += x;
                assert!(s > 0);
            }
            assert_eq!(s, 1);
        }
        // n = 2 の括弧列 2 通りが両方出る
        let mut seen = BTreeSet::new();
        for _ in 0..200 {
            seen.insert(random_bracket(2));
        }
        assert_eq!(seen.len(), 2);
    }

    #[test]
    fn graphs() {
        for it in 0..300 {
            let n = it % 8;
            for directed in [false, true] {
                for simple in [false, true] {
                    let g = random_graph(n, directed, simple);
                    assert!(g.iter().all(|&(a, b)| a < n && b < n));
                    if simple {
                        assert!(g.iter().all(|&(a, b)| a != b));
                        let keys: BTreeSet<(usize, usize)> = g
                            .iter()
                            .map(|&(a, b)| if directed { (a, b) } else { (a.min(b), a.max(b)) })
                            .collect();
                        assert_eq!(keys.len(), g.len());
                    }
                    if n >= 1 {
                        let g = random_connected_graph(n, directed, simple);
                        assert!(connected(n, &g));
                    }
                }
            }
            let t = random_tree(n);
            assert_eq!(t.len(), n.saturating_sub(1));
            assert!(connected(n, &t));
        }
    }

    // 全域木を取り、木にない辺ごとに木の上の道の辺を数える。どの木の辺も高々 1 回なら、閉路どうしが辺を共有しない
    fn cover_counts(n: usize, g: &[(usize, usize)]) -> Vec<usize> {
        let mut adj = vec![vec![]; n];
        for (i, &(a, b)) in g.iter().enumerate() {
            adj[a].push((b, i));
            adj[b].push((a, i));
        }
        let (mut par, mut dep) = (vec![usize::MAX; n], vec![usize::MAX; n]);
        let mut tree_edge = vec![false; g.len()];
        dep[0] = 0;
        let mut st = vec![0];
        while let Some(v) = st.pop() {
            for &(u, i) in &adj[v] {
                if dep[u] == usize::MAX {
                    dep[u] = dep[v] + 1;
                    par[u] = v;
                    tree_edge[i] = true;
                    st.push(u);
                }
            }
        }
        // cover[v]: 辺 (v, par[v]) を通る回数
        let mut cover = vec![0; n];
        for (i, &(a, b)) in g.iter().enumerate() {
            if tree_edge[i] {
                continue;
            }
            let (mut a, mut b) = (a, b);
            while a != b {
                if dep[a] < dep[b] {
                    std::mem::swap(&mut a, &mut b);
                }
                cover[a] += 1;
                a = par[a];
            }
        }
        cover
    }

    #[test]
    fn cactus_and_others() {
        for it in 0..400 {
            let n = 1 + it % 12;
            let g = random_cactus(n, true);
            assert!(connected(n, &g));
            let keys: BTreeSet<(usize, usize)> = g.iter().map(|&(a, b)| (a.min(b), a.max(b))).collect();
            assert!(keys.len() == g.len() && g.iter().all(|&(a, b)| a != b));
            let cover = cover_counts(n, &g);
            assert!(cover.iter().all(|&c| c <= 1), "edge cactus");

            let g = random_cactus(n, false);
            assert!(connected(n, &g));
            let keys: BTreeSet<(usize, usize)> = g.iter().map(|&(a, b)| (a.min(b), a.max(b))).collect();
            assert!(keys.len() == g.len() && g.iter().all(|&(a, b)| a != b));
            let cover = cover_counts(n, &g);
            assert!(cover.iter().all(|&c| c <= 1));
            // 橋を除くと、各連結成分は 1 頂点か単純閉路(全頂点の次数が 2)
            let bridge = |i: usize| {
                let rest: Vec<(usize, usize)> =
                    g.iter().enumerate().filter(|&(j, _)| j != i).map(|(_, &e)| e).collect();
                !connected(n, &rest)
            };
            let mut deg = vec![0; n];
            for (i, &(a, b)) in g.iter().enumerate() {
                if !bridge(i) {
                    deg[a] += 1;
                    deg[b] += 1;
                }
            }
            assert!(deg.iter().all(|&d| d == 0 || d == 2), "vertex cactus: {g:?}");
        }
        for it in 0..200 {
            let n = it % 15;
            for can_1 in [true, false] {
                if !can_1 && n % 2 == 0 {
                    continue;
                }
                let (l, r) = random_binary_tree(n, can_1);
                let mut par = vec![0; n];
                for v in 0..n {
                    for c in [l[v], r[v]].into_iter().flatten() {
                        assert!(c > v);
                        par[c] += 1;
                    }
                    if !can_1 {
                        assert_eq!(l[v].is_some(), r[v].is_some());
                    }
                }
                assert!((1..n).all(|v| par[v] == 1) && (n == 0 || par[0] == 0));
            }
        }
        for it in 0..200 {
            let n = 3 + it % 10;
            let g = random_outerplanar(n);
            let keys: BTreeSet<(usize, usize)> = g.iter().map(|&(a, b)| (a.min(b), a.max(b))).collect();
            assert!(keys.len() == g.len() && g.iter().all(|&(a, b)| a != b));
            assert!(g.len() >= n && g.len() <= 2 * n - 3);
            // 2 連結: どの頂点を除いても連結
            for v in 0..n {
                let rest: Vec<(usize, usize)> = g
                    .iter()
                    .filter(|&&(a, b)| a != v && b != v)
                    .map(|&(a, b)| (a - (a > v) as usize, b - (b > v) as usize))
                    .collect();
                assert!(connected(n - 1, &rest));
            }
        }
        for it in 0..100 {
            let (n, m) = (it % 6, (it / 6) % 6);
            let rk = rng(n.min(m) as u64 + 1) as usize;
            let a = random_matrix::<Mod998244353>(n, m, rk);
            assert_eq!(a.len(), n);
            if n > 0 && m > 0 {
                assert_eq!(matrix_rank(&a), rk);
            }
            let a = random_monge_matrix(n, m);
            for i in 1..n {
                for j in 1..m {
                    assert!(a[i - 1][j - 1] + a[i][j] <= a[i - 1][j] + a[i][j - 1]);
                }
            }
        }
    }
}
