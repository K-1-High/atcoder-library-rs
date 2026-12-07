//! 移植元: https://maspypy.github.io/library/enumerate/bits.hpp
//!         https://maspypy.github.io/library/enumerate/floor_range.hpp
//!         https://maspypy.github.io/library/enumerate/ceil_range.hpp
//!         https://maspypy.github.io/library/enumerate/xor_range.hpp
//!         https://maspypy.github.io/library/enumerate/product.hpp
//!         https://maspypy.github.io/library/enumerate/partition.hpp
//!         https://maspypy.github.io/library/enumerate/multiset.hpp
//!         https://maspypy.github.io/library/enumerate/triangle.hpp
//!         https://maspypy.github.io/library/enumerate/clique.hpp
//!         https://maspypy.github.io/library/enumerate/maximal_independent_set.hpp

// region: EnumerateBits
/// s の立っているビットの位置を小さい順に。
pub fn all_bits(mut s: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if s == 0 {
            return None;
        }
        let i = s.trailing_zeros() as usize;
        s &= s - 1;
        Some(i)
    })
}

/// s の部分集合を大きい順に(s 自身から)。`inc_empty = true` なら最後に空集合 0 も出す。
pub fn all_subsets(s: u64, inc_empty: bool) -> impl Iterator<Item = u64> {
    let mut t = if s == 0 && !inc_empty { None } else { Some(s) };
    std::iter::from_fn(move || {
        let cur = t?;
        t = if cur == 0 {
            None
        } else {
            let next = (cur - 1) & s;
            if next == 0 && !inc_empty { None } else { Some(next) }
        };
        Some(cur)
    })
}

/// t の下位ビットを、s の立っているビットの位置へ順に配る(x86 の pdep 命令と同じ)。
#[inline]
fn pdep_u64(mut t: u64, mut s: u64) -> u64 {
    let mut r = 0;
    while t != 0 && s != 0 {
        let low = s & s.wrapping_neg();
        if t & 1 == 1 {
            r |= low;
        }
        t >>= 1;
        s ^= low;
    }
    r
}

/// s の部分集合のうち、要素数がちょうど k のものを列挙する。s は全ビットが立ったものを除く。
pub fn all_k_subsets(s: u64, k: usize) -> impl Iterator<Item = u64> {
    assert!(s != !0);
    let k = k.min(64) as u32;
    // t は「s の要素を下から詰めた」世界での集合。次の k 元集合へは下位の 1 の塊を動かして進む
    let n = 1u64 << s.count_ones();
    let mut t = Some((1u64 << k.min(63)) - 1).filter(|&t| k < 64 && t < n);
    std::iter::from_fn(move || {
        let cur = t?;
        t = if k == 0 {
            None
        } else {
            let y = cur + (cur & cur.wrapping_neg());
            Some(y | ((y ^ cur) >> (cur.trailing_zeros() + 2))).filter(|&u| u < n)
        };
        Some(pdep_u64(cur, s))
    })
}

/// {0, ..., n-1} の部分集合のうち、要素数がちょうど k のものを小さい順に(n < 64)。
pub fn all_n_choose_k(n: usize, k: usize) -> impl Iterator<Item = u64> {
    all_k_subsets((1u64 << n) - 1, k)
}
// endregion

// region: FloorRange
/// floor(n / x) = q となる x の区間 [l, r) を f(q, l, r) で渡す(1 <= x <= n)。
/// `q_asc = true` なら q の昇順、`false` なら降順(x の昇順)。n は usize::MAX 未満。
/// `include_q0 = true` なら、商が 0 になる x > n の区間も f(0, n + 1, usize::MAX) として渡す。
pub fn floor_range(n: usize, mut f: impl FnMut(usize, usize, usize), q_asc: bool, include_q0: bool) {
    let sq = n.isqrt();
    let m = if sq * sq + sq <= n { sq } else { sq.saturating_sub(1) };
    if q_asc {
        if include_q0 {
            f(0, n + 1, usize::MAX);
        }
        for q in 1..=m {
            f(q, n / (q + 1) + 1, n / q + 1);
        }
        for l in (1..=sq).rev() {
            f(n / l, l, l + 1);
        }
    } else {
        for l in 1..=sq {
            f(n / l, l, l + 1);
        }
        for q in (1..=m).rev() {
            f(q, n / (q + 1) + 1, n / q + 1);
        }
        if include_q0 {
            f(0, n + 1, usize::MAX);
        }
    }
}

/// ceil(n / x) = q となる x の区間 [l, r) を、q の昇順に f(q, l, r) で渡す(1 <= x <= n)。
/// x > n でも商は 1 だが、q = 1 の区間は [n, n + 1) で渡す。
pub fn ceil_range(n: usize, mut f: impl FnMut(usize, usize, usize)) {
    assert!(n <= 1 << 50);
    let sq = n.isqrt();
    let mut prev = n + 1;
    for q in 1..=sq {
        let x = (n + q - 1) / q;
        f(q, x, prev);
        prev = x;
    }
    let mut m = if n <= sq * sq + sq { sq } else { sq + 1 };
    if n == sq * sq {
        m = m.saturating_sub(1);
    }
    for l in (1..=m).rev() {
        f((n + l - 1) / l, l, l + 1);
    }
}
// endregion

// region: XorRange
/// lo <= (x ^ a) < hi となる x の集合を、区間 [l, r) の集まりとして f(l, r) で渡す。
pub fn xor_range(mut a: u64, mut lo: u64, mut hi: u64, mut f: impl FnMut(u64, u64)) {
    for k in 0..64 {
        if lo == hi {
            break;
        }
        let b = 1u64 << k;
        if lo & b != 0 {
            f(lo ^ a, (lo ^ a) + b);
            lo += b;
        }
        if hi & b != 0 {
            f((hi - b) ^ a, ((hi - b) ^ a) + b);
            hi -= b;
        }
        a &= !b;
    }
}
// endregion

// region: EnumerateProduct
/// [0, a[0]) × [0, a[1]) × ... の全部の組を辞書順に。
pub fn enumerate_product(a: &[usize], mut f: impl FnMut(&[usize])) {
    if a.contains(&0) {
        return;
    }
    let n = a.len();
    let mut p = vec![0; n];
    loop {
        f(&p);
        let mut i = n;
        loop {
            if i == 0 {
                return;
            }
            i -= 1;
            p[i] += 1;
            if p[i] < a[i] {
                break;
            }
            p[i] = 0;
        }
    }
}
// endregion

// region: EnumeratePartition requires=EnumerateBits
/// n の分割(和が n になる正整数の広義減少列)を、辞書式の降順に。
/// `lim_len` は項数の上限、`lim_val` は各項の上限。
pub fn enumerate_partition(n: usize, mut f: impl FnMut(&[usize]), lim_len: Option<usize>, lim_val: Option<usize>) {
    fn dfs(
        n: usize,
        p: &mut Vec<usize>,
        sum: usize,
        f: &mut impl FnMut(&[usize]),
        lim_len: Option<usize>,
        lim_val: Option<usize>,
    ) {
        if sum == n {
            f(p);
            return;
        }
        if lim_len == Some(p.len()) {
            return;
        }
        let mut nxt = p.last().copied().unwrap_or(n).min(n - sum);
        if let Some(v) = lim_val {
            nxt = nxt.min(v);
        }
        p.push(0);
        for x in (1..=nxt).rev() {
            *p.last_mut().unwrap() = x;
            dfs(n, p, sum + x, f, lim_len, lim_val);
        }
        p.pop();
    }
    dfs(n, &mut Vec::new(), 0, &mut f, lim_len, lim_val);
}

/// n 元集合 {0, ..., n-1} を空でない組に分ける方法(ベル数個)を、ビット集合の列で渡す。
pub fn enumerate_set_partition(n: usize, mut f: impl FnMut(&[u32])) {
    fn dfs(rest: u32, s: &mut Vec<u32>, f: &mut impl FnMut(&[u32])) {
        if rest == 0 {
            f(s);
            return;
        }
        // 残りで一番小さい要素が入る組を決める
        let a = rest.trailing_zeros();
        let rest = rest - (1 << a);
        for t in all_subsets(rest as u64, true) {
            let t = t as u32;
            s.push(t | 1 << a);
            dfs(rest - t, s, f);
            s.pop();
        }
    }
    assert!(n <= 32);
    dfs(((1u64 << n) - 1) as u32, &mut Vec::new(), &mut f);
}

/// n 個を k 種類に分ける個数の列(a[0] + ... + a[k-1] = n)を辞書順に。
pub fn enumerate_multiset(n: usize, k: usize, mut f: impl FnMut(&[usize])) {
    fn dfs(k: usize, a: &mut Vec<usize>, p: usize, s: usize, f: &mut impl FnMut(&[usize])) {
        if p == k {
            if s == 0 {
                f(a);
            }
            return;
        }
        for x in 0..=s {
            a[p] = x;
            dfs(k, a, p + 1, s - x, f);
        }
    }
    dfs(k, &mut vec![0; k], 0, n, &mut f);
}
// endregion

// region: EnumerateTriangle
/// 無向グラフの三角形 (a, b, c) を1回ずつ f に渡す。多重辺は1本として扱う。$O(M \sqrt M)$。
pub fn enumerate_triangle(n: usize, edges: &[(usize, usize)], mut f: impl FnMut(usize, usize, usize)) {
    let mut deg = vec![0usize; n];
    for &(a, b) in edges {
        deg[a] += 1;
        deg[b] += 1;
    }
    // 次数の小さい方から大きい方へ向きを付ける。次数だけで比べると閉路ができるので番号も見る
    let mut dir: Vec<(u32, u32)> = edges
        .iter()
        .filter(|&&(a, b)| a != b)
        .map(|&(a, b)| {
            if (deg[a], a) < (deg[b], b) {
                (a as u32, b as u32)
            } else {
                (b as u32, a as u32)
            }
        })
        .collect();
    dir.sort_unstable();
    dir.dedup();
    let mut start = vec![0usize; n + 1];
    for &(a, _) in &dir {
        start[a as usize + 1] += 1;
    }
    for i in 0..n {
        start[i + 1] += start[i];
    }
    let out = |v: usize| &dir[start[v]..start[v + 1]];
    let mut table = vec![false; n];
    for a in 0..n {
        for &(_, b) in out(a) {
            table[b as usize] = true;
        }
        for &(_, b) in out(a) {
            for &(_, c) in out(b as usize) {
                if table[c as usize] {
                    f(a, b as usize, c as usize);
                }
            }
        }
        for &(_, b) in out(a) {
            table[b as usize] = false;
        }
    }
}
// endregion

// region: EnumerateClique
/// 無向グラフのクリーク(空でないもの)を1回ずつ f に渡す。$O(N 2^{\sqrt{2M}})$。
/// https://www.slideshare.net/wata_orz/ss-12131479
pub fn enumerate_clique(n: usize, edges: &[(usize, usize)], mut f: impl FnMut(&[usize])) {
    fn dfs(k: usize, c: &mut Vec<usize>, nbd: &[usize], can: &[bool], n: usize, f: &mut impl FnMut(&[usize])) {
        f(c);
        for i in k..nbd.len() {
            if c.iter().all(|&x| can[x * n + nbd[i]]) {
                c.push(nbd[i]);
                dfs(i + 1, c, nbd, can, n, f);
                c.pop();
            }
        }
    }
    let mut deg = vec![0usize; n];
    let mut can = vec![false; n * n];
    let mut adj = vec![Vec::new(); n];
    for &(a, b) in edges {
        deg[a] += 1;
        deg[b] += 1;
        can[a * n + b] = true;
        can[b * n + a] = true;
        adj[a].push(b);
        adj[b].push(a);
    }
    let mut done = vec![false; n];
    for _ in 0..n {
        // 次数最小の頂点を取り、その頂点を含むクリークを近傍の中から探す
        let v = (0..n).filter(|&i| !done[i]).min_by_key(|&i| deg[i]).unwrap();
        let nbd: Vec<usize> = adj[v].iter().copied().filter(|&u| !done[u]).collect();
        dfs(0, &mut vec![v], &nbd, &can, n, &mut f);
        done[v] = true;
        for &x in &nbd {
            deg[x] -= 1;
        }
    }
}
// endregion

// region: EnumerateMaximalIndependentSet requires=EnumerateBits
/// 無向グラフ(頂点数 64 未満)の極大独立集合を、ビット集合で f に渡す。$O(3^{N/3})$。
/// 元の実装と同じく、同じ集合が2回以上渡されることがある(最大値を取る用途なら問題ない)。
pub fn enumerate_maximal_independent_set(n: usize, edges: &[(usize, usize)], mut f: impl FnMut(u64)) {
    fn dfs(ind: u64, v: u64, adj: &[u64], f: &mut impl FnMut(u64)) {
        if v == 0 {
            f(ind);
            return;
        }
        // 残りの中で次数最小の頂点 x。x 自身か、x の隣のどれかは必ず入る
        let x = all_bits(v).min_by_key(|&i| (v & adj[i]).count_ones()).unwrap();
        let cand = (v & adj[x]) | 1 << x;
        for u in all_bits(cand) {
            dfs(ind | 1 << u, v & !(1 << u) & !adj[u], adj, f);
        }
    }
    assert!(n < 64);
    let mut adj = vec![0u64; n];
    for &(a, b) in edges {
        adj[a] |= 1 << b;
        adj[b] |= 1 << a;
    }
    dfs(0, (1u64 << n) - 1, &adj, &mut f);
}
// endregion

// region: EnumerateCombinatorial requires=EnumerateProduct,EnumeratePartition
// endregion

// region: EnumerateGraph requires=EnumerateTriangle,EnumerateClique,EnumerateMaximalIndependentSet
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    #[test]
    fn bits() {
        assert_eq!(all_bits(0b10110).collect::<Vec<_>>(), vec![1, 2, 4]);
        assert_eq!(all_bits(0).count(), 0);
        assert_eq!(all_bits(!0).count(), 64);
        assert_eq!(all_subsets(0b101, true).collect::<Vec<_>>(), vec![5, 4, 1, 0]);
        assert_eq!(all_subsets(0b101, false).collect::<Vec<_>>(), vec![5, 4, 1]);
        assert_eq!(all_subsets(0, true).collect::<Vec<_>>(), vec![0]);
        assert_eq!(all_subsets(0, false).count(), 0);
        for _ in 0..300 {
            let s = crate::random::rng(1 << 12);
            for k in 0..=13usize {
                let want: Vec<u64> = (0..1u64 << 12).filter(|t| t & !s == 0 && t.count_ones() as usize == k).collect();
                let mut got: Vec<u64> = all_k_subsets(s, k).collect();
                got.sort_unstable();
                assert_eq!(got, want);
            }
        }
        assert_eq!(all_n_choose_k(4, 2).collect::<Vec<_>>(), vec![3, 5, 6, 9, 10, 12]);
        assert_eq!(all_n_choose_k(63, 63).collect::<Vec<_>>(), vec![!0 >> 1]);
        assert_eq!(all_n_choose_k(63, 62).count(), 63);
        assert_eq!(all_n_choose_k(0, 0).collect::<Vec<_>>(), vec![0]);
    }

    #[test]
    fn floor_ceil_range() {
        for n in 0..500usize {
            for asc in [true, false] {
                let mut got = Vec::new();
                floor_range(n, |q, l, r| got.push((q, l, r)), asc, false);
                let mut got0 = Vec::new();
                floor_range(n, |q, l, r| got0.push((q, l, r)), asc, true);
                let zero = (0, n + 1, usize::MAX);
                assert_eq!(if asc { got0.remove(0) } else { got0.pop().unwrap() }, zero);
                assert_eq!(got0, got);
                let mut want: Vec<(usize, usize, usize)> = Vec::new();
                for x in 1..=n {
                    match want.last_mut() {
                        Some(w) if w.0 == n / x => w.2 = x + 1,
                        _ => want.push((n / x, x, x + 1)),
                    }
                }
                if asc {
                    want.reverse();
                }
                assert_eq!(got, want);
            }
            let mut got = Vec::new();
            ceil_range(n, |q, l, r| got.push((q, l, r)));
            let mut want: Vec<(usize, usize, usize)> = Vec::new();
            for x in 1..=n {
                match want.last_mut() {
                    Some(w) if w.0 == (n + x - 1) / x => w.2 = x + 1,
                    _ => want.push(((n + x - 1) / x, x, x + 1)),
                }
            }
            want.reverse();
            assert_eq!(got, want, "{}", n);
        }
        let n = 1_000_000_000_000usize;
        let (mut cnt, mut nxt) = (0usize, 1);
        floor_range(
            n,
            |q, l, r| {
                assert!(l == nxt && q == n / l && q == n / (r - 1));
                nxt = r;
                cnt += 1;
            },
            false,
            false,
        );
        assert_eq!((cnt, nxt), (1_999_999, n + 1));
    }

    #[test]
    fn xor_range_naive() {
        for _ in 0..2000 {
            let a = rng(64);
            let (x, y) = (rng(65), rng(65));
            let (lo, hi) = (x.min(y), x.max(y));
            let mut cnt = vec![0; 200];
            xor_range(a, lo, hi, |l, r| (l..r).for_each(|v| cnt[v as usize] += 1));
            for v in 0..200u64 {
                assert_eq!(cnt[v as usize], (lo <= (v ^ a) && (v ^ a) < hi) as u32);
            }
        }
    }

    #[test]
    fn product_partition_multiset() {
        let mut got = Vec::new();
        enumerate_product(&[2, 1, 3], |p| got.push(p.to_vec()));
        assert_eq!(
            got,
            vec![[0, 0, 0], [0, 0, 1], [0, 0, 2], [1, 0, 0], [1, 0, 1], [1, 0, 2]]
        );
        let mut cnt = 0;
        enumerate_product(&[2, 0, 3], |_| cnt += 1);
        enumerate_product(&[], |_| cnt += 10);
        assert_eq!(cnt, 10);

        let mut got = Vec::new();
        enumerate_partition(5, |p| got.push(p.to_vec()), None, None);
        let want: Vec<Vec<usize>> = vec![
            vec![5],
            vec![4, 1],
            vec![3, 2],
            vec![3, 1, 1],
            vec![2, 2, 1],
            vec![2, 1, 1, 1],
            vec![1, 1, 1, 1, 1],
        ];
        assert_eq!(got, want);
        for (n, c) in [(0, 1), (10, 42), (20, 627), (30, 5604)] {
            let mut cnt = 0;
            enumerate_partition(n, |_| cnt += 1, None, None);
            assert_eq!(cnt, c);
        }
        let mut got = Vec::new();
        enumerate_partition(6, |p| got.push(p.to_vec()), Some(2), Some(4));
        assert_eq!(got, vec![vec![4, 2], vec![3, 3]]);

        for (n, bell) in [(0, 1), (1, 1), (3, 5), (6, 203), (8, 4140)] {
            let mut cnt = 0;
            enumerate_set_partition(n, |s| {
                cnt += 1;
                assert_eq!(s.iter().fold(0, |a, b| a | b), (1u32 << n) - 1);
                assert_eq!(s.iter().map(|x| x.count_ones()).sum::<u32>(), n as u32);
            });
            assert_eq!(cnt, bell);
        }

        let mut got = Vec::new();
        enumerate_multiset(2, 3, |a| got.push(a.to_vec()));
        assert_eq!(
            got,
            vec![[0, 0, 2], [0, 1, 1], [0, 2, 0], [1, 0, 1], [1, 1, 0], [2, 0, 0]]
        );
    }

    fn random_graph(n: usize) -> (Vec<(usize, usize)>, Vec<Vec<bool>>) {
        let mut edges = Vec::new();
        let mut adj = vec![vec![false; n]; n];
        let p = 1 + rng(4);
        for a in 0..n {
            for b in a + 1..n {
                if rng(5) < p {
                    edges.push(if rng(2) == 0 { (a, b) } else { (b, a) });
                    adj[a][b] = true;
                    adj[b][a] = true;
                }
            }
        }
        (edges, adj)
    }

    #[test]
    fn graph_enumeration() {
        for _ in 0..300 {
            let n = 1 + rng(10) as usize;
            let (mut edges, adj) = random_graph(n);
            let mut clique = Vec::new();
            enumerate_clique(n, &edges, |c| clique.push(c.iter().fold(0u64, |s, &v| s | 1 << v)));
            let mut mis = Vec::new();
            enumerate_maximal_independent_set(n, &edges, |s| mis.push(s));
            let (mut want_clique, mut want_mis) = (Vec::new(), Vec::new());
            for s in 0..1u64 << n {
                let vs: Vec<usize> = all_bits(s).collect();
                let pairs = || {
                    vs.iter()
                        .flat_map(|&a| vs.iter().map(move |&b| (a, b)))
                        .filter(|&(a, b)| a < b)
                };
                if s != 0 && pairs().all(|(a, b)| adj[a][b]) {
                    want_clique.push(s);
                }
                let free = (0..n).all(|v| s & (1 << v) != 0 || vs.iter().any(|&u| adj[u][v]));
                if free && pairs().all(|(a, b)| !adj[a][b]) {
                    want_mis.push(s);
                }
            }
            clique.sort_unstable();
            mis.sort_unstable();
            mis.dedup();
            assert_eq!(clique, want_clique);
            assert_eq!(mis, want_mis);

            // 多重辺と自己ループを足しても三角形は変わらない
            if let Some(&e) = edges.first() {
                edges.push(e);
                edges.push((e.0, e.0));
            }
            let mut tri = Vec::new();
            enumerate_triangle(n, &edges, |a, b, c| {
                let mut t = [a, b, c];
                t.sort_unstable();
                tri.push(t);
            });
            tri.sort_unstable();
            let mut want = Vec::new();
            for a in 0..n {
                for b in a + 1..n {
                    for c in b + 1..n {
                        if adj[a][b] && adj[b][c] && adj[a][c] {
                            want.push([a, b, c]);
                        }
                    }
                }
            }
            assert_eq!(tri, want);
        }
    }
}
