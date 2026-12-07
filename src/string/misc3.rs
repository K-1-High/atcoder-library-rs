//! 移植元: https://maspypy.github.io/library/string/ の
//! aho_corasick_for_general_trie, trie_map, palindrome_decomposition_dp, prefix_substring_LCS, rolling_hash_2d,
//! rolling_hash_field, sort_substrings, substring_shortest_border, suffix_lcp_change, suffix_tree

use crate::alg::monoid::Dummy;
use crate::ds::dynamic_array::DynamicArray;
use crate::ds::fastset::FastSet;
use crate::ds::wavelet_matrix::WaveletMatrix;
use crate::modint::modint61::ModInt61;
use crate::random::rng;
use crate::seq::misc::CartesianTree;
use crate::string::automaton::PalindromicTree;
use crate::string::suffix_array::SuffixArray;
use rustc_hash::FxHashMap;
use std::collections::BTreeMap;
use std::ops::{Add, Mul, Sub};

// region: TrieMap
/// 文字の種類が多い(または型が任意の)ときの Trie。子を `BTreeMap` で持つ。
pub struct TrieMap<C> {
    pub to: Vec<BTreeMap<C, usize>>,
    pub par: Vec<Option<usize>>,
    /// 単語ごとの終端ノード
    pub words: Vec<usize>,
}

impl<C: Ord + Clone> Default for TrieMap<C> {
    fn default() -> Self {
        Self::new()
    }
}

impl<C: Ord + Clone> TrieMap<C> {
    pub fn new() -> Self {
        Self {
            to: vec![BTreeMap::new()],
            par: vec![None],
            words: vec![],
        }
    }

    pub fn n_node(&self) -> usize {
        self.to.len()
    }

    /// 単語を足し、終端ノードの番号を返す。
    pub fn add(&mut self, s: &[C]) -> usize {
        let mut v = 0;
        for c in s {
            v = match self.to[v].get(c) {
                Some(&w) => w,
                None => {
                    let w = self.to.len();
                    self.to.push(BTreeMap::new());
                    self.par.push(Some(v));
                    self.to[v].insert(c.clone(), w);
                    w
                }
            };
        }
        self.words.push(v);
        v
    }
}
// endregion

// region: AhoCorasickGeneralTrie requires=DynamicArray,TrieMap
/// 辺にラベルがついた根つき木(Trie)の suffix link を求める。`edges` は (親, 子, ラベル) で、根は 0。
/// 文字の種類が多くても、遷移表を永続配列で持つので $O(N \log N)$ 時間・空間で済む。根の link は `None`。
/// https://qoj.ac/contest/1435/problem/7742
pub fn aho_corasick_for_general_trie(n: usize, edges: &[(usize, usize, u64)]) -> Vec<Option<usize>> {
    let mut key: FxHashMap<u64, usize> = FxHashMap::default();
    let mut ch = vec![vec![]; n];
    for &(p, c, label) in edges {
        let k = key.len();
        ch[p].push((c, *key.entry(label).or_insert(k)));
    }
    // 値は遷移先(書き込んでいなければ根 0)
    let mut x = DynamicArray::<u32, true>::new(0);
    let mut link = vec![None; n];
    let mut s = vec![0usize; n];
    let mut bfs = vec![0];
    s[0] = x.new_root();
    let mut p = 0;
    while p < bfs.len() {
        let v = bfs[p];
        p += 1;
        if v != 0 {
            s[v] = s[link[v].unwrap()];
        }
        for &(w, k) in &ch[v] {
            let to = x.get(s[v], k);
            link[w] = Some(if v == 0 { 0 } else { to as usize });
            s[v] = x.set(s[v], k, w as u32);
            bfs.push(w);
        }
    }
    link
}
// endregion

// region: PalindromeDecompositionDp requires=PalindromicTree
/// 文字列を回文の列に分割する DP を $O(N \log N)$ 回の遷移で行う。dp[j] は接頭辞 s[..j] についての値。
///
/// 位置 j で終わる回文の開始位置は、公差ごとに $O(\log N)$ 本の等差数列に分かれる。
/// 同じ等差数列からの遷移を `gdp` にまとめて使い回す。
/// - `f(j, dp[j], &gdp)`: dp[j] に、まとめた遷移 gdp を取り込む
/// - `g(i, gdp, &dp[i])`: gdp に dp[i] からの遷移を足す
/// - `gdp_unit`: 何も足していない gdp
///
/// 偶数長の回文に限りたいときは、j が奇数のときの `f` で何もしなければよい。
/// https://arxiv.org/pdf/1403.2431.pdf , https://codeforces.com/contest/932/problem/G
pub fn palindrome_decomposition_dp<const SIGMA: usize, D: Clone, G: Clone>(
    s: &[impl Copy + Into<u64>],
    off: impl Into<u64>,
    dp_init: Vec<D>,
    gdp_unit: G,
    mut f: impl FnMut(usize, D, &G) -> D,
    mut g: impl FnMut(usize, G, &D) -> G,
) -> Vec<D> {
    let n = s.len();
    assert_eq!(dp_init.len(), n + 1);
    let x = PalindromicTree::<SIGMA>::new(s, off);
    let m = x.to.len();
    // 各ノードについて: link 先との長さの差、同じ差で何回さかのぼれるか、さかのぼった先
    let mut diff = vec![i64::MAX; m];
    let mut step = vec![0usize; m];
    let mut up = vec![0usize; m];
    for v in 2..m {
        let w = x.link[v];
        diff[v] = x.length[v] - x.length[w];
        step[v] = if diff[v] == diff[w] { step[w] } else { 0 } + 1;
        up[v] = if diff[v] == diff[w] { up[w] } else { w };
    }
    let mut dp = dp_init;
    let mut gdp = vec![gdp_unit.clone(); n + 1];
    for j in 1..=n {
        let mut v = x.path[j];
        let mut i = j - x.length[v] as usize;
        while v >= 2 {
            let d = diff[v] as usize;
            if step[v] == 1 {
                // 1 項だけの等差数列
                gdp[i] = g(i, gdp_unit.clone(), &dp[i]);
            } else {
                // 等差数列の末尾を足す
                let idx = i + d * (step[v] - 1);
                let cur = std::mem::replace(&mut gdp[i], gdp_unit.clone());
                gdp[i] = g(idx, cur, &dp[idx]);
            }
            let cur = dp[j].clone();
            dp[j] = f(j, cur, &gdp[i]);
            i += d * step[v];
            v = up[v];
        }
    }
    dp
}
// endregion

// region: PrefixSubstringLcs requires=WaveletMatrix
/// LCS(s[..n], t[l..r]) を、前計算 $O(|s| |t| \log |t|)$、問い合わせ $O(\log |t|)$ で答える。
/// https://codeforces.com/blog/entry/111625
pub struct PrefixSubstringLcs {
    wm: Vec<WaveletMatrix<Dummy>>,
}

impl PrefixSubstringLcs {
    pub fn new<T: PartialEq>(s: &[T], t: &[T]) -> Self {
        let (n, m) = (s.len(), t.len());
        let mut dph: Vec<usize> = (0..=m).collect();
        let mut wm = vec![WaveletMatrix::new(&dph)];
        let mut dpv = vec![0usize; m + 1];
        for i in 1..=n {
            dpv[0] = 0;
            for j in 1..=m {
                let (a, b) = (dph[j], dpv[j - 1]);
                if s[i - 1] == t[j - 1] {
                    dph[j] = b;
                    dpv[j] = a;
                } else {
                    dph[j] = a.max(b);
                    dpv[j] = a.min(b);
                }
            }
            wm.push(WaveletMatrix::new(&dph));
        }
        Self { wm }
    }

    /// LCS(s[..n], t[l..r])。
    pub fn query(&self, n: usize, l: usize, r: usize) -> usize {
        self.wm[n].count(l + 1, r + 1, 0, l + 1)
    }
}
// endregion

// region: RollingHash2d requires=ModInt61,Rng
/// 2 次元のローリングハッシュ。長方形どうしが等しいかを $O(1)$ で判定する。
/// https://codeforces.com/contest/958/problem/A2
pub struct RollingHash2d {
    b1: ModInt61,
    b2: ModInt61,
    pow1: Vec<ModInt61>,
    pow2: Vec<ModInt61>,
}

impl Default for RollingHash2d {
    fn default() -> Self {
        Self::new()
    }
}

impl RollingHash2d {
    pub fn new() -> Self {
        let gen_base = || ModInt61::new(2 + rng(ModInt61::MOD - 2));
        Self {
            b1: gen_base(),
            b2: gen_base(),
            pow1: vec![ModInt61::new(1)],
            pow2: vec![ModInt61::new(1)],
        }
    }

    /// 累積ハッシュ表((H+1)×(W+1))を作る。同じ `RollingHash2d` で作った表どうしなら比べられる。
    pub fn build<T: Copy + Into<u64>, R: AsRef<[T]>>(&mut self, s: &[R]) -> Vec<Vec<ModInt61>> {
        let h = s.len();
        let w = s.first().map_or(0, |r| r.as_ref().len());
        let mut res = vec![vec![ModInt61::new(0); w + 1]; h + 1];
        for x in 0..h {
            for y in 0..w {
                res[x + 1][y + 1] = res[x + 1][y] * self.b2 + ModInt61::new(s[x].as_ref()[y].into() + 1);
            }
            for y in 0..=w {
                let up = res[x][y];
                res[x + 1][y] += self.b1 * up;
            }
        }
        while self.pow1.len() <= h {
            let v = *self.pow1.last().unwrap() * self.b1;
            self.pow1.push(v);
        }
        while self.pow2.len() <= w {
            let v = *self.pow2.last().unwrap() * self.b2;
            self.pow2.push(v);
        }
        res
    }

    /// 表 a の [xl, xr) × [yl, yr) のハッシュ。
    pub fn query(&self, a: &[Vec<ModInt61>], xl: usize, xr: usize, yl: usize, yr: usize) -> u64 {
        assert!(xl <= xr && xr < a.len() && yl <= yr && yr < a[0].len());
        let p = a[xr][yr] - a[xr][yl] * self.pow2[yr - yl];
        let q = a[xl][yr] - a[xl][yl] * self.pow2[yr - yl];
        (p - q * self.pow1[xr - xl]).val()
    }
}
// endregion

// region: RollingHashField
/// 任意の環(+, -, * がある型)でのローリングハッシュ。法や基数を自分で決めたいとき、複数の法の組を使うときに使う。
pub struct RollingHashField<F> {
    pub base: F,
    power: Vec<F>,
}

impl<F: Copy + Default + PartialEq + Add<Output = F> + Sub<Output = F> + Mul<Output = F>> RollingHashField<F> {
    /// `base`: 基数、`one`: 乗法の単位元。
    pub fn new(base: F, one: F) -> Self {
        Self { base, power: vec![one] }
    }

    fn expand(&mut self, sz: usize) {
        while self.power.len() <= sz {
            let v = *self.power.last().unwrap() * self.base;
            self.power.push(v);
        }
    }

    /// 接頭辞ハッシュの列(長さ |s| + 1)。
    pub fn build(&self, s: &[F]) -> Vec<F> {
        let mut h = Vec::with_capacity(s.len() + 1);
        h.push(F::default());
        for &c in s {
            h.push(*h.last().unwrap() * self.base + c);
        }
        h
    }

    /// [l, r) のハッシュ。
    pub fn query(&mut self, h: &[F], l: usize, r: usize) -> F {
        self.expand(r - l);
        h[r] - h[l] * self.power[r - l]
    }

    /// ハッシュ h1 の列の後ろに、ハッシュ h2(長さ `h2len`)の列をつなげた列のハッシュ。
    pub fn combine(&mut self, h1: F, h2: F, h2len: usize) -> F {
        self.expand(h2len);
        h1 * self.power[h2len] + h2
    }

    /// a の [l1, r1) と b の [l2, r2) の最長共通接頭辞の長さ(二分探索)。
    pub fn lcp(&mut self, a: &[F], l1: usize, r1: usize, b: &[F], l2: usize, r2: usize) -> usize {
        let len = (r1 - l1).min(r2 - l2);
        let (mut lo, mut hi) = (0, len + 1);
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if self.query(a, l1, l1 + mid) == self.query(b, l2, l2 + mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    }
}
// endregion

// region: SuffixArrayApps requires=SuffixArray
type LcpChange = Vec<Vec<(usize, usize, usize)>>;

/// 部分文字列すべてに辞書順の順位(同じ文字列は同じ順位、0 始まり)をつける。
/// `dp[i][k - 1]` が s[i..i+k] の順位(k は 1 以上 `max_len` 以下)。$O(N \cdot \text{max\_len})$。
pub fn sort_substrings<T: Ord>(s: &[T], max_len: usize) -> Vec<Vec<usize>> {
    let n = s.len();
    let mut dp: Vec<Vec<usize>> = (0..n).map(|i| vec![0; (n - i).min(max_len)]).collect();
    if n == 0 {
        return dp;
    }
    let x = SuffixArray::new(s);
    let mut nxt = 0;
    for i in 0..n {
        let l = x.sa[i];
        for k in 1..=(n - l).min(max_len) {
            if i > 0 && x.lcp[i - 1] >= k {
                dp[l][k - 1] = dp[x.sa[i - 1]][k - 1];
            } else {
                dp[l][k - 1] = nxt;
                nxt += 1;
            }
        }
    }
    dp
}

/// 部分文字列 s[l..r] の最短の border(真の接頭辞かつ接尾辞)の長さ。なければ r - l。$O(\sqrt{N})$。
/// https://codeforces.com/contest/1043/problem/G
pub fn substring_shortest_border(x: &SuffixArray, l: usize, r: usize) -> usize {
    // 最短の border B は border を持たないので、B の出現は重ならない。
    // 長い B を接頭辞に持つ接尾辞は O(N / |B|) 個しかなく、接尾辞配列で近くにある
    assert!(l < r);
    let n = x.sa.len();
    let k = n.isqrt() / 2;
    for len in 1..=k.min(r - l - 1) {
        if x.lcp(l, r - len) >= len {
            return len;
        }
    }
    let mut ans = r - l;
    let idx = x.isa[l];
    let mut lcp = usize::MAX;
    for i in idx + 1..n {
        lcp = lcp.min(x.lcp[i - 1]);
        if lcp <= k {
            break;
        }
        let m = x.sa[i];
        if l < m && m < r && r - m <= lcp {
            ans = ans.min(r - m);
        }
    }
    let mut lcp = usize::MAX;
    for i in (0..idx).rev() {
        lcp = lcp.min(x.lcp[i]);
        if lcp <= k {
            break;
        }
        let m = x.sa[i];
        if l < m && m < r && r - m <= lcp {
            ans = ans.min(r - m);
        }
    }
    ans
}

/// 「辞書順 k 番目の接尾辞」と各接尾辞(接尾辞配列の順)の LCP が、k を 1 ずつ増やすとどう変わるか。
/// `init[i]` = 0 番目と i 番目の LCP。`change[k]` は k → k+1 のときの更新 (l, r, x) の列で、
/// [l, r) 番目の LCP を x にする。更新の総数は $O(N)$。
pub fn suffix_lcp_change(x: &SuffixArray) -> (Vec<usize>, LcpChange) {
    let (sa, lcp) = (&x.sa, &x.lcp);
    let n = sa.len();
    let mut init = vec![0; n];
    let mut left = vec![vec![]; n - 1];
    let mut right = vec![vec![]; n - 1];
    {
        let mut st: Vec<(usize, usize, usize)> = vec![(0, 1, n - sa[0])];
        for i in 0..n - 1 {
            while st.last().is_some_and(|t| t.2 > lcp[i]) {
                st.pop();
            }
            let s = st.last().map_or(0, |t| t.1);
            st.push((s, i + 1, lcp[i]));
            if s < i + 1 {
                left[i].push((s, i + 1, lcp[i]));
            }
            st.push((i + 1, i + 2, n - sa[i + 1]));
        }
    }
    {
        let mut st: Vec<(usize, usize, usize)> = vec![(n - 1, n, n - sa[n - 1])];
        for i in (0..n - 1).rev() {
            while let Some(&t) = st.last() {
                if t.2 <= lcp[i] {
                    break;
                }
                right[i].push(t);
                st.pop();
            }
            let t = st.last().map_or(n, |t| t.0);
            st.push((i + 1, t, lcp[i]));
            st.push((i, i + 1, n - sa[i]));
        }
        for &(l, r, v) in &st {
            init[l..r].fill(v);
        }
    }
    let change = (0..n - 1)
        .map(|i| {
            let mut res: Vec<(usize, usize, usize)> = vec![];
            for &(l, r, v) in left[i].iter().chain(&right[i]) {
                match res.last_mut() {
                    Some(last) if last.2 == v => last.1 = r,
                    _ => res.push((l, r, v)),
                }
            }
            res
        })
        .collect();
    (init, change)
}
// endregion

// region: SuffixTree requires=SuffixArray,CartesianTree,FastSet
/// 接尾辞木を、接尾辞配列の上の長方形の集まりとして作る。
/// ノード v は `dat[v] = (l, r, a, b)`: 接尾辞配列の [l, r) 番目の接尾辞の、長さ a 以上 b 未満の接頭辞
/// (同じ出現位置の集合を持つ部分文字列たち)を表す。根は長さ 0 の文字列だけ((0, N, 0, 1))。
/// https://twitter.com/maspy_stars/status/1565901414236205057
pub struct SuffixTree<'a, T> {
    s: &'a [T],
    x: &'a SuffixArray,
    /// (親, 子, 辺の長さ)
    pub edges: Vec<(usize, usize, usize)>,
    pub children: Vec<Vec<usize>>,
    pub dat: Vec<(usize, usize, usize, usize)>,
}

impl<'a, T: Ord> SuffixTree<'a, T> {
    pub fn new(s: &'a [T], x: &'a SuffixArray) -> Self {
        let (sa, lcp) = (&x.sa, &x.lcp);
        let n = sa.len();
        // (l, r, a, b) を長さ (a, b] の形で作り、最後に 1 ずらす
        let mut dat: Vec<(usize, usize, i64, i64)> = vec![];
        let mut edges: Vec<(usize, usize, usize)> = vec![];
        if n == 1 {
            dat.push((0, 1, -1, 0));
            dat.push((0, 1, 0, 1));
            edges.push((0, 1, 1));
        } else {
            dat.push((0, n, -1, 0));
            let ct = CartesianTree::<usize, true>::new(lcp);
            let leaf = |dat: &mut Vec<(usize, usize, i64, i64)>,
                        edges: &mut Vec<(usize, usize, usize)>,
                        p: usize,
                        i: usize,
                        hh: usize| {
                if hh < n - sa[i] {
                    edges.push((p, dat.len(), n - sa[i] - hh));
                    dat.push((i, i + 1, hh as i64, (n - sa[i]) as i64));
                }
            };
            // (親ノード, LCP の添字, 親の深さ, 右側の処理か)
            let mut st: Vec<(usize, usize, usize, bool)> = vec![];
            let r = ct.root;
            if lcp[r] > 0 {
                edges.push((0, 1, lcp[r]));
                dat.push((0, n, 0, lcp[r] as i64));
                st.push((1, r, lcp[r], false));
            } else {
                st.push((0, r, 0, false));
            }
            while let Some((mut p, idx, h, right)) = st.pop() {
                let hh = lcp[idx];
                if right {
                    match ct.rch[idx] {
                        None => leaf(&mut dat, &mut edges, p, idx + 1, hh),
                        Some(c) => st.push((p, c, hh, false)),
                    }
                    continue;
                }
                if h < hh {
                    let (l, r) = ct.range[idx];
                    edges.push((p, dat.len(), hh - h));
                    p = dat.len();
                    dat.push((l, r + 1, h as i64, hh as i64));
                }
                st.push((p, idx, hh, true));
                match ct.lch[idx] {
                    None => leaf(&mut dat, &mut edges, p, idx, hh),
                    Some(c) => st.push((p, c, hh, false)),
                }
            }
        }
        let dat: Vec<(usize, usize, usize, usize)> = dat
            .into_iter()
            .map(|(l, r, a, b)| (l, r, (a + 1) as usize, (b + 1) as usize))
            .collect();
        let mut children = vec![vec![]; dat.len()];
        for &(p, c, _) in &edges {
            children[p].push(c);
        }
        Self {
            s,
            x,
            edges,
            children,
            dat,
        }
    }

    /// 接尾辞 s[i..] 全体を表すノードの番号を、各 i について返す。
    /// https://codeforces.com/problemset/problem/1098/F
    pub fn get_suffix_positions(&self) -> Vec<usize> {
        let n = self.s.len();
        let mut fs = FastSet::from_fn(n, |_| true);
        let mut ans = vec![0; n];
        for v in (0..self.dat.len()).rev() {
            let (a, b, _, _) = self.dat[v];
            let is: Vec<usize> = fs.range(a, b).collect();
            for i in is {
                fs.remove(i);
                ans[self.x.sa[i]] = v;
            }
        }
        ans
    }

    /// Trie のように 1 文字進む。状態は (ノード, 読んだ長さ) で、最初は (0, 0)。進めなければ `None`。
    pub fn next(&self, p: (usize, usize), ch: &T) -> Option<(usize, usize)> {
        let (node, length) = p;
        let (l, _, _, b) = self.dat[node];
        if length + 1 < b {
            return (*ch == self.s[self.x.sa[l] + length]).then_some((node, length + 1));
        }
        self.children[node]
            .iter()
            .copied()
            .find(|&c| *ch == self.s[self.x.sa[self.dat[c].0] + length])
            .map(|c| (c, length + 1))
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::string::automaton::AhoCorasick;
    use std::collections::BTreeSet;

    fn rs(n: usize, sigma: u64) -> Vec<u8> {
        (0..n).map(|_| b'a' + rng(sigma) as u8).collect()
    }

    #[test]
    fn trie_and_general_aho_corasick() {
        for _ in 0..300 {
            let sigma = 1 + rng(3);
            let words: Vec<Vec<u8>> = (0..1 + rng(6)).map(|_| rs(rng(6) as usize, sigma)).collect();
            let mut t = TrieMap::new();
            let mut ac = AhoCorasick::<3>::new(b'a');
            for w in &words {
                assert_eq!(t.add(w), ac.add(w));
            }
            ac.build();
            assert_eq!(t.n_node(), ac.ch.len());
            assert_eq!(t.words, ac.words);
            let mut edges = vec![];
            for v in 0..t.n_node() {
                for (&c, &w) in &t.to[v] {
                    // ラベルは大きな値でもよい
                    edges.push((v, w, c as u64 * 1_000_000_007));
                    assert_eq!(t.par[w], Some(v));
                }
            }
            // 辺の順番に依らない
            crate::randgen::shuffle(&mut edges);
            let link = aho_corasick_for_general_trie(t.n_node(), &edges);
            assert_eq!(link[0], None);
            for v in 1..t.n_node() {
                assert_eq!(link[v], Some(ac.suffix_link[v]), "v = {v}");
            }
        }
    }

    fn is_pal(s: &[u8]) -> bool {
        s.iter().eq(s.iter().rev())
    }

    #[test]
    fn palindrome_dp() {
        for _ in 0..300 {
            let s = rs(rng(25) as usize, 1 + rng(3));
            let n = s.len();
            // 回文への分割の個数と、分割の最小個数
            let mut cnt = vec![0u64; n + 1];
            let mut mn = vec![usize::MAX; n + 1];
            let mut even = vec![0u64; n + 1];
            cnt[0] = 1;
            mn[0] = 0;
            even[0] = 1;
            for j in 1..=n {
                for i in 0..j {
                    if is_pal(&s[i..j]) {
                        cnt[j] += cnt[i];
                        if mn[i] != usize::MAX {
                            mn[j] = mn[j].min(mn[i] + 1);
                        }
                        if (j - i) % 2 == 0 {
                            even[j] += even[i];
                        }
                    }
                }
            }
            let mut init = vec![0u64; n + 1];
            init[0] = 1;
            let got =
                palindrome_decomposition_dp::<3, u64, u64>(&s, b'a', init.clone(), 0, |_, d, g| d + g, |_, g, d| g + d);
            assert_eq!(got, cnt);
            let mut init_mn = vec![usize::MAX; n + 1];
            init_mn[0] = 0;
            let got = palindrome_decomposition_dp::<3, usize, usize>(
                &s,
                b'a',
                init_mn,
                usize::MAX,
                |_, d, g| d.min(g.saturating_add(1)),
                |_, g, d| g.min(*d),
            );
            assert_eq!(got, mn);
            // 偶数長の回文だけ: 開始位置の偶奇が同じものだけまとめたいので、偶奇ごとに持つ
            let got = palindrome_decomposition_dp::<3, u64, [u64; 2]>(
                &s,
                b'a',
                init,
                [0, 0],
                |j, d, g| d + g[j % 2],
                |i, mut g, d| {
                    g[i % 2] += d;
                    g
                },
            );
            assert_eq!(got, even);
        }
    }

    fn lcs(a: &[u8], b: &[u8]) -> usize {
        let mut dp = vec![vec![0; b.len() + 1]; a.len() + 1];
        for i in 0..a.len() {
            for j in 0..b.len() {
                dp[i + 1][j + 1] = if a[i] == b[j] {
                    dp[i][j] + 1
                } else {
                    dp[i][j + 1].max(dp[i + 1][j])
                };
            }
        }
        dp[a.len()][b.len()]
    }

    #[test]
    fn prefix_substring_lcs() {
        for _ in 0..100 {
            let (s, t) = (rs(rng(9) as usize, 2), rs(rng(9) as usize, 2));
            let x = PrefixSubstringLcs::new(&s, &t);
            for n in 0..=s.len() {
                for l in 0..=t.len() {
                    for r in l..=t.len() {
                        assert_eq!(x.query(n, l, r), lcs(&s[..n], &t[l..r]));
                    }
                }
            }
        }
    }

    #[test]
    fn hash_2d_and_field() {
        for _ in 0..50 {
            let (h, w) = (1 + rng(6) as usize, 1 + rng(6) as usize);
            let a: Vec<Vec<u8>> = (0..h).map(|_| (0..w).map(|_| rng(2) as u8).collect()).collect();
            let refs: Vec<&[u8]> = a.iter().map(|r| r.as_slice()).collect();
            let mut rh = RollingHash2d::new();
            let t = rh.build(&refs);
            let rect = || {
                let xl = rng(h as u64 + 1) as usize;
                let yl = rng(w as u64 + 1) as usize;
                (
                    xl,
                    xl + rng((h - xl) as u64 + 1) as usize,
                    yl,
                    yl + rng((w - yl) as u64 + 1) as usize,
                )
            };
            for _ in 0..200 {
                let ((a1, a2, b1, b2), (c1, _, d1, _)) = (rect(), rect());
                let (c2, d2) = (c1 + (a2 - a1), d1 + (b2 - b1));
                if c2 > h || d2 > w {
                    continue;
                }
                let same = (0..a2 - a1).all(|i| a[a1 + i][b1..b2] == a[c1 + i][d1..d2]);
                assert_eq!(rh.query(&t, a1, a2, b1, b2) == rh.query(&t, c1, c2, d1, d2), same);
            }
        }
        // mod 2^61 - 1 と 2 つの法の組の両方で
        #[derive(Clone, Copy, Default, PartialEq, Debug)]
        struct Pair(u64, u64);
        const P: (u64, u64) = (998244353, 1_000_000_007);
        impl Add for Pair {
            type Output = Self;
            fn add(self, o: Self) -> Self {
                Pair((self.0 + o.0) % P.0, (self.1 + o.1) % P.1)
            }
        }
        impl Sub for Pair {
            type Output = Self;
            fn sub(self, o: Self) -> Self {
                Pair((self.0 + P.0 - o.0) % P.0, (self.1 + P.1 - o.1) % P.1)
            }
        }
        impl Mul for Pair {
            type Output = Self;
            fn mul(self, o: Self) -> Self {
                Pair(self.0 * o.0 % P.0, self.1 * o.1 % P.1)
            }
        }
        for _ in 0..100 {
            let (s, t) = (rs(rng(20) as usize, 2), rs(rng(20) as usize, 2));
            let mut rh = RollingHashField::new(Pair(rng(P.0), rng(P.1)), Pair(1, 1));
            let conv = |v: &[u8]| -> Vec<Pair> { v.iter().map(|&c| Pair(c as u64, c as u64)).collect() };
            let (hs, ht) = (rh.build(&conv(&s)), rh.build(&conv(&t)));
            for _ in 0..50 {
                let l1 = rng(s.len() as u64 + 1) as usize;
                let r1 = l1 + rng((s.len() - l1) as u64 + 1) as usize;
                let l2 = rng(t.len() as u64 + 1) as usize;
                let r2 = l2 + rng((t.len() - l2) as u64 + 1) as usize;
                let want = s[l1..r1].iter().zip(&t[l2..r2]).take_while(|(a, b)| a == b).count();
                assert_eq!(rh.lcp(&hs, l1, r1, &ht, l2, r2), want);
                let cat = [&s[l1..r1], &t[l2..r2]].concat();
                let hc = rh.build(&conv(&cat));
                let (q1, q2) = (rh.query(&hs, l1, r1), rh.query(&ht, l2, r2));
                assert_eq!(rh.combine(q1, q2, r2 - l2), hc[cat.len()]);
            }
            let mut rh61 = RollingHashField::new(ModInt61::new(rng(ModInt61::MOD)), ModInt61::new(1));
            let h = rh61.build(&s.iter().map(|&c| ModInt61::new(c as u64)).collect::<Vec<_>>());
            if s.len() >= 2 {
                let n = s.len();
                assert_eq!(
                    rh61.lcp(&h, 0, n, &h, 1, n),
                    s.iter().zip(&s[1..]).take_while(|(a, b)| a == b).count()
                );
            }
        }
    }

    #[test]
    fn suffix_array_apps() {
        for _ in 0..300 {
            let s = rs(1 + rng(20) as usize, 1 + rng(3));
            let n = s.len();
            let max_len = 1 + rng(n as u64) as usize;
            let dp = sort_substrings(&s, max_len);
            let all: BTreeSet<&[u8]> = (0..n)
                .flat_map(|i| (1..=(n - i).min(max_len)).map(move |k| (i, k)))
                .map(|(i, k)| &s[i..i + k])
                .collect();
            let order: Vec<&[u8]> = all.into_iter().collect();
            for i in 0..n {
                assert_eq!(dp[i].len(), (n - i).min(max_len));
                for k in 1..=dp[i].len() {
                    assert_eq!(dp[i][k - 1], order.binary_search(&&s[i..i + k]).unwrap());
                }
            }
            let x = SuffixArray::new(&s);
            for l in 0..n {
                for r in l + 1..=n {
                    let t = &s[l..r];
                    let want = (1..t.len()).find(|&b| t[..b] == t[t.len() - b..]).unwrap_or(t.len());
                    assert_eq!(substring_shortest_border(&x, l, r), want);
                }
            }
            let (init, change) = suffix_lcp_change(&x);
            let mut cur = init;
            for k in 0..n {
                let want: Vec<usize> = (0..n).map(|i| x.lcp(x.sa[k], x.sa[i])).collect();
                assert_eq!(cur, want, "k = {k}");
                if k + 1 < n {
                    for &(l, r, v) in &change[k] {
                        cur[l..r].fill(v);
                    }
                }
            }
            assert!(change.iter().map(|c| c.len()).sum::<usize>() <= 4 * n);
        }
        // 長い文字列(√N より長い border の経路)
        for _ in 0..20 {
            let unit = rs(1 + rng(40) as usize, 2);
            let s: Vec<u8> = unit.iter().cycle().take(300).copied().chain(rs(20, 2)).collect();
            let x = SuffixArray::new(&s);
            for _ in 0..300 {
                let l = rng(s.len() as u64) as usize;
                let r = l + 1 + rng((s.len() - l) as u64) as usize;
                let t = &s[l..r];
                let want = (1..t.len()).find(|&b| t[..b] == t[t.len() - b..]).unwrap_or(t.len());
                assert_eq!(substring_shortest_border(&x, l, r), want);
            }
        }
    }

    #[test]
    fn suffix_tree() {
        for _ in 0..300 {
            let s = rs(1 + rng(15) as usize, 1 + rng(3));
            let n = s.len();
            let x = SuffixArray::new(&s);
            let t = SuffixTree::new(&s, &x);
            // 各ノードの (接尾辞の範囲, 長さ) の組が、相異なる部分文字列(と空文字列)をちょうど 1 回ずつ覆う
            let mut seen: BTreeSet<&[u8]> = BTreeSet::new();
            for &(l, r, a, b) in &t.dat {
                assert!(l < r && a < b);
                for len in a..b {
                    let w = &s[x.sa[l]..x.sa[l] + len];
                    // [l, r) がちょうど w を接頭辞に持つ接尾辞の範囲
                    for i in 0..n {
                        assert_eq!(s[x.sa[i]..].starts_with(w), l <= i && i < r);
                    }
                    assert!(seen.insert(w));
                }
            }
            let mut all: BTreeSet<&[u8]> = (0..n)
                .flat_map(|i| (i..=n).map(move |j| (i, j)))
                .map(|(i, j)| &s[i..j])
                .collect();
            all.insert(&s[0..0]);
            assert_eq!(seen, all);
            assert_eq!(t.edges.len() + 1, t.dat.len());
            for &(p, c, len) in &t.edges {
                assert_eq!(t.dat[p].3, t.dat[c].2);
                assert_eq!(t.dat[c].3 - t.dat[c].2, len);
                assert!(t.dat[p].0 <= t.dat[c].0 && t.dat[c].1 <= t.dat[p].1);
            }
            let pos = t.get_suffix_positions();
            for i in 0..n {
                let (l, r, a, b) = t.dat[pos[i]];
                assert!((l, r) == (x.isa[i], x.isa[i] + 1) || (a..b).contains(&(n - i)));
                assert!(l <= x.isa[i] && x.isa[i] < r && (a..b).contains(&(n - i)));
            }
            // next でたどれるのは部分文字列だけ
            for _ in 0..30 {
                let w = rs(rng(6) as usize, 3);
                let mut st = Some((0, 0));
                for c in &w {
                    st = st.and_then(|p| t.next(p, c));
                }
                let is_sub = w.is_empty() || s.windows(w.len()).any(|v| v == w.as_slice());
                assert_eq!(st.is_some(), is_sub);
                if let Some((node, len)) = st {
                    assert_eq!(len, w.len());
                    let (l, _, a, b) = t.dat[node];
                    assert!((a..b).contains(&len) && s[x.sa[l]..].starts_with(&w));
                }
            }
        }
    }
}
