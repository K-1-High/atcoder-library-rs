//! 移植元: https://maspypy.github.io/library/string/ の
//! all_pairs_lcp, count_unbordered_string, deque_rolling_hash, enumerate_occurrences, inverse_manacher,
//! inverse_suffix_array, inverse_z_algorithm, lex_max_suffix_for_all_prefix, lex_min_suffix_for_all_prefix,
//! many_string_compare, non_dominated_suffix, online_z_algorithm

use crate::ds::fastset::FastSet;
use crate::graph::base::Graph;
use crate::graph::tree::Tree;
use crate::modint::modint61::ModInt61;
use crate::random::rng;
use crate::string::automaton::AhoCorasick;
use crate::string::misc::{IncrementalLyndonFactorization, z_array};
use crate::string::suffix_array::SuffixArray;
use ac_library::{Dsu, Modulus, StaticModInt};
use std::collections::VecDeque;

// region: AllPairsLcp
/// dp[i][j] = s[i..] と t[j..] の最長共通接頭辞の長さ。$O(|s| |t|)$。
pub fn all_pairs_lcp<T: PartialEq>(s: &[T], t: &[T]) -> Vec<Vec<usize>> {
    let (n, m) = (s.len(), t.len());
    let mut dp = vec![vec![0; m]; n];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            if s[i] == t[j] {
                dp[i][j] = 1 + if i + 1 < n && j + 1 < m { dp[i + 1][j + 1] } else { 0 };
            }
        }
    }
    dp
}
// endregion

// region: CountUnborderedString
/// 長さ 0..=n の、border を持たない文字列(真の接頭辞かつ接尾辞になる空でない文字列がない)の個数。$O(n)$。
/// https://oeis.org/A003000
pub fn count_unbordered_string<M: Modulus>(n: usize, sigma: u64) -> Vec<StaticModInt<M>> {
    // 最短の border は border を持たないので dp[n] = σ^n - Σ_{i <= n/2} dp[i] σ^{n-2i}。差を取ると漸化式になる
    let sg = StaticModInt::<M>::new(sigma);
    let mut dp = vec![StaticModInt::<M>::raw(1); n + 1];
    for i in 1..=n {
        dp[i] = sg * dp[i - 1];
        if i % 2 == 0 {
            dp[i] = dp[i] - dp[i / 2];
        }
    }
    dp
}
// endregion

// region: DequeRollingHash requires=ModInt61,Rng
/// 両端に文字を足したり除いたりできるローリングハッシュ。文字は 0 でない u64。
/// 接頭辞のハッシュを H(n) = dat[n] + a b^n の形で持ち、先頭への追加を a の更新で済ませる。
pub struct DequeRollingHash {
    a: ModInt61,
    base: ModInt61,
    ibase: ModInt61,
    pow_table: Vec<ModInt61>,
    s: VecDeque<u64>,
    dat: VecDeque<ModInt61>,
}

impl Default for DequeRollingHash {
    fn default() -> Self {
        Self::new()
    }
}

impl DequeRollingHash {
    /// 基数は乱数で決める。
    pub fn new() -> Self {
        Self::with_base(ModInt61::new(2 + rng(ModInt61::MOD - 2)))
    }

    /// 基数を指定する(別のハッシュと値を比べたいとき)。
    pub fn with_base(base: ModInt61) -> Self {
        let ibase = base.inv().unwrap();
        Self {
            a: ModInt61::new(0),
            base,
            ibase,
            pow_table: vec![ModInt61::new(1), base],
            s: VecDeque::new(),
            dat: VecDeque::from([ModInt61::new(0)]),
        }
    }

    pub fn base(&self) -> ModInt61 {
        self.base
    }

    pub fn len(&self) -> usize {
        self.s.len()
    }

    pub fn is_empty(&self) -> bool {
        self.s.is_empty()
    }

    pub fn pop_l(&mut self) -> Option<u64> {
        let ch = self.s.pop_front()?;
        self.dat.pop_front();
        self.a = self.a * self.base - ModInt61::new(ch);
        Some(ch)
    }

    pub fn pop_r(&mut self) -> Option<u64> {
        let ch = self.s.pop_back()?;
        self.dat.pop_back();
        Some(ch)
    }

    pub fn add_l(&mut self, ch: u64) {
        assert!(ch % ModInt61::MOD != 0);
        self.s.push_front(ch);
        self.a = (self.a + ModInt61::new(ch)) * self.ibase;
        self.dat.push_front(-self.a);
    }

    pub fn add_r(&mut self, ch: u64) {
        assert!(ch % ModInt61::MOD != 0);
        self.s.push_back(ch);
        let last = *self.dat.back().unwrap();
        self.dat.push_back(last * self.base + ModInt61::new(ch));
    }

    /// 今の列の [l, r) のハッシュ(Σ s[i] b^{r-1-i})。
    pub fn get(&mut self, l: usize, r: usize) -> u64 {
        assert!(l <= r && r <= self.s.len());
        while self.pow_table.len() <= r - l {
            let x = *self.pow_table.last().unwrap() * self.base;
            self.pow_table.push(x);
        }
        (self.dat[r] - self.dat[l] * self.pow_table[r - l]).val()
    }
}
// endregion

// region: EnumerateOccurrences requires=AhoCorasick,Tree,FastSet
/// 相異なる文字列 t_i それぞれについて、s の中での出現位置(開始位置)を昇順に列挙して `f(i, &位置)` を呼ぶ。
/// Aho-Corasick の suffix link の木を重い鎖ごとにたどり、位置の集合を使い回す。$O(\sum |t| + |s| \log^2 |s| + |s| \sqrt{\sum |t|})$。
pub fn enumerate_occurrences<const SIGMA: usize>(s: &[impl Copy + Into<u64>], ts: &[&[impl Copy + Into<u64>]], off: impl Into<u64>, mut f: impl FnMut(usize, &[usize])) {
    let mut trie = AhoCorasick::<SIGMA>::new(off);
    for t in ts {
        trie.add(t);
    }
    trie.build();
    let n = trie.ch.len();
    let mut g = Graph::<usize, false>::new(n);
    let mut children = vec![vec![]; n];
    for i in 1..n {
        g.add(trie.suffix_link[i], i, 1);
        children[trie.suffix_link[i]].push(i);
    }
    g.build();
    let tree = Tree::new(&g, 0);
    let mut tid = vec![usize::MAX; n];
    for (i, &w) in trie.words.iter().enumerate() {
        assert!(tid[w] == usize::MAX, "t は相異なること");
        tid[w] = i;
    }
    // 各ノードに、s を読んでそのノードにいた位置を持たせる
    let mut at = vec![vec![]; n];
    let mut v = 0;
    for (i, &c) in s.iter().enumerate() {
        v = trie.next(v, c);
        at[v].push(i);
    }
    struct St<'a, F> {
        tree: &'a Tree<usize>,
        children: &'a [Vec<usize>],
        at: &'a [Vec<usize>],
        tid: &'a [usize],
        lens: &'a [usize],
        fs: FastSet,
        nxt: Vec<usize>,
        pos: Vec<usize>,
        n: usize,
        f: F,
    }
    impl<F: FnMut(usize, &[usize])> St<'_, F> {
        fn ins_v(&mut self, v: usize) {
            for &i in &self.at[v] {
                if i > 0 {
                    if let Some(a) = self.fs.prev(i - 1) {
                        self.nxt[a] = i;
                    }
                }
                self.nxt[i] = self.fs.next(i).unwrap_or(self.n);
                self.fs.insert(i);
            }
        }
        fn dfs(&mut self, h: usize) {
            let path = self.tree.heavy_path_at(h);
            for &v in &path {
                for &c in &self.children[v] {
                    if self.tree.head[c] != h {
                        self.dfs(c);
                    }
                }
            }
            self.fs.clear();
            // 鎖を下から上へ。部分木の位置を足していく(軽い子の部分木は lid の区間で取れる)
            let mut prv = usize::MAX;
            for &v in path.iter().rev() {
                self.ins_v(v);
                if prv != usize::MAX {
                    for k in self.tree.rid[prv]..self.tree.rid[v] {
                        self.ins_v(self.tree.order[k]);
                    }
                }
                prv = v;
                let t = self.tid[v];
                if t != usize::MAX {
                    let m = self.lens[t];
                    self.pos.clear();
                    let mut i = self.fs.next(0).unwrap_or(self.n);
                    while i < self.n {
                        self.pos.push(i + 1 - m);
                        i = self.nxt[i];
                    }
                    (self.f)(t, &self.pos);
                }
            }
        }
    }
    let lens: Vec<usize> = ts.iter().map(|t| t.len()).collect();
    let len = s.len();
    let mut st = St {
        tree: &tree,
        children: &children,
        at: &at,
        tid: &tid,
        lens: &lens,
        fs: FastSet::new(len.max(1)),
        nxt: vec![0; len],
        pos: vec![],
        n: len,
        f: &mut f,
    };
    st.dfs(0);
}
// endregion

// region: InverseStringArrays
// 「同じ文字」の制約を Dsu で、「違う文字」の制約を隣接リストで持ち、成分ごとに使える最小の文字を貪欲に割り当てる
fn assign_min_letters(n: usize, uf: &mut Dsu, neq: &[Vec<usize>]) -> Option<Vec<usize>> {
    for v in 0..n {
        if neq[v].iter().any(|&w| uf.same(v, w)) {
            return None;
        }
    }
    let mut vs = vec![vec![]; n];
    for v in 0..n {
        vs[uf.leader(v)].push(v);
    }
    let mut ans = vec![usize::MAX; n];
    for v in 0..n {
        let r = uf.leader(v);
        if ans[r] != usize::MAX {
            continue;
        }
        let mut used: Vec<usize> = vs[r]
            .iter()
            .flat_map(|&w| neq[w].iter().map(|&to| ans[to]))
            .filter(|&x| x != usize::MAX)
            .collect();
        used.sort_unstable();
        used.dedup();
        let x = used
            .iter()
            .enumerate()
            .find(|&(i, &u)| i != u)
            .map_or(used.len(), |(i, _)| i);
        for &w in &vs[r] {
            ans[w] = x;
        }
    }
    Some(ans)
}

/// 各位置を中心とする極大な(奇数長の)回文の長さ r[i] から、辞書順最小の列を復元する。矛盾すれば `None`。
pub fn inverse_manacher(r: &[usize]) -> Option<Vec<usize>> {
    let n = r.len();
    assert!(r.iter().all(|x| x % 2 == 1));
    let r: Vec<usize> = r.iter().map(|x| (x + 1) / 2).collect();
    let mut uf = Dsu::new(n.max(1));
    let mut diff = vec![vec![]; n];
    let (mut i, mut j) = (0, 0);
    while i < n {
        while i >= j && i + j < n {
            if r[i] != j {
                if j > 0 {
                    uf.merge(i + j, i - j);
                }
                j += 1;
            } else {
                diff[i + j].push(i - j);
                diff[i - j].push(i + j);
                break;
            }
        }
        if r[i] != j {
            return None;
        }
        let mut k = 1;
        while i >= k && i + k < n && k + r[i - k] < j {
            if r[i + k] != r[i - k] {
                return None;
            }
            k += 1;
        }
        i += k;
        j -= k;
    }
    assign_min_letters(n, &mut uf, &diff)
}

/// 接尾辞配列(0..n の順列)から、それを接尾辞配列に持つ辞書順最小の列を復元する。
/// https://atcoder.jp/contests/arc044/tasks/arc044_d
pub fn inverse_suffix_array(a: &[usize]) -> Vec<usize> {
    let n = a.len();
    let mut rk = vec![usize::MAX; n];
    for (i, &x) in a.iter().enumerate() {
        assert!(x < n && rk[x] == usize::MAX);
        rk[x] = i;
    }
    let mut s = vec![0; n];
    for k in 1..n {
        let (i, j) = (a[k - 1], a[k]);
        s[j] = s[i];
        // 次の文字以降の順位で区別できなければ、文字を 1 つ大きくする
        if i < n - 1 && (j == n - 1 || rk[i + 1] > rk[j + 1]) {
            s[j] += 1;
        }
    }
    s
}

/// Z 配列から、辞書順最小の列を復元する。矛盾すれば `None`。
/// https://atcoder.jp/contests/yahoo-procon2018-final-open/tasks/yahoo_procon2018_final_d
pub fn inverse_z_algorithm(z: &[usize]) -> Option<Vec<usize>> {
    let n = z.len();
    if n == 0 {
        return Some(vec![]);
    }
    if z[0] != n {
        return None;
    }
    let mut uf = Dsu::new(n);
    let mut neq = vec![vec![]; n];
    let (mut i, mut j) = (1, 0);
    while i < n {
        while i + j < n {
            if z[i] != j {
                uf.merge(j, i + j);
                j += 1;
            } else {
                neq[j].push(i + j);
                neq[i + j].push(j);
                break;
            }
        }
        if z[i] != j {
            return None;
        }
        if j == 0 {
            i += 1;
            continue;
        }
        let mut k = 1;
        while i + k < n && k + z[k] < j {
            if z[i + k] != z[k] {
                return None;
            }
            k += 1;
        }
        i += k;
        j -= k;
    }
    assign_min_letters(n, &mut uf, &neq)
}
// endregion

// region: LexSuffixForAllPrefix requires=SuffixArray,Lyndon,ZArray
/// ans[i] = 接頭辞 s[..i] の、辞書順最大の接尾辞の長さ(ans[0] = 0)。$O(|s|)$(接尾辞配列の構築を除く)。
/// https://www.codechef.com/START137A/problems/CABABAA
pub fn lex_max_suffix_for_all_prefix<T: Ord>(s: &[T]) -> Vec<usize> {
    let n = s.len();
    let mut ans = vec![0; n + 1];
    if n == 0 {
        return ans;
    }
    // 接尾辞配列の順に見て、後ろから 1 文字ずつ消していく。
    // 自分より長い(開始位置が前の)ものに抜かされるのは、自分がその接頭辞になったとき。一度抜かされたら戻らない
    let x = SuffixArray::new(s);
    let (sa, lcp) = (&x.sa, &x.lcp);
    let mut rm = vec![vec![]; n];
    let mut st: Vec<(usize, usize)> = vec![];
    for i in 0..n {
        let j = sa[i];
        let mut k = if i == 0 { usize::MAX } else { lcp[i - 1] };
        while st.last().is_some_and(|t| t.0 > j) {
            k = k.min(st.pop().unwrap().1);
        }
        if !st.is_empty() {
            rm[j + k].push(j);
        }
        st.push((j, k));
    }
    let mut p = n - 1;
    let mut ng = vec![false; n];
    for i in (1..=n).rev() {
        while ng[sa[p]] || i <= sa[p] {
            p -= 1;
        }
        ans[i] = i - sa[p];
        for &j in &rm[i - 1] {
            ng[j] = true;
        }
    }
    ans
}

/// ans[i] = 接頭辞 s[..i] の、辞書順最小の(空でない)接尾辞の長さ(ans[0] = 0)。Lyndon 分解の最後の語。$O(|s|)$。
pub fn lex_min_suffix_for_all_prefix<T: Ord + Copy>(s: &[T]) -> Vec<usize> {
    let mut ld = IncrementalLyndonFactorization::new();
    for c in s {
        ld.add(*c);
    }
    ld.minimum_suffix_len
}

/// 「自分より辞書順で小さく、自分の接頭辞でもない接尾辞」が存在しない接尾辞の長さを、短い順に返す。
/// 後ろに文字列を足したとき辞書順最小の接尾辞になりうる候補で、互いに border になっている。
pub fn non_dominated_suffix<T: Ord + Copy>(s: &[T]) -> Vec<usize> {
    let n = s.len();
    let mut ld = IncrementalLyndonFactorization::new();
    for c in s {
        ld.add(*c);
    }
    let rs: Vec<T> = s.iter().rev().copied().collect();
    let z = z_array(&rs);
    let mut ans = vec![];
    let mut cut = ld.factorize();
    while cut.len() >= 2 {
        let r = cut.pop().unwrap();
        let l = *cut.last().unwrap();
        // Lyndon 語 s[l..r] の後ろ(長さ m)が、その語の接頭辞になっているか
        let (len, m) = (r - l, n - r);
        if m > 0 && z[len] < m {
            break;
        }
        ans.push(len + m);
    }
    ans
}
// endregion

// region: ManyStringCompare requires=SuffixArray
/// 複数の文字列の部分文字列どうしを $O(1)$ で比較する(全部を連結して接尾辞配列を作る)。
/// https://qoj.ac/contest/1803/problem/9406
pub struct ManyStringCompare<T> {
    n: usize,
    all: Vec<T>,
    pos: Vec<usize>,
    x: Option<SuffixArray>,
}

impl<T: Ord + Copy> ManyStringCompare<T> {
    pub fn new(strs: &[impl AsRef<[T]>]) -> Self {
        let mut all = vec![];
        let mut pos = vec![0];
        for s in strs {
            all.extend_from_slice(s.as_ref());
            pos.push(all.len());
        }
        let x = (!all.is_empty()).then(|| SuffixArray::new(&all));
        Self {
            n: strs.len(),
            all,
            pos,
            x,
        }
    }

    pub fn length(&self, a: usize) -> usize {
        self.pos[a + 1] - self.pos[a]
    }

    /// S_a[la..ra] と S_b[lb..rb] の最長共通接頭辞の長さ。
    pub fn lcp(&self, a: usize, la: usize, ra: usize, b: usize, lb: usize, rb: usize) -> usize {
        assert!(a < self.n && b < self.n);
        assert!(la <= ra && ra <= self.length(a) && lb <= rb && rb <= self.length(b));
        let m = (ra - la).min(rb - lb);
        if m == 0 {
            return 0;
        }
        self.x.as_ref().unwrap().lcp(self.pos[a] + la, self.pos[b] + lb).min(m)
    }

    /// S_a[la..ra] と S_b[lb..rb] の辞書順の比較。
    pub fn comp3(&self, a: usize, la: usize, ra: usize, b: usize, lb: usize, rb: usize) -> std::cmp::Ordering {
        let (na, nb) = (ra - la, rb - lb);
        let k = self.lcp(a, la, ra, b, lb, rb);
        if k == na.min(nb) {
            return na.cmp(&nb);
        }
        self.all[self.pos[a] + la + k].cmp(&self.all[self.pos[b] + lb + k])
    }

    /// S = S_a[la..ra]、T = S_b[lb..rb] として、S + T と T + S の比較(連結して辞書順最小にする並べ替えの比較関数)。
    pub fn st_ts_comp3(&self, a: usize, la: usize, ra: usize, b: usize, lb: usize, rb: usize) -> std::cmp::Ordering {
        let (na, nb) = (ra - la, rb - lb);
        if na > nb {
            return self.st_ts_comp3(b, lb, rb, a, la, ra).reverse();
        }
        // S T と T S を、長さ na・nb - na・na の 3 つの区間に分けて比べる
        let k = self.comp3(a, la, la + na, b, lb, lb + na);
        if k != std::cmp::Ordering::Equal {
            return k;
        }
        let k = self.comp3(b, lb, lb + nb - na, b, lb + na, rb);
        if k != std::cmp::Ordering::Equal {
            return k;
        }
        self.comp3(b, lb + nb - na, rb, a, la, ra)
    }

    /// 部分文字列 (番号, l, r) を連結した列どうしの比較。
    pub fn comp3_concat(&self, xs: &[(usize, usize, usize)], ys: &[(usize, usize, usize)]) -> std::cmp::Ordering {
        let (mut pa, mut pb, mut ka, mut kb) = (0, 0, 0, 0);
        loop {
            while pa < xs.len() && xs[pa].1 + ka >= xs[pa].2 {
                pa += 1;
                ka = 0;
            }
            while pb < ys.len() && ys[pb].1 + kb >= ys[pb].2 {
                pb += 1;
                kb = 0;
            }
            match (pa == xs.len(), pb == ys.len()) {
                (true, true) => return std::cmp::Ordering::Equal,
                (true, false) => return std::cmp::Ordering::Less,
                (false, true) => return std::cmp::Ordering::Greater,
                _ => {}
            }
            let (a, la, ra) = (xs[pa].0, xs[pa].1 + ka, xs[pa].2);
            let (b, lb, rb) = (ys[pb].0, ys[pb].1 + kb, ys[pb].2);
            let k = self.lcp(a, la, ra, b, lb, rb);
            if k == 0 {
                return self.all[self.pos[a] + la].cmp(&self.all[self.pos[b] + lb]);
            }
            ka += k;
            kb += k;
        }
    }
}
// endregion

// region: OnlineZAlgorithm
/// 文字を 1 つずつ足しながら Z 配列を保つ。`add(c)` は、この追加で一致が途切れた開始位置 j
/// (追加前は s[j..] が全体の接頭辞と一致していて、追加で一致しなくなったもの)をすべて返す。ならし $O(1)$。
/// https://heno239.hatenablog.com/entry/2020/07/07/140651 , https://codeforces.com/problemset/problem/1286/E
pub struct OnlineZAlgorithm<T> {
    s: Vec<T>,
    // 確定した値。None は「まだ末尾まで一致が続いている」
    z: Vec<Option<usize>>,
    memo: Vec<Vec<usize>>,
    p: usize,
}

impl<T: PartialEq> Default for OnlineZAlgorithm<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: PartialEq> OnlineZAlgorithm<T> {
    pub fn new() -> Self {
        Self {
            s: vec![],
            z: vec![],
            memo: vec![],
            p: 1,
        }
    }

    pub fn len(&self) -> usize {
        self.s.len()
    }

    pub fn is_empty(&self) -> bool {
        self.s.is_empty()
    }

    pub fn add(&mut self, c: T) -> Vec<usize> {
        let i = self.s.len();
        self.s.push(c);
        self.z.push(None);
        self.memo.push(vec![]);
        let mut end = vec![];
        if i == 0 {
            return end;
        }
        if self.s[0] != self.s[i] {
            self.z[i] = Some(0);
            end.push(i);
        }
        while self.p <= i {
            if self.z[self.p].is_some() {
                self.p += 1;
            } else if self.s[i - self.p] != self.s[i] {
                let j = self.p;
                self.z[j] = Some(i - j);
                self.memo[i].push(j);
                end.push(j);
                self.p += 1;
            } else {
                break;
            }
        }
        if self.p < i {
            // 一番長く続いている一致 p の中で、対応する位置で途切れたものは、こちらでも途切れる
            let p = self.p;
            for t in 0..self.memo[i - p].len() {
                let j = self.memo[i - p][t] + p;
                self.z[j] = Some(i - j);
                self.memo[i].push(j);
                end.push(j);
            }
        }
        end
    }

    /// 今の列での Z 配列の値 z[i](s と s[i..] の最長共通接頭辞の長さ)。
    pub fn query(&self, i: usize) -> usize {
        self.z[i].unwrap_or(self.s.len() - i)
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use ac_library::Mod998244353;

    fn rs(n: usize, sigma: u64) -> Vec<u8> {
        (0..n).map(|_| b'a' + rng(sigma) as u8).collect()
    }

    #[test]
    fn lcp_table_and_unbordered() {
        for _ in 0..200 {
            let (s, t) = (rs(rng(8) as usize, 2), rs(rng(8) as usize, 2));
            let dp = all_pairs_lcp(&s, &t);
            for i in 0..s.len() {
                for j in 0..t.len() {
                    let want = s[i..].iter().zip(&t[j..]).take_while(|(a, b)| a == b).count();
                    assert_eq!(dp[i][j], want);
                }
            }
        }
        for sigma in 1..=3u64 {
            let got = count_unbordered_string::<Mod998244353>(8, sigma);
            for n in 0..=8usize {
                let mut cnt = 0;
                for code in 0..sigma.pow(n as u32) {
                    let s: Vec<u64> = (0..n).map(|i| code / sigma.pow(i as u32) % sigma).collect();
                    if (1..n).all(|b| s[..b] != s[n - b..]) {
                        cnt += 1;
                    }
                }
                assert_eq!(got[n].val() as u64, cnt, "sigma = {sigma}, n = {n}");
            }
        }
    }

    #[test]
    fn deque_hash() {
        for _ in 0..200 {
            let mut x = DequeRollingHash::new();
            let b = x.base();
            let mut naive: VecDeque<u64> = VecDeque::new();
            for _ in 0..60 {
                match rng(5) {
                    0 | 1 => {
                        let c = 1 + rng(3);
                        x.add_l(c);
                        naive.push_front(c);
                    }
                    2 | 3 => {
                        let c = 1 + rng(3);
                        x.add_r(c);
                        naive.push_back(c);
                    }
                    _ => {
                        if rng(2) == 0 {
                            assert_eq!(x.pop_l(), naive.pop_front());
                        } else {
                            assert_eq!(x.pop_r(), naive.pop_back());
                        }
                    }
                }
                assert_eq!(x.len(), naive.len());
                let n = naive.len();
                let l = rng(n as u64 + 1) as usize;
                let r = l + rng((n - l) as u64 + 1) as usize;
                let want = (l..r).fold(ModInt61::new(0), |h, i| h * b + ModInt61::new(naive[i]));
                assert_eq!(x.get(l, r), want.val());
            }
        }
    }

    #[test]
    fn occurrences() {
        for _ in 0..300 {
            let sigma = 1 + rng(3);
            let s = rs(rng(40) as usize, sigma);
            let mut ts: Vec<Vec<u8>> = (0..rng(8)).map(|_| rs(1 + rng(4) as usize, sigma)).collect();
            ts.sort();
            ts.dedup();
            let refs: Vec<&[u8]> = ts.iter().map(|t| t.as_slice()).collect();
            let mut got = vec![None; ts.len()];
            enumerate_occurrences::<3>(&s, &refs, b'a', |i, pos| {
                assert!(got[i].is_none());
                got[i] = Some(pos.to_vec());
            });
            for (i, t) in ts.iter().enumerate() {
                let want: Vec<usize> = (0..s.len()).filter(|&p| s[p..].starts_with(t)).collect();
                assert_eq!(got[i].as_ref(), Some(&want));
            }
        }
    }

    fn manacher_odd(s: &[usize]) -> Vec<usize> {
        let n = s.len();
        (0..n)
            .map(|i| {
                let mut k = 0;
                while i > k && i + k + 1 < n && s[i - k - 1] == s[i + k + 1] {
                    k += 1;
                }
                2 * k + 1
            })
            .collect()
    }

    fn all_strings(n: usize, sigma: usize) -> Vec<Vec<usize>> {
        (0..sigma.pow(n as u32))
            .map(|code| (0..n).map(|i| code / sigma.pow((n - 1 - i) as u32) % sigma).collect())
            .collect()
    }

    #[test]
    fn inverses() {
        for n in 0..=7usize {
            // 文字列を辞書順に全列挙して、同じ配列を与える最初のものが答え
            let strs = all_strings(n, 4);
            let mut first_m: std::collections::BTreeMap<Vec<usize>, &Vec<usize>> = Default::default();
            let mut first_z: std::collections::BTreeMap<Vec<usize>, &Vec<usize>> = Default::default();
            for s in &strs {
                first_m.entry(manacher_odd(s)).or_insert(s);
                first_z.entry(z_array(s)).or_insert(s);
            }
            for (r, s) in &first_m {
                assert_eq!(inverse_manacher(r).as_ref(), Some(*s));
            }
            for (z, s) in &first_z {
                assert_eq!(inverse_z_algorithm(z).as_ref(), Some(*s));
            }
            // 矛盾する配列
            for _ in 0..200 {
                let r: Vec<usize> = (0..n).map(|_| 1 + 2 * rng(3) as usize).collect();
                if !first_m.contains_key(&r) {
                    let res = inverse_manacher(&r);
                    assert!(res.is_none() || manacher_odd(&res.unwrap()) != r || n > 4, "{r:?}");
                }
                let mut z: Vec<usize> = (0..n).map(|_| rng(n as u64 + 1) as usize).collect();
                if n > 0 {
                    z[0] = n;
                }
                if !first_z.contains_key(&z) && n <= 4 {
                    assert_eq!(inverse_z_algorithm(&z), None, "{z:?}");
                }
            }
        }
        // 4 文字で足りない長さでは、復元した列から配列を作り直して一致を見る
        for _ in 0..500 {
            let n = rng(30) as usize;
            let s: Vec<usize> = (0..n).map(|_| rng(3) as usize).collect();
            let r = manacher_odd(&s);
            let t = inverse_manacher(&r).unwrap();
            assert_eq!(manacher_odd(&t), r);
            assert!(t <= s);
            let z = z_array(&s);
            let t = inverse_z_algorithm(&z).unwrap();
            assert_eq!(z_array(&t), z);
            assert!(t <= s);
            if n > 0 {
                let sa = SuffixArray::new(&s).sa;
                let t = inverse_suffix_array(&sa);
                assert_eq!(SuffixArray::new(&t).sa, sa);
                assert!(t <= s);
            }
        }
        for n in 1..=6usize {
            // 順列を全部試し、辞書順最小であることを全探索と比べる
            let strs = all_strings(n, n);
            let mut first: std::collections::BTreeMap<Vec<usize>, &Vec<usize>> = Default::default();
            for s in &strs {
                first.entry(SuffixArray::new(s).sa).or_insert(s);
            }
            assert_eq!(first.len(), (1..=n).product::<usize>());
            for (sa, s) in &first {
                assert_eq!(&inverse_suffix_array(sa), *s);
            }
        }
    }

    #[test]
    fn lex_suffixes() {
        for _ in 0..500 {
            let s = rs(rng(25) as usize, 1 + rng(3));
            let n = s.len();
            let mx = lex_max_suffix_for_all_prefix(&s);
            let mn = lex_min_suffix_for_all_prefix(&s);
            assert_eq!((mx.len(), mn.len()), (n + 1, n + 1));
            for i in 0..=n {
                let best_max = (0..i).max_by_key(|&j| &s[j..i]).map_or(0, |j| i - j);
                let best_min = (0..i).min_by_key(|&j| &s[j..i]).map_or(0, |j| i - j);
                assert_eq!(mx[i], best_max);
                assert_eq!(mn[i], best_min);
            }
            let got = non_dominated_suffix(&s);
            let want: Vec<usize> = (1..=n)
                .filter(|&k| (1..=n).all(|m| !(s[n - m..] < s[n - k..] && !s[n - k..].starts_with(&s[n - m..]))))
                .collect();
            assert_eq!(got, want, "{:?}", String::from_utf8_lossy(&s));
        }
    }

    #[test]
    fn many_compare() {
        for _ in 0..200 {
            let strs: Vec<Vec<u8>> = (0..1 + rng(4)).map(|_| rs(rng(8) as usize, 2)).collect();
            let refs: Vec<&[u8]> = strs.iter().map(|t| t.as_slice()).collect();
            let x = ManyStringCompare::new(&refs);
            let pick = || {
                let a = rng(strs.len() as u64) as usize;
                let l = rng(strs[a].len() as u64 + 1) as usize;
                let r = l + rng((strs[a].len() - l) as u64 + 1) as usize;
                (a, l, r)
            };
            for _ in 0..50 {
                let ((a, la, ra), (b, lb, rb)) = (pick(), pick());
                let (s, t) = (&strs[a][la..ra], &strs[b][lb..rb]);
                assert_eq!(
                    x.lcp(a, la, ra, b, lb, rb),
                    s.iter().zip(t).take_while(|(p, q)| p == q).count()
                );
                assert_eq!(x.comp3(a, la, ra, b, lb, rb), s.cmp(t));
                assert_eq!(
                    x.st_ts_comp3(a, la, ra, b, lb, rb),
                    [s, t].concat().cmp(&[t, s].concat())
                );
                let xs: Vec<(usize, usize, usize)> = (0..rng(4)).map(|_| pick()).collect();
                let ys: Vec<(usize, usize, usize)> = (0..rng(4)).map(|_| pick()).collect();
                let cat = |v: &[(usize, usize, usize)]| -> Vec<u8> {
                    v.iter().flat_map(|&(i, l, r)| strs[i][l..r].to_vec()).collect()
                };
                assert_eq!(x.comp3_concat(&xs, &ys), cat(&xs).cmp(&cat(&ys)));
            }
        }
    }

    #[test]
    fn online_z() {
        for _ in 0..300 {
            let s = rs(rng(30) as usize, 1 + rng(3));
            let mut x = OnlineZAlgorithm::new();
            let mut alive: Vec<usize> = vec![];
            for i in 0..s.len() {
                let mut ended = x.add(s[i]);
                ended.sort();
                // 追加前に末尾まで一致していた開始位置(と新しい位置 i)のうち、一致が途切れたもの
                let mut cand = alive.clone();
                cand.push(i);
                let z = z_array(&s[..=i]);
                let mut want: Vec<usize> = cand.iter().copied().filter(|&j| j > 0 && j + z[j] < i + 1).collect();
                want.sort();
                assert_eq!(ended, want);
                alive = (1..=i).filter(|&j| j + z[j] == i + 1).collect();
                for j in 0..=i {
                    assert_eq!(x.query(j), z[j]);
                }
            }
        }
    }
}
