//! 移植元: https://maspypy.github.io/library/string/trie.hpp
//! https://maspypy.github.io/library/string/palindromic_tree.hpp
//! https://maspypy.github.io/library/string/suffix_automaton.hpp

use crate::graph::base::Graph;
use crate::graph::tree::Tree;

// region: AhoCorasick
/// 文字の種類が SIGMA 個の Trie に、Aho-Corasick の suffix link と遷移表を足したもの。
/// 文字は `c - off` が 0..SIGMA になるもの。`char` でも `u8` でもよい(英小文字なら off = 'a')。
/// `add` で単語を足し、`build` のあと `next(v, c)` で「今まで読んだ文字列の、Trie にある最長の接尾辞」を遷移する。
pub struct AhoCorasick<const SIGMA: usize> {
    pub ch: Vec<[Option<usize>; SIGMA]>,
    /// 遷移表(build 後): v で文字 c を読んだ後のノード
    pub nxt: Vec<[usize; SIGMA]>,
    pub parent: Vec<Option<usize>>,
    pub suffix_link: Vec<usize>,
    /// 単語ごとの終端ノード
    pub words: Vec<usize>,
    /// 根から BFS 順(build 後)
    pub bfs: Vec<usize>,
    off: u64,
}

impl<const SIGMA: usize> AhoCorasick<SIGMA> {
    pub fn new(off: impl Into<u64>) -> Self {
        Self {
            ch: vec![[None; SIGMA]],
            nxt: vec![],
            parent: vec![None],
            suffix_link: vec![0],
            words: vec![],
            bfs: vec![],
            off: off.into(),
        }
    }

    pub fn add(&mut self, s: &[impl Copy + Into<u64>]) -> usize {
        let mut v = 0;
        for &c in s {
            let c = (c.into() - self.off) as usize;
            v = match self.ch[v][c] {
                Some(w) => w,
                None => {
                    self.ch.push([None; SIGMA]);
                    self.parent.push(Some(v));
                    self.suffix_link.push(0);
                    let w = self.ch.len() - 1;
                    self.ch[v][c] = Some(w);
                    w
                }
            };
        }
        self.words.push(v);
        v
    }

    pub fn build(&mut self) {
        let n = self.ch.len();
        self.nxt = vec![[0; SIGMA]; n];
        self.bfs = vec![0];
        let mut i = 0;
        while i < self.bfs.len() {
            let v = self.bfs[i];
            i += 1;
            if v != 0 {
                self.nxt[v] = self.nxt[self.suffix_link[v]];
            }
            for c in 0..SIGMA {
                if let Some(w) = self.ch[v][c] {
                    self.suffix_link[w] = if v == 0 { 0 } else { self.nxt[v][c] };
                    self.nxt[v][c] = w;
                    self.bfs.push(w);
                }
            }
        }
    }

    pub fn next(&self, v: usize, c: impl Into<u64>) -> usize {
        self.nxt[v][(c.into() - self.off) as usize]
    }

    /// ノードごとの「そのノードの文字列の接尾辞になっている単語の数」。
    /// テキストを読みながらこの値を足すと、全単語の出現回数の合計になる。
    pub fn count(&self) -> Vec<usize> {
        let mut cnt = vec![0; self.ch.len()];
        self.words.iter().for_each(|&w| cnt[w] += 1);
        for &v in &self.bfs[1..] {
            cnt[v] += cnt[self.suffix_link[v]];
        }
        cnt
    }
}
// endregion

// region: PalindromicTree
/// 回文木。文字列に現れる相異なる回文(高々 n 個)をノードにする。
/// ノード 0 は長さ -1 の仮の根、1 は空文字列。`path[i]` は s[0..i) の最長回文接尾辞のノード。
pub struct PalindromicTree<const SIGMA: usize> {
    pub to: Vec<[Option<usize>; SIGMA]>,
    pub link: Vec<usize>,
    /// 回文の長さ(ノード 0 は -1)
    pub length: Vec<i64>,
    /// 出現位置の1つ [l, r)
    pub pos: Vec<(usize, usize)>,
    /// link 先との長さの差
    pub diff: Vec<i64>,
    /// series link: link を、diff が変わるところまでたどった先
    pub slink: Vec<usize>,
    pub path: Vec<usize>,
}

impl<const SIGMA: usize> PalindromicTree<SIGMA> {
    pub fn new(s: &[impl Copy + Into<u64>], off: impl Into<u64>) -> Self {
        let off = off.into();
        let mut t = Self {
            to: vec![[None; SIGMA]; 2],
            link: vec![0, 0],
            length: vec![-1, 0],
            pos: vec![(0, 0); 2],
            diff: vec![0, 0],
            slink: vec![0, 0],
            path: vec![],
        };
        let s: Vec<usize> = s.iter().map(|&c| (c.into() - off) as usize).collect();
        // i の直前に、ノード p の回文の1つ前の文字 s[i-1-len] が c なら伸ばせる
        let fits = |t: &Self, p: usize, i: usize, c: usize| {
            let j = i as i64 - 1 - t.length[p];
            j >= 0 && s[j as usize] == c
        };
        let mut p = 1;
        for i in 0..s.len() {
            t.path.push(p);
            let c = s[i];
            while p != 0 && !fits(&t, p, i, c) {
                p = t.link[p];
            }
            if let Some(w) = t.to[p][c] {
                p = w;
                continue;
            }
            let l = (i as i64 - 1 - t.length[p]) as usize;
            let mut link = 1;
            if p != 0 {
                let mut q = t.link[p];
                while !fits(&t, q, i, c) {
                    q = t.link[q];
                }
                link = t.to[q][c].unwrap();
            }
            let w = t.to.len();
            t.to.push([None; SIGMA]);
            t.link.push(link);
            t.length.push((i + 1 - l) as i64);
            t.pos.push((l, i + 1));
            let d = (i + 1 - l) as i64 - t.length[link];
            t.diff.push(d);
            t.slink.push(if d == t.diff[link] { t.slink[link] } else { link });
            t.to[p][c] = Some(w);
            p = w;
        }
        t.path.push(p);
        t
    }

    /// 相異なる回文の数(空文字列を除く)
    pub fn distinct(&self) -> usize {
        self.to.len() - 2
    }

    /// s[l..r) の接尾辞である回文のうち最長のものの長さ(l < r)。
    /// 回文接尾辞の長さは等差数列 $O(\log n)$ 本に分かれるので、series link で列ごとに飛ぶ。
    pub fn max_suffix_length(&self, l: usize, r: usize) -> usize {
        assert!(l < r && r < self.path.len());
        let n = (r - l) as i64;
        let mut v = self.path[r];
        while v > 1 {
            let (d, hi, u) = (self.diff[v], self.length[v], self.slink[v]);
            let low = self.length[u] + d;
            if hi <= n {
                return hi as usize;
            }
            if low <= n {
                // hi - x d <= n となる最小の x
                let x = (hi - n + d - 1) / d;
                return (hi - x * d) as usize;
            }
            v = u;
        }
        unreachable!()
    }

    /// ノードごとの出現回数(0, 1 は 0)
    pub fn count(&self) -> Vec<usize> {
        let mut res = vec![0; self.to.len()];
        self.path.iter().for_each(|&p| res[p] += 1);
        for k in (2..self.to.len()).rev() {
            res[self.link[k]] += res[k];
        }
        res[0] = 0;
        res[1] = 0;
        res
    }
}
// endregion

// region: SuffixAutomaton requires=Tree
/// 接尾辞オートマトン。s の部分文字列を、終了位置の集合が同じものごとにまとめた DAG。ノード数 2n 以下。
/// ノード v は長さ (max_len[link[v]], max_len[v]] の部分文字列を表す。
/// ノード番号は max_len の昇順に付け直してあるので、link も遷移も番号の小さい方から大きい方へ向く。
pub struct SuffixAutomaton<const SIGMA: usize> {
    pub nxt: Vec<[Option<usize>; SIGMA]>,
    pub link: Vec<Option<usize>>,
    pub max_len: Vec<usize>,
    /// ノードの部分文字列の出現回数
    pub occ: Vec<usize>,
    /// 終了位置(部分文字列の直後の添字)の最小と最大
    pub min_pos: Vec<usize>,
    pub max_pos: Vec<usize>,
    /// pos[i] = 接頭辞 s[0..i) のノード
    pub pos: Vec<usize>,
}

impl<const SIGMA: usize> SuffixAutomaton<SIGMA> {
    pub fn new(s: &[impl Copy + Into<u64>], off: impl Into<u64>) -> Self {
        let off = off.into();
        let n = s.len();
        let mut t = Self {
            nxt: vec![[None; SIGMA]],
            link: vec![None],
            max_len: vec![0],
            occ: Vec::new(),
            min_pos: Vec::new(),
            max_pos: Vec::new(),
            pos: vec![0],
        };
        let mut last = 0;
        for &ch in s {
            let c = (ch.into() - off) as usize;
            let cur = t.push(t.max_len[last] + 1, None);
            let mut p = Some(last);
            while let Some(q) = p {
                if t.nxt[q][c].is_some() {
                    break;
                }
                t.nxt[q][c] = Some(cur);
                p = t.link[q];
            }
            match p {
                None => t.link[cur] = Some(0),
                Some(p) => {
                    let q = t.nxt[p][c].unwrap();
                    if t.max_len[p] + 1 == t.max_len[q] {
                        t.link[cur] = Some(q);
                    } else {
                        // q を分割して、長さ max_len[p] + 1 までの部分を clone に移す
                        let clone = t.push(t.max_len[p] + 1, t.link[q]);
                        t.nxt[clone] = t.nxt[q];
                        t.link[q] = Some(clone);
                        t.link[cur] = Some(clone);
                        let mut p = Some(p);
                        while let Some(x) = p {
                            if t.nxt[x][c] != Some(q) {
                                break;
                            }
                            t.nxt[x][c] = Some(clone);
                            p = t.link[x];
                        }
                    }
                }
            }
            last = cur;
            t.pos.push(last);
        }
        let m = t.max_len.len();
        let (mut occ, mut min_pos, mut max_pos) = (vec![0; m], vec![usize::MAX; m], vec![0; m]);
        for (i, &v) in t.pos.iter().enumerate() {
            occ[v] += 1;
            min_pos[v] = min_pos[v].min(i);
            max_pos[v] = max_pos[v].max(i);
        }
        // max_len の昇順に並べる(数え上げソート)。長い方から link 先へ情報を集める
        let mut cnt = vec![0; n + 2];
        for &l in &t.max_len {
            cnt[l + 1] += 1;
        }
        for i in 0..=n {
            cnt[i + 1] += cnt[i];
        }
        let mut ord = vec![0; m];
        for v in 0..m {
            ord[cnt[t.max_len[v]]] = v;
            cnt[t.max_len[v]] += 1;
        }
        for &v in ord.iter().skip(1).rev() {
            let p = t.link[v].unwrap();
            occ[p] += occ[v];
            min_pos[p] = min_pos[p].min(min_pos[v]);
            max_pos[p] = max_pos[p].max(max_pos[v]);
        }
        // 番号の付け直し
        let mut new_idx = vec![0; m];
        ord.iter().enumerate().for_each(|(i, &v)| new_idx[v] = i);
        let re = |x: Option<usize>| x.map(|v| new_idx[v]);
        Self {
            nxt: ord.iter().map(|&v| t.nxt[v].map(re)).collect(),
            link: ord.iter().map(|&v| re(t.link[v])).collect(),
            max_len: ord.iter().map(|&v| t.max_len[v]).collect(),
            occ: ord.iter().map(|&v| occ[v]).collect(),
            min_pos: ord.iter().map(|&v| min_pos[v]).collect(),
            max_pos: ord.iter().map(|&v| max_pos[v]).collect(),
            pos: t.pos.iter().map(|&v| new_idx[v]).collect(),
        }
    }

    fn push(&mut self, len: usize, link: Option<usize>) -> usize {
        self.nxt.push([None; SIGMA]);
        self.link.push(link);
        self.max_len.push(len);
        self.nxt.len() - 1
    }

    /// 相異なる部分文字列の数(空文字列を除く)
    pub fn distinct(&self) -> usize {
        (1..self.max_len.len())
            .map(|v| self.max_len[v] - self.max_len[self.link[v].unwrap()])
            .sum()
    }

    /// t が部分文字列として何回出現するか
    pub fn occurrences(&self, t: &[impl Copy + Into<u64>], off: impl Into<u64>) -> usize {
        let off = off.into();
        let mut v = 0;
        for &ch in t {
            match self.nxt[v][(ch.into() - off) as usize] {
                Some(w) => v = w,
                None => return 0,
            }
        }
        self.occ[v]
    }

    /// ノード v が表す文字列の長さの半開区間。
    pub fn len_range(&self, v: usize) -> (usize, usize) {
        match self.link[v] {
            None => (0, 1),
            Some(p) => (self.max_len[p] + 1, self.max_len[v] + 1),
        }
    }

    /// link をたどる木(根は 0)。`find_node` に渡す。
    pub fn build_tree(&self) -> Tree<i64> {
        let m = self.max_len.len();
        let mut g = Graph::<i64, false>::new(m);
        for v in 1..m {
            g.add(self.link[v].unwrap(), v, 1);
        }
        g.build();
        Tree::new(&g, 0)
    }

    /// 部分文字列 s[l..r) を表す (ノード, 長さ)。
    pub fn find_node(&self, tree: &Tree<i64>, l: usize, r: usize) -> (usize, usize) {
        assert!(l <= r && r < self.pos.len());
        if l == r {
            return (0, 0);
        }
        let k = r - l;
        // 接頭辞 s[0..r) のノードから link を上り、長さ k をまだ含む最後のノード
        let v = tree.max_path(|u| self.max_len[u] >= k, self.pos[r], 0).unwrap();
        (v, k)
    }

    /// 相異なる部分文字列(空文字列を除く)を辞書順に並べたときの k 番目(0 始まり)を、文字番号(`c - off`)の列で返す。
    /// k が範囲外なら `None`。呼ぶたびに各ノードから先の個数を数え直すので、1 回あたり $O(n \sigma)$
    /// (shortcut: 同じ SAM に何度も聞くなら個数の表を使い回す形にする)。
    pub fn kth_substring(&self, k: usize) -> Option<Vec<usize>> {
        let m = self.max_len.len();
        // cnt[v] = v から先に読める文字列の数(空文字列を含む)。遷移は番号の増える向きなので後ろから決まる
        let mut cnt = vec![1usize; m];
        for v in (0..m).rev() {
            for &w in self.nxt[v].iter().flatten() {
                cnt[v] += cnt[w];
            }
        }
        // 根の空文字列が 0 番目になるので、1 つずらす
        let mut k = k + 1;
        if k >= cnt[0] {
            return None;
        }
        let (mut v, mut res) = (0, Vec::new());
        while k > 0 {
            k -= 1;
            for (c, &w) in self.nxt[v].iter().enumerate() {
                let Some(w) = w else { continue };
                if k < cnt[w] {
                    res.push(c);
                    v = w;
                    break;
                }
                k -= cnt[w];
            }
        }
        Some(res)
    }

    /// 状態 (ノード, 長さ) に文字 c を足す。s の部分文字列でなくなる場合は、部分文字列になる最長の接尾辞へ移る。
    pub fn next(&self, state: (usize, usize), c: impl Into<u64>, off: impl Into<u64>) -> (usize, usize) {
        let c = (c.into() - off.into()) as usize;
        let (mut v, mut k) = state;
        while v != 0 && self.nxt[v][c].is_none() {
            v = self.link[v].unwrap();
            k = self.max_len[v];
        }
        match self.nxt[v][c] {
            Some(to) => (to, k + 1),
            None => (0, 0),
        }
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;
    use std::collections::HashSet;

    fn rand_s(n: usize) -> Vec<u8> {
        (0..n).map(|_| b'a' + rng(3) as u8).collect()
    }

    fn occ(s: &[u8], t: &[u8]) -> usize {
        if t.is_empty() {
            return s.len() + 1;
        }
        s.windows(t.len()).filter(|w| *w == t).count()
    }

    #[test]
    fn kth_substring_naive() {
        for _ in 0..300 {
            let s = rand_s(rng(12) as usize);
            let mut subs: Vec<Vec<usize>> = (0..s.len())
                .flat_map(|i| (i + 1..=s.len()).map(move |j| (i, j)))
                .map(|(i, j)| s[i..j].iter().map(|&c| (c - b'a') as usize).collect())
                .collect();
            subs.sort_unstable();
            subs.dedup();
            let sam = SuffixAutomaton::<3>::new(&s, b'a');
            for k in 0..=subs.len() + 1 {
                assert_eq!(sam.kth_substring(k), subs.get(k).cloned());
            }
        }
    }

    #[test]
    fn naive() {
        for _ in 0..200 {
            let s = rand_s(rng(15) as usize);
            let sr = &s;
            let subs: HashSet<&[u8]> = (0..s.len())
                .flat_map(|i| (i + 1..=sr.len()).map(move |j| &sr[i..j]))
                .collect();
            let sam = SuffixAutomaton::<3>::new(&s, b'a');
            assert_eq!(sam.distinct(), subs.len());
            for _ in 0..10 {
                let t = rand_s(rng(4) as usize);
                assert_eq!(sam.occurrences(&t, b'a'), occ(&s, &t));
            }
            let pt = PalindromicTree::<3>::new(&s, b'a');
            let pals: Vec<&[u8]> = subs.iter().copied().filter(|t| t.iter().eq(t.iter().rev())).collect();
            assert_eq!(pt.distinct(), pals.len());
            let cnt = pt.count();
            for v in 2..pt.to.len() {
                let (l, r) = pt.pos[v];
                assert_eq!(cnt[v], occ(&s, &s[l..r]));
                assert_eq!((r - l) as i64, pt.length[v]);
            }
            // Aho-Corasick: 全単語の出現回数の合計
            let words: Vec<Vec<u8>> = (0..1 + rng(4)).map(|_| rand_s(1 + rng(3) as usize)).collect();
            let mut ac = AhoCorasick::<3>::new(b'a');
            words.iter().for_each(|w| {
                ac.add(w);
            });
            ac.build();
            let c = ac.count();
            let (mut v, mut total) = (0, 0);
            for &ch in &s {
                v = ac.next(v, ch);
                total += c[v];
            }
            assert_eq!(total, words.iter().map(|w| occ(&s, w)).sum::<usize>());
        }
    }

    #[test]
    fn deferred_parts() {
        for _ in 0..300 {
            let n = 1 + rng(14) as usize;
            let s = rand_s(n);
            let is_pal = |l: usize, r: usize| (l..r).all(|i| s[i] == s[l + r - 1 - i]);
            let pt = PalindromicTree::<3>::new(&s, b'a');
            for v in 2..pt.to.len() {
                assert_eq!(pt.diff[v], pt.length[v] - pt.length[pt.link[v]]);
                // series link: diff が同じあいだ link をたどった先
                let mut u = pt.link[v];
                while u > 1 && pt.diff[u] == pt.diff[v] {
                    u = pt.link[u];
                }
                assert_eq!(pt.slink[v], u);
            }
            for l in 0..n {
                for r in l + 1..=n {
                    let want = (1..=r - l).rev().find(|&k| is_pal(r - k, r)).unwrap();
                    assert_eq!(pt.max_suffix_length(l, r), want);
                }
            }

            let sam = SuffixAutomaton::<3>::new(&s, b'a');
            let m = sam.max_len.len();
            for v in 1..m {
                assert!(sam.link[v].unwrap() < v);
                assert!(sam.nxt[v].iter().flatten().all(|&to| v < to));
            }
            let tree = sam.build_tree();
            for l in 0..=n {
                for r in l..=n {
                    let (v, k) = sam.find_node(&tree, l, r);
                    assert_eq!(k, r - l);
                    let (a, b) = sam.len_range(v);
                    assert!(a <= k && k < b);
                    if l < r {
                        // 終了位置の一覧
                        let ends: Vec<usize> = (k..=n).filter(|&e| s[e - k..e] == s[l..r]).collect();
                        assert_eq!(sam.occ[v], ends.len());
                        assert_eq!((sam.min_pos[v], sam.max_pos[v]), (ends[0], *ends.last().unwrap()));
                        // 文字を順に読んでも同じノードに着く
                        let mut st = (0, 0);
                        for &c in &s[l..r] {
                            st = sam.next(st, c, b'a');
                        }
                        assert_eq!(st, (v, k));
                    }
                }
            }
            // 別の文字列を読ませる: 状態の長さ = s の部分文字列である最長の接尾辞
            let t = rand_s(20);
            let mut st = (0, 0);
            for i in 0..t.len() {
                st = sam.next(st, t[i], b'a');
                let want = (0..=i + 1)
                    .rev()
                    .find(|&k| k == 0 || s.windows(k).any(|w| w == &t[i + 1 - k..=i]))
                    .unwrap();
                assert_eq!(st.1, want);
            }
        }
    }
}
