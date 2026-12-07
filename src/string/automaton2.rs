//! 移植元: https://maspypy.github.io/library/string/ の
//! generalized_suffix_automaton, double_ended_palindromic_tree, basic_substring_structure, substring_abundant_string

use crate::graph::base::Graph;
use crate::graph::tree::Tree;
use crate::modint::modint61::ModInt61;
use crate::random::rng;
use crate::seq::misc::CartesianTree;
use crate::string::basic::run_length;
use crate::string::suffix_array::SuffixArray;
use rustc_hash::FxHashMap;

// region: GeneralizedSuffixAutomaton requires=Tree
/// 複数の文字列(または Trie)に対する接尾辞オートマトン。どれかの文字列の部分文字列を、ちょうど 1 つのノードの
/// 1 つの長さとして表す。ノード番号は max_len の昇順で、link も遷移も番号の小さいほうから大きいほうへ向く。
pub struct GeneralizedSuffixAutomaton<const SIGMA: usize> {
    pub nxt: Vec<[Option<usize>; SIGMA]>,
    pub link: Vec<Option<usize>>,
    pub max_len: Vec<usize>,
}

const GSA_NIL: usize = usize::MAX;

impl<const SIGMA: usize> GeneralizedSuffixAutomaton<SIGMA> {
    /// 文字は `c - off` が 0..SIGMA になるもの(`char` でも `u8` でもよい)。
    pub fn new<T: Copy + Into<u64>>(strs: &[impl AsRef<[T]>], off: impl Into<u64>) -> Self {
        let off = off.into();
        let mut ch: Vec<[Option<usize>; SIGMA]> = vec![[None; SIGMA]];
        for s in strs {
            let mut v = 0;
            for &c in s.as_ref() {
                let c = (c.into() - off) as usize;
                v = match ch[v][c] {
                    Some(w) => w,
                    None => {
                        ch.push([None; SIGMA]);
                        let w = ch.len() - 1;
                        ch[v][c] = Some(w);
                        w
                    }
                };
            }
        }
        Self::from_trie(&ch)
    }

    /// Trie(`ch[v][c]` が子、根は 0)から作る。$O(n \sigma)$。
    pub fn from_trie(ch: &[[Option<usize>; SIGMA]]) -> Self {
        let n = ch.len();
        let mut nxt: Vec<[usize; SIGMA]> = vec![[GSA_NIL; SIGMA]];
        let mut link = vec![GSA_NIL];
        let mut max_len = vec![0usize];
        // Trie を深さの昇順(BFS)で処理する
        let mut trie_pos = vec![0; n];
        let mut que = vec![0];
        let mut ql = 0;
        while ql < que.len() {
            let v = que[ql];
            ql += 1;
            for c in 0..SIGMA {
                if let Some(w) = ch[v][c] {
                    trie_pos[w] = Self::add_single(&mut nxt, &mut link, &mut max_len, trie_pos[v], c);
                    que.push(w);
                }
            }
        }
        // max_len の昇順に番号を付け直す
        let m = nxt.len();
        let mx = *max_len.iter().max().unwrap();
        let mut cnt = vec![0; mx + 2];
        for &l in &max_len {
            cnt[l + 1] += 1;
        }
        for i in 0..=mx {
            cnt[i + 1] += cnt[i];
        }
        let mut ord = vec![0; m];
        for v in 0..m {
            ord[cnt[max_len[v]]] = v;
            cnt[max_len[v]] += 1;
        }
        let mut new_idx = vec![0; m];
        ord.iter().enumerate().for_each(|(i, &v)| new_idx[v] = i);
        let re = |x: usize| (x != GSA_NIL).then(|| new_idx[x]);
        Self {
            nxt: ord.iter().map(|&v| nxt[v].map(re)).collect(),
            link: ord.iter().map(|&v| re(link[v])).collect(),
            max_len: ord.iter().map(|&v| max_len[v]).collect(),
        }
    }

    // Trie の辺 p --c--> ? を足す。p は深さの昇順に来る
    fn add_single(
        nxt: &mut Vec<[usize; SIGMA]>,
        link: &mut Vec<usize>,
        max_len: &mut Vec<usize>,
        p: usize,
        c: usize,
    ) -> usize {
        // q を、長さ len までの部分(clone)と残りに分ける
        let split = |nxt: &mut Vec<[usize; SIGMA]>,
                     link: &mut Vec<usize>,
                     max_len: &mut Vec<usize>,
                     mut x: usize,
                     q: usize,
                     len: usize|
         -> usize {
            let clone = nxt.len();
            nxt.push(nxt[q]);
            link.push(link[q]);
            max_len.push(len);
            while x != GSA_NIL && nxt[x][c] == q {
                nxt[x][c] = clone;
                x = link[x];
            }
            link[q] = clone;
            clone
        };
        if nxt[p][c] != GSA_NIL {
            // すでに遷移がある。遷移先の長さがちょうどなら使い回し、飛んでいれば分ける
            let q = nxt[p][c];
            if max_len[p] + 1 == max_len[q] {
                return q;
            }
            return split(nxt, link, max_len, p, q, max_len[p] + 1);
        }
        let cur = nxt.len();
        nxt.push([GSA_NIL; SIGMA]);
        link.push(GSA_NIL);
        max_len.push(max_len[p] + 1);
        let mut x = p;
        while x != GSA_NIL && nxt[x][c] == GSA_NIL {
            nxt[x][c] = cur;
            x = link[x];
        }
        if x == GSA_NIL {
            link[cur] = 0;
            return cur;
        }
        let q = nxt[x][c];
        link[cur] = if max_len[x] + 1 == max_len[q] {
            q
        } else {
            split(nxt, link, max_len, x, q, max_len[x] + 1)
        };
        cur
    }

    pub fn n_node(&self) -> usize {
        self.nxt.len()
    }

    /// ノード v が表す文字列の長さの半開区間。
    pub fn len_range(&self, v: usize) -> (usize, usize) {
        match self.link[v] {
            None => (0, 1),
            Some(p) => (self.max_len[p] + 1, self.max_len[v] + 1),
        }
    }

    /// 相異なる部分文字列の数(空文字列を除く)。
    pub fn distinct(&self) -> usize {
        (1..self.n_node())
            .map(|v| self.max_len[v] - self.max_len[self.link[v].unwrap()])
            .sum()
    }

    /// link をたどる木(根は 0)。
    pub fn build_tree(&self) -> Tree<i64> {
        let m = self.n_node();
        let mut g = Graph::<i64, false>::new(m);
        for v in 1..m {
            g.add(self.link[v].unwrap(), v, 1);
        }
        g.build();
        Tree::new(&g, 0)
    }

    /// 状態 (ノード, 長さ) に文字 c(`c - off` が 0..SIGMA)を足す。どの文字列の部分文字列でもなくなる場合は、
    /// 部分文字列になる最長の接尾辞へ移る。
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

// region: DoubleEndedPalindromicTree
#[derive(Clone)]
struct DeptNode<const SIGMA: usize> {
    // 両端に同じ文字を足してできる回文 / 両端を除いてできる回文
    to: [usize; SIGMA],
    par: usize,
    // 最長の(真の)回文接尾辞
    link: usize,
    length: i64,
    cnt: usize,
    // link の木での子の個数
    linkcnt: usize,
    // direct_link[c] = w: str(v) + c の最長の回文接尾辞が c + str(w) + c(メモ)
    direct_link: [usize; SIGMA],
}

#[derive(Clone, Copy, Default)]
struct DeptCell {
    c: usize,
    // その位置から左・右へ伸びる極大回文が surface ならそのノード、そうでなければ EVEN
    left_surface: usize,
    right_surface: usize,
}

/// 両端への追加と削除ができる回文木。相異なる回文の数と、最長の回文接頭辞・接尾辞を保つ。
/// https://arxiv.org/abs/2210.02292 , https://codeforces.com/contest/1738/submission/263034583
pub struct DoubleEndedPalindromicTree<const SIGMA: usize> {
    nodes: Vec<DeptNode<SIGMA>>,
    free: Vec<usize>,
    mask: i64,
    dat: Vec<DeptCell>,
    // 文字列は全体の添字の [l, r)
    l: i64,
    r: i64,
    num_node: usize,
    off: u64,
}

const DEPT_NIL: usize = usize::MAX;
const DEPT_ODD: usize = 0;
const DEPT_EVEN: usize = 1;

impl<const SIGMA: usize> DoubleEndedPalindromicTree<SIGMA> {
    /// `max_size`: 同時に持つ長さの上限。文字は `c - off` が 0..SIGMA になるもの(`char` でも `u8` でもよい)。
    pub fn new(max_size: usize, off: impl Into<u64>) -> Self {
        // リングバッファの添字を mask で巻き戻すので、容量は 2 のべき(max_size + 1 以上)
        let m = (max_size + 1).next_power_of_two().max(4);
        let mut t = Self {
            nodes: vec![],
            free: vec![],
            mask: m as i64 - 1,
            dat: vec![DeptCell::default(); m],
            l: 0,
            r: 0,
            num_node: 0,
            off: off.into(),
        };
        t.new_node(DEPT_NIL, DEPT_NIL, -1, 0);
        t.new_node(DEPT_NIL, DEPT_ODD, 0, 0);
        t.nodes[DEPT_ODD].cnt = usize::MAX / 2;
        t.nodes[DEPT_EVEN].cnt = usize::MAX / 2;
        t
    }

    fn new_node(&mut self, par: usize, link: usize, length: i64, c: usize) -> usize {
        self.num_node += 1;
        let node = DeptNode {
            to: [DEPT_NIL; SIGMA],
            par,
            link,
            length,
            cnt: 0,
            linkcnt: 0,
            direct_link: [DEPT_NIL; SIGMA],
        };
        if link != DEPT_NIL {
            self.nodes[link].linkcnt += 1;
        }
        let p = match self.free.pop() {
            Some(p) => {
                self.nodes[p] = node;
                p
            }
            None => {
                self.nodes.push(node);
                self.nodes.len() - 1
            }
        };
        if par != DEPT_NIL {
            self.nodes[par].to[c] = p;
        }
        p
    }

    fn remove_node(&mut self, v: usize, c: usize) {
        self.num_node -= 1;
        let p = self.nodes[v].par;
        debug_assert_eq!(self.nodes[p].to[c], v);
        self.nodes[p].to[c] = DEPT_NIL;
        let k = self.nodes[v].link;
        self.nodes[k].linkcnt -= 1;
        self.free.push(v);
    }

    #[inline]
    fn at(&self, i: i64) -> usize {
        (i & self.mask) as usize
    }

    fn suffix_node(&self) -> usize {
        if self.l == self.r {
            DEPT_EVEN
        } else {
            self.dat[self.at(self.r - 1)].left_surface
        }
    }

    fn prefix_node(&self) -> usize {
        if self.l == self.r {
            DEPT_EVEN
        } else {
            self.dat[self.at(self.l)].right_surface
        }
    }

    // str(v) の回文接尾辞 p(真のもの)で、その外側の文字が c であるような最長のもの。
    // `outer(len)` は、長さ len の回文接尾辞(接頭辞)の外側の文字の位置
    fn direct(&mut self, mut v: usize, c: usize, outer: impl Fn(i64) -> i64) -> usize {
        let mut path = vec![];
        let res = loop {
            let w = self.nodes[v].direct_link[c];
            if w != DEPT_NIL {
                break w;
            }
            path.push(v);
            let p = self.nodes[v].link;
            if self.dat[self.at(outer(self.nodes[p].length))].c == c {
                break p;
            }
            v = p;
        };
        for u in path {
            self.nodes[u].direct_link[c] = res;
        }
        res
    }

    // 今の最長回文接尾辞(接頭辞)v の外側に c を足したときの、新しい最長回文接尾辞(接頭辞)のノード
    fn extend(
        &mut self,
        mut v: usize,
        c: usize,
        outer: impl Fn(i64) -> i64 + Copy,
        inside: impl Fn(i64) -> bool,
    ) -> usize {
        // 今のノードの外側が c でなければ、足せるところまで戻る
        let j = outer(self.nodes[v].length);
        if !(inside(j) && self.dat[self.at(j)].c == c) {
            v = self.direct(v, c, outer);
        }
        if self.nodes[v].to[c] != DEPT_NIL {
            return self.nodes[v].to[c];
        }
        let link = if v == DEPT_ODD {
            DEPT_EVEN
        } else {
            let w = self.direct(v, c, outer);
            self.nodes[w].to[c]
        };
        self.new_node(v, link, self.nodes[v].length + 2, c)
    }

    pub fn len(&self) -> usize {
        (self.r - self.l) as usize
    }

    pub fn is_empty(&self) -> bool {
        self.l == self.r
    }

    pub fn push_back(&mut self, c: impl Into<u64>) {
        assert!(self.r - self.l < self.mask);
        let c = (c.into() - self.off) as usize;
        let v = self.suffix_node();
        let (l, r) = (self.l, self.r);
        let i = self.at(r);
        self.dat[i].c = c;
        let v = self.extend(v, c, |len| r - 1 - len, |j| l <= j && j <= r);
        let len = self.nodes[v].length;
        self.dat[i].right_surface = DEPT_EVEN;
        let i2 = self.at(r - len + 1);
        self.dat[i2].right_surface = v;
        self.dat[i].left_surface = v;
        let w = self.nodes[v].link;
        let k = self.at(r - len + self.nodes[w].length);
        if self.nodes[w].length >= 1 && self.dat[k].left_surface == w {
            self.dat[k].left_surface = DEPT_EVEN;
        }
        self.r += 1;
        self.nodes[v].cnt += 1;
    }

    pub fn pop_back(&mut self) {
        assert!(self.l < self.r);
        let v = self.suffix_node();
        let w = self.nodes[v].link;
        let wl = self.nodes[w].length;
        let k = self.r - 1 - self.nodes[v].length + wl;
        let (ki, ki2) = (self.at(k), self.at(k - wl + 1));
        if self.nodes[self.dat[ki].left_surface].length < wl {
            self.dat[ki].left_surface = w;
            self.dat[ki2].right_surface = w;
        } else {
            self.dat[ki2].right_surface = DEPT_EVEN;
        }
        self.nodes[v].cnt -= 1;
        if self.nodes[v].linkcnt == 0 && self.nodes[v].cnt == 0 {
            let c = self.dat[self.at(self.r - 1)].c;
            self.remove_node(v, c);
        }
        self.r -= 1;
    }

    pub fn push_front(&mut self, c: impl Into<u64>) {
        assert!(self.r - self.l < self.mask);
        let c = (c.into() - self.off) as usize;
        let v = self.prefix_node();
        let (l, r) = (self.l, self.r);
        let i = self.at(l - 1);
        self.dat[i].c = c;
        let v = self.extend(v, c, |len| l + len, |j| l - 1 <= j && j < r);
        let len = self.nodes[v].length;
        self.dat[i].left_surface = DEPT_EVEN;
        let i2 = self.at(l - 2 + len);
        self.dat[i2].left_surface = v;
        self.dat[i].right_surface = v;
        let w = self.nodes[v].link;
        let k = self.at(l - 1 + len - self.nodes[w].length);
        if self.nodes[w].length >= 1 && self.dat[k].right_surface == w {
            self.dat[k].right_surface = DEPT_EVEN;
        }
        self.l -= 1;
        self.nodes[v].cnt += 1;
    }

    pub fn pop_front(&mut self) {
        assert!(self.l < self.r);
        let v = self.prefix_node();
        let w = self.nodes[v].link;
        let wl = self.nodes[w].length;
        let k = self.l + self.nodes[v].length - wl;
        let (ki, ki2) = (self.at(k), self.at(k + wl - 1));
        if self.nodes[self.dat[ki].right_surface].length < wl {
            self.dat[ki].right_surface = w;
            self.dat[ki2].left_surface = w;
        } else {
            self.dat[ki2].left_surface = DEPT_EVEN;
        }
        self.nodes[v].cnt -= 1;
        if self.nodes[v].linkcnt == 0 && self.nodes[v].cnt == 0 {
            let c = self.dat[self.at(self.l)].c;
            self.remove_node(v, c);
        }
        self.l += 1;
    }

    /// 今の文字列に現れる相異なる回文(空でないもの)の数。
    pub fn count_distinct_palindromes(&self) -> usize {
        self.num_node - 2
    }

    /// 最長の回文接頭辞の長さ。
    pub fn maximum_prefix_palindrome(&self) -> usize {
        self.nodes[self.prefix_node()].length as usize
    }

    /// 最長の回文接尾辞の長さ。
    pub fn maximum_suffix_palindrome(&self) -> usize {
        self.nodes[self.suffix_node()].length as usize
    }
}
// endregion

// region: BasicSubstringStructure requires=SuffixArray,CartesianTree,ModInt61,Rng
/// 基本子串構造(basic substring structure)。相異なる部分文字列を「出現位置の集合が同じ」同値類(block)に分け、
/// 各 block を階段状の図形として、全体を 1 つの格子に並べる。
///
/// block k は [x[k], x[k+1]) × [y[k], y[k+1]) の長方形の中にあり、行 X では列 [y[k], y[k] + width[X]) が、
/// 列 Y では行 [x[k], x[k] + height[Y]) が有効なマス。block の代表元(最長の文字列)を s[l..r] とすると、
/// マス (x[k] + dx, y[k] + dy) は s[l + dy .. r - dx](左から dy 文字、右から dx 文字を除いたもの)を表す。
/// `right[X]`: 行 X の文字列から左を width[X] 文字除いた(出現が増える)文字列がある行。`down[Y]`: 同様に右を除いた列。
/// https://arxiv.org/pdf/2312.11873 , https://uoj.ac/problem/697
pub struct BasicSubstringStructure {
    n: usize,
    sh: Vec<ModInt61>,
    pw: Vec<ModInt61>,
    s_sa: SuffixArray,
    hash_to_col: FxHashMap<u64, usize>,
    /// 各 block の代表元の (l, r)。出現回数の多い順で、最後が s 全体の block
    pub raw_index: Vec<(usize, usize)>,
    pub occurrence: Vec<usize>,
    pub x: Vec<usize>,
    pub y: Vec<usize>,
    pub x_to_block: Vec<usize>,
    pub y_to_block: Vec<usize>,
    pub width: Vec<usize>,
    pub height: Vec<usize>,
    pub right: Vec<Option<usize>>,
    pub down: Vec<Option<usize>>,
}

impl BasicSubstringStructure {
    pub fn new<T: Copy + Ord + Into<u64>>(s: &[T]) -> Self {
        let n = s.len();
        assert!(n >= 1);
        let base = ModInt61::new(2 + rng(ModInt61::MOD - 2));
        let mut sh = vec![ModInt61::new(0); n + 1];
        let mut pw = vec![ModInt61::new(1); n + 1];
        for i in 0..n {
            sh[i + 1] = sh[i] * base + ModInt61::new(s[i].into() + 1);
            pw[i + 1] = pw[i] * base;
        }
        let t: Vec<T> = s.iter().rev().copied().collect();
        let (s_sa, t_sa) = (SuffixArray::new(s), SuffixArray::new(&t));
        let mut res = Self {
            n,
            sh,
            pw,
            s_sa,
            hash_to_col: FxHashMap::default(),
            raw_index: vec![],
            occurrence: vec![],
            x: vec![0],
            y: vec![0],
            x_to_block: vec![],
            y_to_block: vec![],
            width: vec![],
            height: vec![],
            right: vec![],
            down: vec![],
        };
        if n == 1 {
            res.new_block(1, 1, 0, 1, 1);
            res.width[0] = 1;
            res.height[0] = 1;
            return res;
        }
        let cs = CartesianTree::<usize, true>::new(&res.s_sa.lcp);
        let ct = CartesianTree::<usize, true>::new(&t_sa.lcp);
        // 値が親と同じものは同じノード。出現が 2 回以上の文字列の同値類が、LCP の Cartesian tree のノードになる
        let is_node =
            |c: &CartesianTree<usize, true>, i: usize| c.a[i] > 0 && c.par[i].is_none_or(|p| c.a[p] != c.a[i]);
        let diff = |c: &CartesianTree<usize, true>, i: usize| c.a[i] - c.par[i].map_or(0, |p| c.a[p]);
        let occ_of = |c: &CartesianTree<usize, true>, i: usize| c.range[i].1 - c.range[i].0 + 1;
        // 列の先頭(各同値類で、右へ伸ばしきった文字列)のハッシュ
        let mut tmp: FxHashMap<u64, usize> = FxHashMap::default();
        for i in 0..n - 1 {
            if is_node(&cs, i) {
                let (st, len) = (res.s_sa.sa[i], res.s_sa.lcp[i]);
                tmp.insert(res.hash(st, st + len), i);
            }
        }
        // 出現回数の多い行から block を作る
        let mut order: Vec<usize> = (0..n - 1).filter(|&i| is_node(&ct, i)).collect();
        order.sort_by_key(|&i| occ_of(&ct, i));
        order.reverse();
        let mut hash_to_row: FxHashMap<u64, usize> = FxHashMap::default();
        for &a0 in &order {
            let (j, len) = (n - t_sa.sa[a0], t_sa.lcp[a0]);
            let Some(&b0) = tmp.get(&res.hash(j - len, j)) else {
                continue;
            };
            // 左にも右にも伸ばしきった文字列 = block の代表元
            let bid = res.new_block(diff(&cs, b0), diff(&ct, a0), j - len, j, occ_of(&ct, a0));
            for x in res.x[bid]..res.x[bid + 1] {
                hash_to_row.insert(res.hash(j - len, j - (x - res.x[bid])), x);
            }
            for y in res.y[bid]..res.y[bid + 1] {
                let h = res.hash(j - len + (y - res.y[bid]), j);
                res.hash_to_col.insert(h, y);
            }
        }
        let lookup = |mp: &FxHashMap<u64, usize>, res: &Self, l: usize, r: usize| {
            if l < r { mp.get(&res.hash(l, r)).copied() } else { None }
        };
        for i in 0..n - 1 {
            if is_node(&ct, i) {
                let (r, len) = (n - t_sa.sa[i], t_sa.lcp[i]);
                let x = hash_to_row[&res.hash(r - len, r)];
                res.width[x] = diff(&ct, i);
                res.right[x] = lookup(&hash_to_row, &res, r - len + res.width[x], r);
            }
        }
        for i in 0..n - 1 {
            if is_node(&cs, i) {
                let (l, len) = (res.s_sa.sa[i], res.s_sa.lcp[i]);
                let y = res.hash_to_col[&res.hash(l, l + len)];
                res.height[y] = diff(&cs, i);
                res.down[y] = lookup(&res.hash_to_col, &res, l, l + len - res.height[y]);
            }
        }
        // 出現が 1 回の文字列。接頭辞 s[..i] から左を何文字除けるか / 接尾辞 s[i..] から右を何文字除けるか
        let unique_len = |sa: &SuffixArray, k: usize, len: usize| {
            let mut m = 0;
            if k > 0 {
                m = m.max(sa.lcp[k - 1]);
            }
            if k < n - 1 {
                m = m.max(sa.lcp[k]);
            }
            len - m
        };
        let get_w2 = |i: usize| unique_len(&t_sa, t_sa.isa[n - i], i);
        let get_h2 = |res: &Self, i: usize| unique_len(&res.s_sa, res.s_sa.isa[i], n - i);
        let (h, w) = (get_h2(&res, 0), get_w2(n));
        let bid = res.new_block(h, w, 0, n, 1);
        for x in res.x[bid]..res.x[bid + 1] {
            let r = n - (x - res.x[bid]);
            res.width[x] = get_w2(r);
            res.right[x] = lookup(&hash_to_row, &res, res.width[x], r);
        }
        for y in res.y[bid]..res.y[bid + 1] {
            let l = y - res.y[bid];
            res.height[y] = get_h2(&res, l);
            res.down[y] = lookup(&res.hash_to_col, &res, l, n - res.height[y]);
        }
        res
    }

    fn hash(&self, l: usize, r: usize) -> u64 {
        (self.sh[r] - self.sh[l] * self.pw[r - l]).val()
    }

    fn new_block(&mut self, h: usize, w: usize, i: usize, j: usize, occ: usize) -> usize {
        let bid = self.raw_index.len();
        self.raw_index.push((i, j));
        self.occurrence.push(occ);
        self.x.push(self.x[bid] + h);
        self.y.push(self.y[bid] + w);
        for _ in 0..h {
            self.x_to_block.push(bid);
            self.width.push(0);
            self.right.push(None);
        }
        for _ in 0..w {
            self.y_to_block.push(bid);
            self.height.push(0);
            self.down.push(None);
        }
        bid
    }

    pub fn n_block(&self) -> usize {
        self.raw_index.len()
    }

    /// 格子全体の (行数, 列数)。
    pub fn shape(&self) -> (usize, usize) {
        (*self.x.last().unwrap(), *self.y.last().unwrap())
    }

    /// block k の長方形 (x1, x2, y1, y2)。
    pub fn get_rectangle(&self, k: usize) -> (usize, usize, usize, usize) {
        (self.x[k], self.x[k + 1], self.y[k], self.y[k + 1])
    }

    /// 部分文字列 s[i..j](i < j)に対応するマス (x, y)。$O(\log N)$。
    pub fn get_position(&self, i: usize, j: usize) -> (usize, usize) {
        assert!(i < j && j <= self.n);
        // 出現位置の集合を保ったまま、右へ伸ばせるだけ伸ばす
        let len = j - i;
        let (a, b) = self.s_sa.lcp_range(i, len);
        let m = if b - a == 1 {
            self.n - i
        } else {
            self.s_sa.lcp(self.s_sa.sa[a], self.s_sa.sa[b - 1])
        };
        match self.hash_to_col.get(&self.hash(i, i + m)) {
            None => {
                debug_assert_eq!(i + m, self.n);
                let last = self.n_block() - 1;
                (self.x[last] + (self.n - j), self.y[last] + i)
            }
            Some(&y) => {
                let bid = self.y_to_block[y];
                let (l, r) = self.raw_index[bid];
                (self.x[bid] + self.y[bid] + ((r - l) - len) - y, y)
            }
        }
    }
}
// endregion

// region: SubstringAbundantString requires=RunLength
/// 相異なる部分文字列の数が最大になる、長さ n の 01 文字列('0' / '1' の列)を作る。
/// 最大値は Σ_k min(2^k, n - k + 1)。https://oeis.org/A094913 , https://qoj.ac/contest/1096/problem/5434
pub fn substring_abundant_string(n0: usize) -> Vec<u8> {
    let mut n = 1;
    while (1usize << n) + (n - 1) < n0 {
        n += 1;
    }
    // x を巡回させて、y で終わる形にする
    let shift = |x: &[u8], y: &[u8]| -> Vec<u8> {
        let n = x.len();
        let xx = [x, x].concat();
        for i in n..2 * n {
            if xx[i - y.len()..i] == *y {
                return xx[i - n..i].to_vec();
            }
        }
        vec![]
    };
    let not = |x: &[u8]| -> Vec<u8> { x.iter().map(|&c| c ^ 1).collect() };
    let s = if n == 1 {
        b"01".to_vec()
    } else if n == 2 {
        b"00110".to_vec()
    } else {
        let oplus = |x: &[u8], y: &[u8]| -> Vec<u8> {
            let k = y.len().trailing_zeros() as usize;
            assert!(x.len() == 1 << k && y.len() == 1 << k);
            [x, &shift(y, &x[x.len() - k..])].concat()
        };
        // 累積 xor を取ってから、反転したものとつなぐ(次数を 1 つ上げた de Bruijn 列)
        let next = |x: &[u8]| -> Vec<u8> {
            let mut a = 0;
            let p: Vec<u8> = x
                .iter()
                .map(|&c| {
                    a ^= c - b'0';
                    b'0' + a
                })
                .collect();
            oplus(&p, &not(&p))
        };
        let otimes = |x: &[u8], y: &[u8]| -> Vec<u8> {
            let t = vec![b'0'; x.len().trailing_zeros() as usize];
            let (mut x, mut y) = (shift(x, &t), shift(y, &t));
            x.rotate_right(t.len());
            y.rotate_right(t.len());
            let (rx, ry) = (run_length(&x), run_length(&y));
            let longest = |r: &[(u8, usize)], ch: u8, init: usize| {
                r.iter().filter(|e| e.0 == ch).map(|e| e.1).fold(init, usize::max)
            };
            let (x0, x1) = (longest(&rx, b'0', 0), longest(&rx, b'1', 0));
            let (y0, y1) = (longest(&ry, b'0', 0), longest(&ry, b'1', 1));
            // 最長の連を、片方では 1 つ縮め、もう片方では 1 つ伸ばす
            let mut res = vec![];
            for &(k, v) in &rx {
                let len = if k == b'0' {
                    if v == x0 { v - 1 } else { v }
                } else if v == x1 {
                    v + 1
                } else {
                    v
                };
                res.extend(std::iter::repeat_n(k, len));
            }
            for &(k, v) in &ry {
                let len = if k == b'0' {
                    if v == y0 { v + 1 } else { v }
                } else if v == y1 {
                    v - 1
                } else {
                    v
                };
                res.extend(std::iter::repeat_n(k, len));
            }
            res
        };
        let (mut x, mut y) = (b"0011".to_vec(), b"0011".to_vec());
        for i in 2..n - 1 {
            let t = vec![b'1'; i];
            x = next(&shift(&x, &t));
            y = not(&next(&shift(&y, &t)));
        }
        let mut x = otimes(&x, &y);
        for i in 0..n - 1 {
            x.push(x[i]);
        }
        x
    };
    s[..n0].to_vec()
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet, VecDeque};

    fn rs(n: usize, sigma: u64) -> Vec<u8> {
        (0..n).map(|_| b'a' + rng(sigma) as u8).collect()
    }

    #[test]
    fn generalized_sam() {
        for _ in 0..300 {
            let strs: Vec<Vec<u8>> = (0..1 + rng(4)).map(|_| rs(rng(8) as usize, 1 + rng(3))).collect();
            let refs: Vec<&[u8]> = strs.iter().map(|s| s.as_slice()).collect();
            let g = GeneralizedSuffixAutomaton::<3>::new(&refs, b'a');
            let subs: BTreeSet<&[u8]> = strs
                .iter()
                .flat_map(|s| (0..s.len()).flat_map(move |i| (i + 1..=s.len()).map(move |j| &s[i..j])))
                .collect();
            assert_eq!(g.distinct(), subs.len());
            let m = g.n_node();
            assert!(m <= 2 * strs.iter().map(|s| s.len()).sum::<usize>().max(1));
            for v in 0..m {
                if v > 0 {
                    assert!(g.link[v].unwrap() < v);
                }
                assert!(g.nxt[v].iter().flatten().all(|&to| v < to));
                let (lo, hi) = g.len_range(v);
                assert!(lo < hi && hi == g.max_len[v] + 1);
            }
            // 各部分文字列が、遷移でたどり着いたノードの長さの範囲に入る。別の文字列は別の (ノード, 長さ)
            let mut seen = BTreeSet::new();
            for w in &subs {
                let mut v = 0;
                for &c in w.iter() {
                    v = g.nxt[v][(c - b'a') as usize].unwrap();
                }
                let (lo, hi) = g.len_range(v);
                assert!((lo..hi).contains(&w.len()));
                assert!(seen.insert((v, w.len())));
            }
            // next: 読んだ文字列の、部分文字列になっている最長の接尾辞
            let text = rs(20, 3);
            let mut st = (0, 0);
            for i in 0..text.len() {
                st = g.next(st, text[i], b'a');
                let want = (0..=i + 1)
                    .rev()
                    .find(|&k| k == 0 || subs.contains(&text[i + 1 - k..=i]))
                    .unwrap();
                assert_eq!(st.1, want);
                let (lo, hi) = g.len_range(st.0);
                assert!((lo..hi).contains(&st.1));
            }
            let tree = g.build_tree();
            assert_eq!(tree.n, m);
        }
    }

    #[test]
    fn double_ended_palindromic_tree() {
        for _ in 0..300 {
            let sigma = 1 + rng(3);
            let mut t = DoubleEndedPalindromicTree::<3>::new(40, b'a');
            let mut s: VecDeque<u8> = VecDeque::new();
            for _ in 0..200 {
                let grow = s.len() < 40 && (s.is_empty() || rng(5) < 3);
                let c = b'a' + rng(sigma) as u8;
                match (grow, rng(2)) {
                    (true, 0) => {
                        t.push_back(c);
                        s.push_back(c);
                    }
                    (true, _) => {
                        t.push_front(c);
                        s.push_front(c);
                    }
                    (false, 0) => {
                        t.pop_back();
                        s.pop_back();
                    }
                    (false, _) => {
                        t.pop_front();
                        s.pop_front();
                    }
                }
                let v: Vec<u8> = s.iter().copied().collect();
                let n = v.len();
                let is_pal = |a: &[u8]| a.iter().eq(a.iter().rev());
                let pals: BTreeSet<&[u8]> = (0..n)
                    .flat_map(|i| (i + 1..=n).map(move |j| (i, j)))
                    .map(|(i, j)| &v[i..j])
                    .filter(|a| is_pal(a))
                    .collect();
                assert_eq!(t.len(), n);
                assert_eq!(
                    t.count_distinct_palindromes(),
                    pals.len(),
                    "{:?}",
                    String::from_utf8_lossy(&v)
                );
                assert_eq!(
                    t.maximum_prefix_palindrome(),
                    (0..=n).rev().find(|&k| is_pal(&v[..k])).unwrap()
                );
                assert_eq!(
                    t.maximum_suffix_palindrome(),
                    (0..=n).rev().find(|&k| is_pal(&v[n - k..])).unwrap()
                );
            }
            // ノードを使い回しているので、長く動かしても増え続けない
            assert!(t.nodes.len() <= 2 + 200);
        }
    }

    #[test]
    fn basic_substring_structure() {
        for it in 0..400 {
            let s = rs(1 + rng(if it % 10 == 0 { 40 } else { 12 }) as usize, 1 + rng(3));
            let n = s.len();
            let b = BasicSubstringStructure::new(&s);
            let (hh, ww) = b.shape();
            assert_eq!((b.x_to_block.len(), b.y_to_block.len()), (hh, ww));
            let occ = |w: &[u8]| s.windows(w.len()).filter(|v| *v == w).count();
            // 有効なマス全部の文字列が相異なり、相異なる部分文字列をちょうど覆う
            let mut cell: BTreeMap<&[u8], (usize, usize)> = BTreeMap::new();
            for k in 0..b.n_block() {
                let (x1, x2, y1, y2) = b.get_rectangle(k);
                let (l, r) = b.raw_index[k];
                assert_eq!(b.occurrence[k], occ(&s[l..r]));
                for x in x1..x2 {
                    assert_eq!(b.x_to_block[x], k);
                    assert!(b.width[x] >= 1 && b.width[x] <= y2 - y1);
                    for y in y1..y1 + b.width[x] {
                        assert!(x - x1 < b.height[y], "階段の形が行と列で一致する");
                        let w = &s[l + (y - y1)..r - (x - x1)];
                        assert_eq!(occ(w), b.occurrence[k]);
                        assert!(cell.insert(w, (x, y)).is_none());
                    }
                }
                for y in y1..y2 {
                    assert_eq!(b.y_to_block[y], k);
                    assert_eq!(b.height[y], (x1..x2).filter(|&x| y - y1 < b.width[x]).count());
                }
            }
            let subs: BTreeSet<&[u8]> = (0..n)
                .flat_map(|i| (i + 1..=n).map(move |j| (i, j)))
                .map(|(i, j)| &s[i..j])
                .collect();
            assert_eq!(cell.len(), subs.len());
            for i in 0..n {
                for j in i + 1..=n {
                    assert_eq!(
                        b.get_position(i, j),
                        cell[&s[i..j]],
                        "{:?} [{i}, {j})",
                        String::from_utf8_lossy(&s)
                    );
                }
            }
            // right / down: 行(列)の文字列を使い切った次の文字列がある行(列)
            for x in 0..hh {
                let k = b.x_to_block[x];
                let (l, r) = b.raw_index[k];
                let row = &s[l..r - (x - b.x[k])];
                let rest = &row[b.width[x]..];
                match b.right[x] {
                    None => assert!(rest.is_empty()),
                    Some(x2) => {
                        let k2 = b.x_to_block[x2];
                        let (l2, r2) = b.raw_index[k2];
                        assert_eq!(&s[l2..r2 - (x2 - b.x[k2])], rest);
                    }
                }
            }
            for y in 0..ww {
                let k = b.y_to_block[y];
                let (l, r) = b.raw_index[k];
                let col = &s[l + (y - b.y[k])..r];
                let rest = &col[..col.len() - b.height[y]];
                match b.down[y] {
                    None => assert!(rest.is_empty()),
                    Some(y2) => {
                        let k2 = b.y_to_block[y2];
                        let (l2, r2) = b.raw_index[k2];
                        assert_eq!(&s[l2 + (y2 - b.y[k2])..r2], rest);
                    }
                }
            }
            assert_eq!(*b.raw_index.last().unwrap(), (0, n));
        }
    }

    #[test]
    fn abundant() {
        for n in 0..=600usize {
            let s = substring_abundant_string(n);
            assert_eq!(s.len(), n);
            assert!(s.iter().all(|&c| c == b'0' || c == b'1'));
            let want: usize = (1..=n)
                .map(|k| {
                    if k < 60 {
                        (1usize << k).min(n - k + 1)
                    } else {
                        n - k + 1
                    }
                })
                .sum();
            let x = if n == 0 {
                0
            } else {
                GeneralizedSuffixAutomaton::<2>::new(&[&s], b'0').distinct()
            };
            assert_eq!(x, want, "n = {n}");
        }
    }
}
