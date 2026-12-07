//! 移植元: https://maspypy.github.io/library/ds/splaytree/splaytree.hpp
//!         https://maspypy.github.io/library/ds/splaytree/splaytree_acted_monoid.hpp
//!         https://maspypy.github.io/library/ds/splaytree/splaytree_monoid.hpp
//!         https://maspypy.github.io/library/seq/cycle_decomposition.hpp

use ac_library::{MapMonoid, Monoid};

// region: SplayTree
const SPLAY_NIL: u32 = u32::MAX;

type SplayS<F> = <<F as MapMonoid>::M as Monoid>::S;

struct SplayNode<F: MapMonoid> {
    p: u32,
    l: u32,
    r: u32,
    x: SplayS<F>,
    prod: SplayS<F>,
    /// 左右を逆に掛けた積。`NONCOMM = true` のときだけ保つ。
    rprod: SplayS<F>,
    lazy: F::F,
    size: u32,
    rev: bool,
    has_lazy: bool,
}

/// 列を splay 木で持ち、分割・連結・区間作用・区間積・区間反転を償却 O(log n) で行う。
/// ノードは親を持つので、ノード番号から「それが属する列の根」や「列の中での位置」を引ける。
///
/// 作用は `ac_library::MapMonoid`(区間の長さが要るなら値の側に持たせる)。
/// 列は根 `Option<u32>`(`None` が空列)で表す。根の値は操作で変わるので、`&mut` で渡すか戻り値で受け取り直す。
/// モノイドが非可換で `reverse` を使うなら `NONCOMM = true`(逆向きの積も持つ)。
pub struct SplayTree<F: MapMonoid, const NONCOMM: bool> {
    nodes: Vec<SplayNode<F>>,
}

type SplayRoot = Option<u32>;

impl<F: MapMonoid, const NONCOMM: bool> Default for SplayTree<F, NONCOMM> {
    fn default() -> Self {
        Self::new()
    }
}

impl<F: MapMonoid, const NONCOMM: bool> SplayTree<F, NONCOMM> {
    pub fn new() -> Self {
        Self { nodes: Vec::new() }
    }

    pub fn reset(&mut self) {
        self.nodes.clear();
    }

    /// 長さ 1 の列を作る。返る番号は、そのノードを指す番号としてずっと使える。
    pub fn new_node(&mut self, x: SplayS<F>) -> u32 {
        self.nodes.push(SplayNode {
            p: SPLAY_NIL,
            l: SPLAY_NIL,
            r: SPLAY_NIL,
            prod: x.clone(),
            rprod: x.clone(),
            x,
            lazy: F::identity_map(),
            size: 1,
            rev: false,
            has_lazy: false,
        });
        self.nodes.len() as u32 - 1
    }

    /// 列 v を表す木を、はじめから平衡した形で作る。
    pub fn from_vec(&mut self, v: &[SplayS<F>]) -> SplayRoot {
        if v.is_empty() {
            return None;
        }
        let m = v.len() / 2;
        let (l, r) = (self.from_vec(&v[..m]), self.from_vec(&v[m + 1..]));
        let c = self.new_node(v[m].clone());
        if let Some(ch) = l {
            self.nodes[ch as usize].p = c;
            self.nodes[c as usize].l = ch;
        }
        if let Some(ch) = r {
            self.nodes[ch as usize].p = c;
            self.nodes[c as usize].r = ch;
        }
        self.update(c);
        Some(c)
    }

    pub fn len(&self, root: SplayRoot) -> usize {
        root.map_or(0, |c| self.nodes[c as usize].size as usize)
    }

    #[inline]
    fn sz(&self, c: u32) -> u32 {
        if c == SPLAY_NIL { 0 } else { self.nodes[c as usize].size }
    }

    fn update(&mut self, c: u32) {
        let (l, r) = (self.nodes[c as usize].l, self.nodes[c as usize].r);
        let mut size = 1;
        let mut prod = self.nodes[c as usize].x.clone();
        let mut rprod = prod.clone();
        if l != SPLAY_NIL {
            size += self.nodes[l as usize].size;
            prod = F::binary_operation(&self.nodes[l as usize].prod, &prod);
            if NONCOMM {
                rprod = F::binary_operation(&rprod, &self.nodes[l as usize].rprod);
            }
        }
        if r != SPLAY_NIL {
            size += self.nodes[r as usize].size;
            prod = F::binary_operation(&prod, &self.nodes[r as usize].prod);
            if NONCOMM {
                rprod = F::binary_operation(&self.nodes[r as usize].rprod, &rprod);
            }
        }
        let n = &mut self.nodes[c as usize];
        n.size = size;
        n.prod = prod;
        if NONCOMM {
            n.rprod = rprod;
        }
    }

    fn apply_node(&mut self, c: u32, f: &F::F) {
        let n = &mut self.nodes[c as usize];
        n.x = F::mapping(f, &n.x);
        n.prod = F::mapping(f, &n.prod);
        if NONCOMM {
            n.rprod = F::mapping(f, &n.rprod);
        }
        n.lazy = F::composition(f, &n.lazy);
        n.has_lazy = true;
    }

    fn reverse_node(&mut self, c: u32) {
        let n = &mut self.nodes[c as usize];
        std::mem::swap(&mut n.l, &mut n.r);
        if NONCOMM {
            std::mem::swap(&mut n.prod, &mut n.rprod);
        }
        n.rev ^= true;
    }

    fn push(&mut self, c: u32) {
        let (l, r) = (self.nodes[c as usize].l, self.nodes[c as usize].r);
        if self.nodes[c as usize].has_lazy {
            let f = std::mem::replace(&mut self.nodes[c as usize].lazy, F::identity_map());
            self.nodes[c as usize].has_lazy = false;
            if l != SPLAY_NIL {
                self.apply_node(l, &f);
            }
            if r != SPLAY_NIL {
                self.apply_node(r, &f);
            }
        }
        if self.nodes[c as usize].rev {
            self.nodes[c as usize].rev = false;
            if l != SPLAY_NIL {
                self.reverse_node(l);
            }
            if r != SPLAY_NIL {
                self.reverse_node(r);
            }
        }
    }

    /// n を親の位置へ上げる。push・update は外で行う。
    fn rotate(&mut self, n: u32) {
        let p = self.nodes[n as usize].p;
        let pp = self.nodes[p as usize].p;
        let c;
        if self.nodes[p as usize].l == n {
            c = self.nodes[n as usize].r;
            self.nodes[n as usize].r = p;
            self.nodes[p as usize].l = c;
        } else {
            c = self.nodes[n as usize].l;
            self.nodes[n as usize].l = p;
            self.nodes[p as usize].r = c;
        }
        if pp != SPLAY_NIL {
            if self.nodes[pp as usize].l == p {
                self.nodes[pp as usize].l = n;
            } else if self.nodes[pp as usize].r == p {
                self.nodes[pp as usize].r = n;
            }
        }
        self.nodes[n as usize].p = pp;
        self.nodes[p as usize].p = n;
        if c != SPLAY_NIL {
            self.nodes[c as usize].p = p;
        }
    }

    /// ノード me を、それが属する木の根まで持ち上げる。
    /// `pushed = false` なら、根から me までの遅延を先に下ろす(ノード番号から直接呼ぶときはこちら)。
    pub fn splay(&mut self, me: u32, pushed: bool) {
        if !pushed {
            let mut path = Vec::new();
            let mut c = self.nodes[me as usize].p;
            while c != SPLAY_NIL {
                path.push(c);
                c = self.nodes[c as usize].p;
            }
            while let Some(c) = path.pop() {
                self.push(c);
            }
        }
        self.push(me);
        loop {
            let p = self.nodes[me as usize].p;
            if p == SPLAY_NIL {
                break;
            }
            let pp = self.nodes[p as usize].p;
            if pp == SPLAY_NIL {
                self.rotate(me);
                self.update(p);
                break;
            }
            let same = (self.nodes[p as usize].l == me) == (self.nodes[pp as usize].l == p);
            if same {
                self.rotate(p);
                self.rotate(me);
            } else {
                self.rotate(me);
                self.rotate(me);
            }
            self.update(pp);
            self.update(p);
        }
        self.update(me);
    }

    /// 根が root の木の k 番目のノードを根にし、その番号を返す。
    pub fn splay_kth(&mut self, root: u32, mut k: usize) -> u32 {
        assert!(k < self.nodes[root as usize].size as usize);
        let mut c = root;
        loop {
            self.push(c);
            let s1 = self.sz(self.nodes[c as usize].l) as usize;
            if k < s1 {
                c = self.nodes[c as usize].l;
            } else if k == s1 {
                break;
            } else {
                k -= s1 + 1;
                c = self.nodes[c as usize].r;
            }
        }
        self.splay(c, true);
        c
    }

    /// 根のノード root の左部分木の大きさ(= root の列の中での位置)。`splay` の直後に使う。
    pub fn left_size(&self, root: u32) -> usize {
        self.sz(self.nodes[root as usize].l) as usize
    }

    pub fn merge(&mut self, l: SplayRoot, r: SplayRoot) -> SplayRoot {
        let (Some(l), Some(r)) = (l, r) else { return l.or(r) };
        assert!(self.nodes[l as usize].p == SPLAY_NIL && self.nodes[r as usize].p == SPLAY_NIL);
        let r = self.splay_kth(r, 0);
        self.nodes[r as usize].l = l;
        self.nodes[l as usize].p = r;
        self.update(r);
        Some(r)
    }

    pub fn merge3(&mut self, a: SplayRoot, b: SplayRoot, c: SplayRoot) -> SplayRoot {
        let ab = self.merge(a, b);
        self.merge(ab, c)
    }

    /// 先頭 k 個と残りに分ける。
    pub fn split(&mut self, root: SplayRoot, k: usize) -> (SplayRoot, SplayRoot) {
        let Some(root) = root else {
            assert_eq!(k, 0);
            return (None, None);
        };
        assert!(self.nodes[root as usize].p == SPLAY_NIL);
        if k == 0 {
            return (None, Some(root));
        }
        if k == self.nodes[root as usize].size as usize {
            return (Some(root), None);
        }
        let root = self.splay_kth(root, k - 1);
        let right = self.nodes[root as usize].r;
        self.nodes[root as usize].r = SPLAY_NIL;
        self.nodes[right as usize].p = SPLAY_NIL;
        self.update(root);
        (Some(root), Some(right))
    }

    /// k 番目に x を挿入する(k == len で末尾)。新しいノードの番号を返す。
    pub fn insert(&mut self, root: &mut SplayRoot, k: usize, x: SplayS<F>) -> u32 {
        let (a, b) = self.split(*root, k);
        let c = self.new_node(x);
        *root = self.merge3(a, Some(c), b);
        c
    }

    /// k 番目を取り除いて、その値を返す。k < len であること。
    pub fn remove(&mut self, root: &mut SplayRoot, k: usize) -> SplayS<F> {
        assert!(k < self.len(*root));
        let (a, b, c) = self.split3(*root, k, k + 1);
        let x = self.get_all(b).pop().unwrap();
        *root = self.merge(a, c);
        x
    }

    /// [0, l), [l, r), [r, n) に分ける。
    pub fn split3(&mut self, root: SplayRoot, l: usize, r: usize) -> (SplayRoot, SplayRoot, SplayRoot) {
        let (root, c) = self.split(root, r);
        let (a, b) = self.split(root, l);
        (a, b, c)
    }

    /// 部分木がちょうど区間 [l, r) になるノードを作って返す。使ったあとは、そのノードを `splay` して根を取り直す。
    fn goto_between(&mut self, root: u32, l: usize, r: usize) -> u32 {
        let n = self.nodes[root as usize].size as usize;
        if l == 0 && r == n {
            return root;
        }
        if l == 0 {
            let root = self.splay_kth(root, r);
            return self.nodes[root as usize].l;
        }
        if r == n {
            let root = self.splay_kth(root, l - 1);
            return self.nodes[root as usize].r;
        }
        let rp = self.splay_kth(root, r);
        let sub = self.nodes[rp as usize].l;
        // sub を rp から一時的に切り離す。こうすると sub の中だけで splay が閉じ、rp は根のまま残る
        self.nodes[sub as usize].p = SPLAY_NIL;
        let sub = self.splay_kth(sub, l - 1);
        self.nodes[sub as usize].p = rp;
        self.nodes[rp as usize].l = sub;
        self.update(rp);
        self.nodes[sub as usize].r
    }

    pub fn get(&mut self, root: &mut SplayRoot, k: usize) -> SplayS<F> {
        let c = self.splay_kth(root.unwrap(), k);
        *root = Some(c);
        self.nodes[c as usize].x.clone()
    }

    pub fn set(&mut self, root: &mut SplayRoot, k: usize, x: SplayS<F>) {
        let c = self.splay_kth(root.unwrap(), k);
        *root = Some(c);
        self.nodes[c as usize].x = x;
        self.update(c);
    }

    /// k 番目に右から x を掛ける。
    pub fn multiply(&mut self, root: &mut SplayRoot, k: usize, x: SplayS<F>) {
        let c = self.splay_kth(root.unwrap(), k);
        *root = Some(c);
        self.nodes[c as usize].x = F::binary_operation(&self.nodes[c as usize].x, &x);
        self.update(c);
    }

    pub fn all_prod(&self, root: SplayRoot) -> SplayS<F> {
        root.map_or_else(F::identity_element, |c| self.nodes[c as usize].prod.clone())
    }

    pub fn prod(&mut self, root: &mut SplayRoot, l: usize, r: usize) -> SplayS<F> {
        if l == r {
            return F::identity_element();
        }
        assert!(l < r && r <= self.len(*root));
        let c = self.goto_between(root.unwrap(), l, r);
        let res = self.nodes[c as usize].prod.clone();
        self.splay(c, true);
        *root = Some(c);
        res
    }

    pub fn apply(&mut self, root: &mut SplayRoot, l: usize, r: usize, f: F::F) {
        if l == r {
            return;
        }
        assert!(l < r && r <= self.len(*root));
        let c = self.goto_between(root.unwrap(), l, r);
        self.apply_node(c, &f);
        self.splay(c, true);
        *root = Some(c);
    }

    pub fn reverse(&mut self, root: &mut SplayRoot, l: usize, r: usize) {
        if l == r {
            return;
        }
        assert!(l < r && r <= self.len(*root));
        let c = self.goto_between(root.unwrap(), l, r);
        self.reverse_node(c);
        self.splay(c, true);
        *root = Some(c);
    }

    /// 列の中身を前から順に。
    pub fn get_all(&mut self, root: SplayRoot) -> Vec<SplayS<F>> {
        let mut res = Vec::with_capacity(self.len(root));
        let mut st = Vec::new();
        let mut c = root.unwrap_or(SPLAY_NIL);
        while c != SPLAY_NIL || !st.is_empty() {
            while c != SPLAY_NIL {
                self.push(c);
                st.push(c);
                c = self.nodes[c as usize].l;
            }
            let v = st.pop().unwrap();
            res.push(self.nodes[v as usize].x.clone());
            c = self.nodes[v as usize].r;
        }
        res
    }

    /// last を根にしたあと、ok を境に左右へ切る。ok がなければ全部が右。
    fn cut_after(&mut self, ok: u32, last: u32) -> (SplayRoot, SplayRoot) {
        self.splay(last, true);
        if ok == SPLAY_NIL {
            return (None, Some(last));
        }
        self.splay(ok, true);
        let right = self.nodes[ok as usize].r;
        if right == SPLAY_NIL {
            return (Some(ok), None);
        }
        self.nodes[right as usize].p = SPLAY_NIL;
        self.nodes[ok as usize].r = SPLAY_NIL;
        self.update(ok);
        (Some(ok), Some(right))
    }

    /// 左側の要素がすべて `check(値)` を満たす、最も長い位置で切る(check は列の上で単調)。
    pub fn split_max_right(&mut self, root: SplayRoot, check: impl Fn(&SplayS<F>) -> bool) -> (SplayRoot, SplayRoot) {
        self.split_max_right_cnt(root, |x, _| check(x))
    }

    /// `check(値, その要素までの個数)` を使う版。
    pub fn split_max_right_cnt(
        &mut self,
        root: SplayRoot,
        check: impl Fn(&SplayS<F>, usize) -> bool,
    ) -> (SplayRoot, SplayRoot) {
        let Some(root) = root else { return (None, None) };
        let (mut ok, mut last, mut c, mut n) = (SPLAY_NIL, SPLAY_NIL, root, 0);
        while c != SPLAY_NIL {
            last = c;
            self.push(c);
            let k = self.sz(self.nodes[c as usize].l) as usize + 1;
            if check(&self.nodes[c as usize].x, n + k) {
                ok = c;
                n += k;
                c = self.nodes[c as usize].r;
            } else {
                c = self.nodes[c as usize].l;
            }
        }
        self.cut_after(ok, last)
    }

    /// 左側の積が `check` を満たす、最も長い位置で切る。
    pub fn split_max_right_prod(
        &mut self,
        root: SplayRoot,
        check: impl Fn(&SplayS<F>) -> bool,
    ) -> (SplayRoot, SplayRoot) {
        let Some(root) = root else { return (None, None) };
        let (mut ok, mut last, mut c) = (SPLAY_NIL, SPLAY_NIL, root);
        let mut prod = F::identity_element();
        while c != SPLAY_NIL {
            last = c;
            self.push(c);
            let l = self.nodes[c as usize].l;
            let mut lprod = prod.clone();
            if l != SPLAY_NIL {
                lprod = F::binary_operation(&lprod, &self.nodes[l as usize].prod);
            }
            lprod = F::binary_operation(&lprod, &self.nodes[c as usize].x);
            if check(&lprod) {
                prod = lprod;
                ok = c;
                c = self.nodes[c as usize].r;
            } else {
                c = l;
            }
        }
        self.cut_after(ok, last)
    }
}
// endregion

// region: CycleDecomposition requires=SplayTree
/// 値を持たないモノイド。`SplayTree` を列の形だけで使うためのもの。
pub struct SplayUnit;
impl Monoid for SplayUnit {
    type S = usize;
    fn identity() -> usize {
        0
    }
    fn binary_operation(_: &usize, _: &usize) -> usize {
        0
    }
}
impl MapMonoid for SplayUnit {
    type M = SplayUnit;
    type F = ();
    fn identity_map() {}
    fn mapping(_: &(), x: &usize) -> usize {
        *x
    }
    fn composition(_: &(), _: &()) {}
}

/// 順列のサイクル分解を、互換(2要素の入れ替え)を掛けながら保つ。各サイクルを splay 木の列で持つ。
/// https://atcoder.jp/contests/jag2017summer-day3/tasks/jag2017summer_day3_k
pub struct CycleDecomposition {
    pub n_comp: usize,
    st: SplayTree<SplayUnit, false>,
}

impl CycleDecomposition {
    /// 恒等置換(長さ 1 のサイクルが n 個)。
    pub fn new(n: usize) -> Self {
        let mut st = SplayTree::new();
        for i in 0..n {
            st.new_node(i);
        }
        Self { n_comp: n, st }
    }

    /// (v が属するサイクルの代表(列の先頭の頂点), その列の中で v が何番目か)。
    pub fn get(&mut self, v: usize) -> (usize, usize) {
        self.st.splay(v as u32, false);
        let idx = self.st.left_size(v as u32);
        let head = self.st.splay_kth(v as u32, 0);
        (head as usize, idx)
    }

    pub fn get_comp(&mut self, v: usize) -> usize {
        self.get(v).0
    }

    /// v が属するサイクルの長さ。
    pub fn size(&mut self, v: usize) -> usize {
        self.st.splay(v as u32, false);
        self.st.len(Some(v as u32))
    }

    /// サイクルの列を回して、v を末尾にする。
    fn rotate(&mut self, v: usize) {
        self.st.splay(v as u32, false);
        let k = self.st.left_size(v as u32) + 1;
        let (l, r) = self.st.split(Some(v as u32), k);
        self.st.merge(r, l);
    }

    /// i と j を入れ替える互換を掛ける。別のサイクルなら1つにつながり、同じサイクルなら2つに分かれる。
    pub fn swap(&mut self, i: usize, j: usize) {
        if self.get_comp(i) != self.get_comp(j) {
            self.n_comp -= 1;
            self.rotate(i);
            self.rotate(j);
            self.st.splay(i as u32, false);
            self.st.splay(j as u32, false);
            self.st.merge(Some(i as u32), Some(j as u32));
        } else {
            self.n_comp += 1;
            self.rotate(j);
            self.st.splay(i as u32, false);
            let k = self.st.left_size(i as u32) + 1;
            self.st.split(Some(i as u32), k);
        }
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    /// (和, 長さ)
    struct SumLen;
    impl Monoid for SumLen {
        type S = (i64, i64);
        fn identity() -> (i64, i64) {
            (0, 0)
        }
        fn binary_operation(a: &(i64, i64), b: &(i64, i64)) -> (i64, i64) {
            (a.0 + b.0, a.1 + b.1)
        }
    }
    struct Affine;
    impl MapMonoid for Affine {
        type M = SumLen;
        type F = (i64, i64);
        fn identity_map() -> (i64, i64) {
            (1, 0)
        }
        fn mapping(&(a, b): &(i64, i64), &(s, n): &(i64, i64)) -> (i64, i64) {
            (a * s + b * n, n)
        }
        fn composition(&(a, b): &(i64, i64), &(c, d): &(i64, i64)) -> (i64, i64) {
            (a * c, a * d + b)
        }
    }

    #[test]
    fn naive() {
        let mut t = SplayTree::<Affine, false>::new();
        let mut v: Vec<i64> = (0..10).map(|_| rng(10) as i64).collect();
        let init: Vec<(i64, i64)> = v.iter().map(|&x| (x, 1)).collect();
        let mut root = t.from_vec(&init);
        for _ in 0..5000 {
            let n = v.len();
            let (x, y) = (rng(n as u64 + 1) as usize, rng(n as u64 + 1) as usize);
            let (l, r) = (x.min(y), x.max(y));
            match rng(10) {
                0 => {
                    let f = (rng(3) as i64 - 1, rng(5) as i64);
                    t.apply(&mut root, l, r, f);
                    v[l..r].iter_mut().for_each(|e| *e = f.0 * *e + f.1);
                }
                1 => {
                    t.reverse(&mut root, l, r);
                    v[l..r].reverse();
                }
                2 => assert_eq!(t.prod(&mut root, l, r), (v[l..r].iter().sum(), (r - l) as i64)),
                3 if n < 40 => {
                    let x = rng(10) as i64;
                    t.insert(&mut root, l, (x, 1));
                    v.insert(l, x);
                }
                4 if n > 0 => {
                    let k = l.min(n - 1);
                    assert_eq!(t.remove(&mut root, k), (v[k], 1));
                    v.remove(k);
                }
                5 if n > 0 => {
                    let k = l.min(n - 1);
                    assert_eq!(t.get(&mut root, k), (v[k], 1));
                    let x = rng(10) as i64;
                    t.set(&mut root, k, (x, 1));
                    v[k] = x;
                    t.multiply(&mut root, k, (3, 0));
                    v[k] += 3;
                }
                6 => {
                    // 値が非負とは限らないので、個数で切る
                    let (a, b) = t.split_max_right_cnt(root, |_, cnt| cnt <= l);
                    assert_eq!((t.len(a), t.len(b)), (l, n - l));
                    root = t.merge(a, b);
                }
                7 => {
                    let (a, b) = t.split_max_right_prod(root, |p| p.1 <= l as i64);
                    assert_eq!(t.len(a), l);
                    assert_eq!(t.all_prod(a), (v[..l].iter().sum(), l as i64));
                    root = t.merge(a, b);
                }
                8 => {
                    // 先頭から「値が 5 未満」が続くところまで
                    let k = v.iter().take_while(|&&x| x < 5).count();
                    let (a, b) = t.split_max_right(root, |x| x.0 < 5);
                    assert!(t.len(a) >= k || v[..t.len(a)].iter().all(|&x| x < 5));
                    root = t.merge(a, b);
                }
                _ => {}
            }
            assert_eq!(t.len(root), v.len());
            assert_eq!(t.all_prod(root).0, v.iter().sum::<i64>());
            if rng(20) == 0 {
                assert_eq!(t.get_all(root), v.iter().map(|&x| (x, 1)).collect::<Vec<_>>());
            }
        }
    }

    /// 文字列の連結(非可換)
    struct Cat;
    impl Monoid for Cat {
        type S = Vec<u8>;
        fn identity() -> Vec<u8> {
            Vec::new()
        }
        fn binary_operation(a: &Vec<u8>, b: &Vec<u8>) -> Vec<u8> {
            [a.as_slice(), b.as_slice()].concat()
        }
    }
    struct CatId;
    impl MapMonoid for CatId {
        type M = Cat;
        type F = ();
        fn identity_map() {}
        fn mapping(_: &(), x: &Vec<u8>) -> Vec<u8> {
            x.clone()
        }
        fn composition(_: &(), _: &()) {}
    }

    #[test]
    fn noncommutative_reverse() {
        let mut t = SplayTree::<CatId, true>::new();
        let mut v: Vec<u8> = (0..12).map(|i| b'a' + i).collect();
        let mut root = t.from_vec(&v.iter().map(|&c| vec![c]).collect::<Vec<_>>());
        for _ in 0..2000 {
            let (x, y) = (rng(13) as usize, rng(13) as usize);
            let (l, r) = (x.min(y), x.max(y));
            if rng(2) == 0 {
                t.reverse(&mut root, l, r);
                v[l..r].reverse();
            } else {
                assert_eq!(t.prod(&mut root, l, r), v[l..r].to_vec());
            }
        }
    }

    #[test]
    fn cycle_decomposition() {
        for _ in 0..200 {
            let n = 1 + rng(12) as usize;
            let mut cd = CycleDecomposition::new(n);
            let mut p: Vec<usize> = (0..n).collect();
            for _ in 0..60 {
                let (i, j) = (rng(n as u64) as usize, rng(n as u64) as usize);
                if i != j {
                    cd.swap(i, j);
                    p.swap(i, j);
                }
                // サイクルを素朴に求める
                let mut id = vec![usize::MAX; n];
                let mut sizes = Vec::new();
                for s in 0..n {
                    if id[s] != usize::MAX {
                        continue;
                    }
                    let (mut v, mut len) = (s, 0);
                    while id[v] == usize::MAX {
                        id[v] = sizes.len();
                        v = p[v];
                        len += 1;
                    }
                    sizes.push(len);
                }
                assert_eq!(cd.n_comp, sizes.len());
                for a in 0..n {
                    assert_eq!(cd.size(a), sizes[id[a]]);
                    for b in 0..n {
                        assert_eq!(cd.get_comp(a) == cd.get_comp(b), id[a] == id[b]);
                    }
                    let (head, idx) = cd.get(a);
                    assert!(idx < sizes[id[a]] && id[head] == id[a]);
                }
            }
        }
    }
}
