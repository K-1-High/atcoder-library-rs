//! 移植元: https://maspypy.github.io/library/ds/randomized_bst/rbst_acted_monoid.hpp

use ac_library::{MapMonoid, Monoid};

// region: Rbst
type S<F> = <<F as MapMonoid>::M as Monoid>::S;

struct RbstNode<F: MapMonoid> {
    l: Option<u32>,
    r: Option<u32>,
    /// 自分の値と部分木の積(どちらも自分の lazy・rev は反映済み)
    x: S<F>,
    prod: S<F>,
    /// 左右を逆に掛けた積。`NONCOMM = true` のときだけ保つ。
    rprod: S<F>,
    lazy: Option<F::F>,
    size: u32,
    rev: bool,
}

impl<F: MapMonoid> Clone for RbstNode<F> {
    fn clone(&self) -> Self {
        Self {
            l: self.l,
            r: self.r,
            x: self.x.clone(),
            prod: self.prod.clone(),
            rprod: self.rprod.clone(),
            lazy: self.lazy.clone(),
            size: self.size,
            rev: self.rev,
        }
    }
}

/// 列を乱択平衡二分木で持ち、分割・連結・区間作用・区間積・区間反転を O(log n) で行う。
/// 作用は `ac_library::MapMonoid`(区間の長さが要るなら値の側に持たせる)。
/// 列は根 `Option<u32>`(`None` が空列)で表し、操作の戻り値で受け取り直す。
/// モノイドが非可換で `reverse` を使うなら `NONCOMM = true`(逆向きの積も持つ)。
/// `PERSISTENT = true` なら操作前の列も残る。
pub struct Rbst<F: MapMonoid, const PERSISTENT: bool, const NONCOMM: bool> {
    nodes: Vec<RbstNode<F>>,
    seed: u64,
}

type Root = Option<u32>;

impl<F: MapMonoid, const PERSISTENT: bool, const NONCOMM: bool> Default for Rbst<F, PERSISTENT, NONCOMM> {
    fn default() -> Self {
        Self::new()
    }
}

impl<F: MapMonoid, const PERSISTENT: bool, const NONCOMM: bool> Rbst<F, PERSISTENT, NONCOMM> {
    pub fn new() -> Self {
        Self {
            nodes: vec![],
            seed: 88172645463325252,
        }
    }

    pub fn reset(&mut self) {
        self.nodes.clear();
    }

    fn rand(&mut self) -> u64 {
        self.seed ^= self.seed << 7;
        self.seed ^= self.seed >> 9;
        self.seed
    }

    pub fn new_node(&mut self, x: S<F>) -> Root {
        self.nodes.push(RbstNode {
            l: None,
            r: None,
            prod: x.clone(),
            rprod: x.clone(),
            x,
            lazy: None,
            size: 1,
            rev: false,
        });
        Some(self.nodes.len() as u32 - 1)
    }

    pub fn from_vec(&mut self, v: &[S<F>]) -> Root {
        if v.is_empty() {
            return None;
        }
        let m = v.len() / 2;
        let (l, r) = (self.from_vec(&v[..m]), self.from_vec(&v[m + 1..]));
        let c = self.new_node(v[m].clone()).unwrap();
        (self.nodes[c as usize].l, self.nodes[c as usize].r) = (l, r);
        self.update(c);
        Some(c)
    }

    pub fn len(&self, root: Root) -> usize {
        root.map_or(0, |c| self.nodes[c as usize].size as usize)
    }

    fn copy(&mut self, c: u32) -> u32 {
        if !PERSISTENT {
            return c;
        }
        self.nodes.push(self.nodes[c as usize].clone());
        self.nodes.len() as u32 - 1
    }

    fn act(&mut self, c: u32, f: &F::F) {
        let n = &mut self.nodes[c as usize];
        n.x = F::mapping(f, &n.x);
        n.prod = F::mapping(f, &n.prod);
        if NONCOMM {
            n.rprod = F::mapping(f, &n.rprod);
        }
        n.lazy = Some(match &n.lazy {
            Some(g) => F::composition(f, g),
            None => f.clone(),
        });
    }

    fn flip(&mut self, c: u32) {
        let n = &mut self.nodes[c as usize];
        n.rev ^= true;
        std::mem::swap(&mut n.l, &mut n.r);
        if NONCOMM {
            std::mem::swap(&mut n.prod, &mut n.rprod);
        }
    }

    /// 子に lazy と rev を下ろす。永続なら子は複数の親を持ちうるので複製する。
    fn push(&mut self, c: u32) {
        let lazy = self.nodes[c as usize].lazy.take();
        let rev = std::mem::take(&mut self.nodes[c as usize].rev);
        if lazy.is_none() && !rev {
            return;
        }
        for left in [true, false] {
            let n = &self.nodes[c as usize];
            let Some(ch) = (if left { n.l } else { n.r }) else {
                continue;
            };
            let ch = self.copy(ch);
            if let Some(f) = &lazy {
                self.act(ch, f);
            }
            if rev {
                self.flip(ch);
            }
            let n = &mut self.nodes[c as usize];
            if left {
                n.l = Some(ch);
            } else {
                n.r = Some(ch);
            }
        }
    }

    fn update(&mut self, c: u32) {
        let n = &self.nodes[c as usize];
        let (mut size, mut prod) = (1, n.x.clone());
        let mut rprod = prod.clone();
        if let Some(l) = n.l {
            size += self.nodes[l as usize].size;
            prod = F::M::binary_operation(&self.nodes[l as usize].prod, &prod);
            if NONCOMM {
                rprod = F::M::binary_operation(&rprod, &self.nodes[l as usize].rprod);
            }
        }
        if let Some(r) = n.r {
            size += self.nodes[r as usize].size;
            prod = F::M::binary_operation(&prod, &self.nodes[r as usize].prod);
            if NONCOMM {
                rprod = F::M::binary_operation(&self.nodes[r as usize].rprod, &rprod);
            }
        }
        let n = &mut self.nodes[c as usize];
        (n.size, n.prod) = (size, prod);
        if NONCOMM {
            n.rprod = rprod;
        }
    }

    pub fn merge(&mut self, a: Root, b: Root) -> Root {
        let (Some(a), Some(b)) = (a, b) else { return a.or(b) };
        let (sa, sb) = (self.nodes[a as usize].size as u64, self.nodes[b as usize].size as u64);
        if self.rand() % (sa + sb) < sa {
            self.push(a);
            let a = self.copy(a);
            let r = self.nodes[a as usize].r;
            self.nodes[a as usize].r = self.merge(r, Some(b));
            self.update(a);
            Some(a)
        } else {
            self.push(b);
            let b = self.copy(b);
            let l = self.nodes[b as usize].l;
            self.nodes[b as usize].l = self.merge(Some(a), l);
            self.update(b);
            Some(b)
        }
    }

    pub fn merge3(&mut self, a: Root, b: Root, c: Root) -> Root {
        let ab = self.merge(a, b);
        self.merge(ab, c)
    }

    /// 先頭 k 個と残り。
    pub fn split(&mut self, root: Root, k: usize) -> (Root, Root) {
        let Some(c) = root else {
            assert_eq!(k, 0);
            return (None, None);
        };
        self.push(c);
        let n = &self.nodes[c as usize];
        let sl = self.len(n.l);
        let c = self.copy(c);
        if k <= sl {
            let l = self.nodes[c as usize].l;
            let (a, b) = self.split(l, k);
            self.nodes[c as usize].l = b;
            self.update(c);
            (a, Some(c))
        } else {
            let r = self.nodes[c as usize].r;
            let (a, b) = self.split(r, k - sl - 1);
            self.nodes[c as usize].r = a;
            self.update(c);
            (Some(c), b)
        }
    }

    /// [0, l), [l, r), [r, n)
    pub fn split3(&mut self, root: Root, l: usize, r: usize) -> (Root, Root, Root) {
        let (ab, c) = self.split(root, r);
        let (a, b) = self.split(ab, l);
        (a, b, c)
    }

    pub fn all_prod(&self, root: Root) -> S<F> {
        root.map_or_else(F::M::identity, |c| self.nodes[c as usize].prod.clone())
    }

    /// [l, r) の積。木は変えない。
    pub fn prod(&self, root: Root, l: usize, r: usize) -> S<F> {
        assert!(l <= r && r <= self.len(root));
        if l == r {
            return F::M::identity();
        }
        self.prod_rec(root.unwrap(), l, r, false)
    }

    /// rev は「祖先の rev を合わせると、この部分木を左右逆に読む」か。
    fn prod_rec(&self, c: u32, l: usize, r: usize, rev: bool) -> S<F> {
        let n = &self.nodes[c as usize];
        if l == 0 && r == n.size as usize {
            return if rev && NONCOMM {
                n.rprod.clone()
            } else {
                n.prod.clone()
            };
        }
        let (left, right) = if rev { (n.r, n.l) } else { (n.l, n.r) };
        let sl = self.len(left);
        let act = |y: S<F>| n.lazy.as_ref().map_or_else(|| y.clone(), |f| F::mapping(f, &y));
        let mut res = F::M::identity();
        if l < sl {
            let y = self.prod_rec(left.unwrap(), l, r.min(sl), rev ^ n.rev);
            res = F::M::binary_operation(&res, &act(y));
        }
        if l <= sl && sl < r {
            res = F::M::binary_operation(&res, &n.x);
        }
        if sl + 1 < r {
            let y = self.prod_rec(right.unwrap(), l.max(sl + 1) - sl - 1, r - sl - 1, rev ^ n.rev);
            res = F::M::binary_operation(&res, &act(y));
        }
        res
    }

    pub fn apply(&mut self, root: Root, l: usize, r: usize, f: F::F) -> Root {
        let (a, b, c) = self.split3(root, l, r);
        if let Some(b) = b {
            self.act(b, &f);
        }
        self.merge3(a, b, c)
    }

    pub fn reverse(&mut self, root: Root, l: usize, r: usize) -> Root {
        let (a, b, c) = self.split3(root, l, r);
        if let Some(b) = b {
            self.flip(b);
        }
        self.merge3(a, b, c)
    }

    /// k 番目に x を差し込む(先頭は 0)。
    pub fn insert(&mut self, root: Root, k: usize, x: S<F>) -> Root {
        let (a, c) = self.split(root, k);
        let b = self.new_node(x);
        self.merge3(a, b, c)
    }

    /// k 番目を取り除く。
    pub fn remove(&mut self, root: Root, k: usize) -> Root {
        let (a, _, c) = self.split3(root, k, k + 1);
        self.merge(a, c)
    }

    pub fn set(&mut self, root: Root, k: usize, x: S<F>) -> Root {
        let (a, _, c) = self.split3(root, k, k + 1);
        let b = self.new_node(x);
        self.merge3(a, b, c)
    }

    pub fn get(&self, root: Root, k: usize) -> S<F> {
        self.prod(root, k, k + 1)
    }

    pub fn get_all(&self, root: Root) -> Vec<S<F>> {
        let mut out = Vec::with_capacity(self.len(root));
        self.collect(root, false, None, &mut out);
        out
    }

    fn collect(&self, c: Root, rev: bool, lazy: Option<&F::F>, out: &mut Vec<S<F>>) {
        let Some(c) = c else { return };
        let n = &self.nodes[c as usize];
        let lz = match (&n.lazy, lazy) {
            (Some(g), Some(f)) => Some(F::composition(f, g)),
            (g, f) => g.clone().or(f.cloned()),
        };
        let (left, right) = if rev { (n.r, n.l) } else { (n.l, n.r) };
        let rev = rev ^ n.rev;
        self.collect(left, rev, lz.as_ref(), out);
        out.push(lazy.map_or_else(|| n.x.clone(), |f| F::mapping(f, &n.x)));
        self.collect(right, rev, lz.as_ref(), out);
    }

    /// 先頭から積を取っていき、`check(積)` が true である最も長いところで切る。check は単位元で true。
    pub fn split_max_right(&mut self, root: Root, check: impl Fn(&S<F>) -> bool) -> (Root, Root) {
        assert!(check(&F::M::identity()));
        let mut x = F::M::identity();
        self.split_max_right_rec(root, &check, &mut x)
    }

    fn split_max_right_rec(&mut self, root: Root, check: &impl Fn(&S<F>) -> bool, x: &mut S<F>) -> (Root, Root) {
        let Some(c) = root else { return (None, None) };
        self.push(c);
        let c = self.copy(c);
        let y = F::M::binary_operation(x, &self.nodes[c as usize].prod);
        if check(&y) {
            *x = y;
            return (Some(c), None);
        }
        let (left, right) = (self.nodes[c as usize].l, self.nodes[c as usize].r);
        if let Some(l) = left {
            let y = F::M::binary_operation(x, &self.nodes[l as usize].prod);
            if !check(&y) {
                let (n1, n2) = self.split_max_right_rec(left, check, x);
                self.nodes[c as usize].l = n2;
                self.update(c);
                return (n1, Some(c));
            }
            *x = y;
        }
        let y = F::M::binary_operation(x, &self.nodes[c as usize].x);
        if !check(&y) {
            self.nodes[c as usize].l = None;
            self.update(c);
            return (left, Some(c));
        }
        *x = y;
        let (n1, n2) = self.split_max_right_rec(right, check, x);
        self.nodes[c as usize].r = n1;
        self.update(c);
        (Some(c), n2)
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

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
    fn noncommutative_and_split_max_right() {
        for persistent in [false, true] {
            let mut v: Vec<u8> = (0..12).map(|i| b'a' + i).collect();
            let init: Vec<Vec<u8>> = v.iter().map(|&c| vec![c]).collect();
            let mut tp = Rbst::<CatId, true, true>::new();
            let mut tn = Rbst::<CatId, false, true>::new();
            let (mut rp, mut rn) = (tp.from_vec(&init), tn.from_vec(&init));
            for _ in 0..2000 {
                let (x, y) = (rng(13) as usize, rng(13) as usize);
                let (l, r) = (x.min(y), x.max(y));
                match rng(3) {
                    0 => {
                        if persistent {
                            rp = tp.reverse(rp, l, r);
                        } else {
                            rn = tn.reverse(rn, l, r);
                        }
                        v[l..r].reverse();
                    }
                    1 => {
                        let got = if persistent {
                            tp.prod(rp, l, r)
                        } else {
                            tn.prod(rn, l, r)
                        };
                        assert_eq!(got, v[l..r].to_vec());
                    }
                    _ => {
                        // 積(連結した列)の長さが l 以下である最長の接頭辞
                        if persistent {
                            let (a, b) = tp.split_max_right(rp, |p| p.len() <= l);
                            assert_eq!(tp.all_prod(a), v[..l].to_vec());
                            assert_eq!(tp.all_prod(rp), v);
                            rp = tp.merge(a, b);
                        } else {
                            let (a, b) = tn.split_max_right(rn, |p| p.len() <= l);
                            assert_eq!(tn.all_prod(a), v[..l].to_vec());
                            rn = tn.merge(a, b);
                        }
                    }
                }
            }
        }
    }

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
    /// (掛ける, 足す): x -> a x + b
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

    fn run<const P: bool>() {
        let mut t = Rbst::<Affine, P, false>::new();
        let mut v: Vec<i64> = (0..10).map(|_| rng(10) as i64).collect();
        let init: Vec<(i64, i64)> = v.iter().map(|&x| (x, 1)).collect();
        let mut root = t.from_vec(&init);
        let mut hist = vec![];
        for _ in 0..2000 {
            let n = v.len();
            let (x, y) = (rng(n as u64 + 1) as usize, rng(n as u64 + 1) as usize);
            let (l, r) = (x.min(y), x.max(y));
            match rng(6) {
                0 => {
                    let f = (rng(3) as i64 - 1, rng(5) as i64);
                    root = t.apply(root, l, r, f);
                    v[l..r].iter_mut().for_each(|e| *e = f.0 * *e + f.1);
                }
                1 => {
                    root = t.reverse(root, l, r);
                    v[l..r].reverse();
                }
                2 => {
                    let x = rng(10) as i64;
                    root = t.insert(root, l, (x, 1));
                    v.insert(l, x);
                }
                3 if n > 0 && l < n => {
                    root = t.remove(root, l);
                    v.remove(l);
                }
                4 => {
                    assert_eq!(t.prod(root, l, r), (v[l..r].iter().sum(), (r - l) as i64));
                }
                _ => {
                    let all: Vec<i64> = t.get_all(root).into_iter().map(|e| e.0).collect();
                    assert_eq!(all, v);
                }
            }
            assert_eq!(t.len(root), v.len());
            if P {
                hist.push((root, v.clone()));
            }
        }
        for (root, v) in hist.into_iter().step_by(37) {
            let all: Vec<i64> = t.get_all(root).into_iter().map(|e| e.0).collect();
            assert_eq!(all, v);
        }
    }

    #[test]
    fn naive() {
        run::<false>();
        run::<true>();
    }
}
