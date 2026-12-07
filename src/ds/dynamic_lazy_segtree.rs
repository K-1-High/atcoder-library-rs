//! 移植元: https://maspypy.github.io/library/ds/segtree/dynamic_lazy_segtree.hpp

use ac_library::{MapMonoid, Monoid};

// region: DynamicLazySegtree
struct DlNode<S, F> {
    l: Option<u32>,
    r: Option<u32>,
    x: S,
    lazy: F,
}

impl<S: Clone, F: Clone> Clone for DlNode<S, F> {
    fn clone(&self) -> Self {
        Self {
            l: self.l,
            r: self.r,
            x: self.x.clone(),
            lazy: self.lazy.clone(),
        }
    }
}

/// 添字の範囲 [L0, R0) が巨大でも、触ったところだけノードを作る遅延セグ木。
/// 作用は `ac_library::MapMonoid`。ACL と同じく、作用に区間の長さが要るなら値の側に長さを持たせ、
/// `default_prod(l, r)` で未作成の区間 [l, r) の値(長さ r - l を含む)を返す。
/// `PERSISTENT = true` なら更新が新しい根を返し、古い根も使える。
pub struct DynamicLazySegtree<F: MapMonoid, const PERSISTENT: bool> {
    l0: i64,
    r0: i64,
    default_prod: Box<dyn Fn(i64, i64) -> <F::M as Monoid>::S>,
    nodes: Vec<DlNode<<F::M as Monoid>::S, F::F>>,
}

type S<F> = <<F as MapMonoid>::M as Monoid>::S;

impl<F: MapMonoid, const PERSISTENT: bool> DynamicLazySegtree<F, PERSISTENT> {
    pub fn new(l0: i64, r0: i64, default_prod: impl Fn(i64, i64) -> S<F> + 'static) -> Self {
        assert!(l0 < r0);
        Self {
            l0,
            r0,
            default_prod: Box::new(default_prod),
            nodes: Vec::new(),
        }
    }

    fn node(&mut self, x: S<F>) -> u32 {
        self.nodes.push(DlNode {
            l: None,
            r: None,
            x,
            lazy: F::identity_map(),
        });
        self.nodes.len() as u32 - 1
    }

    fn copy(&mut self, c: u32) -> u32 {
        if !PERSISTENT {
            return c;
        }
        self.nodes.push(self.nodes[c as usize].clone());
        self.nodes.len() as u32 - 1
    }

    pub fn new_root(&mut self) -> usize {
        let x = (self.default_prod)(self.l0, self.r0);
        (self.node(x)) as usize
    }

    /// 全ノードを捨てる(それまでの根は使えなくなる)。
    pub fn reset(&mut self) {
        self.nodes.clear();
    }

    fn mid(l: i64, r: i64) -> i64 {
        l + (r - l) / 2
    }

    /// 子を(なければ作って、永続なら複製して)用意し、c の遅延作用を子へ下ろす。
    fn push(&mut self, c: u32, l: i64, r: i64) {
        let m = Self::mid(l, r);
        let lazy = std::mem::replace(&mut self.nodes[c as usize].lazy, F::identity_map());
        let mut kids = [self.nodes[c as usize].l, self.nodes[c as usize].r];
        for (k, (lo, hi)) in kids.iter_mut().zip([(l, m), (m, r)]) {
            let id = match *k {
                Some(ch) => self.copy(ch),
                None => {
                    let x = (self.default_prod)(lo, hi);
                    self.node(x)
                }
            };
            let n = &mut self.nodes[id as usize];
            n.x = F::mapping(&lazy, &n.x);
            n.lazy = F::composition(&lazy, &n.lazy);
            *k = Some(id);
        }
        let n = &mut self.nodes[c as usize];
        (n.l, n.r) = (kids[0], kids[1]);
    }

    fn pull(&mut self, c: u32) {
        let n = &self.nodes[c as usize];
        let (a, b) = (n.l.unwrap() as usize, n.r.unwrap() as usize);
        self.nodes[c as usize].x = F::M::binary_operation(&self.nodes[a].x, &self.nodes[b].x);
    }

    pub fn prod(&self, root: usize, l: i64, r: i64) -> S<F> {
        assert!(self.l0 <= l && l <= r && r <= self.r0);
        if l == r {
            return F::M::identity();
        }
        self.prod_rec(Some(root as u32), self.l0, self.r0, l, r, &F::identity_map())
    }

    fn prod_rec(&self, c: Option<u32>, l: i64, r: i64, ql: i64, qr: i64, lazy: &F::F) -> S<F> {
        let (ql, qr) = (ql.max(l), qr.min(r));
        if ql >= qr {
            return F::M::identity();
        }
        let Some(c) = c else {
            return F::mapping(lazy, &(self.default_prod)(ql, qr));
        };
        let n = &self.nodes[c as usize];
        if (l, r) == (ql, qr) {
            return F::mapping(lazy, &n.x);
        }
        let lazy = F::composition(lazy, &n.lazy);
        let m = Self::mid(l, r);
        F::M::binary_operation(
            &self.prod_rec(n.l, l, m, ql, qr, &lazy),
            &self.prod_rec(n.r, m, r, ql, qr, &lazy),
        )
    }

    pub fn all_prod(&self, root: usize) -> S<F> {
        self.nodes[root].x.clone()
    }

    pub fn set(&mut self, root: usize, i: i64, x: S<F>) -> usize {
        assert!(self.l0 <= i && i < self.r0);
        let root = self.copy(root as u32);
        self.set_rec(root, self.l0, self.r0, i, x);
        root as usize
    }

    fn set_rec(&mut self, c: u32, l: i64, r: i64, i: i64, x: S<F>) {
        if r == l + 1 {
            let n = &mut self.nodes[c as usize];
            (n.x, n.lazy) = (x, F::identity_map());
            return;
        }
        self.push(c, l, r);
        let m = Self::mid(l, r);
        let n = &self.nodes[c as usize];
        if i < m {
            self.set_rec(n.l.unwrap(), l, m, i, x);
        } else {
            self.set_rec(n.r.unwrap(), m, r, i, x);
        }
        self.pull(c);
    }

    pub fn get(&self, root: usize, i: i64) -> S<F> {
        self.prod(root, i, i + 1)
    }

    /// [l, r) に作用 f を掛けた新しい根。
    pub fn apply(&mut self, root: usize, l: i64, r: i64, f: F::F) -> usize {
        assert!(self.l0 <= l && l <= r && r <= self.r0);
        if l == r {
            return root;
        }
        let root = self.copy(root as u32);
        self.apply_rec(root, self.l0, self.r0, l, r, &f);
        root as usize
    }

    fn apply_rec(&mut self, c: u32, l: i64, r: i64, ql: i64, qr: i64, f: &F::F) {
        if ql <= l && r <= qr {
            let n = &mut self.nodes[c as usize];
            n.x = F::mapping(f, &n.x);
            n.lazy = F::composition(f, &n.lazy);
            return;
        }
        self.push(c, l, r);
        let m = Self::mid(l, r);
        let n = &self.nodes[c as usize];
        let (a, b) = (n.l.unwrap(), n.r.unwrap());
        if ql < m {
            self.apply_rec(a, l, m, ql, qr, f);
        }
        if m < qr {
            self.apply_rec(b, m, r, ql, qr, f);
        }
        self.pull(c);
    }
    /// `check(prod(l, r))` が true である最大の r。check は単位元で true、r について単調であること。
    pub fn max_right(&mut self, root: usize, l: i64, check: impl Fn(&S<F>) -> bool) -> i64 {
        assert!(self.l0 <= l && l <= self.r0 && check(&F::M::identity()));
        let mut x = F::M::identity();
        self.max_right_rec(root as u32, &check, self.l0, self.r0, l, &mut x)
    }

    fn max_right_rec(&mut self, c: u32, check: &impl Fn(&S<F>) -> bool, l: i64, r: i64, ql: i64, x: &mut S<F>) -> i64 {
        if r <= ql {
            return r;
        }
        let ql = ql.max(l);
        if l == ql {
            let y = F::M::binary_operation(x, &self.nodes[c as usize].x);
            if check(&y) {
                *x = y;
                return r;
            }
        }
        if r == l + 1 {
            return l;
        }
        self.push(c, l, r);
        let m = Self::mid(l, r);
        let (a, b) = (self.nodes[c as usize].l.unwrap(), self.nodes[c as usize].r.unwrap());
        let k = self.max_right_rec(a, check, l, m, ql, x);
        if k < m {
            return k;
        }
        self.max_right_rec(b, check, m, r, ql, x)
    }

    /// `check(prod(l, r))` が true である最小の l。
    pub fn min_left(&mut self, root: usize, r: i64, check: impl Fn(&S<F>) -> bool) -> i64 {
        assert!(self.l0 <= r && r <= self.r0 && check(&F::M::identity()));
        let mut x = F::M::identity();
        self.min_left_rec(root as u32, &check, self.l0, self.r0, r, &mut x)
    }

    fn min_left_rec(&mut self, c: u32, check: &impl Fn(&S<F>) -> bool, l: i64, r: i64, qr: i64, x: &mut S<F>) -> i64 {
        if qr <= l {
            return l;
        }
        let qr = qr.min(r);
        if r == qr {
            let y = F::M::binary_operation(&self.nodes[c as usize].x, x);
            if check(&y) {
                *x = y;
                return l;
            }
        }
        if r == l + 1 {
            return r;
        }
        self.push(c, l, r);
        let m = Self::mid(l, r);
        let (a, b) = (self.nodes[c as usize].l.unwrap(), self.nodes[c as usize].r.unwrap());
        let k = self.min_left_rec(b, check, m, r, qr, x);
        if m < k {
            return k;
        }
        self.min_left_rec(a, check, l, m, qr, x)
    }

    /// ノードのある葉(一度でも1点まで下りた位置)を、添字の昇順に f(添字, 値) で渡す。
    pub fn enumerate(&self, root: usize, mut f: impl FnMut(i64, S<F>)) {
        self.enumerate_rec(Some(root as u32), self.l0, self.r0, &F::identity_map(), &mut f);
    }

    fn enumerate_rec(&self, c: Option<u32>, l: i64, r: i64, lazy: &F::F, f: &mut impl FnMut(i64, S<F>)) {
        let Some(c) = c else { return };
        let n = &self.nodes[c as usize];
        if r - l == 1 {
            f(l, F::mapping(lazy, &n.x));
            return;
        }
        let m = Self::mid(l, r);
        let lazy = F::composition(lazy, &n.lazy);
        self.enumerate_rec(n.l, l, m, &lazy, f);
        self.enumerate_rec(n.r, m, r, &lazy, f);
    }

    /// root の [l, r) を「other の [l, r) に作用 a を掛けたもの」で置き換えた新しい根。
    /// other の部分木を共有するので、永続版でだけ使える。root と other が同じ根なら何もしない(元の実装どおり)。
    pub fn copy_interval(&mut self, root: usize, other: usize, l: i64, r: i64, a: F::F) -> usize {
        assert!(PERSISTENT);
        if root == other {
            return root;
        }
        let root = self.copy(root as u32);
        self.copy_interval_rec(root, Some(other as u32), self.l0, self.r0, l, r, a);
        root as usize
    }

    fn copy_interval_rec(&mut self, c: u32, d: Option<u32>, l: i64, r: i64, ql: i64, qr: i64, a: F::F) {
        let (ql, qr) = (ql.max(l), qr.min(r));
        if ql >= qr {
            return;
        }
        if (l, r) == (ql, qr) {
            let (x, lazy, kl, kr) = match d {
                Some(d) => {
                    let n = &self.nodes[d as usize];
                    (F::mapping(&a, &n.x), F::composition(&a, &n.lazy), n.l, n.r)
                }
                None => (F::mapping(&a, &(self.default_prod)(l, r)), a, None, None),
            };
            let n = &mut self.nodes[c as usize];
            (n.x, n.lazy, n.l, n.r) = (x, lazy, kl, kr);
            return;
        }
        self.push(c, l, r);
        let m = Self::mid(l, r);
        let (mut dl, mut dr) = (None, None);
        let a = match d {
            Some(d) => {
                let n = &self.nodes[d as usize];
                (dl, dr) = (n.l, n.r);
                F::composition(&a, &n.lazy)
            }
            None => a,
        };
        let (cl, cr) = (self.nodes[c as usize].l.unwrap(), self.nodes[c as usize].r.unwrap());
        self.copy_interval_rec(cl, dl, l, m, ql, qr, a.clone());
        self.copy_interval_rec(cr, dr, m, r, ql, qr, a);
        self.pull(c);
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    /// (和, 長さ) に 区間加算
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
    struct AddSum;
    impl MapMonoid for AddSum {
        type M = SumLen;
        type F = i64;
        fn identity_map() -> i64 {
            0
        }
        fn mapping(&f: &i64, &(s, n): &(i64, i64)) -> (i64, i64) {
            (s + f * n, n)
        }
        fn composition(f: &i64, g: &i64) -> i64 {
            f + g
        }
    }

    #[test]
    fn naive() {
        let (l0, r0) = (-20i64, 30i64);
        let mut seg = DynamicLazySegtree::<AddSum, false>::new(l0, r0, |l, r| (0, r - l));
        let mut root = seg.new_root();
        let mut a = vec![0i64; (r0 - l0) as usize];
        for _ in 0..2000 {
            let (x, y) = (rng(51) as i64 + l0, rng(51) as i64 + l0);
            let (l, r) = (x.min(y), x.max(y));
            let (il, ir) = ((l - l0) as usize, (r - l0) as usize);
            match rng(3) {
                0 => {
                    let v = rng(10) as i64 - 5;
                    root = seg.apply(root, l, r, v);
                    a[il..ir].iter_mut().for_each(|e| *e += v);
                }
                1 if l < r0 => {
                    let v = rng(10) as i64;
                    root = seg.set(root, l, (v, 1));
                    a[il] = v;
                }
                _ => assert_eq!(seg.prod(root, l, r), (a[il..ir].iter().sum(), r - l)),
            }
        }
    }

    #[test]
    fn persistent() {
        let mut seg = DynamicLazySegtree::<AddSum, true>::new(0, 1 << 40, |l, r| (0, r - l));
        let v0 = seg.new_root();
        let v1 = seg.apply(v0, 10, 1 << 39, 2);
        let v2 = seg.set(v1, 20, (100, 1));
        assert_eq!(seg.prod(v0, 0, 100).0, 0);
        assert_eq!(seg.prod(v1, 0, 100).0, 180);
        assert_eq!(seg.prod(v2, 0, 100).0, 180 - 2 + 100);
        assert_eq!(seg.get(v1, 20).0, 2);
    }

    #[test]
    fn search_enumerate_copy() {
        let (l0, r0) = (-20i64, 30i64);
        let w = (r0 - l0) as usize;
        let mut seg = DynamicLazySegtree::<AddSum, true>::new(l0, r0, |l, r| (0, r - l));
        let mut roots = vec![seg.new_root()];
        let mut arrs = vec![vec![0i64; w]];
        for _ in 0..1500 {
            let k = rng(roots.len() as u64) as usize;
            let (x, y) = (rng(51) as i64 + l0, rng(51) as i64 + l0);
            let (l, r) = (x.min(y), x.max(y));
            let (il, ir) = ((l - l0) as usize, (r - l0) as usize);
            match rng(5) {
                0 => {
                    let v = rng(6) as i64;
                    roots.push(seg.apply(roots[k], l, r, v));
                    let mut a = arrs[k].clone();
                    a[il..ir].iter_mut().for_each(|e| *e += v);
                    arrs.push(a);
                }
                1 => {
                    let j = rng(roots.len() as u64) as usize;
                    let v = rng(6) as i64;
                    roots.push(seg.copy_interval(roots[k], roots[j], l, r, v));
                    let mut a = arrs[k].clone();
                    // 同じ根どうしだと元の実装は何もしない(長さ 0 の apply は根を作り直さないので、番号違いでも同じ根がありうる)
                    if roots[k] != roots[j] {
                        for i in il..ir {
                            a[i] = arrs[j][i] + v;
                        }
                    }
                    arrs.push(a);
                }
                2 => {
                    let lim = rng(60) as i64;
                    let a = &arrs[k];
                    let want = (il..=w).rev().find(|&e| a[il..e].iter().sum::<i64>() <= lim).unwrap();
                    assert_eq!(seg.max_right(roots[k], l, |p| p.0 <= lim), want as i64 + l0);
                    let want = (0..=ir).find(|&b| a[b..ir].iter().sum::<i64>() <= lim).unwrap();
                    assert_eq!(seg.min_left(roots[k], r, |p| p.0 <= lim), want as i64 + l0);
                }
                3 => {
                    let mut last = l0 - 1;
                    seg.enumerate(roots[k], |i, v| {
                        assert!(last < i);
                        last = i;
                        assert_eq!(v, (arrs[k][(i - l0) as usize], 1));
                    });
                }
                _ => assert_eq!(seg.prod(roots[k], l, r), (arrs[k][il..ir].iter().sum(), r - l)),
            }
            if roots.len() > 30 {
                roots.drain(..10);
                arrs.drain(..10);
            }
        }
    }
}
