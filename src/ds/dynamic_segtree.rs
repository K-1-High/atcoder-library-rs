//! 移植元: https://maspypy.github.io/library/ds/segtree/dynamic_segtree.hpp

use ac_library::Monoid;

// region: DynamicSegtree
#[derive(Clone)]
struct DsNode<S> {
    l: Option<u32>,
    r: Option<u32>,
    x: S,
}

/// 添字の範囲 [L0, R0) が巨大(例: ±10^18)でも、触ったところだけノードを作るセグ木。
/// まだ作っていない区間 [l, r) の値は `default_prod(l, r)`(既定は単位元)とみなす。
/// `PERSISTENT = true` なら `set` / `multiply` が新しい版の根を返し、古い根も使える。
/// 根は `usize`(ノード番号)。`new_root` で作り、`set` などの戻り値で受け取り直す。
pub struct DynamicSegtree<M: Monoid, const PERSISTENT: bool> {
    l0: i64,
    r0: i64,
    default_prod: Box<dyn Fn(i64, i64) -> M::S>,
    nodes: Vec<DsNode<M::S>>,
}

impl<M: Monoid, const PERSISTENT: bool> DynamicSegtree<M, PERSISTENT> {
    /// 全体が単位元の [l0, r0)。
    pub fn new(l0: i64, r0: i64) -> Self {
        Self::with_default(l0, r0, |_, _| M::identity())
    }

    /// まだ触っていない区間 [l, r) の積を `default_prod(l, r)` とする。
    pub fn with_default(l0: i64, r0: i64, default_prod: impl Fn(i64, i64) -> M::S + 'static) -> Self {
        assert!(l0 < r0);
        DynamicSegtree {
            l0,
            r0,
            default_prod: Box::new(default_prod),
            nodes: Vec::new(),
        }
    }

    fn new_node(&mut self, l: i64, r: i64) -> u32 {
        let x = (self.default_prod)(l, r);
        self.nodes.push(DsNode { l: None, r: None, x });
        (self.nodes.len() - 1) as u32
    }

    /// 永続のときは更新のたびに複製して、古い根が指す木を壊さない。
    fn copy(&mut self, c: u32) -> u32 {
        if !PERSISTENT {
            return c;
        }
        self.nodes.push(self.nodes[c as usize].clone());
        (self.nodes.len() - 1) as u32
    }

    pub fn new_root(&mut self) -> usize {
        (self.new_node(self.l0, self.r0)) as usize
    }

    /// 全ノードを捨てる(それまでの根は使えなくなる)。
    pub fn reset(&mut self) {
        self.nodes.clear();
    }

    /// r - l >= 2 なら l < m < r。l + r を作らないので、±10^18 の範囲でも溢れない。
    fn mid(l: i64, r: i64) -> i64 {
        l + (r - l) / 2
    }

    fn value(&self, c: Option<u32>, l: i64, r: i64) -> M::S {
        c.map_or_else(|| (self.default_prod)(l, r), |c| self.nodes[c as usize].x.clone())
    }

    /// i 番目の値を `upd(旧値)` にした新しい根。
    fn update(&mut self, root: u32, i: i64, upd: &dyn Fn(&M::S) -> M::S) -> u32 {
        assert!(self.l0 <= i && i < self.r0);
        let root = self.copy(root);
        self.update_rec(root, self.l0, self.r0, i, upd);
        root
    }

    fn update_rec(&mut self, c: u32, l: i64, r: i64, i: i64, upd: &dyn Fn(&M::S) -> M::S) {
        if r == l + 1 {
            let x = upd(&self.nodes[c as usize].x);
            self.nodes[c as usize].x = x;
            return;
        }
        let m = Self::mid(l, r);
        let (go_l, lo, hi) = if i < m { (true, l, m) } else { (false, m, r) };
        let child = if go_l {
            self.nodes[c as usize].l
        } else {
            self.nodes[c as usize].r
        };
        let child = match child {
            Some(ch) => self.copy(ch),
            None => self.new_node(lo, hi),
        };
        if go_l {
            self.nodes[c as usize].l = Some(child);
        } else {
            self.nodes[c as usize].r = Some(child);
        }
        self.update_rec(child, lo, hi, i, upd);
        let n = &self.nodes[c as usize];
        let (cl, cr) = (n.l, n.r);
        let x = M::binary_operation(&self.value(cl, l, m), &self.value(cr, m, r));
        self.nodes[c as usize].x = x;
    }

    pub fn set(&mut self, root: usize, i: i64, x: M::S) -> usize {
        (self.update(root as u32, i, &|_| x.clone())) as usize
    }

    pub fn multiply(&mut self, root: usize, i: i64, x: M::S) -> usize {
        (self.update(root as u32, i, &|v| M::binary_operation(v, &x))) as usize
    }

    /// [l, r) の積。
    pub fn prod(&self, root: usize, l: i64, r: i64) -> M::S {
        assert!(self.l0 <= l && l <= r && r <= self.r0);
        let mut x = M::identity();
        self.prod_rec(Some(root as u32), self.l0, self.r0, l, r, &mut x);
        x
    }

    fn prod_rec(&self, c: Option<u32>, l: i64, r: i64, ql: i64, qr: i64, x: &mut M::S) {
        let (ql, qr) = (ql.max(l), qr.min(r));
        if ql >= qr {
            return;
        }
        let Some(c) = c else {
            *x = M::binary_operation(x, &(self.default_prod)(ql, qr));
            return;
        };
        if l == ql && r == qr {
            *x = M::binary_operation(x, &self.nodes[c as usize].x);
            return;
        }
        let m = Self::mid(l, r);
        let n = &self.nodes[c as usize];
        let (cl, cr) = (n.l, n.r);
        self.prod_rec(cl, l, m, ql, qr, x);
        self.prod_rec(cr, m, r, ql, qr, x);
    }

    /// 区間 [l, r) のノード c の値。未作成なら `prod` と同じく `default_prod` とみなす。
    fn value_opt(&self, c: Option<u32>, l: i64, r: i64) -> M::S {
        c.map_or_else(|| (self.default_prod)(l, r), |c| self.nodes[c as usize].x.clone())
    }

    fn children(&self, c: Option<u32>) -> (Option<u32>, Option<u32>) {
        c.map_or((None, None), |c| (self.nodes[c as usize].l, self.nodes[c as usize].r))
    }

    /// `check(prod(l, r))` が true の最大の r。
    /// 未作成のノードは作らず既定値で読むので、`&self` で呼べ、永続版の古い根も壊れない。
    pub fn max_right(&self, root: usize, l: i64, check: impl Fn(&M::S) -> bool) -> i64 {
        assert!(self.l0 <= l && l <= self.r0 && check(&M::identity()));
        let mut x = M::identity();
        self.max_right_rec(Some(root as u32), self.l0, self.r0, l, &check, &mut x)
            .unwrap_or(self.r0)
    }

    /// 境目が見つかれば `Some(境目)`、この部分木を全部含めても true なら `None`。
    fn max_right_rec(
        &self,
        c: Option<u32>,
        l: i64,
        r: i64,
        ql: i64,
        check: &impl Fn(&M::S) -> bool,
        x: &mut M::S,
    ) -> Option<i64> {
        if r <= ql {
            return None;
        }
        let nx = M::binary_operation(x, &self.value_opt(c, l, r));
        if ql <= l && check(&nx) {
            *x = nx;
            return None;
        }
        if r == l + 1 {
            return Some(l);
        }
        let m = Self::mid(l, r);
        let (lc, rc) = self.children(c);
        if let Some(k) = self.max_right_rec(lc, l, m, ql, check, x) {
            return Some(k);
        }
        self.max_right_rec(rc, m, r, ql, check, x)
    }

    /// `check(prod(l, r))` が true の最小の l。`max_right` と同じく木を変更しない。
    pub fn min_left(&self, root: usize, r: i64, check: impl Fn(&M::S) -> bool) -> i64 {
        assert!(self.l0 <= r && r <= self.r0 && check(&M::identity()));
        let mut x = M::identity();
        self.min_left_rec(Some(root as u32), self.l0, self.r0, r, &check, &mut x)
            .unwrap_or(self.l0)
    }

    fn min_left_rec(
        &self,
        c: Option<u32>,
        l: i64,
        r: i64,
        qr: i64,
        check: &impl Fn(&M::S) -> bool,
        x: &mut M::S,
    ) -> Option<i64> {
        if qr <= l {
            return None;
        }
        let nx = M::binary_operation(&self.value_opt(c, l, r), x);
        if r <= qr && check(&nx) {
            *x = nx;
            return None;
        }
        if r == l + 1 {
            return Some(r);
        }
        let m = Self::mid(l, r);
        let (lc, rc) = self.children(c);
        if let Some(k) = self.min_left_rec(rc, m, r, qr, check, x) {
            return Some(k);
        }
        self.min_left_rec(lc, l, m, qr, check, x)
    }

    /// 値を持つ葉を (添字, 値) で添字順に `f` へ渡す。
    pub fn enumerate(&self, root: usize, mut f: impl FnMut(i64, &M::S)) {
        let mut st = vec![(root, self.l0, self.r0)];
        let mut out = vec![];
        while let Some((c, l, r)) = st.pop() {
            let n = &self.nodes[c];
            if r - l == 1 {
                out.push((l, c));
                continue;
            }
            let m = Self::mid(l, r);
            if let Some(ch) = n.r {
                st.push((ch as usize, m, r));
            }
            if let Some(ch) = n.l {
                st.push((ch as usize, l, m));
            }
        }
        out.into_iter().for_each(|(i, c)| f(i, &self.nodes[c].x));
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alg::monoid::Affine;
    use ac_library::{Additive, ModInt998244353 as Mint};

    type A = Affine<Mint>;

    #[test]
    fn matches_naive_and_keeps_versions() {
        let mut s = 777777u64;
        let mut next = |m: u64| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % m) as i64
        };
        let (l0, r0) = (-40i64, 40i64);
        let w = (r0 - l0) as usize;
        let mut t: DynamicSegtree<A, true> = DynamicSegtree::new(l0, r0);
        let mut root = t.new_root();
        let id = (Mint::new(1), Mint::new(0));
        let mut naive = vec![id; w];
        let mut versions = vec![];
        // 和の方は未作成の区間の値を「長さ」にする(全部 1 が入っている扱い)
        let mut u: DynamicSegtree<Additive<i64>, false> = DynamicSegtree::with_default(l0, r0, |l, r| r - l);
        let uroot = u.new_root();
        let mut un = vec![1i64; w];
        for _ in 0..1500 {
            let i = next(w as u64) + l0;
            let f = (Mint::new(next(5) as u32 + 1), Mint::new(next(5) as u32));
            if next(2) == 0 {
                root = t.set(root, i, f);
                naive[(i - l0) as usize] = f;
            } else {
                root = t.multiply(root, i, f);
                let v = &mut naive[(i - l0) as usize];
                *v = A::binary_operation(v, &f);
            }
            let v = next(5);
            u.set(uroot, i, v);
            un[(i - l0) as usize] = v;
            if next(8) == 0 {
                versions.push((root, naive.clone()));
            }
            let (a, b) = (next(w as u64 + 1) + l0, next(w as u64 + 1) + l0);
            let (l, r) = (a.min(b), a.max(b));
            let fold = |v: &[(Mint, Mint)]| v.iter().fold(A::identity(), |x, y| A::binary_operation(&x, y));
            assert_eq!(t.prod(root, l, r), fold(&naive[(l - l0) as usize..(r - l0) as usize]));
            let ul = (l - l0) as usize;
            let ur = (r - l0) as usize;
            assert_eq!(u.prod(uroot, l, r), un[ul..ur].iter().sum::<i64>());
            let k = next(30);
            let mr = (ul..=w)
                .take_while(|&j| un[ul..j].iter().sum::<i64>() <= k)
                .last()
                .unwrap() as i64
                + l0;
            assert_eq!(u.max_right(uroot, l, |&x| x <= k), mr);
            let ml = (0..=ur)
                .rev()
                .take_while(|&j| un[j..ur].iter().sum::<i64>() <= k)
                .last()
                .unwrap() as i64
                + l0;
            assert_eq!(u.min_left(uroot, r, |&x| x <= k), ml);
        }
        for (rt, nv) in &versions {
            assert_eq!(
                t.prod(*rt, l0, r0),
                nv.iter().fold(A::identity(), |x, y| A::binary_operation(&x, y))
            );
        }
        // max_right / min_left は木を変えない(永続版でノードが増えない)
        let cnt = t.nodes.len();
        let k = Mint::new(3);
        t.max_right(root, l0, |p| p.0 != k);
        t.min_left(root, r0, |p| p.0 != k);
        assert_eq!(t.nodes.len(), cnt);
        let mut seen = vec![];
        t.enumerate(root, |i, _| seen.push(i));
        assert!(seen.windows(2).all(|p| p[0] < p[1]));
    }
}
