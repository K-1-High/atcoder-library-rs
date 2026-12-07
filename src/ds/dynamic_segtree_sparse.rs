//! 移植元: https://maspypy.github.io/library/ds/segtree/dynamic_segtree_sparse.hpp

use ac_library::Monoid;
use std::mem::swap;
use std::ops::{Bound, RangeBounds};

// region: DynamicSegtreeSparse
#[derive(Clone)]
struct SpNode<S> {
    ch: [u32; 2],
    idx: i64,
    prod: S,
    x: S,
}

/// ほとんどの要素が単位元の列を持つ動的セグ木。値を入れた添字 1 つにつきノード 1 つしか使わない
/// (普通の動的セグ木は 1 回の更新で深さ分のノードを作る)。
/// 各ノードは区間の中の添字を 1 つ直接持ち、新しい添字は「区間の左半分なら小さい方を下へ」と振り分ける。
/// 根は `usize` で、0 が空の木(番兵ノード)。`set` / `multiply` の戻り値で受け取り直す。
/// `PERSISTENT = true` なら更新が新しい版を返し、古い根も使える。
pub struct DynamicSegtreeSparse<M: Monoid, const PERSISTENT: bool> {
    l0: i64,
    r0: i64,
    node: Vec<SpNode<M::S>>,
    free: Vec<u32>,
}

impl<M: Monoid, const PERSISTENT: bool> DynamicSegtreeSparse<M, PERSISTENT> {
    pub fn new(l0: i64, r0: i64) -> Self {
        let mut s = Self {
            l0,
            r0,
            node: vec![],
            free: vec![],
        };
        s.reset();
        s
    }

    pub fn reserve(&mut self, n: usize) {
        self.node.reserve(n + 1);
    }

    pub fn reset(&mut self) {
        self.node.clear();
        self.free.clear();
        // 0 番は空の木を表す番兵。積が単位元なので、子が無い場合の分岐が要らない
        self.node.push(SpNode {
            ch: [0, 0],
            idx: 0,
            prod: M::identity(),
            x: M::identity(),
        });
    }

    /// 部分木のノードを再利用に回す(木 DP のマージでメモリを抑える)。以後その根は使えない。
    pub fn free_subtree(&mut self, c: usize) {
        let mut st = vec![c as u32];
        while let Some(v) = st.pop() {
            if v == 0 {
                continue;
            }
            st.extend(self.node[v as usize].ch);
            self.free.push(v);
        }
    }

    pub fn new_root(&self) -> usize {
        0
    }

    fn new_node(&mut self, idx: i64, x: M::S) -> u32 {
        let nd = SpNode {
            ch: [0, 0],
            idx,
            prod: x.clone(),
            x,
        };
        if let Some(id) = self.free.pop() {
            self.node[id as usize] = nd;
            return id;
        }
        self.node.push(nd);
        self.node.len() as u32 - 1
    }

    fn update(&mut self, c: u32) {
        let n = &self.node[c as usize];
        let p = M::binary_operation(
            &M::binary_operation(&self.node[n.ch[0] as usize].prod, &n.x),
            &self.node[n.ch[1] as usize].prod,
        );
        self.node[c as usize].prod = p;
    }

    fn copy(&mut self, c: u32) -> u32 {
        if !PERSISTENT || c == 0 {
            return c;
        }
        self.node.push(self.node[c as usize].clone());
        self.node.len() as u32 - 1
    }

    pub fn all_prod(&self, root: usize) -> M::S {
        self.node[root].prod.clone()
    }

    /// 範囲は `l..r` / `..=x` / `x..` などで渡す。[l0, r0) をはみ出た分は切り捨て、空なら単位元。
    pub fn prod(&self, root: usize, range: impl RangeBounds<i64>) -> M::S {
        let (l, r) = self.clamp(range);
        let mut x = M::identity();
        if root != 0 && l < r {
            self.prod_rec(root as u32, self.l0, self.r0, l, r, &mut x);
        }
        x
    }

    fn clamp(&self, range: impl RangeBounds<i64>) -> (i64, i64) {
        let l = match range.start_bound() {
            Bound::Included(&l) => l,
            Bound::Excluded(&l) => l.saturating_add(1),
            Bound::Unbounded => self.l0,
        };
        let r = match range.end_bound() {
            Bound::Included(&r) => r.saturating_add(1),
            Bound::Excluded(&r) => r,
            Bound::Unbounded => self.r0,
        };
        (l.max(self.l0), r.min(self.r0))
    }

    fn prod_rec(&self, c: u32, l: i64, r: i64, ql: i64, qr: i64, x: &mut M::S) {
        let (ql, qr) = (ql.max(l), qr.min(r));
        if ql >= qr || c == 0 {
            return;
        }
        let n = &self.node[c as usize];
        if l == ql && r == qr {
            *x = M::binary_operation(x, &n.prod);
            return;
        }
        let m = l + (r - l) / 2;
        self.prod_rec(n.ch[0], l, m, ql, qr, x);
        if ql <= n.idx && n.idx < qr {
            *x = M::binary_operation(x, &n.x);
        }
        self.prod_rec(n.ch[1], m, r, ql, qr, x);
    }

    pub fn set(&mut self, root: usize, i: i64, x: M::S) -> usize {
        assert!(self.l0 <= i && i < self.r0);
        (self.upd_rec(root as u32, self.l0, self.r0, i, x, false)) as usize
    }

    pub fn multiply(&mut self, root: usize, i: i64, x: M::S) -> usize {
        assert!(self.l0 <= i && i < self.r0);
        (self.upd_rec(root as u32, self.l0, self.r0, i, x, true)) as usize
    }

    fn upd_rec(&mut self, c: u32, l: i64, r: i64, mut i: i64, mut x: M::S, mul: bool) -> u32 {
        if c == 0 {
            return self.new_node(i, x);
        }
        let c = self.copy(c);
        let ci = c as usize;
        if self.node[ci].idx == i {
            self.node[ci].x = if mul {
                M::binary_operation(&self.node[ci].x, &x)
            } else {
                x
            };
            self.update(c);
            return c;
        }
        let m = l + (r - l) / 2;
        let (d, cl, cr) = if i < m { (0, l, m) } else { (1, m, r) };
        // 左の子には「自分より小さい添字」だけ、右の子には「大きい添字」だけが行くように入れ替える
        let needs_swap = if d == 0 {
            self.node[ci].idx < i
        } else {
            i < self.node[ci].idx
        };
        if needs_swap {
            swap(&mut self.node[ci].idx, &mut i);
            swap(&mut self.node[ci].x, &mut x);
        }
        let ch = self.node[ci].ch[d];
        self.node[ci].ch[d] = self.upd_rec(ch, cl, cr, i, x, mul);
        self.update(c);
        c
    }

    pub fn get(&self, root: usize, idx: i64) -> M::S {
        let mut c = root;
        while c != 0 {
            let n = &self.node[c];
            if n.idx == idx {
                return n.x.clone();
            }
            c = (n.ch[(idx > n.idx) as usize]) as usize;
        }
        M::identity()
    }

    /// 値を入れた (添字, 値) を添字の昇順に。
    pub fn get_all(&self, root: usize) -> Vec<(i64, M::S)> {
        let mut res = vec![];
        self.get_all_rec(root as u32, &mut res);
        res
    }

    fn get_all_rec(&self, c: u32, res: &mut Vec<(i64, M::S)>) {
        if c == 0 {
            return;
        }
        let n = &self.node[c as usize];
        self.get_all_rec(n.ch[0], res);
        res.push((n.idx, n.x.clone()));
        self.get_all_rec(n.ch[1], res);
    }

    /// `check(prod(l, r))` が true の最大の r。
    pub fn max_right(&self, root: usize, l: i64, check: impl Fn(&M::S) -> bool) -> i64 {
        assert!(self.l0 <= l && l <= self.r0 && check(&M::identity()));
        let mut x = M::identity();
        self.max_right_rec(root as u32, &check, self.l0, self.r0, l, &mut x)
            .unwrap_or(self.r0)
    }

    fn max_right_rec(
        &self,
        c: u32,
        check: &impl Fn(&M::S) -> bool,
        l: i64,
        r: i64,
        ql: i64,
        x: &mut M::S,
    ) -> Option<i64> {
        if c == 0 || r <= ql {
            return None;
        }
        let n = &self.node[c as usize];
        if ql <= l {
            let y = M::binary_operation(x, &n.prod);
            if check(&y) {
                *x = y;
                return None;
            }
        }
        let m = l + (r - l) / 2;
        if let Some(k) = self.max_right_rec(n.ch[0], check, l, m, ql, x) {
            return Some(k);
        }
        if ql <= n.idx {
            *x = M::binary_operation(x, &n.x);
            if !check(x) {
                return Some(n.idx);
            }
        }
        self.max_right_rec(n.ch[1], check, m, r, ql, x)
    }

    /// `check(prod(l, r))` が true の最小の l。
    pub fn min_left(&self, root: usize, r: i64, check: impl Fn(&M::S) -> bool) -> i64 {
        assert!(self.l0 <= r && r <= self.r0 && check(&M::identity()));
        let mut x = M::identity();
        self.min_left_rec(root as u32, &check, self.l0, self.r0, r, &mut x)
            .unwrap_or(self.l0)
    }

    fn min_left_rec(
        &self,
        c: u32,
        check: &impl Fn(&M::S) -> bool,
        l: i64,
        r: i64,
        qr: i64,
        x: &mut M::S,
    ) -> Option<i64> {
        if c == 0 || qr <= l {
            return None;
        }
        let n = &self.node[c as usize];
        // 元の実装はここで r <= qr を確かめていないが、区間が qr をはみ出すノードの積をまるごと足すと誤るので足した
        if r <= qr {
            let y = M::binary_operation(&n.prod, x);
            if check(&y) {
                *x = y;
                return None;
            }
        }
        let m = l + (r - l) / 2;
        if let Some(k) = self.min_left_rec(n.ch[1], check, m, r, qr, x) {
            return Some(k);
        }
        if n.idx < qr {
            *x = M::binary_operation(&n.x, x);
            if !check(x) {
                return Some(n.idx + 1);
            }
        }
        self.min_left_rec(n.ch[0], check, l, m, qr, x)
    }

    /// 小さい方から k 番目(0 始まり)の添字。`cnt` は値が表す個数(積が個数の和になる前提。単位元は 0)。
    /// 添字ごとに個数を持つ多重集合の「k 番目」に使う。全体が k 個以下なら None。O(log(r0 - l0))
    pub fn kth(&self, root: usize, mut k: usize, cnt: impl Fn(&M::S) -> usize) -> Option<i64> {
        let mut c = root;
        while c != 0 {
            let n = &self.node[c];
            let left = cnt(&self.node[n.ch[0] as usize].prod);
            if k < left {
                c = n.ch[0] as usize;
                continue;
            }
            k -= left;
            let here = cnt(&n.x);
            if k < here {
                return Some(n.idx);
            }
            k -= here;
            c = n.ch[1] as usize;
        }
        None
    }

    /// 今あるノード数(番兵を除く)
    pub fn node_count(&self) -> usize {
        self.node.len() - 1 - self.free.len()
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;
    use ac_library::Additive;
    use std::collections::BTreeMap;

    fn run<const P: bool>() {
        let (l0, r0) = (-50i64, 60i64);
        let mut seg = DynamicSegtreeSparse::<Additive<i64>, P>::new(l0, r0);
        let mut root = seg.new_root();
        let mut a: BTreeMap<i64, i64> = BTreeMap::new();
        let mut hist = vec![];
        let sum = |a: &BTreeMap<i64, i64>, l: i64, r: i64| {
            if l < r {
                a.range(l..r).map(|x| x.1).sum::<i64>()
            } else {
                0
            }
        };
        for _ in 0..3000 {
            let (x, y) = (rng(111) as i64 + l0, rng(111) as i64 + l0);
            let (l, r) = (x.min(y), x.max(y));
            match rng(6) {
                0 if l < r0 => {
                    let v = rng(10) as i64;
                    root = seg.set(root, l, v);
                    a.insert(l, v);
                }
                1 if l < r0 => {
                    let v = rng(10) as i64;
                    root = seg.multiply(root, l, v);
                    *a.entry(l).or_default() += v;
                }
                2 => {
                    let lim = rng(60) as i64;
                    let want_r = (l..=r0).rev().find(|&k| sum(&a, l, k) <= lim).unwrap();
                    assert_eq!(seg.max_right(root, l, |&s| s <= lim), want_r);
                    let want_l = (l0..=r).find(|&k| sum(&a, k, r) <= lim).unwrap();
                    assert_eq!(seg.min_left(root, r, |&s| s <= lim), want_l);
                }
                3 => {
                    // 値域をはみ出す・逆順の区間は切り詰めて、空なら 0
                    let (x, y) = (rng(161) as i64 - 80, rng(161) as i64 - 80);
                    let (cx, cy) = (x.clamp(l0, r0), (y + 1).clamp(l0, r0));
                    assert_eq!(seg.prod(root, x..y), sum(&a, x.clamp(l0, r0), y.clamp(l0, r0)));
                    assert_eq!(seg.prod(root, x..=y), sum(&a, cx, cy));
                    assert_eq!(seg.prod(root, ..=y), sum(&a, l0, cy));
                    assert_eq!(seg.prod(root, x..), sum(&a, cx, r0));
                    assert_eq!(seg.prod(root, ..), sum(&a, l0, r0));
                }
                _ => {
                    assert_eq!(seg.prod(root, l..r), sum(&a, l, r));
                    if l < r0 {
                        assert_eq!(seg.get(root, l), a.get(&l).copied().unwrap_or(0));
                    }
                }
            }
            assert_eq!(seg.all_prod(root), a.values().sum::<i64>());
            let k = rng(60) as usize;
            let want = a.iter().flat_map(|(&i, &v)| std::iter::repeat(i).take(v as usize)).nth(k);
            assert_eq!(seg.kth(root, k, |&s| s as usize), want);
            if !P {
                assert_eq!(seg.node_count(), a.len());
            } else if hist.len() < 200 {
                hist.push((root, a.clone()));
            }
        }
        assert_eq!(seg.get_all(root), a.iter().map(|(&k, &v)| (k, v)).collect::<Vec<_>>());
        for (r, b) in hist {
            assert_eq!(seg.get_all(r), b.iter().map(|(&k, &v)| (k, v)).collect::<Vec<_>>());
        }
    }

    #[test]
    fn naive() {
        run::<false>();
        run::<true>();
    }
}
