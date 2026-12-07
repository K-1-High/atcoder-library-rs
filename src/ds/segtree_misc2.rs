//! 移植元: https://maspypy.github.io/library/ds/segtree/beats_kinetic.hpp
//! ほか beats_multiset_chmin.hpp, dynamic_dual_segtree.hpp, rollback_lazy_segtree.hpp, sortable_segtree.hpp

use crate::alg::monoid::AddPair;
use crate::ds::fastset::FastSet;
use crate::ds::rollback_array::RollbackArray;
use crate::ds::segtree_beats::{BeatsAct, SegtreeBeats};
use ac_library::{MapMonoid, Monoid, Segtree};
use std::convert::Infallible;

// region: BeatsKinetic requires=SegtreeBeats,AddPair
/// (位置, x, y, 次に max が入れ替わるまでの a の余裕)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KineticNode {
    pub idx: usize,
    pub x: i64,
    pub y: i64,
    nxt_change: i64,
}

pub struct KineticMonoid<const MAX: bool>(Infallible);
impl<const MAX: bool> Monoid for KineticMonoid<MAX> {
    type S = Option<KineticNode>;
    fn identity() -> Self::S {
        None
    }
    fn binary_operation(a: &Self::S, b: &Self::S) -> Self::S {
        let (mut l, mut r) = match (a, b) {
            (Some(l), Some(r)) => (*l, *r),
            (x, None) => return *x,
            (None, y) => return *y,
        };
        if (MAX && l.y < r.y) || (!MAX && l.y > r.y) {
            std::mem::swap(&mut l, &mut r);
        }
        let mut nxt = l.nxt_change.min(r.nxt_change);
        if MAX && l.x < r.x {
            nxt = nxt.min((l.y - r.y).div_euclid(r.x - l.x) + 1);
        }
        if !MAX && l.x > r.x {
            nxt = nxt.min((r.y - l.y).div_euclid(l.x - r.x) + 1);
        }
        Some(KineticNode {
            idx: l.idx,
            x: l.x,
            y: l.y,
            nxt_change: nxt,
        })
    }
}

pub struct KineticAct<const MAX: bool>(Infallible);
impl<const MAX: bool> BeatsAct for KineticAct<MAX> {
    type M = KineticMonoid<MAX>;
    type F = AddPair<i64>;
    fn act(x: &Option<KineticNode>, f: &(i64, i64), _len: usize) -> Option<Option<KineticNode>> {
        let Some(mut m) = *x else { return Some(None) };
        assert!(f.0 >= 0);
        if m.nxt_change <= f.0 {
            return None;
        }
        m.y += f.0 * m.x + f.1;
        m.nxt_change -= f.0;
        Some(Some(m))
    }
}

/// 列 (x[i], y[i]) に、区間で y[i] += a * x[i] + b(a >= 0)をかけながら、区間の y の max を答える
/// (`MAX = false` なら min)。x に単調性は要らない。`BeatsKineticMax` / `BeatsKineticMin` として使う。
pub struct BeatsKinetic<const MAX: bool> {
    seg: SegtreeBeats<KineticAct<MAX>>,
}
pub type BeatsKineticMax = BeatsKinetic<true>;
pub type BeatsKineticMin = BeatsKinetic<false>;

impl<const MAX: bool> BeatsKinetic<MAX> {
    const INF: i64 = 1 << 60;

    pub fn new(xs: &[i64], ys: &[i64]) -> Self {
        let v: Vec<_> = (0..xs.len())
            .map(|i| {
                Some(KineticNode {
                    idx: i,
                    x: xs[i],
                    y: ys[i],
                    nxt_change: Self::INF,
                })
            })
            .collect();
        BeatsKinetic { seg: v.into() }
    }

    pub fn set(&mut self, i: usize, x: i64, y: i64) {
        self.seg.set(
            i,
            Some(KineticNode {
                idx: i,
                x,
                y,
                nxt_change: Self::INF,
            }),
        );
    }

    /// [l, r) で y が最大の (位置, x, y)。空なら `None`。
    pub fn prod(&mut self, l: usize, r: usize) -> Option<(usize, i64, i64)> {
        self.seg.prod(l, r).map(|e| (e.idx, e.x, e.y))
    }

    pub fn all_prod(&self) -> Option<(usize, i64, i64)> {
        self.seg.all_prod().map(|e| (e.idx, e.x, e.y))
    }

    /// [l, r) で y[i] += a * x[i] + b。a >= 0。
    pub fn apply(&mut self, l: usize, r: usize, a: i64, b: i64) {
        self.seg.apply(l, r, (a, b));
    }
}
// endregion

// region: BeatsMultisetChmin
#[derive(Clone, Copy)]
struct MsNode {
    max: i64,
    max2: i64,
    cnt: u32,
    maxc: u32,
    lazy: i64,
}

/// 1 点代入と区間 chmin をしながら、列を多重集合として追いかける。
/// 値が変わるたびに `f(前の値, 後の値, 個数)` が呼ばれるので、頻度表などを外で更新する。
pub struct BeatsMultisetChmin {
    size: usize,
    dat: Vec<MsNode>,
}

impl BeatsMultisetChmin {
    const EMPTY: MsNode = MsNode {
        max: i64::MIN,
        max2: i64::MIN,
        cnt: 0,
        maxc: 0,
        lazy: i64::MAX,
    };

    pub fn new(v: &[i64]) -> Self {
        let size = v.len().next_power_of_two();
        let mut dat = vec![Self::EMPTY; 2 * size];
        for (i, &x) in v.iter().enumerate() {
            dat[size + i] = Self::leaf(x);
        }
        let mut s = BeatsMultisetChmin { size, dat };
        for i in (1..size).rev() {
            s.update(i);
        }
        s
    }

    fn leaf(x: i64) -> MsNode {
        MsNode {
            max: x,
            max2: i64::MIN,
            cnt: 1,
            maxc: 1,
            lazy: i64::MAX,
        }
    }

    fn update(&mut self, i: usize) {
        let (l, r) = (self.dat[2 * i], self.dat[2 * i + 1]);
        self.dat[i] = if l.cnt == 0 {
            r
        } else if r.cnt == 0 {
            l
        } else {
            let max = l.max.max(r.max);
            let mut max2 = i64::MIN;
            for v in [l.max, l.max2, r.max, r.max2] {
                if v < max {
                    max2 = max2.max(v);
                }
            }
            let maxc = if l.max == max { l.maxc } else { 0 } + if r.max == max { r.maxc } else { 0 };
            MsNode {
                max,
                max2,
                cnt: l.cnt + r.cnt,
                maxc,
                lazy: i64::MAX,
            }
        };
        self.dat[i].lazy = i64::MAX;
    }

    fn push(&mut self, i: usize) {
        let x = self.dat[i].lazy;
        for j in [2 * i, 2 * i + 1] {
            self.dat[j].max = self.dat[j].max.min(x);
            self.dat[j].lazy = self.dat[j].lazy.min(x);
        }
    }

    /// a[i] = x。値が変われば `f(前, 後, 1)` を呼ぶ。
    pub fn set(&mut self, i: usize, x: i64, mut f: impl FnMut(i64, i64, usize)) {
        let mut idx = 1;
        let (mut a, mut b) = (0, self.size);
        while idx < self.size {
            self.push(idx);
            let c = (a + b) / 2;
            if i < c {
                idx *= 2;
                b = c;
            } else {
                idx = 2 * idx + 1;
                a = c;
            }
        }
        let now = self.dat[idx].max;
        if now != x {
            f(now, x, 1);
        }
        self.dat[idx] = Self::leaf(x);
        while idx > 1 {
            idx /= 2;
            self.update(idx);
        }
    }

    /// [l, r) で a[i] = min(a[i], x)。変わった値ごとに `f(前, 後, 個数)` を呼ぶ。
    pub fn chmin(&mut self, l: usize, r: usize, x: i64, mut f: impl FnMut(i64, i64, usize)) {
        self.chmin_rec(1, 0, self.size, l, r, x, &mut f);
    }

    #[allow(clippy::too_many_arguments)]
    fn chmin_rec(
        &mut self,
        idx: usize,
        a: usize,
        b: usize,
        l: usize,
        r: usize,
        x: i64,
        f: &mut impl FnMut(i64, i64, usize),
    ) {
        if r <= a || b <= l || self.dat[idx].max <= x {
            return;
        }
        if l <= a && b <= r && self.dat[idx].max2 < x {
            f(self.dat[idx].max, x, self.dat[idx].maxc as usize);
            self.dat[idx].max = x;
            self.dat[idx].lazy = x;
            return;
        }
        self.push(idx);
        let c = (a + b) / 2;
        self.chmin_rec(2 * idx, a, c, l, r, x, f);
        self.chmin_rec(2 * idx + 1, c, b, l, r, x, f);
        self.update(idx);
    }
}
// endregion

// region: DynamicDualSegtree
/// 座標が大きい [l0, r0) の上の双対セグ木(区間に作用を掛け、1 点の値を取る)。
/// 根は `usize`。`PERSISTENT = true` なら `apply` が新しい版の根を返し、古い根も使える。
/// ノードは 1 回の `apply` で 2 log(r0 - l0) 個ほど増える。
pub struct DynamicDualSegtree<M: Monoid, const PERSISTENT: bool> {
    l0: i64,
    r0: i64,
    node: Vec<(u32, u32, M::S)>,
}

impl<M: Monoid, const PERSISTENT: bool> DynamicDualSegtree<M, PERSISTENT> {
    pub fn new(l0: i64, r0: i64) -> Self {
        // 0 番は「ノードなし」
        DynamicDualSegtree {
            l0,
            r0,
            node: vec![(0, 0, M::identity())],
        }
    }

    pub fn reset(&mut self) {
        self.node.truncate(1);
    }

    pub fn node_count(&self) -> usize {
        self.node.len() - 1
    }

    fn new_node(&mut self, x: M::S) -> u32 {
        self.node.push((0, 0, x));
        self.node.len() as u32 - 1
    }

    /// 全点が単位元の木。
    pub fn new_root(&mut self) -> usize {
        (self.new_node(M::identity())) as usize
    }

    /// `dat` で初期化した木。区間が [0, dat.len()) であること。
    pub fn new_root_from(&mut self, dat: &[M::S]) -> usize {
        assert!(self.l0 == 0 && self.r0 == dat.len() as i64);
        (self.build(dat, 0, dat.len())) as usize
    }

    fn build(&mut self, dat: &[M::S], l: usize, r: usize) -> u32 {
        if l == r {
            return 0;
        }
        if r == l + 1 {
            return self.new_node(dat[l].clone());
        }
        let m = (l + r) / 2;
        let (a, b) = (self.build(dat, l, m), self.build(dat, m, r));
        let c = self.new_node(M::identity());
        self.node[c as usize].0 = a;
        self.node[c as usize].1 = b;
        c
    }

    fn copy(&mut self, c: u32) -> u32 {
        if c == 0 || !PERSISTENT {
            return c;
        }
        let v = self.node[c as usize].clone();
        self.node.push(v);
        self.node.len() as u32 - 1
    }

    pub fn get(&self, root: usize, i: i64) -> M::S {
        assert!(self.l0 <= i && i < self.r0);
        let mut x = M::identity();
        let (mut c, mut l, mut r) = (root, self.l0, self.r0);
        while c != 0 {
            let nd = &self.node[c];
            x = M::binary_operation(&nd.2, &x);
            if r == l + 1 {
                break;
            }
            let m = (l + r) / 2;
            if i < m {
                c = nd.0 as usize;
                r = m;
            } else {
                c = nd.1 as usize;
                l = m;
            }
        }
        x
    }

    /// [l, r) に x を右から掛けた木の根を返す。
    pub fn apply(&mut self, root: usize, l: i64, r: i64, x: &M::S) -> usize {
        if l == r {
            return root;
        }
        assert!(root != 0 && self.l0 <= l && l < r && r <= self.r0);
        let root = self.copy(root as u32);
        self.apply_rec(root, self.l0, self.r0, l, r, x);
        root as usize
    }

    /// root の [l, r) を「other の [l, r) に x を掛けたもの」で上書きした木の根を返す。
    /// other のノードを共有するので、`PERSISTENT = true` で使う。
    pub fn copy_interval(&mut self, root: usize, other: usize, l: i64, r: i64, x: M::S) -> usize {
        // 非永続だと other のノードを共有したまま書き換えてしまい、両方の木が壊れる
        assert!(PERSISTENT);
        if root == other {
            return self.apply(root, l, r, &x);
        }
        let root = self.copy(root as u32);
        self.copy_interval_rec(root, other as u32, self.l0, self.r0, l, r, x);
        root as usize
    }

    pub fn get_all(&self, root: usize) -> Vec<M::S> {
        let mut res = Vec::with_capacity((self.r0 - self.l0) as usize);
        self.get_all_rec(root as u32, self.l0, self.r0, M::identity(), &mut res);
        res
    }

    fn get_all_rec(&self, c: u32, l: i64, r: i64, x: M::S, res: &mut Vec<M::S>) {
        if c == 0 {
            for _ in l..r {
                res.push(x.clone());
            }
            return;
        }
        let nd = &self.node[c as usize];
        let x = M::binary_operation(&nd.2, &x);
        if r == l + 1 {
            res.push(x);
            return;
        }
        let m = (l + r) / 2;
        self.get_all_rec(nd.0, l, m, x.clone(), res);
        self.get_all_rec(nd.1, m, r, x, res);
    }

    fn push(&mut self, c: u32) {
        let (cl, cr) = (self.node[c as usize].0, self.node[c as usize].1);
        let cl = if cl != 0 {
            self.copy(cl)
        } else {
            self.new_node(M::identity())
        };
        let cr = if cr != 0 {
            self.copy(cr)
        } else {
            self.new_node(M::identity())
        };
        let x = std::mem::replace(&mut self.node[c as usize].2, M::identity());
        self.node[c as usize].0 = cl;
        self.node[c as usize].1 = cr;
        for ch in [cl, cr] {
            self.node[ch as usize].2 = M::binary_operation(&self.node[ch as usize].2, &x);
        }
    }

    fn apply_rec(&mut self, c: u32, l: i64, r: i64, ql: i64, qr: i64, a: &M::S) {
        let (ql, qr) = (ql.max(l), qr.min(r));
        if ql >= qr {
            return;
        }
        if l == ql && r == qr {
            self.node[c as usize].2 = M::binary_operation(&self.node[c as usize].2, a);
            return;
        }
        self.push(c);
        let m = (l + r) / 2;
        let (cl, cr) = (self.node[c as usize].0, self.node[c as usize].1);
        self.apply_rec(cl, l, m, ql, qr, a);
        self.apply_rec(cr, m, r, ql, qr, a);
    }

    #[allow(clippy::too_many_arguments)]
    fn copy_interval_rec(&mut self, c: u32, d: u32, l: i64, r: i64, ql: i64, qr: i64, x: M::S) {
        let (ql, qr) = (ql.max(l), qr.min(r));
        if ql >= qr {
            return;
        }
        if l == ql && r == qr {
            self.node[c as usize] = if d != 0 {
                let nd = &self.node[d as usize];
                (nd.0, nd.1, M::binary_operation(&nd.2, &x))
            } else {
                (0, 0, x)
            };
            return;
        }
        self.push(c);
        let m = (l + r) / 2;
        let (cl, cr) = (self.node[c as usize].0, self.node[c as usize].1);
        let (x, dl, dr) = if d != 0 {
            let nd = &self.node[d as usize];
            (M::binary_operation(&nd.2, &x), nd.0, nd.1)
        } else {
            (x, 0, 0)
        };
        self.copy_interval_rec(cl, dl, l, m, ql, qr, x.clone());
        self.copy_interval_rec(cr, dr, m, r, ql, qr, x);
    }
}
// endregion

// region: RollbackLazySegtree requires=RollbackArray
/// 巻き戻せる遅延セグ木。`time()` で取った時刻へ `rollback` で戻る。
/// 書き込みをすべて履歴に積むので、1 回の操作でメモリが O(log N) 増える。
pub struct RollbackLazySegtree<F: MapMonoid> {
    n: usize,
    log: u32,
    size: usize,
    dat: RollbackArray<<F::M as Monoid>::S>,
    laz: RollbackArray<F::F>,
}

impl<F: MapMonoid> RollbackLazySegtree<F>
where
    F::F: PartialEq,
{
    pub fn new(n: usize) -> Self {
        Self::from_vec(vec![F::identity_element(); n])
    }

    pub fn from_vec(v: Vec<<F::M as Monoid>::S>) -> Self {
        let n = v.len();
        let size = n.next_power_of_two();
        let log = size.trailing_zeros();
        let mut dat = vec![F::identity_element(); 2 * size];
        for (i, x) in v.into_iter().enumerate() {
            dat[size + i] = x;
        }
        for i in (1..size).rev() {
            dat[i] = F::binary_operation(&dat[2 * i], &dat[2 * i + 1]);
        }
        RollbackLazySegtree {
            n,
            log,
            size,
            dat: RollbackArray::new(dat),
            laz: RollbackArray::new(vec![F::identity_map(); size]),
        }
    }

    fn update(&mut self, k: usize) {
        let v = F::binary_operation(self.dat.get(2 * k), self.dat.get(2 * k + 1));
        self.dat.set(k, v);
    }

    fn apply_at(&mut self, k: usize, a: &F::F) {
        let v = F::mapping(a, self.dat.get(k));
        self.dat.set(k, v);
        if k < self.size {
            let f = F::composition(a, self.laz.get(k));
            self.laz.set(k, f);
        }
    }

    fn push(&mut self, k: usize) {
        if *self.laz.get(k) == F::identity_map() {
            return;
        }
        let a = self.laz.get(k).clone();
        self.apply_at(2 * k, &a);
        self.apply_at(2 * k + 1, &a);
        self.laz.set(k, F::identity_map());
    }

    pub fn set(&mut self, p: usize, x: <F::M as Monoid>::S) {
        assert!(p < self.n);
        let p = p + self.size;
        for i in (1..=self.log).rev() {
            self.push(p >> i);
        }
        self.dat.set(p, x);
        for i in 1..=self.log {
            self.update(p >> i);
        }
    }

    pub fn multiply(&mut self, p: usize, x: &<F::M as Monoid>::S) {
        let v = F::binary_operation(&self.get(p), x);
        self.set(p, v);
    }

    pub fn get(&mut self, p: usize) -> <F::M as Monoid>::S {
        assert!(p < self.n);
        let p = p + self.size;
        for i in (1..=self.log).rev() {
            self.push(p >> i);
        }
        self.dat.get(p).clone()
    }

    pub fn get_all(&mut self) -> Vec<<F::M as Monoid>::S> {
        for k in 1..self.size {
            self.push(k);
        }
        self.dat.as_slice()[self.size..self.size + self.n].to_vec()
    }

    fn push_range(&mut self, l: usize, r: usize) {
        for i in (1..=self.log).rev() {
            if (l >> i) << i != l {
                self.push(l >> i);
            }
            if (r >> i) << i != r {
                self.push((r - 1) >> i);
            }
        }
    }

    pub fn prod(&mut self, l: usize, r: usize) -> <F::M as Monoid>::S {
        assert!(l <= r && r <= self.n);
        if l == r {
            return F::identity_element();
        }
        let (mut l, mut r) = (l + self.size, r + self.size);
        self.push_range(l, r);
        let (mut xl, mut xr) = (F::identity_element(), F::identity_element());
        while l < r {
            if l & 1 == 1 {
                xl = F::binary_operation(&xl, self.dat.get(l));
                l += 1;
            }
            if r & 1 == 1 {
                r -= 1;
                xr = F::binary_operation(self.dat.get(r), &xr);
            }
            l >>= 1;
            r >>= 1;
        }
        F::binary_operation(&xl, &xr)
    }

    pub fn all_prod(&self) -> <F::M as Monoid>::S {
        self.dat.get(1).clone()
    }

    pub fn apply(&mut self, l: usize, r: usize, a: &F::F) {
        assert!(l <= r && r <= self.n);
        if l == r {
            return;
        }
        let (l, r) = (l + self.size, r + self.size);
        self.push_range(l, r);
        let (mut a2, mut b2) = (l, r);
        while a2 < b2 {
            if a2 & 1 == 1 {
                self.apply_at(a2, a);
                a2 += 1;
            }
            if b2 & 1 == 1 {
                b2 -= 1;
                self.apply_at(b2, a);
            }
            a2 >>= 1;
            b2 >>= 1;
        }
        for i in 1..=self.log {
            if (l >> i) << i != l {
                self.update(l >> i);
            }
            if (r >> i) << i != r {
                self.update((r - 1) >> i);
            }
        }
    }

    /// check(prod(l, r)) が真である最大の r。
    pub fn max_right(&mut self, l: usize, check: impl Fn(&<F::M as Monoid>::S) -> bool) -> usize {
        assert!(l <= self.n && check(&F::identity_element()));
        if l == self.n {
            return self.n;
        }
        let mut l = l + self.size;
        for i in (1..=self.log).rev() {
            self.push(l >> i);
        }
        let mut sm = F::identity_element();
        loop {
            while l.is_multiple_of(2) {
                l >>= 1;
            }
            if !check(&F::binary_operation(&sm, self.dat.get(l))) {
                while l < self.size {
                    self.push(l);
                    l *= 2;
                    let t = F::binary_operation(&sm, self.dat.get(l));
                    if check(&t) {
                        sm = t;
                        l += 1;
                    }
                }
                return (l - self.size).min(self.n);
            }
            sm = F::binary_operation(&sm, self.dat.get(l));
            l += 1;
            if l.isolate_lowest_one() == l {
                return self.n;
            }
        }
    }

    /// check(prod(l, r)) が真である最小の l。
    pub fn min_left(&mut self, r: usize, check: impl Fn(&<F::M as Monoid>::S) -> bool) -> usize {
        assert!(r <= self.n && check(&F::identity_element()));
        if r == 0 {
            return 0;
        }
        let mut r = r + self.size;
        for i in (1..=self.log).rev() {
            self.push((r - 1) >> i);
        }
        let mut sm = F::identity_element();
        loop {
            r -= 1;
            while r > 1 && r % 2 == 1 {
                r >>= 1;
            }
            if !check(&F::binary_operation(self.dat.get(r), &sm)) {
                while r < self.size {
                    self.push(r);
                    r = 2 * r + 1;
                    let t = F::binary_operation(self.dat.get(r), &sm);
                    if check(&t) {
                        sm = t;
                        r -= 1;
                    }
                }
                return r + 1 - self.size;
            }
            sm = F::binary_operation(self.dat.get(r), &sm);
            if r.isolate_lowest_one() == r {
                return 0;
            }
        }
    }

    pub fn time(&self) -> (usize, usize) {
        (self.dat.time(), self.laz.time())
    }

    pub fn rollback(&mut self, t: (usize, usize)) {
        self.dat.rollback(t.0);
        self.laz.rollback(t.1);
    }
}
// endregion

// region: SortableSegtree requires=FastSet
#[derive(Clone)]
struct SsNode<S> {
    x: S,
    rev_x: S,
    size: u32,
    l: u32,
    r: u32,
}

/// 区間をキーの昇順・降順に並べ替えられるセグ木。各位置は (キー, 値) を持ち、区間積は並び順で掛ける。
/// キーは 0 以上 `key_max` 未満で、すべて相異なること。並べ替えはならし O(log key_max)。
pub struct SortableSegtree<M: Monoid> {
    n: usize,
    key_max: usize,
    node: Vec<SsNode<M::S>>,
    /// まとめて持っている区間の左端
    ss: FastSet,
    /// 区間の積を左端に載せたセグ木
    seg: Segtree<M>,
    root: Vec<u32>,
    rev: Vec<bool>,
}

impl<M: Monoid> SortableSegtree<M> {
    pub fn new(key_max: usize, key: &[usize], dat: Vec<M::S>) -> Self {
        let n = key.len();
        assert_eq!(n, dat.len());
        let mut s = SortableSegtree {
            n,
            key_max,
            node: vec![SsNode {
                x: M::identity(),
                rev_x: M::identity(),
                size: 0,
                l: 0,
                r: 0,
            }],
            ss: FastSet::from_fn(n, |_| true),
            seg: Segtree::from(dat.clone()),
            root: vec![0; n],
            rev: vec![false; n],
        };
        for (i, x) in dat.into_iter().enumerate() {
            assert!(key[i] < key_max);
            s.root[i] = s.new_node();
            s.set_rec(s.root[i], 0, key_max, key[i], x);
        }
        s
    }

    pub fn set(&mut self, i: usize, key: usize, x: M::S) {
        assert!(key < self.key_max);
        self.split_at(i);
        self.split_at(i + 1);
        self.rev[i] = false;
        self.root[i] = self.new_node();
        self.set_rec(self.root[i], 0, self.key_max, key, x.clone());
        self.seg.set(i, x);
    }

    pub fn all_prod(&self) -> M::S {
        self.seg.all_prod()
    }

    pub fn prod(&mut self, l: usize, r: usize) -> M::S {
        assert!(l <= r && r <= self.n);
        self.split_at(l);
        self.split_at(r);
        self.seg.prod(l..r)
    }

    /// [l, r) をキーの昇順に並べ替える。
    pub fn sort_inc(&mut self, l: usize, r: usize) {
        assert!(l <= r && r <= self.n);
        if l == r {
            return;
        }
        self.split_at(l);
        self.split_at(r);
        loop {
            let i = self.ss.next(l + 1).unwrap_or(self.n);
            if i == r {
                break;
            }
            self.root[l] = self.merge(self.root[l], self.root[i]);
            self.ss.remove(i);
            self.seg.set(i, M::identity());
        }
        self.rev[l] = false;
        self.seg.set(l, self.node[self.root[l] as usize].x.clone());
    }

    /// [l, r) をキーの降順に並べ替える。
    pub fn sort_dec(&mut self, l: usize, r: usize) {
        if l == r {
            return;
        }
        self.sort_inc(l, r);
        self.rev[l] = true;
        self.seg.set(l, self.node[self.root[l] as usize].rev_x.clone());
    }

    /// いまの並びの (キーの列, 値の列)。
    pub fn get_all(&self) -> (Vec<usize>, Vec<M::S>) {
        let (mut key, mut dat) = (Vec::with_capacity(self.n), Vec::with_capacity(self.n));
        for i in 0..self.n {
            if self.ss.contains(i) {
                self.collect(self.root[i], 0, self.key_max, self.rev[i], &mut key, &mut dat);
            }
        }
        (key, dat)
    }

    fn collect(&self, c: u32, l: usize, r: usize, rev: bool, key: &mut Vec<usize>, dat: &mut Vec<M::S>) {
        if c == 0 {
            return;
        }
        if r == l + 1 {
            key.push(l);
            dat.push(self.node[c as usize].x.clone());
            return;
        }
        let m = (l + r) / 2;
        let nd = &self.node[c as usize];
        if !rev {
            self.collect(nd.l, l, m, rev, key, dat);
            self.collect(nd.r, m, r, rev, key, dat);
        } else {
            self.collect(nd.r, m, r, rev, key, dat);
            self.collect(nd.l, l, m, rev, key, dat);
        }
    }

    /// x が区間の左端になるように割る。
    fn split_at(&mut self, x: usize) {
        if x == self.n || self.ss.contains(x) {
            return;
        }
        let a = self.ss.prev(x).unwrap();
        let b = self.ss.next(a + 1).unwrap_or(self.n);
        self.ss.insert(x);
        if !self.rev[a] {
            let (nl, nr) = self.split(self.root[a], (x - a) as u32);
            self.root[a] = nl;
            self.root[x] = nr;
            self.rev[x] = false;
            self.seg.set(a, self.node[nl as usize].x.clone());
            self.seg.set(x, self.node[nr as usize].x.clone());
        } else {
            let (nl, nr) = self.split(self.root[a], (b - x) as u32);
            self.root[a] = nr;
            self.root[x] = nl;
            self.rev[x] = true;
            self.seg.set(a, self.node[nr as usize].rev_x.clone());
            self.seg.set(x, self.node[nl as usize].rev_x.clone());
        }
    }

    fn new_node(&mut self) -> u32 {
        self.node.push(SsNode {
            x: M::identity(),
            rev_x: M::identity(),
            size: 1,
            l: 0,
            r: 0,
        });
        self.node.len() as u32 - 1
    }

    /// キーの小さいほうから k 個とそれ以外に割る。
    fn split(&mut self, n: u32, k: u32) -> (u32, u32) {
        if k == 0 {
            return (0, n);
        }
        if k == self.node[n as usize].size {
            return (n, 0);
        }
        let (nl0, nr0) = (self.node[n as usize].l, self.node[n as usize].r);
        let s = self.node[nl0 as usize].size;
        let b = self.new_node();
        if k <= s {
            let (nl, nr) = self.split(nl0, k);
            self.node[b as usize].l = nr;
            self.node[b as usize].r = nr0;
            self.node[n as usize].l = nl;
            self.node[n as usize].r = 0;
        } else {
            let (nl, nr) = self.split(nr0, k - s);
            self.node[n as usize].r = nl;
            self.node[b as usize].l = 0;
            self.node[b as usize].r = nr;
        }
        self.update(n);
        self.update(b);
        (n, b)
    }

    fn merge(&mut self, a: u32, b: u32) -> u32 {
        if a == 0 {
            return b;
        }
        if b == 0 {
            return a;
        }
        let l = self.merge(self.node[a as usize].l, self.node[b as usize].l);
        let r = self.merge(self.node[a as usize].r, self.node[b as usize].r);
        self.node[a as usize].l = l;
        self.node[a as usize].r = r;
        self.update(a);
        a
    }

    fn update(&mut self, n: u32) {
        let (l, r) = (self.node[n as usize].l as usize, self.node[n as usize].r as usize);
        if l == 0 && r == 0 {
            return;
        }
        let (x, rev_x, size) = if l == 0 {
            (self.node[r].x.clone(), self.node[r].rev_x.clone(), self.node[r].size)
        } else if r == 0 {
            (self.node[l].x.clone(), self.node[l].rev_x.clone(), self.node[l].size)
        } else {
            (
                M::binary_operation(&self.node[l].x, &self.node[r].x),
                M::binary_operation(&self.node[r].rev_x, &self.node[l].rev_x),
                self.node[l].size + self.node[r].size,
            )
        };
        let nd = &mut self.node[n as usize];
        nd.x = x;
        nd.rev_x = rev_x;
        nd.size = size;
    }

    fn set_rec(&mut self, n: u32, l: usize, r: usize, k: usize, x: M::S) {
        if r == l + 1 {
            self.node[n as usize].x = x.clone();
            self.node[n as usize].rev_x = x;
            return;
        }
        let m = (l + r) / 2;
        if k < m {
            if self.node[n as usize].l == 0 {
                let c = self.new_node();
                self.node[n as usize].l = c;
            }
            self.set_rec(self.node[n as usize].l, l, m, k, x);
        } else {
            if self.node[n as usize].r == 0 {
                let c = self.new_node();
                self.node[n as usize].r = c;
            }
            self.set_rec(self.node[n as usize].r, m, r, k, x);
        }
        self.update(n);
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alg::acted_monoid::CntSumAffine;
    use crate::alg::monoid::Affine;
    use crate::random::rng;
    use ac_library::ModInt998244353 as Mint;

    type A = Affine<Mint>;

    fn range(n: usize) -> (usize, usize) {
        let (a, b) = (rng(n as u64 + 1) as usize, rng(n as u64 + 1) as usize);
        (a.min(b), a.max(b))
    }

    fn run_kinetic<const MAX: bool>() {
        for _ in 0..300 {
            let n = rng(30) as usize;
            let mut xs: Vec<i64> = (0..n).map(|_| rng(40) as i64 - 20).collect();
            let mut ys: Vec<i64> = (0..n).map(|_| rng(200) as i64 - 100).collect();
            let mut s = BeatsKinetic::<MAX>::new(&xs, &ys);
            for _ in 0..60 {
                let (l, r) = range(n);
                match rng(4) {
                    0 if l < n => {
                        xs[l] = rng(40) as i64 - 20;
                        ys[l] = rng(200) as i64 - 100;
                        s.set(l, xs[l], ys[l]);
                    }
                    1 | 2 => {
                        let (a, b) = (rng(6) as i64, rng(40) as i64 - 20);
                        for i in l..r {
                            ys[i] += a * xs[i] + b;
                        }
                        s.apply(l, r, a, b);
                    }
                    _ => {}
                }
                let (l, r) = range(n);
                let want = if MAX {
                    ys[l..r].iter().copied().max()
                } else {
                    ys[l..r].iter().copied().min()
                };
                let got = s.prod(l, r);
                assert_eq!(got.map(|g| g.2), want);
                if let Some((i, x, y)) = got {
                    assert!(l <= i && i < r && xs[i] == x && ys[i] == y);
                }
            }
            assert_eq!(
                s.all_prod().map(|g| g.2),
                if MAX {
                    ys.iter().copied().max()
                } else {
                    ys.iter().copied().min()
                }
            );
        }
    }

    #[test]
    fn kinetic_matches_naive() {
        run_kinetic::<true>();
        run_kinetic::<false>();
    }

    #[test]
    fn multiset_chmin_matches_naive() {
        for _ in 0..300 {
            let n = rng(30) as usize;
            let mut a: Vec<i64> = (0..n).map(|_| rng(30) as i64).collect();
            let mut s = BeatsMultisetChmin::new(&a);
            let mut freq = vec![0i64; 30];
            for &v in &a {
                freq[v as usize] += 1;
            }
            for _ in 0..60 {
                let (l, r) = range(n);
                let x = rng(30) as i64;
                let mut upd = |b: i64, c: i64, k: usize| {
                    freq[b as usize] -= k as i64;
                    freq[c as usize] += k as i64;
                };
                if rng(3) == 0 && l < n {
                    a[l] = x;
                    s.set(l, x, &mut upd);
                } else {
                    a[l..r].iter_mut().for_each(|v| *v = (*v).min(x));
                    s.chmin(l, r, x, &mut upd);
                }
                let mut want = vec![0i64; 30];
                for &v in &a {
                    want[v as usize] += 1;
                }
                assert_eq!(freq, want);
            }
        }
    }

    #[test]
    fn dynamic_dual_matches_naive() {
        for _ in 0..300 {
            let n = 1 + rng(20) as usize;
            let mut seg = DynamicDualSegtree::<A, true>::new(0, n as i64);
            let init: Vec<(Mint, Mint)> = (0..n).map(|_| ((1 + rng(9)).into(), rng(100).into())).collect();
            let use_init = rng(2) == 0;
            let mut roots = vec![if use_init {
                seg.new_root_from(&init)
            } else {
                seg.new_root()
            }];
            let mut vers = vec![if use_init { init.clone() } else { vec![A::identity(); n] }];
            for _ in 0..40 {
                let t = rng(roots.len() as u64) as usize;
                let (l, r) = range(n);
                let x = ((1 + rng(9)).into(), rng(100).into());
                let mut v = vers[t].clone();
                let root = if rng(3) == 0 {
                    let o = rng(roots.len() as u64) as usize;
                    for i in l..r {
                        v[i] = A::binary_operation(&vers[o][i], &x);
                    }
                    seg.copy_interval(roots[t], roots[o], l as i64, r as i64, x)
                } else {
                    for i in l..r {
                        v[i] = A::binary_operation(&v[i], &x);
                    }
                    seg.apply(roots[t], l as i64, r as i64, &x)
                };
                roots.push(root);
                vers.push(v);
                let t = rng(roots.len() as u64) as usize;
                assert_eq!(seg.get_all(roots[t]), vers[t]);
                let i = rng(n as u64) as usize;
                assert_eq!(seg.get(roots[t], i as i64), vers[t][i]);
            }
        }
        // 永続でない版
        let mut seg = DynamicDualSegtree::<ac_library::Additive<i64>, false>::new(-10, 1 << 40);
        let mut root = seg.new_root();
        root = seg.apply(root, -5, 1 << 30, &3);
        root = seg.apply(root, 100, 1 << 40, &10);
        assert_eq!(
            (
                seg.get(root, -6),
                seg.get(root, 0),
                seg.get(root, 100),
                seg.get(root, 1 << 35)
            ),
            (0, 3, 13, 10)
        );
    }

    #[test]
    fn rollback_lazy_matches_naive() {
        const P: i64 = 998244353;
        type F = CntSumAffine<Mint>;
        for _ in 0..300 {
            let n = rng(20) as usize;
            let mut a: Vec<i64> = (0..n).map(|_| rng(100) as i64).collect();
            let mut s = RollbackLazySegtree::<F>::from_vec(a.iter().map(|&v| (1.into(), v.into())).collect());
            let mut hist = vec![(s.time(), a.clone())];
            for _ in 0..60 {
                let (l, r) = range(n);
                match rng(5) {
                    0 => {
                        let (c, d) = (rng(5) as i64, rng(100) as i64);
                        a[l..r].iter_mut().for_each(|v| *v = (*v * c + d) % P);
                        s.apply(l, r, &(c.into(), d.into()));
                    }
                    1 if l < n => {
                        a[l] = rng(100) as i64;
                        s.set(l, (1.into(), a[l].into()));
                    }
                    2 => hist.push((s.time(), a.clone())),
                    3 => {
                        let k = rng(hist.len() as u64) as usize;
                        hist.truncate(k + 1);
                        s.rollback(hist[k].0);
                        a = hist[k].1.clone();
                    }
                    _ => {}
                }
                let (l, r) = range(n);
                let sum = |l: usize, r: usize| a[l..r].iter().sum::<i64>() % P;
                assert_eq!(s.prod(l, r).1.val() as i64, sum(l, r));
                // 個数で単調な判定にする
                let k = rng(n as u64 + 1) as u32;
                assert_eq!(s.max_right(l, |x| x.0.val() <= k), (l + k as usize).min(n));
                assert_eq!(s.min_left(r, |x| x.0.val() <= k), r.saturating_sub(k as usize));
                if l < n {
                    assert_eq!(s.get(l).1.val() as i64, a[l]);
                }
                if rng(5) == 0 {
                    assert_eq!(s.get_all().iter().map(|x| x.1.val() as i64).collect::<Vec<_>>(), a);
                }
            }
        }
    }

    #[test]
    fn sortable_matches_naive() {
        for _ in 0..300 {
            let n = rng(20) as usize;
            let key_max = n + 1 + rng(10) as usize;
            let mut perm: Vec<usize> = (0..key_max).collect();
            for i in (1..key_max).rev() {
                perm.swap(i, rng(i as u64 + 1) as usize);
            }
            let mut a: Vec<(usize, (Mint, Mint))> = (0..n)
                .map(|i| (perm[i], ((1 + rng(9)).into(), rng(100).into())))
                .collect();
            let mut s = SortableSegtree::<A>::new(
                key_max,
                &a.iter().map(|p| p.0).collect::<Vec<_>>(),
                a.iter().map(|p| p.1).collect(),
            );
            for _ in 0..60 {
                let (l, r) = range(n);
                match rng(4) {
                    0 => {
                        a[l..r].sort_by_key(|p| p.0);
                        s.sort_inc(l, r);
                    }
                    1 => {
                        a[l..r].sort_by_key(|p| std::cmp::Reverse(p.0));
                        s.sort_dec(l, r);
                    }
                    2 if l < n => {
                        // 使っていないキーを選ぶ
                        let used: Vec<usize> = a.iter().map(|p| p.0).collect();
                        let k = (0..key_max).filter(|k| !used.contains(k)).next().unwrap();
                        a[l] = (k, ((1 + rng(9)).into(), rng(100).into()));
                        s.set(l, k, a[l].1);
                    }
                    _ => {}
                }
                let (l, r) = range(n);
                let want = a[l..r]
                    .iter()
                    .fold(A::identity(), |acc, p| A::binary_operation(&acc, &p.1));
                assert_eq!(s.prod(l, r), want);
                if rng(4) == 0 {
                    let (k, d) = s.get_all();
                    assert_eq!(k, a.iter().map(|p| p.0).collect::<Vec<_>>());
                    assert_eq!(d, a.iter().map(|p| p.1).collect::<Vec<_>>());
                    assert_eq!(
                        s.all_prod(),
                        a.iter().fold(A::identity(), |acc, p| A::binary_operation(&acc, &p.1))
                    );
                }
            }
        }
    }
}
