//! 移植元: https://maspypy.github.io/library/ds/kdtree/kdtree.hpp ほか kdtree 4 本

use ac_library::{MapMonoid, Monoid};
use std::ops::{Add, Mul, Sub};

// region: KdBase
/// kd 木の形。頂点 1 が根、子は 2i と 2i+1。x と y を交互に中央値で割る。
#[allow(dead_code)]
pub(crate) struct KdBase<XY> {
    pub log: u32,
    /// 頂点が持つ点の外接長方形(閉区間) [xmin, xmax, ymin, ymax]
    pub range: Vec<[XY; 4]>,
    pub exist: Vec<bool>,
    pub leaf: Vec<bool>,
    /// 頂点が持つ点は ids[l..r]
    pub span: Vec<(u32, u32)>,
    pub ids: Vec<u32>,
}

#[allow(dead_code)]
impl<XY: Copy + PartialOrd> KdBase<XY> {
    /// `merge_same` なら、同じ座標の点だけになった時点で葉にする。
    pub fn new(xs: &[XY], ys: &[XY], merge_same: bool) -> Self {
        assert_eq!(xs.len(), ys.len());
        let n = xs.len();
        let mut log = 0;
        while (1usize << log) < n {
            log += 1;
        }
        let sz = 1usize << (log + 1);
        let mut res = KdBase {
            log,
            range: if n == 0 {
                vec![]
            } else {
                vec![[xs[0], xs[0], ys[0], ys[0]]; sz]
            },
            exist: vec![false; sz],
            leaf: vec![false; sz],
            span: vec![(0, 0); sz],
            ids: (0..n as u32).collect(),
        };
        if n == 0 {
            return res;
        }
        let mut st = vec![(1usize, 0usize, n, true)];
        while let Some((idx, l, r, divx)) = st.pop() {
            res.exist[idx] = true;
            res.span[idx] = (l as u32, r as u32);
            let i0 = res.ids[l] as usize;
            let mut b = [xs[i0], xs[i0], ys[i0], ys[i0]];
            for &i in &res.ids[l + 1..r] {
                let (x, y) = (xs[i as usize], ys[i as usize]);
                if x < b[0] {
                    b[0] = x;
                }
                if x > b[1] {
                    b[1] = x;
                }
                if y < b[2] {
                    b[2] = y;
                }
                if y > b[3] {
                    b[3] = y;
                }
            }
            res.range[idx] = b;
            if r - l == 1 || (merge_same && b[0] == b[1] && b[2] == b[3]) {
                res.leaf[idx] = true;
                continue;
            }
            let m = (r - l) / 2;
            let key = if divx { xs } else { ys };
            res.ids[l..r].select_nth_unstable_by(m, |&i, &j| key[i as usize].partial_cmp(&key[j as usize]).unwrap());
            st.push((2 * idx, l, l + m, !divx));
            st.push((2 * idx + 1, l + m, r, !divx));
        }
        res
    }

    /// 長方形 [x1, x2) x [y1, y2) と頂点の外接長方形が交わらない。
    #[inline]
    pub fn disjoint(&self, i: usize, x1: XY, x2: XY, y1: XY, y2: XY) -> bool {
        let [xmin, xmax, ymin, ymax] = self.range[i];
        x2 <= xmin || xmax < x1 || y2 <= ymin || ymax < y1
    }

    /// 頂点の外接長方形が [x1, x2) x [y1, y2) に含まれる。
    #[inline]
    pub fn inside(&self, i: usize, x1: XY, x2: XY, y1: XY, y2: XY) -> bool {
        let [xmin, xmax, ymin, ymax] = self.range[i];
        x1 <= xmin && xmax < x2 && y1 <= ymin && ymax < y2
    }
}
// endregion

// region: KdTree requires=KdBase
/// kd 木(点の列挙と最近点)。同じ座標の点もまとめずに別々に持つ。
pub struct KdTree<XY> {
    base: KdBase<XY>,
    n: usize,
}

impl<XY: Copy + PartialOrd> KdTree<XY> {
    pub fn new(xs: &[XY], ys: &[XY]) -> Self {
        KdTree {
            base: KdBase::new(xs, ys, false),
            n: xs.len(),
        }
    }

    /// [xl, xr) x [yl, yr) にある点の番号を、多くとも `max_size` 個返す。
    pub fn collect_rect(&self, xl: XY, xr: XY, yl: XY, yr: XY, max_size: Option<usize>) -> Vec<usize> {
        assert!(xl <= xr && yl <= yr);
        let mut res = vec![];
        if self.n > 0 {
            self.rect_rec(1, xl, xr, yl, yr, &mut res, max_size.unwrap_or(self.n));
        }
        res
    }

    /// [xl, xr) x [yl, yr) にある点の個数。番号を集めないので、点が多くても出力サイズに引きずられない。O(√N)。
    pub fn count_rect(&self, xl: XY, xr: XY, yl: XY, yr: XY) -> usize {
        assert!(xl <= xr && yl <= yr);
        if self.n == 0 {
            return 0;
        }
        self.count_rec(1, xl, xr, yl, yr)
    }

    fn count_rec(&self, i: usize, x1: XY, x2: XY, y1: XY, y2: XY) -> usize {
        if self.base.disjoint(i, x1, x2, y1, y2) {
            return 0;
        }
        if self.base.inside(i, x1, x2, y1, y2) {
            let (l, r) = self.base.span[i];
            return (r - l) as usize;
        }
        self.count_rec(2 * i, x1, x2, y1, y2) + self.count_rec(2 * i + 1, x1, x2, y1, y2)
    }

    fn rect_rec(&self, i: usize, x1: XY, x2: XY, y1: XY, y2: XY, res: &mut Vec<usize>, ms: usize) {
        if res.len() == ms || self.base.disjoint(i, x1, x2, y1, y2) {
            return;
        }
        if self.base.leaf[i] {
            res.push(self.base.ids[self.base.span[i].0 as usize] as usize);
            return;
        }
        self.rect_rec(2 * i, x1, x2, y1, y2, res, ms);
        self.rect_rec(2 * i + 1, x1, x2, y1, y2, res, ms);
    }
}

impl<XY> KdTree<XY>
where
    XY: Copy + PartialOrd + Sub<Output = XY> + Mul<Output = XY> + Add<Output = XY>,
{
    /// (x, y) に最も近い点の番号。点が無ければ `None`。
    /// 計算量の保証は無い。点がランダムなら O(log N)。距離の 2 乗が XY に収まること。
    pub fn nearest_neighbor(&self, x: XY, y: XY) -> Option<usize> {
        if self.n == 0 {
            return None;
        }
        let mut res = None;
        self.nns_rec(1, x, y, &mut res);
        res.map(|(i, _)| i)
    }

    fn best_dist_squared(&self, i: usize, x: XY, y: XY) -> XY {
        let [xmin, xmax, ymin, ymax] = self.base.range[i];
        let cl = |v: XY, lo: XY, hi: XY| {
            if v < lo {
                lo
            } else if v > hi {
                hi
            } else {
                v
            }
        };
        let dx = x - cl(x, xmin, xmax);
        let dy = y - cl(y, ymin, ymax);
        dx * dx + dy * dy
    }

    fn nns_rec(&self, i: usize, x: XY, y: XY, res: &mut Option<(usize, XY)>) {
        let d = self.best_dist_squared(i, x, y);
        if matches!(res, Some((_, best)) if d >= *best) {
            return;
        }
        if self.base.leaf[i] {
            *res = Some((self.base.ids[self.base.span[i].0 as usize] as usize, d));
            return;
        }
        let d0 = self.best_dist_squared(2 * i, x, y);
        let d1 = self.best_dist_squared(2 * i + 1, x, y);
        if d0 < d1 {
            self.nns_rec(2 * i, x, y, res);
            self.nns_rec(2 * i + 1, x, y, res);
        } else {
            self.nns_rec(2 * i + 1, x, y, res);
            self.nns_rec(2 * i, x, y, res);
        }
    }
}
// endregion

// region: KdTreeMonoid requires=KdBase
/// kd 木(1 点への積と長方形の積)。モノイドは可換であること。同じ座標の点は 1 つの葉にまとめる。
pub struct KdTreeMonoid<M: Monoid, XY> {
    base: KdBase<XY>,
    dat: Vec<M::S>,
}

impl<M: Monoid, XY: Copy + PartialOrd> KdTreeMonoid<M, XY> {
    pub fn new(xs: &[XY], ys: &[XY], vs: &[M::S]) -> Self {
        let base = KdBase::new(xs, ys, true);
        let sz = base.exist.len();
        let mut dat = vec![M::identity(); sz];
        for i in (1..sz).rev() {
            if !base.exist[i] {
                continue;
            }
            if base.leaf[i] {
                let (l, r) = base.span[i];
                for &k in &base.ids[l as usize..r as usize] {
                    dat[i] = M::binary_operation(&dat[i], &vs[k as usize]);
                }
            } else {
                dat[i] = M::binary_operation(&dat[2 * i], &dat[2 * i + 1]);
            }
        }
        KdTreeMonoid { base, dat }
    }

    /// 座標 (x, y) の点の値に v を掛ける。その座標の点が無ければ何もせず false。
    pub fn multiply(&mut self, x: XY, y: XY, v: &M::S) -> bool {
        self.base.exist[1] && self.multiply_rec(1, x, y, v)
    }

    /// [xl, xr) x [yl, yr) の積。
    pub fn prod(&self, xl: XY, xr: XY, yl: XY, yr: XY) -> M::S {
        assert!(xl <= xr && yl <= yr);
        if !self.base.exist[1] {
            return M::identity();
        }
        self.prod_rec(1, xl, xr, yl, yr)
    }

    pub fn all_prod(&self) -> M::S {
        self.dat[1].clone()
    }

    fn multiply_rec(&mut self, i: usize, x: XY, y: XY, v: &M::S) -> bool {
        let [xmin, xmax, ymin, ymax] = self.base.range[i];
        if !(xmin <= x && x <= xmax && ymin <= y && y <= ymax) {
            return false;
        }
        if self.base.leaf[i] {
            self.dat[i] = M::binary_operation(&self.dat[i], v);
            return true;
        }
        let done = self.multiply_rec(2 * i, x, y, v) || self.multiply_rec(2 * i + 1, x, y, v);
        if done {
            self.dat[i] = M::binary_operation(&self.dat[2 * i], &self.dat[2 * i + 1]);
        }
        done
    }

    fn prod_rec(&self, i: usize, x1: XY, x2: XY, y1: XY, y2: XY) -> M::S {
        if self.base.disjoint(i, x1, x2, y1, y2) {
            return M::identity();
        }
        if self.base.inside(i, x1, x2, y1, y2) {
            return self.dat[i].clone();
        }
        M::binary_operation(
            &self.prod_rec(2 * i, x1, x2, y1, y2),
            &self.prod_rec(2 * i + 1, x1, x2, y1, y2),
        )
    }
}
// endregion

// region: KdTreeActedMonoid requires=KdBase
/// kd 木(長方形への作用と長方形の積)。値のモノイドは可換であること。
/// 点は `new` に渡した順の番号で指す。作用が要素数に依るときは、ACL と同じく値に個数を持たせる。
pub struct KdTreeActedMonoid<F: MapMonoid, XY> {
    base: KdBase<XY>,
    dat: Vec<<F::M as Monoid>::S>,
    lazy: Vec<F::F>,
    has: Vec<bool>,
    pos: Vec<u32>,
}

impl<F: MapMonoid, XY: Copy + PartialOrd> KdTreeActedMonoid<F, XY> {
    pub fn new(xs: &[XY], ys: &[XY], vs: &[<F::M as Monoid>::S]) -> Self {
        let base = KdBase::new(xs, ys, false);
        let sz = base.exist.len();
        let mut dat = vec![F::identity_element(); sz];
        let mut pos = vec![0u32; xs.len()];
        for i in (1..sz).rev() {
            if !base.exist[i] {
                continue;
            }
            if base.leaf[i] {
                let k = base.ids[base.span[i].0 as usize] as usize;
                dat[i] = vs[k].clone();
                pos[k] = i as u32;
            } else {
                dat[i] = F::binary_operation(&dat[2 * i], &dat[2 * i + 1]);
            }
        }
        KdTreeActedMonoid {
            base,
            dat,
            lazy: vec![F::identity_map(); sz],
            has: vec![false; sz],
            pos,
        }
    }

    fn push_to(&mut self, i: usize) {
        for k in (1..=self.base.log).rev() {
            if i >> k >= 1 {
                self.push(i >> k);
            }
        }
    }

    fn pull_from(&mut self, mut i: usize) {
        while i > 1 {
            i /= 2;
            self.dat[i] = F::binary_operation(&self.dat[2 * i], &self.dat[2 * i + 1]);
        }
    }

    pub fn get(&mut self, i: usize) -> <F::M as Monoid>::S {
        let i = self.pos[i] as usize;
        self.push_to(i);
        self.dat[i].clone()
    }

    pub fn set(&mut self, i: usize, v: <F::M as Monoid>::S) {
        let i = self.pos[i] as usize;
        self.push_to(i);
        self.dat[i] = v;
        self.pull_from(i);
    }

    pub fn multiply(&mut self, i: usize, v: &<F::M as Monoid>::S) {
        let i = self.pos[i] as usize;
        self.push_to(i);
        self.dat[i] = F::binary_operation(&self.dat[i], v);
        self.pull_from(i);
    }

    /// [xl, xr) x [yl, yr) の積。
    pub fn prod(&mut self, xl: XY, xr: XY, yl: XY, yr: XY) -> <F::M as Monoid>::S {
        assert!(xl <= xr && yl <= yr);
        if !self.base.exist[1] {
            return F::identity_element();
        }
        self.prod_rec(1, xl, xr, yl, yr)
    }

    pub fn all_prod(&self) -> <F::M as Monoid>::S {
        self.dat[1].clone()
    }

    /// [xl, xr) x [yl, yr) の点に a を作用させる。
    pub fn apply(&mut self, xl: XY, xr: XY, yl: XY, yr: XY, a: &F::F) {
        assert!(xl <= xr && yl <= yr);
        if self.base.exist[1] {
            self.apply_rec(1, xl, xr, yl, yr, a);
        }
    }

    fn apply_at(&mut self, i: usize, a: &F::F) {
        self.dat[i] = F::mapping(a, &self.dat[i]);
        if !self.base.leaf[i] {
            self.lazy[i] = F::composition(a, &self.lazy[i]);
            self.has[i] = true;
        }
    }

    fn push(&mut self, i: usize) {
        if !self.has[i] {
            return;
        }
        let a = std::mem::replace(&mut self.lazy[i], F::identity_map());
        self.apply_at(2 * i, &a);
        self.apply_at(2 * i + 1, &a);
        self.has[i] = false;
    }

    fn prod_rec(&mut self, i: usize, x1: XY, x2: XY, y1: XY, y2: XY) -> <F::M as Monoid>::S {
        if self.base.disjoint(i, x1, x2, y1, y2) {
            return F::identity_element();
        }
        if self.base.inside(i, x1, x2, y1, y2) {
            return self.dat[i].clone();
        }
        self.push(i);
        let l = self.prod_rec(2 * i, x1, x2, y1, y2);
        let r = self.prod_rec(2 * i + 1, x1, x2, y1, y2);
        F::binary_operation(&l, &r)
    }

    fn apply_rec(&mut self, i: usize, x1: XY, x2: XY, y1: XY, y2: XY, a: &F::F) {
        if self.base.disjoint(i, x1, x2, y1, y2) {
            return;
        }
        if self.base.inside(i, x1, x2, y1, y2) {
            return self.apply_at(i, a);
        }
        self.push(i);
        self.apply_rec(2 * i, x1, x2, y1, y2, a);
        self.apply_rec(2 * i + 1, x1, x2, y1, y2, a);
        self.dat[i] = F::binary_operation(&self.dat[2 * i], &self.dat[2 * i + 1]);
    }
}
// endregion

// region: DualKdTreeMonoid requires=KdBase
/// 双対 kd 木(長方形への作用と 1 点の取得)。点 i の値は、かかった作用を古い順に掛けたもの。
pub struct DualKdTreeMonoid<M: Monoid, XY> {
    base: KdBase<XY>,
    lazy: Vec<M::S>,
    has: Vec<bool>,
    pos: Vec<u32>,
}

impl<M: Monoid, XY: Copy + PartialOrd> DualKdTreeMonoid<M, XY> {
    pub fn new(xs: &[XY], ys: &[XY]) -> Self {
        let base = KdBase::new(xs, ys, false);
        let sz = base.exist.len();
        let mut pos = vec![0u32; xs.len()];
        for i in 1..sz {
            if base.exist[i] && base.leaf[i] {
                pos[base.ids[base.span[i].0 as usize] as usize] = i as u32;
            }
        }
        DualKdTreeMonoid {
            base,
            lazy: vec![M::identity(); sz],
            has: vec![false; sz],
            pos,
        }
    }

    /// [xl, xr) x [yl, yr) の点に a を右から掛ける。
    pub fn apply(&mut self, xl: XY, xr: XY, yl: XY, yr: XY, a: &M::S) {
        assert!(xl <= xr && yl <= yr);
        if self.base.exist[1] {
            self.apply_rec(1, xl, xr, yl, yr, a);
        }
    }

    /// `new` に渡した順で i 番目の点の値。
    pub fn get(&mut self, i: usize) -> M::S {
        let i = self.pos[i] as usize;
        for k in (1..=self.base.log).rev() {
            if i >> k >= 1 {
                self.push(i >> k);
            }
        }
        self.lazy[i].clone()
    }

    fn apply_at(&mut self, i: usize, a: &M::S) {
        self.lazy[i] = M::binary_operation(&self.lazy[i], a);
        self.has[i] = true;
    }

    fn push(&mut self, i: usize) {
        if !self.has[i] {
            return;
        }
        let a = std::mem::replace(&mut self.lazy[i], M::identity());
        self.apply_at(2 * i, &a);
        self.apply_at(2 * i + 1, &a);
        self.has[i] = false;
    }

    fn apply_rec(&mut self, i: usize, x1: XY, x2: XY, y1: XY, y2: XY, a: &M::S) {
        if self.base.disjoint(i, x1, x2, y1, y2) {
            return;
        }
        if self.base.inside(i, x1, x2, y1, y2) {
            return self.apply_at(i, a);
        }
        self.push(i);
        self.apply_rec(2 * i, x1, x2, y1, y2, a);
        self.apply_rec(2 * i + 1, x1, x2, y1, y2, a);
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alg::acted_monoid::CntSumAffine;
    use crate::alg::monoid::Affine;
    use crate::random::rng;
    use ac_library::Additive;

    fn pts(n: usize, lim: u64) -> (Vec<i64>, Vec<i64>) {
        (
            (0..n).map(|_| rng(lim) as i64).collect(),
            (0..n).map(|_| rng(lim) as i64).collect(),
        )
    }

    fn rect(lim: u64) -> (i64, i64, i64, i64) {
        let (a, b, c, d) = (
            rng(lim + 2) as i64 - 1,
            rng(lim + 2) as i64 - 1,
            rng(lim + 2) as i64 - 1,
            rng(lim + 2) as i64 - 1,
        );
        (a.min(b), a.max(b), c.min(d), c.max(d))
    }

    #[test]
    fn kdtree_matches_naive() {
        for _ in 0..300 {
            let n = rng(30) as usize;
            let lim = 1 + rng(12);
            let (xs, ys) = pts(n, lim);
            let kd = KdTree::new(&xs, &ys);
            for _ in 0..20 {
                let (xl, xr, yl, yr) = rect(lim);
                let mut got = kd.collect_rect(xl, xr, yl, yr, None);
                got.sort();
                let want: Vec<usize> = (0..n)
                    .filter(|&i| xl <= xs[i] && xs[i] < xr && yl <= ys[i] && ys[i] < yr)
                    .collect();
                assert_eq!(got, want);
                assert_eq!(kd.count_rect(xl, xr, yl, yr), want.len());
                let part = kd.collect_rect(xl, xr, yl, yr, Some(2));
                assert_eq!(part.len(), want.len().min(2));
                assert!(part.iter().all(|i| want.contains(i)));
                let (x, y) = (rng(2 * lim) as i64 - 3, rng(2 * lim) as i64 - 3);
                let d = |i: usize| (xs[i] - x).pow(2) + (ys[i] - y).pow(2);
                match kd.nearest_neighbor(x, y) {
                    None => assert_eq!(n, 0),
                    Some(i) => assert_eq!(d(i), (0..n).map(d).min().unwrap()),
                }
            }
        }
        let kd = KdTree::new(&[0.5, 2.0], &[0.5, -1.0]);
        assert_eq!(kd.nearest_neighbor(1.9, -0.5), Some(1));
        assert_eq!(kd.collect_rect(0.0, 1.0, 0.0, 1.0, None), vec![0]);
        assert_eq!(kd.count_rect(0.0, 1.0, 0.0, 1.0), 1);
    }

    #[test]
    fn kdtree_monoid_matches_naive() {
        for _ in 0..300 {
            let n = rng(30) as usize;
            let lim = 1 + rng(8);
            let (xs, ys) = pts(n, lim);
            let mut vs: Vec<i64> = (0..n).map(|_| rng(100) as i64).collect();
            let mut kd = KdTreeMonoid::<Additive<i64>, i64>::new(&xs, &ys, &vs);
            for _ in 0..30 {
                if rng(2) == 0 {
                    let (x, y, v) = (rng(lim) as i64, rng(lim) as i64, rng(100) as i64);
                    let hit = (0..n).find(|&i| xs[i] == x && ys[i] == y);
                    assert_eq!(kd.multiply(x, y, &v), hit.is_some());
                    if let Some(i) = hit {
                        vs[i] += v;
                    }
                } else {
                    let (xl, xr, yl, yr) = rect(lim);
                    let want: i64 = (0..n)
                        .filter(|&i| xl <= xs[i] && xs[i] < xr && yl <= ys[i] && ys[i] < yr)
                        .map(|i| vs[i])
                        .sum();
                    assert_eq!(kd.prod(xl, xr, yl, yr), want);
                }
                assert_eq!(kd.all_prod(), vs.iter().sum::<i64>());
            }
        }
    }

    #[test]
    fn kdtree_acted_matches_naive() {
        const P: i64 = 998244353;
        type F = CntSumAffine<ac_library::ModInt998244353>;
        for _ in 0..300 {
            let n = rng(30) as usize;
            let lim = 1 + rng(8);
            let (xs, ys) = pts(n, lim);
            let mut vs: Vec<i64> = (0..n).map(|_| rng(100) as i64).collect();
            let init: Vec<_> = vs.iter().map(|&v| (1.into(), v.into())).collect();
            let mut kd = KdTreeActedMonoid::<F, i64>::new(&xs, &ys, &init);
            for _ in 0..30 {
                let (xl, xr, yl, yr) = rect(lim);
                let isin = |i: usize| xl <= xs[i] && xs[i] < xr && yl <= ys[i] && ys[i] < yr;
                match rng(4) {
                    0 => {
                        let (a, b) = (rng(5) as i64, rng(100) as i64);
                        for i in 0..n {
                            if isin(i) {
                                vs[i] = (vs[i] * a + b) % P;
                            }
                        }
                        kd.apply(xl, xr, yl, yr, &(a.into(), b.into()));
                    }
                    1 if n > 0 => {
                        let (i, v) = (rng(n as u64) as usize, rng(100) as i64);
                        if rng(2) == 0 {
                            vs[i] = v;
                            kd.set(i, (1.into(), v.into()));
                        } else {
                            assert_eq!(kd.get(i).1.val() as i64, vs[i]);
                        }
                    }
                    _ => {
                        let want = (0..n)
                            .filter(|&i| isin(i))
                            .fold((0, 0), |(c, s), i| (c + 1, (s + vs[i]) % P));
                        let got = kd.prod(xl, xr, yl, yr);
                        assert_eq!((got.0.val() as i64, got.1.val() as i64), want);
                    }
                }
            }
        }
    }

    #[test]
    fn dual_kdtree_matches_naive() {
        type A = Affine<ac_library::ModInt998244353>;
        for _ in 0..300 {
            let n = rng(30) as usize;
            let lim = 1 + rng(8);
            let (xs, ys) = pts(n, lim);
            let mut vs = vec![A::identity(); n];
            let mut kd = DualKdTreeMonoid::<A, i64>::new(&xs, &ys);
            for _ in 0..30 {
                let (xl, xr, yl, yr) = rect(lim);
                let a = ((1 + rng(5) as i64).into(), (rng(100) as i64).into());
                for i in 0..n {
                    if xl <= xs[i] && xs[i] < xr && yl <= ys[i] && ys[i] < yr {
                        vs[i] = A::binary_operation(&vs[i], &a);
                    }
                }
                kd.apply(xl, xr, yl, yr, &a);
                if n > 0 {
                    let i = rng(n as u64) as usize;
                    assert_eq!(kd.get(i), vs[i]);
                }
            }
        }
    }
}
