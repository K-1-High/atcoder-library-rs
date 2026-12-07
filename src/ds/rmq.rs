//! 移植元: https://maspypy.github.io/library/ds/rmq/range_add_range_max.hpp
//! ほか range_add_range_min.hpp, range_add_range_maxidx.hpp, range_add_range_minidx.hpp, suffix_max.hpp, suffix_min.hpp

use crate::ds::dynamic_segtree_sparse::DynamicSegtreeSparse;
use ac_library::{Dsu, Monoid};
use std::convert::Infallible;

// region: RangeAddRangeMax
/// 区間加算・区間 max(`MAX = false` なら min)。階差を (和, 接頭辞和の max) のセグ木に載せるので、
/// 遅延伝搬が要らず遅延セグ木より速い。`RangeAddRangeMax` / `RangeAddRangeMin` として使う。
pub struct RangeAddRangeExt<const MAX: bool> {
    n: usize,
    size: usize,
    lazy: i64,
    dat: Vec<(i64, i64)>,
}
pub type RangeAddRangeMax = RangeAddRangeExt<true>;
pub type RangeAddRangeMin = RangeAddRangeExt<false>;

impl<const MAX: bool> RangeAddRangeExt<MAX> {
    const ID: (i64, i64) = (0, if MAX { -(1 << 61) } else { 1 << 61 });

    #[inline]
    fn op(l: (i64, i64), r: (i64, i64)) -> (i64, i64) {
        (l.0 + r.0, if MAX { l.1.max(l.0 + r.1) } else { l.1.min(l.0 + r.1) })
    }

    /// 全部 0 で始める。
    pub fn new(n: usize) -> Self {
        Self::from_slice(&vec![0; n])
    }

    pub fn from_slice(v: &[i64]) -> Self {
        let n = v.len();
        let size = n.next_power_of_two();
        let mut dat = vec![Self::ID; 2 * size];
        let mut pre = 0;
        for i in 0..n {
            let t = v[i] - pre;
            pre = v[i];
            dat[size + i] = (t, t);
        }
        for i in (1..size).rev() {
            dat[i] = Self::op(dat[2 * i], dat[2 * i + 1]);
        }
        RangeAddRangeExt { n, size, lazy: 0, dat }
    }

    fn set_diff(&mut self, i: usize, t: i64) {
        let mut i = i + self.size;
        self.dat[i] = (t, t);
        while i > 1 {
            i >>= 1;
            self.dat[i] = Self::op(self.dat[2 * i], self.dat[2 * i + 1]);
        }
    }

    /// [l, r) の max(min)。空なら `None`。
    pub fn prod(&self, l: usize, r: usize) -> Option<i64> {
        assert!(l <= r && r <= self.n);
        if l == r {
            return None;
        }
        let (mut vl, mut vr) = (Self::ID, Self::ID);
        let (mut a, mut b) = (l + self.size, r + self.size);
        while a < b {
            if a & 1 == 1 {
                vl = Self::op(vl, self.dat[a]);
                a += 1;
            }
            if b & 1 == 1 {
                b -= 1;
                vr = Self::op(self.dat[b], vr);
            }
            a >>= 1;
            b >>= 1;
        }
        let mut ans = Self::op(vl, vr).1;
        // 木の積は階差の [l, n) 側しか見ないので、a[l] の値に直すために l より左の階差の和を足す
        let mut a = l + self.size;
        while a > 0 {
            if a & 1 == 1 {
                a -= 1;
                ans += self.dat[a].0;
            }
            a >>= 1;
        }
        Some(ans + self.lazy)
    }

    pub fn all_prod(&self) -> Option<i64> {
        self.prod(0, self.n)
    }

    pub fn get(&self, i: usize) -> i64 {
        self.prod(i, i + 1).unwrap()
    }

    /// [l, r) に x を足す。
    pub fn apply(&mut self, l: usize, r: usize, x: i64) {
        self.apply_suffix(l, x);
        self.apply_suffix(r, -x);
    }

    /// [0, i) に x を足す。
    pub fn apply_prefix(&mut self, i: usize, x: i64) {
        self.lazy += x;
        self.apply_suffix(i, -x);
    }

    /// [i, n) に x を足す。
    pub fn apply_suffix(&mut self, i: usize, x: i64) {
        if i == self.n {
            return;
        }
        let t = self.dat[self.size + i].0 + x;
        self.set_diff(i, t);
    }

    pub fn apply_all(&mut self, x: i64) {
        self.lazy += x;
    }

    pub fn set(&mut self, i: usize, x: i64) {
        let now = self.get(i);
        self.apply(i, i + 1, x - now);
    }

    /// a[i] を max(a[i], x) にする(`MAX = false` なら min)。
    pub fn multiply(&mut self, i: usize, x: i64) {
        let now = self.get(i);
        if (MAX && now < x) || (!MAX && now > x) {
            self.apply(i, i + 1, x - now);
        }
    }
}
// endregion

// region: RangeAddRangeMaxIdx
/// 区間加算・区間 max とその位置(`MAX = false` なら min)。同じ値なら左の位置を返す。
pub struct RangeAddRangeExtIdx<const MAX: bool> {
    n: usize,
    size: usize,
    lazy: i64,
    dat: Vec<(i64, i64, u32)>,
}
pub type RangeAddRangeMaxIdx = RangeAddRangeExtIdx<true>;
pub type RangeAddRangeMinIdx = RangeAddRangeExtIdx<false>;

impl<const MAX: bool> RangeAddRangeExtIdx<MAX> {
    const ID: (i64, i64, u32) = (0, if MAX { -(1 << 61) } else { 1 << 61 }, u32::MAX);

    #[inline]
    fn op(l: (i64, i64, u32), r: (i64, i64, u32)) -> (i64, i64, u32) {
        let rv = l.0 + r.1;
        if (MAX && l.1 >= rv) || (!MAX && l.1 <= rv) {
            (l.0 + r.0, l.1, l.2)
        } else {
            (l.0 + r.0, rv, r.2)
        }
    }

    /// 全部 0 で始める。
    pub fn new(n: usize) -> Self {
        Self::from_slice(&vec![0; n])
    }

    pub fn from_slice(v: &[i64]) -> Self {
        let n = v.len();
        let size = n.next_power_of_two();
        let mut dat = vec![Self::ID; 2 * size];
        let mut pre = 0;
        for i in 0..n {
            let t = v[i] - pre;
            pre = v[i];
            dat[size + i] = (t, t, i as u32);
        }
        for i in (1..size).rev() {
            dat[i] = Self::op(dat[2 * i], dat[2 * i + 1]);
        }
        RangeAddRangeExtIdx { n, size, lazy: 0, dat }
    }

    /// [l, r) の (max, その位置)。空なら `None`。
    pub fn prod(&self, l: usize, r: usize) -> Option<(i64, usize)> {
        assert!(l <= r && r <= self.n);
        if l == r {
            return None;
        }
        let (mut vl, mut vr) = (Self::ID, Self::ID);
        let (mut a, mut b) = (l + self.size, r + self.size);
        while a < b {
            if a & 1 == 1 {
                vl = Self::op(vl, self.dat[a]);
                a += 1;
            }
            if b & 1 == 1 {
                b -= 1;
                vr = Self::op(self.dat[b], vr);
            }
            a >>= 1;
            b >>= 1;
        }
        let x = Self::op(vl, vr);
        let mut ans = x.1;
        let mut a = l + self.size;
        while a > 0 {
            if a & 1 == 1 {
                a -= 1;
                ans += self.dat[a].0;
            }
            a >>= 1;
        }
        Some((ans + self.lazy, x.2 as usize))
    }

    pub fn all_prod(&self) -> Option<(i64, usize)> {
        self.prod(0, self.n)
    }

    pub fn get(&self, i: usize) -> i64 {
        self.prod(i, i + 1).unwrap().0
    }

    /// [l, r) に x を足す。
    pub fn apply(&mut self, l: usize, r: usize, x: i64) {
        self.apply_suffix(l, x);
        self.apply_suffix(r, -x);
    }

    /// [0, i) に x を足す。
    pub fn apply_prefix(&mut self, i: usize, x: i64) {
        self.lazy += x;
        self.apply_suffix(i, -x);
    }

    /// [i, n) に x を足す。
    pub fn apply_suffix(&mut self, i: usize, x: i64) {
        if i == self.n {
            return;
        }
        let t = self.dat[self.size + i].0 + x;
        let mut k = i + self.size;
        self.dat[k] = (t, t, i as u32);
        while k > 1 {
            k >>= 1;
            self.dat[k] = Self::op(self.dat[2 * k], self.dat[2 * k + 1]);
        }
    }

    pub fn apply_all(&mut self, x: i64) {
        self.lazy += x;
    }

    pub fn set(&mut self, i: usize, x: i64) {
        let now = self.get(i);
        self.apply(i, i + 1, x - now);
    }

    /// a[i] を max(a[i], x) にする(`MAX = false` なら min)。
    pub fn multiply(&mut self, i: usize, x: i64) {
        let now = self.get(i);
        if (MAX && now < x) || (!MAX && now > x) {
            self.apply(i, i + 1, x - now);
        }
    }
}
// endregion

// region: DynamicRangeAddRangeMax requires=DynamicSegtreeSparse
/// (和, 空でない接頭辞和の max)。
pub struct DiffMaxMonoid(Infallible);
impl Monoid for DiffMaxMonoid {
    type S = (i64, i64);
    fn identity() -> (i64, i64) {
        (0, -(1 << 61))
    }
    fn binary_operation(l: &(i64, i64), r: &(i64, i64)) -> (i64, i64) {
        (l.0 + r.0, l.1.max(l.0 + r.1))
    }
}

/// 座標が大きい [l0, r0) の上の区間加算・区間 max。最初は全部 0。
pub struct DynamicRangeAddRangeMax {
    l0: i64,
    r0: i64,
    seg: DynamicSegtreeSparse<DiffMaxMonoid, false>,
    root: usize,
    lazy: i64,
}

impl DynamicRangeAddRangeMax {
    pub fn new(l0: i64, r0: i64) -> Self {
        let seg = DynamicSegtreeSparse::new(l0, r0);
        let root = seg.new_root();
        DynamicRangeAddRangeMax {
            l0,
            r0,
            seg,
            root,
            lazy: 0,
        }
    }

    /// [l, r) の max。空なら `None`。
    pub fn prod(&self, l: i64, r: i64) -> Option<i64> {
        if l == r {
            return None;
        }
        // 階差が 0 の位置はノードが無い。l がそうなら a[l] は l より前の和そのもの(接頭辞和 0)
        let mut best = self.seg.prod(self.root, l..r).1;
        if self.seg.get(self.root, l).0 == 0 {
            best = best.max(0);
        }
        Some(best + self.seg.prod(self.root, self.l0..l).0 + self.lazy)
    }

    /// [l, r) に x を足す。
    pub fn apply(&mut self, l: i64, r: i64, x: i64) {
        self.apply_suffix(l, x);
        self.apply_suffix(r, -x);
    }

    /// [i, r0) に x を足す。
    pub fn apply_suffix(&mut self, i: i64, x: i64) {
        if i == self.r0 {
            return;
        }
        let t = self.seg.get(self.root, i).0 + x;
        self.root = self.seg.set(self.root, i, (t, t));
    }

    pub fn apply_all(&mut self, x: i64) {
        self.lazy += x;
    }
}
// endregion

// region: SuffixMax
/// 末尾に足していく列の、接尾辞 a[i..] の max(`MAX = false` なら min)。単調スタックと UnionFind。
/// `SuffixMax<T>` / `SuffixMin<T>` として使う。
pub struct SuffixExt<T, const MAX: bool> {
    n: usize,
    p: usize,
    uf: Dsu,
    ans: Vec<Option<T>>,
    st: Vec<(T, usize)>,
}
pub type SuffixMax<T> = SuffixExt<T, true>;
pub type SuffixMin<T> = SuffixExt<T, false>;

impl<T: Copy + PartialOrd, const MAX: bool> SuffixExt<T, MAX> {
    /// 多くとも n 個まで足せる。
    pub fn new(n: usize) -> Self {
        SuffixExt {
            n,
            p: 0,
            uf: Dsu::new(n + 1),
            ans: vec![None; n + 1],
            st: Vec::with_capacity(n),
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new(self.n);
    }

    pub fn len(&self) -> usize {
        self.p
    }

    pub fn is_empty(&self) -> bool {
        self.p == 0
    }

    pub fn push(&mut self, x: T) {
        while let Some(&(v, r)) = self.st.last() {
            if (MAX && v <= x) || (!MAX && v >= x) {
                self.uf.merge(self.p, r);
                self.st.pop();
            } else {
                break;
            }
        }
        let r = self.uf.leader(self.p);
        self.p += 1;
        self.ans[r] = Some(x);
        self.st.push((x, r));
    }

    /// a[i..] の max(min)。i が長さと同じなら `None`。
    pub fn query(&mut self, i: usize) -> Option<T> {
        assert!(i <= self.p);
        if i == self.p {
            return None;
        }
        self.ans[self.uf.leader(i)]
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    fn range(n: usize) -> (usize, usize) {
        let (a, b) = (rng(n as u64 + 1) as usize, rng(n as u64 + 1) as usize);
        (a.min(b), a.max(b))
    }

    fn run<const MAX: bool>() {
        for _ in 0..300 {
            let n = rng(40) as usize;
            let mut a: Vec<i64> = (0..n).map(|_| rng(200) as i64 - 100).collect();
            let mut s = RangeAddRangeExt::<MAX>::from_slice(&a);
            let mut t = RangeAddRangeExtIdx::<MAX>::from_slice(&a);
            for _ in 0..60 {
                let (l, r) = range(n);
                let x = rng(200) as i64 - 100;
                match rng(6) {
                    0 => {
                        a[l..r].iter_mut().for_each(|v| *v += x);
                        s.apply(l, r, x);
                        t.apply(l, r, x);
                    }
                    1 => {
                        a[..l].iter_mut().for_each(|v| *v += x);
                        s.apply_prefix(l, x);
                        t.apply_prefix(l, x);
                    }
                    2 => {
                        a.iter_mut().for_each(|v| *v += x);
                        s.apply_all(x);
                        t.apply_all(x);
                    }
                    3 if l < n => {
                        a[l] = x;
                        s.set(l, x);
                        t.set(l, x);
                    }
                    4 if l < n => {
                        a[l] = if MAX { a[l].max(x) } else { a[l].min(x) };
                        s.multiply(l, x);
                        t.multiply(l, x);
                    }
                    _ => {}
                }
                let (l, r) = range(n);
                let want = if MAX {
                    a[l..r].iter().copied().max()
                } else {
                    a[l..r].iter().copied().min()
                };
                assert_eq!(s.prod(l, r), want);
                let widx = want.map(|w| (w, l + a[l..r].iter().position(|&v| v == w).unwrap()));
                assert_eq!(t.prod(l, r), widx);
            }
        }
    }

    #[test]
    fn range_add_range_ext_matches_naive() {
        run::<true>();
        run::<false>();
    }

    #[test]
    fn dynamic_matches_naive() {
        for _ in 0..300 {
            let n = 1 + rng(40) as usize;
            let off = 1_000_000_000_000i64;
            let mut a = vec![0i64; n];
            let mut s = DynamicRangeAddRangeMax::new(off, off + n as i64);
            for _ in 0..60 {
                let (l, r) = range(n);
                let x = rng(200) as i64 - 100;
                if rng(5) == 0 {
                    a.iter_mut().for_each(|v| *v += x);
                    s.apply_all(x);
                } else {
                    a[l..r].iter_mut().for_each(|v| *v += x);
                    s.apply(off + l as i64, off + r as i64, x);
                }
                let (l, r) = range(n);
                assert_eq!(s.prod(off + l as i64, off + r as i64), a[l..r].iter().copied().max());
            }
        }
    }

    #[test]
    fn suffix_ext_matches_naive() {
        for _ in 0..300 {
            let n = rng(40) as usize;
            let mut a = vec![];
            let mut mx = SuffixMax::<i64>::new(n);
            let mut mn = SuffixMin::<i64>::new(n);
            for _ in 0..n {
                let x = rng(20) as i64;
                a.push(x);
                mx.push(x);
                mn.push(x);
                for i in 0..=a.len() {
                    assert_eq!(mx.query(i), a[i..].iter().copied().max());
                    assert_eq!(mn.query(i), a[i..].iter().copied().min());
                }
            }
            mx.reset();
            assert!(mx.is_empty() && mx.query(0).is_none());
        }
    }
}
