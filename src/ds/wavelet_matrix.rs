//! 移植元: https://maspypy.github.io/library/ds/wavelet_matrix/wavelet_matrix.hpp

#[allow(unused_imports)]
use crate::alg::monoid::Dummy;
#[allow(unused_imports)]
use crate::ds::bit_vector::BitVector;
use ac_library::{Monoid, Segtree};

// region: WaveletMatrix requires=BitVector,Dummy
/// 値の列 A(0 以上の整数)を静的に持ち、区間 [l, r) について「k 番目に小さい値」「y 未満の値の個数」
/// 「値が [y1, y2) の要素に付けたデータの積」を O(log V) (積は O(log V log n))で答える。
/// 値を上位ビットから見て、各段で「そのビットが 0 の要素を前、1 を後ろ」に安定に並べ替えた列を持つ。
/// 各段にセグ木を持たせるとデータの積と点更新もできる(可換モノイド)。データが要らなければ `M = Dummy`。
/// 値が負や巨大なら `CompressedWaveletMatrix` を使う。
pub struct WaveletMatrix<M: Monoid> {
    log: usize,
    limit: usize,
    mid: Vec<usize>,
    bv: Vec<BitVector>,
    seg: Vec<Segtree<M>>,
}

impl WaveletMatrix<Dummy> {
    pub fn new(a: &[usize]) -> Self {
        Self::with_data(a, &vec![(); a.len()])
    }
}

impl<M: Monoid> WaveletMatrix<M> {
    /// 要素 i に値 a[i] とデータ s[i] を持たせる。
    pub fn with_data(a: &[usize], s: &[M::S]) -> Self {
        let n = a.len();
        assert_eq!(s.len(), n);
        let log = a.iter().map(|&x| 64 - x.leading_zeros() as usize).max().unwrap_or(0);
        assert!(log <= 63);
        let mut a = a.to_vec();
        let mut s = s.to_vec();
        let mut mid = vec![0; log];
        let mut bv: Vec<BitVector> = (0..log).map(|_| BitVector::new(n)).collect();
        let mut seg: Vec<Segtree<M>> = (0..=log).map(|_| Segtree::new(0)).collect();
        seg[log] = Segtree::from(s.clone());
        for d in (0..log).rev() {
            let (mut a0, mut a1, mut s0, mut s1) = (vec![], vec![], vec![], vec![]);
            for i in 0..n {
                if a[i] & (1 << d) != 0 {
                    bv[d].set(i);
                    a1.push(a[i]);
                    s1.push(s[i].clone());
                } else {
                    a0.push(a[i]);
                    s0.push(s[i].clone());
                }
            }
            mid[d] = a0.len();
            bv[d].build();
            a0.append(&mut a1);
            s0.append(&mut s1);
            a = a0;
            s = s0;
            seg[d] = Segtree::from(s.clone());
        }
        WaveletMatrix {
            log,
            limit: 1 << log,
            mid,
            bv,
            seg,
        }
    }

    /// 段 d で [l, r) にいた要素が、段 d - 1 で 0 側 [l0, r0)、1 側 [l1, r1) のどこに来るか
    fn subtree(&self, d: usize, l: usize, r: usize) -> (usize, usize, usize, usize) {
        let (a, b) = (self.bv[d - 1].count_prefix(l), self.bv[d - 1].count_prefix(r));
        (l - a, r - b, self.mid[d - 1] + a, self.mid[d - 1] + b)
    }

    /// [l, r) × [0, y) を段ごとの区間に分けて f(段, 左, 右) を呼ぶ
    fn work_prefix(&self, mut f: impl FnMut(usize, usize, usize), mut l: usize, mut r: usize, y: usize) {
        let y = y.min(self.limit);
        if y == 0 {
            return;
        }
        if y == self.limit {
            f(self.log, l, r);
            return;
        }
        for d in (0..self.log).rev() {
            let (l0, r0, l1, r1) = self.subtree(d + 1, l, r);
            if y & (1 << d) != 0 {
                f(d, l0, r0);
                (l, r) = (l1, r1);
            } else {
                (l, r) = (l0, r0);
            }
        }
    }

    /// [l, r) の中で y 未満の値の個数
    pub fn prefix_count(&self, l: usize, r: usize, y: usize) -> usize {
        let mut cnt = 0;
        self.work_prefix(|_, a, b| cnt += b - a, l, r, y);
        cnt
    }

    /// [l, r) の中で値が [y1, y2) の要素の個数
    pub fn count(&self, l: usize, r: usize, y1: usize, y2: usize) -> usize {
        if y1 >= y2 {
            return 0;
        }
        self.prefix_count(l, r, y2) - self.prefix_count(l, r, y1)
    }

    /// [l, r) の中で y 未満の値を持つ要素のデータの積
    pub fn prefix_prod(&self, l: usize, r: usize, y: usize) -> M::S {
        let mut ans = M::identity();
        self.work_prefix(
            |d, a, b| ans = M::binary_operation(&ans, &self.seg[d].prod(a..b)),
            l,
            r,
            y,
        );
        ans
    }

    /// [l, r) の中で値が [y1, y2) の要素のデータの積
    pub fn prod(&self, l: usize, r: usize, y1: usize, y2: usize) -> M::S {
        let y2 = y2.min(self.limit);
        let mut ans = M::identity();
        if y1 < y2 {
            self.prod_dfs(&mut ans, self.log, l, r, y1, y2);
        }
        ans
    }

    fn prod_dfs(&self, ans: &mut M::S, d: usize, l: usize, r: usize, y1: usize, y2: usize) {
        if y1 == y2 {
            return;
        }
        if y1 == 0 && y2 == 1 << d {
            *ans = M::binary_operation(ans, &self.seg[d].prod(l..r));
            return;
        }
        let (l0, r0, l1, r1) = self.subtree(d, l, r);
        let m = 1 << (d - 1);
        if y2 <= m {
            self.prod_dfs(ans, d - 1, l0, r0, y1, y2);
        } else if y1 >= m {
            self.prod_dfs(ans, d - 1, l1, r1, y1 - m, y2 - m);
        } else {
            self.prod_dfs(ans, d - 1, l0, r0, y1, m);
            self.prod_dfs(ans, d - 1, l1, r1, 0, y2 - m);
        }
    }

    pub fn prod_all(&self, l: usize, r: usize) -> M::S {
        self.seg[self.log].prod(l..r)
    }

    /// [l, r) の中で k 番目(0 始まり)に小さい値
    pub fn kth(&self, mut l: usize, mut r: usize, mut k: usize) -> usize {
        assert!(k < r - l);
        let mut ans = 0;
        for d in (0..self.log).rev() {
            let (l0, r0, l1, r1) = self.subtree(d + 1, l, r);
            if k < r0 - l0 {
                (l, r) = (l0, r0);
            } else {
                ans |= 1 << d;
                k -= r0 - l0;
                (l, r) = (l1, r1);
            }
        }
        ans
    }

    /// 中央値。長さが偶数のとき upper なら大きい方、そうでなければ小さい方
    pub fn median(&self, l: usize, r: usize, upper: bool) -> usize {
        let k = if upper { (r - l) / 2 } else { (r - l - 1) / 2 };
        self.kth(l, r, k)
    }

    /// 要素 i のデータを t にする
    pub fn set(&mut self, i: usize, t: M::S) {
        self.work_point(i, |seg, j| seg.set(j, t.clone()));
    }

    /// 要素 i のデータに t を掛ける
    pub fn multiply(&mut self, i: usize, t: M::S) {
        self.work_point(i, |seg, j| {
            let v = M::binary_operation(&seg.get(j), &t);
            seg.set(j, v)
        });
    }

    fn work_point(&mut self, mut i: usize, mut f: impl FnMut(&mut Segtree<M>, usize)) {
        f(&mut self.seg[self.log], i);
        for d in (0..self.log).rev() {
            let a = self.bv[d].count_prefix(i);
            i = if self.bv[d].get(i) { self.mid[d] + a } else { i - a };
            f(&mut self.seg[d], i);
        }
    }

    /// [l, r) × [0, y) の (y, 個数, 積) について check が true になる最大の y とそのときの個数・積。
    /// check(0, 0, 単位元) は true であること。全部入れても true なら y = 2^log(値の上限)を返す。
    pub fn max_right(
        &self,
        check: impl Fn(usize, usize, &M::S) -> bool,
        mut l: usize,
        mut r: usize,
    ) -> (usize, usize, M::S) {
        let t_all = self.prod_all(l, r);
        if check(self.limit, r - l, &t_all) {
            return (self.limit, r - l, t_all);
        }
        let (mut y, mut cnt, mut t) = (0, 0, M::identity());
        for d in (0..self.log).rev() {
            let (l0, r0, l1, r1) = self.subtree(d + 1, l, r);
            let y1 = y | 1 << d;
            let cnt1 = cnt + r0 - l0;
            let t1 = M::binary_operation(&t, &self.seg[d].prod(l0..r0));
            if check(y1, cnt1, &t1) {
                (y, cnt, t) = (y1, cnt1, t1);
                (l, r) = (l1, r1);
            } else {
                (l, r) = (l0, r0);
            }
        }
        (y, cnt, t)
    }
    /// `max_right` を、複数の区間 [l, r) をまとめた列に対して行う。
    /// 値が y 未満の要素の (個数, 積) について `check(y, 個数, 積)` が true である最大の y と、そのときの個数・積。
    pub fn max_right_many(
        &self,
        check: impl Fn(usize, usize, &M::S) -> bool,
        lr: &[(usize, usize)],
    ) -> (usize, usize, M::S) {
        let mut lr = lr.to_vec();
        let (mut cnt_all, mut t_all) = (0, M::identity());
        for &(l, r) in &lr {
            cnt_all += r - l;
            t_all = M::binary_operation(&t_all, &self.prod_all(l, r));
        }
        if check(self.limit, cnt_all, &t_all) {
            return (self.limit, cnt_all, t_all);
        }
        let (mut y, mut cnt, mut t) = (0, 0, M::identity());
        for d in (0..self.log).rev() {
            let (mut cnt1, mut t1) = (cnt, t.clone());
            for &(l, r) in &lr {
                let (l0, r0, _, _) = self.subtree(d + 1, l, r);
                cnt1 += r0 - l0;
                t1 = M::binary_operation(&t1, &self.seg[d].prod(l0..r0));
            }
            let go = check(y | 1 << d, cnt1, &t1);
            if go {
                (y, cnt, t) = (y | 1 << d, cnt1, t1);
            }
            for e in lr.iter_mut() {
                let (l0, r0, l1, r1) = self.subtree(d + 1, e.0, e.1);
                *e = if go { (l1, r1) } else { (l0, r0) };
            }
        }
        (y, cnt, t)
    }

    /// 値が y 以上の要素の (個数, 積) について `check(y, 個数, 積)` が true である最小の y と、そのときの個数・積。
    /// 個数 0 では true であること。
    pub fn min_left(&self, check: impl Fn(usize, usize, &M::S) -> bool, l: usize, r: usize) -> (usize, usize, M::S) {
        self.min_left_many(check, &[(l, r)])
    }

    /// `min_left` を、複数の区間をまとめた列に対して行う。https://qoj.ac/contest/1047/problem/5094
    pub fn min_left_many(
        &self,
        check: impl Fn(usize, usize, &M::S) -> bool,
        lr: &[(usize, usize)],
    ) -> (usize, usize, M::S) {
        assert!(check(self.limit, 0, &M::identity()));
        let mut lr = lr.to_vec();
        let (mut cnt_all, mut t_all) = (0, M::identity());
        for &(l, r) in &lr {
            cnt_all += r - l;
            t_all = M::binary_operation(&t_all, &self.prod_all(l, r));
        }
        if check(0, cnt_all, &t_all) {
            return (0, cnt_all, t_all);
        }
        let (mut y, mut cnt, mut t) = (self.limit, 0, M::identity());
        for d in (0..self.log).rev() {
            let (mut cnt1, mut t1) = (cnt, t.clone());
            for &(l, r) in &lr {
                let (_, _, l1, r1) = self.subtree(d + 1, l, r);
                cnt1 += r1 - l1;
                t1 = M::binary_operation(&t1, &self.seg[d].prod(l1..r1));
            }
            let go = check(y - (1 << d), cnt1, &t1);
            if go {
                (y, cnt, t) = (y - (1 << d), cnt1, t1);
            }
            for e in lr.iter_mut() {
                let (l0, r0, l1, r1) = self.subtree(d + 1, e.0, e.1);
                *e = if go { (l0, r0) } else { (l1, r1) };
            }
        }
        (y, cnt, t)
    }
}
// endregion

// region: CompressedWaveletMatrix requires=WaveletMatrix
/// 値を座標圧縮してから `WaveletMatrix` に載せる版。値は負でも巨大でもよい(Ord であればよい)。
pub struct CompressedWaveletMatrix<Y, M: Monoid> {
    key: Vec<Y>,
    wm: WaveletMatrix<M>,
}

impl<Y: Ord + Copy> CompressedWaveletMatrix<Y, Dummy> {
    pub fn new(a: &[Y]) -> Self {
        Self::with_data(a, &vec![(); a.len()])
    }
}

impl<Y: Ord + Copy, M: Monoid> CompressedWaveletMatrix<Y, M> {
    pub fn with_data(a: &[Y], s: &[M::S]) -> Self {
        let mut key = a.to_vec();
        key.sort();
        key.dedup();
        let ia: Vec<usize> = a.iter().map(|x| key.partition_point(|k| k < x)).collect();
        CompressedWaveletMatrix {
            wm: WaveletMatrix::with_data(&ia, s),
            key,
        }
    }

    fn lb(&self, y: Y) -> usize {
        self.key.partition_point(|k| *k < y)
    }

    pub fn kth(&self, l: usize, r: usize, k: usize) -> Y {
        self.key[self.wm.kth(l, r, k)]
    }

    pub fn median(&self, l: usize, r: usize, upper: bool) -> Y {
        self.key[self.wm.median(l, r, upper)]
    }

    /// [l, r) の中で y 未満の値の個数
    pub fn prefix_count(&self, l: usize, r: usize, y: Y) -> usize {
        self.wm.prefix_count(l, r, self.lb(y))
    }

    /// [l, r) の中で値が [y1, y2) の要素の個数
    pub fn count(&self, l: usize, r: usize, y1: Y, y2: Y) -> usize {
        self.wm.count(l, r, self.lb(y1), self.lb(y2))
    }

    pub fn prefix_prod(&self, l: usize, r: usize, y: Y) -> M::S {
        self.wm.prefix_prod(l, r, self.lb(y))
    }

    pub fn prod(&self, l: usize, r: usize, y1: Y, y2: Y) -> M::S {
        self.wm.prod(l, r, self.lb(y1), self.lb(y2))
    }

    pub fn prod_all(&self, l: usize, r: usize) -> M::S {
        self.wm.prod_all(l, r)
    }

    pub fn set(&mut self, i: usize, t: M::S) {
        self.wm.set(i, t)
    }

    pub fn multiply(&mut self, i: usize, t: M::S) {
        self.wm.multiply(i, t)
    }

    /// [l, r) のうち値が y 未満の要素の (個数, 積) について `check(y, 個数, 積)` が true になる最大の y と、
    /// そのときの個数・積。y は「全部」を表すとき `None`。
    pub fn max_right(
        &self,
        check: impl Fn(Option<Y>, usize, &M::S) -> bool,
        l: usize,
        r: usize,
    ) -> (Option<Y>, usize, M::S) {
        let to = |k: usize| self.key.get(k).copied();
        let (k, c, t) = self.wm.max_right(|k, c, t| check(to(k), c, t), l, r);
        (to(k), c, t)
    }

    /// `max_right` を、複数の区間 [l, r) をまとめた列に対して行う。
    pub fn max_right_many(
        &self,
        check: impl Fn(Option<Y>, usize, &M::S) -> bool,
        lr: &[(usize, usize)],
    ) -> (Option<Y>, usize, M::S) {
        let to = |k: usize| self.key.get(k).copied();
        let (k, c, t) = self.wm.max_right_many(|k, c, t| check(to(k), c, t), lr);
        (to(k), c, t)
    }
}
// endregion

// region: WaveletMatrix2dRange requires=CompressedWaveletMatrix
/// 平面上の点 (x, y) に可換モノイドの値を載せ、長方形 [x1, x2) × [y1, y2) の個数と積を答える。
/// 点を x の昇順に並べて wavelet 行列に載せる。値の 1 点更新もできる(点の集合は固定)。
pub struct WaveletMatrix2dRange<X, Y, M: Monoid> {
    xs: Vec<X>,
    new_idx: Vec<usize>,
    wm: CompressedWaveletMatrix<Y, M>,
}

impl<X: Ord + Copy, Y: Ord + Copy, M: Monoid> WaveletMatrix2dRange<X, Y, M> {
    pub fn new(pts: &[(X, Y)], s: &[M::S]) -> Self {
        let n = pts.len();
        let mut ord: Vec<usize> = (0..n).collect();
        ord.sort_by_key(|&i| pts[i].0);
        let mut new_idx = vec![0; n];
        for (k, &i) in ord.iter().enumerate() {
            new_idx[i] = k;
        }
        let ys: Vec<Y> = ord.iter().map(|&i| pts[i].1).collect();
        let vs: Vec<M::S> = ord.iter().map(|&i| s[i].clone()).collect();
        WaveletMatrix2dRange {
            xs: ord.iter().map(|&i| pts[i].0).collect(),
            new_idx,
            wm: CompressedWaveletMatrix::with_data(&ys, &vs),
        }
    }

    fn lb(&self, x: X) -> usize {
        self.xs.partition_point(|k| *k < x)
    }

    pub fn count(&self, x1: X, x2: X, y1: Y, y2: Y) -> usize {
        self.wm.count(self.lb(x1), self.lb(x2), y1, y2)
    }

    /// [x1, x2) × (-∞, y) の個数
    pub fn prefix_count(&self, x1: X, x2: X, y: Y) -> usize {
        self.wm.prefix_count(self.lb(x1), self.lb(x2), y)
    }

    pub fn prod(&self, x1: X, x2: X, y1: Y, y2: Y) -> M::S {
        self.wm.prod(self.lb(x1), self.lb(x2), y1, y2)
    }

    /// [x1, x2) × (-∞, y) の積
    pub fn prefix_prod(&self, x1: X, x2: X, y: Y) -> M::S {
        self.wm.prefix_prod(self.lb(x1), self.lb(x2), y)
    }

    /// [x1, x2) × 全体 の積
    pub fn prod_all(&self, x1: X, x2: X) -> M::S {
        self.wm.prod_all(self.lb(x1), self.lb(x2))
    }

    /// i は `new` に渡した順の番号。
    pub fn set(&mut self, i: usize, t: M::S) {
        self.wm.set(self.new_idx[i], t)
    }

    pub fn multiply(&mut self, i: usize, t: M::S) {
        self.wm.multiply(self.new_idx[i], t)
    }

    /// [x1, x2) × (-∞, y) の (個数, 積) について `check(y, 個数, 積)` が true になる最大の y と、そのときの個数・積。
    /// y は「全部」を表すとき `None`。
    pub fn max_right(&self, check: impl Fn(Option<Y>, usize, &M::S) -> bool, x1: X, x2: X) -> (Option<Y>, usize, M::S) {
        self.wm.max_right(check, self.lb(x1), self.lb(x2))
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use ac_library::Additive;

    #[test]
    fn range_2d_matches_naive() {
        use crate::random::rng;
        for _ in 0..300 {
            let n = rng(30) as usize;
            let pts: Vec<(i64, i64)> = (0..n).map(|_| (rng(10) as i64 - 5, rng(10) as i64 - 5)).collect();
            let mut w: Vec<i64> = (0..n).map(|_| rng(10) as i64).collect();
            let mut wm = WaveletMatrix2dRange::<i64, i64, Additive<i64>>::new(&pts, &w);
            for _ in 0..40 {
                if n > 0 && rng(3) == 0 {
                    let i = rng(n as u64) as usize;
                    w[i] = rng(10) as i64;
                    wm.set(i, w[i]);
                }
                let r = |_: ()| rng(12) as i64 - 6;
                let (a, b, c, d) = (r(()), r(()), r(()), r(()));
                let (x1, x2, y1, y2) = (a.min(b), a.max(b), c.min(d), c.max(d));
                let pts = &pts;
                let sel = |y1: i64, y2: i64| {
                    (0..n).filter(move |&i| x1 <= pts[i].0 && pts[i].0 < x2 && y1 <= pts[i].1 && pts[i].1 < y2)
                };
                assert_eq!(wm.count(x1, x2, y1, y2), sel(y1, y2).count());
                assert_eq!(wm.prod(x1, x2, y1, y2), sel(y1, y2).map(|i| w[i]).sum::<i64>());
                assert_eq!(wm.prefix_count(x1, x2, y2), sel(-100, y2).count());
                assert_eq!(wm.prefix_prod(x1, x2, y2), sel(-100, y2).map(|i| w[i]).sum::<i64>());
                assert_eq!(wm.prod_all(x1, x2), sel(-100, 100).map(|i| w[i]).sum::<i64>());
                // 重みの和が lim 以下である最大の y
                let lim = rng(40) as i64;
                let (y, cnt, sum) = wm.max_right(|_, _, s| *s <= lim, x1, x2);
                let yy = y.unwrap_or(100);
                assert_eq!(
                    (cnt, sum),
                    (sel(-100, yy).count(), sel(-100, yy).map(|i| w[i]).sum::<i64>())
                );
                assert!(sum <= lim);
                if let Some(y) = y {
                    assert!(sel(-100, y + 1).map(|i| w[i]).sum::<i64>() > lim || sel(y, y + 1).count() == 0);
                }
            }
        }
    }

    #[test]
    fn search_many() {
        use crate::random::rng;
        for _ in 0..300 {
            let n = 1 + rng(30) as usize;
            let a: Vec<usize> = (0..n).map(|_| rng(16) as usize).collect();
            let w: Vec<i64> = (0..n).map(|_| rng(10) as i64).collect();
            let wm = WaveletMatrix::<Additive<i64>>::with_data(&a, &w);
            let lr: Vec<(usize, usize)> = (0..1 + rng(3))
                .map(|_| {
                    let (x, y) = (rng(n as u64 + 1) as usize, rng(n as u64 + 1) as usize);
                    (x.min(y), x.max(y))
                })
                .collect();
            let idx: Vec<usize> = lr.iter().flat_map(|&(l, r)| l..r).collect();
            let below = |y: usize| {
                let v: Vec<usize> = idx.iter().copied().filter(|&i| a[i] < y).collect();
                (v.len(), v.iter().map(|&i| w[i]).sum::<i64>())
            };
            let above = |y: usize| {
                let v: Vec<usize> = idx.iter().copied().filter(|&i| a[i] >= y).collect();
                (v.len(), v.iter().map(|&i| w[i]).sum::<i64>())
            };
            let lim = wm.limit;
            let (kc, ks) = (rng(idx.len() as u64 + 2) as usize, rng(60) as i64);
            for by_sum in [false, true] {
                let chk = |_: usize, c: usize, s: &i64| if by_sum { *s <= ks } else { c <= kc };
                let want = (0..=lim).rev().find(|&y| chk(y, below(y).0, &below(y).1)).unwrap();
                assert_eq!(wm.max_right_many(chk, &lr), (want, below(want).0, below(want).1));
                let want = (0..=lim).find(|&y| chk(y, above(y).0, &above(y).1)).unwrap();
                assert_eq!(wm.min_left_many(chk, &lr), (want, above(want).0, above(want).1));
                if lr.len() == 1 {
                    assert_eq!(wm.min_left(chk, lr[0].0, lr[0].1).0, want);
                }
            }
        }
    }

    #[test]
    fn matches_naive() {
        let mut s = 88172645463325252u64;
        let mut next = |m: u64| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s % m
        };
        for n in [0usize, 1, 2, 9, 60] {
            for vmax in [1u64, 2, 20, 1 << 40] {
                let a: Vec<usize> = (0..n).map(|_| next(vmax) as usize).collect();
                let mut dat: Vec<i64> = (0..n).map(|_| next(100) as i64).collect();
                let mut wm: WaveletMatrix<Additive<i64>> = WaveletMatrix::with_data(&a, &dat);
                let plain = WaveletMatrix::new(&a);
                for _ in 0..300 {
                    if n > 0 && next(4) == 0 {
                        let i = next(n as u64) as usize;
                        let v = next(100) as i64;
                        wm.multiply(i, v);
                        dat[i] += v;
                        continue;
                    }
                    let l = next(n as u64 + 1) as usize;
                    let r = l + next((n - l) as u64 + 1) as usize;
                    let y1 = next(vmax + 2) as usize;
                    let y2 = next(vmax + 2) as usize;
                    let in_range = |i: &usize| y1 <= a[*i] && a[*i] < y2;
                    assert_eq!(plain.count(l, r, y1, y2), (l..r).filter(in_range).count());
                    assert_eq!(wm.prod(l, r, y1, y2), (l..r).filter(in_range).map(|i| dat[i]).sum());
                    assert_eq!(
                        wm.prefix_prod(l, r, y2),
                        (l..r).filter(|&i| a[i] < y2).map(|i| dat[i]).sum()
                    );
                    if l < r {
                        let mut v = a[l..r].to_vec();
                        v.sort();
                        let k = next((r - l) as u64) as usize;
                        assert_eq!(plain.kth(l, r, k), v[k]);
                        // 和が 150 以下に収まる最大の y
                        let lim = 150;
                        let (y, cnt, t) = wm.max_right(|_, _, &t| t <= lim, l, r);
                        let upto = |y: usize| (l..r).filter(|&i| a[i] < y).map(|i| dat[i]).sum::<i64>();
                        assert!(upto(y) == t && t <= lim);
                        assert_eq!(cnt, (l..r).filter(|&i| a[i] < y).count());
                        if y < 1 << 63 && (l..r).any(|i| a[i] >= y) {
                            assert!(upto(y + 1) > lim || y == wm.limit);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn compressed() {
        let a = vec![-5i64, 10, 3, -5, 1_000_000_000_000];
        let wm = CompressedWaveletMatrix::new(&a);
        assert_eq!(wm.kth(0, 5, 0), -5);
        assert_eq!(wm.kth(0, 5, 4), 1_000_000_000_000);
        assert_eq!(wm.count(0, 5, -5, 4), 3);
        assert_eq!(wm.prefix_count(1, 4, 0), 1);
        assert_eq!(wm.median(0, 4, false), -5);
        assert_eq!(wm.median(0, 4, true), 3);
    }
}
