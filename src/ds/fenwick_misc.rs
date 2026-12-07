//! 移植元: https://maspypy.github.io/library/ds/fenwicktree/fenwicktree_01.hpp
//! ほか fenwicktree_2d_dense.hpp, dual_fenwicktree_2d.hpp

use crate::alg::group::Group;

// region: FenwickTree01
/// 0/1 の列の Fenwick 木。64 個ずつ u64 にまとめ、語ごとの個数だけを Fenwick 木で持つ。
/// 普通の Fenwick 木よりメモリが 1/64 で、キャッシュに乗りやすい。
pub struct FenwickTree01 {
    n: usize,
    words: usize,
    dat: Vec<u64>,
    bit: Vec<i32>,
}

impl FenwickTree01 {
    pub fn new(n: usize) -> Self {
        Self::from_fn(n, |_| false)
    }

    pub fn from_fn(n: usize, f: impl Fn(usize) -> bool) -> Self {
        // prefix_sum(n) が dat[n / 64] を引くので、n が 64 の倍数でもその語が要る
        let words = (n + 1).div_ceil(64);
        let mut dat = vec![0u64; words];
        for i in 0..n {
            dat[i / 64] |= (f(i) as u64) << (i % 64);
        }
        let mut bit = vec![0i32; words + 1];
        for i in 1..=words {
            bit[i] += dat[i - 1].count_ones() as i32;
            let j = i + (i & i.wrapping_neg());
            if j <= words {
                bit[j] += bit[i];
            }
        }
        FenwickTree01 { n, words, dat, bit }
    }

    fn word_prefix(&self, mut i: usize) -> usize {
        let mut s = 0;
        while i > 0 {
            s += self.bit[i];
            i &= i - 1;
        }
        s as usize
    }

    fn word_add(&mut self, i: usize, x: i32) {
        let mut i = i + 1;
        while i <= self.words {
            self.bit[i] += x;
            i += i & i.wrapping_neg();
        }
    }

    /// 語の個数の累積和が target 以下である最大の語数。
    fn word_max_right(&self, target: usize) -> usize {
        let mut i = 0;
        let mut rest = target as i32;
        let mut k = 1usize << (usize::BITS - 1 - self.words.max(1).leading_zeros());
        while k > 0 {
            if i + k <= self.words && self.bit[i + k] <= rest {
                i += k;
                rest -= self.bit[i];
            }
            k >>= 1;
        }
        i
    }

    pub fn sum_all(&self) -> usize {
        self.word_prefix(self.words)
    }

    /// [0, k) にある 1 の個数。
    pub fn prefix_sum(&self, k: usize) -> usize {
        assert!(k <= self.n);
        self.word_prefix(k / 64) + (self.dat[k / 64] & ((1u64 << (k % 64)) - 1)).count_ones() as usize
    }

    /// [l, r) にある 1 の個数。
    pub fn sum(&self, l: usize, r: usize) -> usize {
        assert!(l <= r && r <= self.n);
        self.prefix_sum(r) - self.prefix_sum(l)
    }

    pub fn get(&self, i: usize) -> bool {
        assert!(i < self.n);
        self.dat[i / 64] & (1 << (i % 64)) != 0
    }

    /// 0 を 1 にする。すでに 1 なら panic。
    pub fn add(&mut self, k: usize) {
        assert!(!self.get(k));
        self.dat[k / 64] |= 1u64 << (k % 64);
        self.word_add(k / 64, 1);
    }

    /// 1 を 0 にする。すでに 0 なら panic。
    pub fn remove(&mut self, k: usize) {
        assert!(self.get(k));
        self.dat[k / 64] &= !(1u64 << (k % 64));
        self.word_add(k / 64, -1);
    }

    /// l 以降で k 番目(0 始まり)の 1 の位置。
    pub fn kth(&self, k: usize, l: usize) -> Option<usize> {
        assert!(l <= self.n);
        let target = k + self.prefix_sum(l);
        let idx = self.word_max_right(target);
        if idx == self.words {
            return None;
        }
        let mut k = (target - self.word_prefix(idx)) as u32;
        let mut x = self.dat[idx];
        let mut pos = 0;
        for w in [32, 16, 8, 4, 2, 1] {
            let low = x & ((1u64 << w) - 1);
            let c = low.count_ones();
            if c <= k {
                k -= c;
                x >>= w;
                pos += w;
            } else {
                x = low;
            }
        }
        Some(64 * idx + pos)
    }

    /// k 以上で最小の 1 の位置。
    pub fn next(&self, k: usize) -> Option<usize> {
        assert!(k <= self.n);
        let idx = k / 64;
        let x = self.dat[idx] & !((1u64 << (k % 64)) - 1);
        if x != 0 {
            return Some(64 * idx + x.trailing_zeros() as usize);
        }
        let j = self.word_max_right(self.word_prefix(idx + 1));
        (j < self.words).then(|| 64 * j + self.dat[j].trailing_zeros() as usize)
    }

    /// k 以下で最大の 1 の位置。
    pub fn prev(&self, k: usize) -> Option<usize> {
        assert!(k <= self.n);
        let idx = k / 64;
        let k = k % 64;
        let mut x = self.dat[idx];
        if k < 63 {
            x &= (1u64 << (k + 1)) - 1;
        }
        if x != 0 {
            return Some(64 * idx + x.ilog2() as usize);
        }
        let c = self.word_prefix(idx);
        if c == 0 {
            return None;
        }
        let j = self.word_max_right(c - 1);
        Some(64 * j + self.dat[j].ilog2() as usize)
    }
}

impl std::fmt::Display for FenwickTree01 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s: String = (0..self.n).map(|i| if self.get(i) { '1' } else { '0' }).collect();
        f.write_str(&s)
    }
}
// endregion

// region: FenwickTree2dDense requires=Group
/// H x W の表をそのまま持つ 2 次元 Fenwick 木。可換群。
pub struct FenwickTree2dDense<G: Group> {
    h: usize,
    w: usize,
    dat: Vec<G::S>,
}

impl<G: Group> FenwickTree2dDense<G> {
    pub fn new(h: usize, w: usize) -> Self {
        FenwickTree2dDense {
            h,
            w,
            dat: vec![G::identity(); h * w],
        }
    }

    pub fn from_fn(h: usize, w: usize, f: impl Fn(usize, usize) -> G::S) -> Self {
        let mut dat = Vec::with_capacity(h * w);
        for x in 0..h {
            for y in 0..w {
                dat.push(f(x, y));
            }
        }
        let idx = |x: usize, y: usize| w * (x - 1) + (y - 1);
        for x in 1..=h {
            for y in 1..=w {
                let ny = y + (y & y.wrapping_neg());
                if ny <= w {
                    dat[idx(x, ny)] = G::binary_operation(&dat[idx(x, ny)], &dat[idx(x, y)]);
                }
            }
        }
        for x in 1..=h {
            for y in 1..=w {
                let nx = x + (x & x.wrapping_neg());
                if nx <= h {
                    dat[idx(nx, y)] = G::binary_operation(&dat[idx(nx, y)], &dat[idx(x, y)]);
                }
            }
        }
        FenwickTree2dDense { h, w, dat }
    }

    pub fn add(&mut self, x: usize, y: usize, val: &G::S) {
        let mut x = x + 1;
        while x <= self.h {
            let mut y = y + 1;
            while y <= self.w {
                let i = self.w * (x - 1) + (y - 1);
                self.dat[i] = G::binary_operation(&self.dat[i], val);
                y += y & y.wrapping_neg();
            }
            x += x & x.wrapping_neg();
        }
    }

    /// [lx, rx) x [ly, ry) の和。
    pub fn sum(&self, mut lx: usize, mut rx: usize, ly: usize, ry: usize) -> G::S {
        let (mut pos, mut neg) = (G::identity(), G::identity());
        while lx < rx {
            pos = G::binary_operation(&pos, &self.sum_x(rx, ly, ry));
            rx &= rx - 1;
        }
        while rx < lx {
            neg = G::binary_operation(&neg, &self.sum_x(lx, ly, ry));
            lx &= lx - 1;
        }
        G::binary_operation(&pos, &G::inverse(&neg))
    }

    /// [0, rx) x [0, ry) の和。
    pub fn prefix_sum(&self, mut rx: usize, ry: usize) -> G::S {
        let mut pos = G::identity();
        while rx > 0 {
            let mut y = ry;
            while y > 0 {
                pos = G::binary_operation(&pos, &self.dat[self.w * (rx - 1) + (y - 1)]);
                y &= y - 1;
            }
            rx &= rx - 1;
        }
        pos
    }

    fn sum_x(&self, x: usize, mut ly: usize, mut ry: usize) -> G::S {
        let (mut pos, mut neg) = (G::identity(), G::identity());
        let base = self.w * (x - 1);
        while ly < ry {
            pos = G::binary_operation(&pos, &self.dat[base + ry - 1]);
            ry &= ry - 1;
        }
        while ry < ly {
            neg = G::binary_operation(&neg, &self.dat[base + ly - 1]);
            ly &= ly - 1;
        }
        G::binary_operation(&pos, &G::inverse(&neg))
    }
}
// endregion

// region: DualFenwickTree2d requires=Group
/// 双対 2 次元 Fenwick 木(オフライン)。値を見る点 (x, y) を先に全部渡して作り、
/// 長方形 [lx, rx) x [ly, ry) への加算と、渡した点の値の取得を O(log^2 n) で行う。可換群。
pub struct DualFenwickTree2d<G: Group, XY> {
    key_x: Vec<XY>,
    indptr: Vec<usize>,
    key_y: Vec<XY>,
    dat: Vec<G::S>,
}

impl<G: Group, XY: Ord + Copy> DualFenwickTree2d<G, XY> {
    pub fn new(xs: &[XY], ys: &[XY]) -> Self {
        assert_eq!(xs.len(), ys.len());
        let mut key_x = xs.to_vec();
        key_x.sort_unstable();
        key_x.dedup();
        let n = key_x.len();
        let mut ord: Vec<usize> = (0..xs.len()).collect();
        ord.sort_by_key(|&i| ys[i]);
        let pts: Vec<(usize, XY)> = ord
            .iter()
            .map(|&i| (key_x.partition_point(|k| *k < xs[i]), ys[i]))
            .collect();
        let mut indptr = vec![0usize; n + 1];
        let mut last_y: Vec<Option<XY>> = vec![None; n];
        for &(mut ix, y) in &pts {
            while ix < n && last_y[ix] != Some(y) {
                last_y[ix] = Some(y);
                indptr[ix + 1] += 1;
                ix |= ix + 1;
            }
        }
        for i in 0..n {
            indptr[i + 1] += indptr[i];
        }
        let total = indptr[n];
        let mut key_y: Vec<XY> = Vec::with_capacity(total);
        if let Some(&(_, y0)) = pts.first() {
            key_y.resize(total, y0);
        }
        let mut prog = indptr.clone();
        last_y.fill(None);
        for &(mut ix, y) in &pts {
            while ix < n && last_y[ix] != Some(y) {
                last_y[ix] = Some(y);
                key_y[prog[ix]] = y;
                prog[ix] += 1;
                ix |= ix + 1;
            }
        }
        DualFenwickTree2d {
            key_x,
            indptr,
            key_y,
            dat: vec![G::identity(); total],
        }
    }

    /// 点 (x, y) の値。`new` に渡した点であること。
    pub fn get(&self, x: XY, y: XY) -> G::S {
        let n = self.key_x.len();
        let mut i = self.key_x.partition_point(|k| *k < x);
        assert!(i < n && self.key_x[i] == x);
        let mut val = G::identity();
        while i < n {
            let (lid, m) = (self.indptr[i], self.indptr[i + 1] - self.indptr[i]);
            let mut j = self.key_y[lid..lid + m].partition_point(|k| *k < y);
            while j < m {
                val = G::binary_operation(&val, &self.dat[lid + j]);
                j |= j + 1;
            }
            i |= i + 1;
        }
        val
    }

    /// [lx, rx) x [ly, ry) の点に val を足す。
    pub fn apply(&mut self, lx: XY, rx: XY, ly: XY, ry: XY, val: &G::S) {
        let mut l = self.key_x.partition_point(|k| *k < lx);
        let mut r = self.key_x.partition_point(|k| *k < rx);
        let neg = G::inverse(val);
        while l < r {
            self.apply_i(r - 1, ly, ry, val, &neg);
            r &= r - 1;
        }
        while r < l {
            self.apply_i(l - 1, ly, ry, &neg, val);
            l &= l - 1;
        }
    }

    fn apply_i(&mut self, i: usize, ly: XY, ry: XY, val: &G::S, neg: &G::S) {
        let (lid, m) = (self.indptr[i], self.indptr[i + 1] - self.indptr[i]);
        let mut l = self.key_y[lid..lid + m].partition_point(|k| *k < ly);
        let mut r = self.key_y[lid..lid + m].partition_point(|k| *k < ry);
        while l < r {
            self.dat[lid + r - 1] = G::binary_operation(val, &self.dat[lid + r - 1]);
            r &= r - 1;
        }
        while r < l {
            self.dat[lid + l - 1] = G::binary_operation(neg, &self.dat[lid + l - 1]);
            l &= l - 1;
        }
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;
    use ac_library::Additive;

    #[test]
    fn fenwick01_matches_naive() {
        for _ in 0..200 {
            let n = rng(300) as usize;
            let mut a: Vec<bool> = (0..n).map(|_| rng(4) == 0).collect();
            let mut f = FenwickTree01::from_fn(n, |i| a[i]);
            for _ in 0..200 {
                if n > 0 {
                    let i = rng(n as u64) as usize;
                    if a[i] {
                        f.remove(i);
                    } else {
                        f.add(i);
                    }
                    a[i] = !a[i];
                    assert_eq!(f.get(i), a[i]);
                }
                let l = rng(n as u64 + 1) as usize;
                let r = l + rng((n - l) as u64 + 1) as usize;
                assert_eq!(f.sum(l, r), a[l..r].iter().filter(|&&b| b).count());
                assert_eq!(f.next(l), (l..n).find(|&i| a[i]));
                assert_eq!(f.prev(l), (0..=l.min(n.wrapping_sub(1))).rev().find(|&i| n > 0 && a[i]));
                let k = rng(n as u64 + 2) as usize;
                assert_eq!(f.kth(k, l), (l..n).filter(|&i| a[i]).nth(k));
            }
            assert_eq!(f.sum_all(), a.iter().filter(|&&b| b).count());
            assert_eq!(
                f.to_string(),
                a.iter().map(|&b| if b { '1' } else { '0' }).collect::<String>()
            );
        }
    }

    #[test]
    fn dense_2d_matches_naive() {
        for _ in 0..200 {
            let (h, w) = (rng(8) as usize, rng(8) as usize);
            let mut a: Vec<Vec<i64>> = (0..h).map(|_| (0..w).map(|_| rng(100) as i64).collect()).collect();
            let mut f = FenwickTree2dDense::<Additive<i64>>::from_fn(h, w, |x, y| a[x][y]);
            for _ in 0..50 {
                if h > 0 && w > 0 {
                    let (x, y, v) = (rng(h as u64) as usize, rng(w as u64) as usize, rng(100) as i64 - 50);
                    a[x][y] += v;
                    f.add(x, y, &v);
                }
                let (lx, rx) = (rng(h as u64 + 1) as usize, rng(h as u64 + 1) as usize);
                let (ly, ry) = (rng(w as u64 + 1) as usize, rng(w as u64 + 1) as usize);
                let (lx, rx, ly, ry) = (lx.min(rx), lx.max(rx), ly.min(ry), ly.max(ry));
                let naive = |lx: usize, rx: usize, ly: usize, ry: usize| -> i64 {
                    (lx..rx).map(|x| a[x][ly..ry].iter().sum::<i64>()).sum()
                };
                assert_eq!(f.sum(lx, rx, ly, ry), naive(lx, rx, ly, ry));
                assert_eq!(f.prefix_sum(rx, ry), naive(0, rx, 0, ry));
            }
        }
    }

    #[test]
    fn dual_2d_matches_naive() {
        for _ in 0..300 {
            let n = rng(30) as usize;
            let lim = 1 + rng(10);
            let xs: Vec<i64> = (0..n).map(|_| rng(lim) as i64).collect();
            let ys: Vec<i64> = (0..n).map(|_| rng(lim) as i64).collect();
            let mut vs = vec![0i64; n];
            let mut f = DualFenwickTree2d::<Additive<i64>, i64>::new(&xs, &ys);
            for _ in 0..40 {
                let r = |_: ()| rng(lim + 2) as i64 - 1;
                let (a, b, c, d) = (r(()), r(()), r(()), r(()));
                let (lx, rx, ly, ry) = (a.min(b), a.max(b), c.min(d), c.max(d));
                let v = rng(100) as i64 - 50;
                f.apply(lx, rx, ly, ry, &v);
                for i in 0..n {
                    if lx <= xs[i] && xs[i] < rx && ly <= ys[i] && ys[i] < ry {
                        vs[i] += v;
                    }
                }
                for i in 0..n {
                    assert_eq!(f.get(xs[i], ys[i]), vs[i]);
                }
            }
        }
    }
}
