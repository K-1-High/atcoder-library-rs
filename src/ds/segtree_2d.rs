//! 移植元: https://maspypy.github.io/library/ds/segtree/segtree_2d.hpp

use ac_library::Monoid;

// region: Segtree2d
/// 2次元セグ木(オフライン)。点の列を先に渡して作り、i 番目の点の値の変更と、
/// 矩形 [lx, rx) × [ly, ry) の積を O(log^2 n) で行う(可換モノイド。max・min・和など、逆元は要らない)。
/// x のセグ木の各ノードに、そこへ入る点を y 順に並べた列とその上のセグ木を持つ。子へ降りるときの
/// 位置は、各ノードで「左の子へ行った点の数の累積」を持つことで二分探索なしに求める(fractional cascading)。
/// 同じ座標の点も別の点として扱う。C++ の SMALL_X 版は移植していない。
pub struct Segtree2d<M: Monoid, XY> {
    key_x: Vec<XY>,
    all_y: Vec<XY>,
    pos: Vec<usize>,
    size: usize,
    indptr: Vec<usize>,
    dat: Vec<M::S>,
    to_left: Vec<usize>,
}

impl<M: Monoid, XY: Ord + Copy> Segtree2d<M, XY> {
    /// 点 (xs[i], ys[i]) の初期値を vals[i] にする。
    pub fn new(xs: &[XY], ys: &[XY], vals: &[M::S]) -> Self {
        let n = xs.len();
        assert!(ys.len() == n && vals.len() == n);
        let mut key_x = xs.to_vec();
        key_x.sort();
        key_x.dedup();
        let size = key_x.len().next_power_of_two();
        let ix: Vec<usize> = xs.iter().map(|x| key_x.partition_point(|k| k < x)).collect();

        // indptr[v]: ノード v の点列の開始位置(ノード番号順に並べる)
        let mut cnt = vec![0usize; 2 * size];
        for &i in &ix {
            let mut v = i + size;
            while v > 0 {
                cnt[v] += 1;
                v /= 2;
            }
        }
        let mut indptr = vec![0; 2 * size + 1];
        for v in 0..2 * size {
            indptr[v + 1] = indptr[v] + cnt[v];
        }
        let mut dat = vec![M::identity(); 2 * indptr[2 * size]];
        let mut to_left = vec![0usize; indptr[size] + 1];

        let mut ord: Vec<usize> = (0..n).collect();
        ord.sort_by_key(|&i| ys[i]);
        let mut pos = vec![0; n];
        for (k, &i) in ord.iter().enumerate() {
            pos[i] = k;
        }
        let mut ptr = indptr.clone();
        for &i in &ord {
            let mut v = ix[i] + size;
            let mut child: Option<usize> = None;
            while v > 0 {
                let p = ptr[v];
                ptr[v] += 1;
                // ノード v のセグ木の葉は 2*indptr[v] + (点数) + ローカル位置 = indptr[v+1] + p
                dat[indptr[v + 1] + p] = vals[i].clone();
                if let Some(c) = child {
                    to_left[p + 1] = (c % 2 == 0) as usize;
                }
                child = Some(v);
                v /= 2;
            }
        }
        for p in 0..indptr[size] {
            to_left[p + 1] += to_left[p];
        }
        for v in 0..2 * size {
            let (off, m) = (2 * indptr[v], indptr[v + 1] - indptr[v]);
            for j in (1..m).rev() {
                dat[off + j] = M::binary_operation(&dat[off + 2 * j], &dat[off + 2 * j + 1]);
            }
        }
        let mut all_y = ys.to_vec();
        all_y.sort();
        Segtree2d {
            key_x,
            all_y,
            pos,
            size,
            indptr,
            dat,
            to_left,
        }
    }

    fn xtoi(&self, x: XY) -> usize {
        self.key_x.partition_point(|k| *k < x)
    }

    /// 左の子へ行った点の数(ノード v の先頭からローカル位置 a まで)。
    fn left_count(&self, v: usize, a: usize) -> usize {
        self.to_left[self.indptr[v] + a] - self.to_left[self.indptr[v]]
    }

    /// raw_idx 番目の点を根から葉まで辿り、各ノードのローカル位置で `f` を呼ぶ。
    fn walk(&mut self, raw_idx: usize, mut f: impl FnMut(&mut Self, usize, usize)) {
        let (mut v, mut p) = (1, self.pos[raw_idx]);
        loop {
            let local = p - self.indptr[v];
            f(self, v, local);
            if v >= self.size {
                break;
            }
            let lc = self.left_count(v, local);
            if self.to_left[p + 1] - self.to_left[p] == 1 {
                p = self.indptr[2 * v] + lc;
                v *= 2;
            } else {
                p = self.indptr[2 * v + 1] + (local - lc);
                v = 2 * v + 1;
            }
        }
    }

    /// raw_idx 番目(作るときの順番)の点の値を x にする。
    pub fn set(&mut self, raw_idx: usize, x: M::S) {
        self.walk(raw_idx, |t, v, j| {
            let (off, m) = (2 * t.indptr[v], t.indptr[v + 1] - t.indptr[v]);
            let mut j = j + m;
            t.dat[off + j] = x.clone();
            while j > 1 {
                j /= 2;
                t.dat[off + j] = M::binary_operation(&t.dat[off + 2 * j], &t.dat[off + 2 * j + 1]);
            }
        });
    }

    /// raw_idx 番目の点の値に x を掛ける。
    pub fn multiply(&mut self, raw_idx: usize, x: M::S) {
        self.walk(raw_idx, |t, v, j| {
            let (off, m) = (2 * t.indptr[v], t.indptr[v + 1] - t.indptr[v]);
            let mut j = j + m;
            while j > 0 {
                t.dat[off + j] = M::binary_operation(&t.dat[off + j], &x);
                j /= 2;
            }
        });
    }

    fn prod_i(&self, v: usize, a: usize, b: usize) -> M::S {
        let (off, m) = (2 * self.indptr[v], self.indptr[v + 1] - self.indptr[v]);
        let (mut l, mut r) = (m + a, m + b);
        let mut val = M::identity();
        while l < r {
            if l & 1 == 1 {
                val = M::binary_operation(&val, &self.dat[off + l]);
                l += 1;
            }
            if r & 1 == 1 {
                r -= 1;
                val = M::binary_operation(&self.dat[off + r], &val);
            }
            l >>= 1;
            r >>= 1;
        }
        val
    }

    /// 矩形の中の点を、x のセグ木を辿りながら「完全に含まれるノードの y 区間」に分けて `f` に渡す。
    fn visit(&self, lx: XY, rx: XY, ly: XY, ry: XY, f: &mut impl FnMut(usize, usize, usize)) {
        let (lo, hi) = (self.xtoi(lx), self.xtoi(rx));
        let a = self.all_y.partition_point(|y| *y < ly);
        let b = self.all_y.partition_point(|y| *y < ry);
        let mut st = vec![(1usize, 0usize, self.size, a, b)];
        while let Some((v, l, r, a, b)) = st.pop() {
            if a >= b || hi <= l || r <= lo {
                continue;
            }
            if lo <= l && r <= hi {
                f(v, a, b);
                continue;
            }
            let (la, lb) = (self.left_count(v, a), self.left_count(v, b));
            let m = (l + r) / 2;
            st.push((2 * v, l, m, la, lb));
            st.push((2 * v + 1, m, r, a - la, b - lb));
        }
    }

    /// [lx, rx) × [ly, ry) の積。
    pub fn prod(&self, lx: XY, rx: XY, ly: XY, ry: XY) -> M::S {
        let mut res = M::identity();
        self.visit(lx, rx, ly, ry, &mut |v, a, b| {
            res = M::binary_operation(&res, &self.prod_i(v, a, b))
        });
        res
    }

    /// 矩形の中の点の数。
    pub fn count(&self, lx: XY, rx: XY, ly: XY, ry: XY) -> usize {
        let mut res = 0;
        self.visit(lx, rx, ly, ry, &mut |_, a, b| res += b - a);
        res
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use ac_library::Max;

    #[test]
    fn matches_naive() {
        let mut s = 7654321u64;
        let mut next = |m: u64| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % m) as i64
        };
        for n in [0usize, 1, 2, 7, 80] {
            let xs: Vec<i64> = (0..n).map(|_| next(12) - 6).collect();
            let ys: Vec<i64> = (0..n).map(|_| next(12) - 6).collect();
            let mut vals: Vec<i64> = (0..n).map(|_| next(100)).collect();
            let mut t: Segtree2d<Max<i64>, i64> = Segtree2d::new(&xs, &ys, &vals);
            for _ in 0..500 {
                if n > 0 && next(3) == 0 {
                    let i = next(n as u64) as usize;
                    let v = next(100);
                    if next(2) == 0 {
                        t.set(i, v);
                        vals[i] = v;
                    } else {
                        t.multiply(i, v);
                        vals[i] = vals[i].max(v);
                    }
                }
                let (a, b, c, d) = (next(15) - 7, next(15) - 7, next(15) - 7, next(15) - 7);
                let (lx, rx, ly, ry) = (a.min(b), a.max(b), c.min(d), c.max(d));
                let inside: Vec<usize> = (0..n)
                    .filter(|&i| lx <= xs[i] && xs[i] < rx && ly <= ys[i] && ys[i] < ry)
                    .collect();
                assert_eq!(
                    t.prod(lx, rx, ly, ry),
                    inside.iter().map(|&i| vals[i]).max().unwrap_or(i64::MIN)
                );
                assert_eq!(t.count(lx, rx, ly, ry), inside.len());
            }
        }
    }
}
