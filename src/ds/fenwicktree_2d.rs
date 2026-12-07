//! 移植元: https://maspypy.github.io/library/ds/fenwicktree/fenwicktree_2d.hpp

use crate::alg::group::Group;

// region: FenwickTree2d requires=Group
/// 2次元 Fenwick 木(オフライン)。値を足しうる点 (x, y) を先に全部渡して作り、
/// その点への加算と、矩形 [lx, rx) × [ly, ry) の和を O(log^2 n) で行う。
/// x の Fenwick の各ノードに、そこへ入る点の y をソートして並べ、その上の Fenwick を持つ。
/// メモリは O(n log n)。`G` は可換群(和・xor など)。C++ の SMALL_X 版は移植していない。
pub struct FenwickTree2d<G: Group, XY> {
    key_x: Vec<XY>,
    indptr: Vec<usize>,
    key_y: Vec<XY>,
    dat: Vec<G::S>,
}

fn nxt(i: usize) -> usize {
    i | (i + 1)
}

/// Fenwick で1つ前の区間の末尾(-1 まで下がる)。
fn prv(i: isize) -> isize {
    (i & (i + 1)) - 1
}

impl<G: Group, XY: Ord + Copy> FenwickTree2d<G, XY> {
    /// 点 (xs[i], ys[i]) に初期値 wt[i] を置く。同じ点が複数あれば足す。
    pub fn new(xs: &[XY], ys: &[XY], wt: &[G::S]) -> Self {
        assert!(xs.len() == ys.len() && ys.len() == wt.len());
        let mut key_x = xs.to_vec();
        key_x.sort();
        key_x.dedup();
        let n = key_x.len();
        let mut ord: Vec<usize> = (0..xs.len()).collect();
        ord.sort_by_key(|&i| ys[i]);
        let ix: Vec<usize> = ord.iter().map(|&i| key_x.partition_point(|k| *k < xs[i])).collect();

        // C++ の -infty-1 番兵の代わりに None
        let mut last_y: Vec<Option<XY>> = vec![None; n];
        let mut indptr = vec![0; n + 1];
        for (k, &i) in ord.iter().enumerate() {
            let mut p = ix[k];
            while p < n && last_y[p] != Some(ys[i]) {
                last_y[p] = Some(ys[i]);
                indptr[p + 1] += 1;
                p = nxt(p);
            }
        }
        for p in 0..n {
            indptr[p + 1] += indptr[p];
        }
        let mut key_y: Vec<Option<XY>> = vec![None; indptr[n]];
        let mut dat = vec![G::identity(); indptr[n]];
        last_y.iter_mut().for_each(|v| *v = None);
        let mut prog = indptr.clone();
        for (k, &i) in ord.iter().enumerate() {
            let mut p = ix[k];
            while p < n {
                if last_y[p] != Some(ys[i]) {
                    last_y[p] = Some(ys[i]);
                    key_y[prog[p]] = Some(ys[i]);
                    dat[prog[p]] = wt[i].clone();
                    prog[p] += 1;
                } else {
                    dat[prog[p] - 1] = G::binary_operation(&dat[prog[p] - 1], &wt[i]);
                }
                p = nxt(p);
            }
        }
        // 各ノードの y 列の上で Fenwick を作る
        for p in 0..n {
            let (off, m) = (indptr[p], indptr[p + 1] - indptr[p]);
            for j in 0..m.saturating_sub(1) {
                let k = nxt(j);
                if k < m {
                    dat[off + k] = G::binary_operation(&dat[off + k], &dat[off + j]);
                }
            }
        }
        FenwickTree2d {
            key_x,
            indptr,
            key_y: key_y.into_iter().map(Option::unwrap).collect(),
            dat,
        }
    }

    fn xtoi(&self, x: XY) -> usize {
        self.key_x.partition_point(|k| *k < x)
    }

    fn ytoi(&self, p: usize, y: XY) -> usize {
        self.key_y[self.indptr[p]..self.indptr[p + 1]].partition_point(|k| *k < y)
    }

    /// 点 (x, y) に val を足す。(x, y) は作るときに渡した点であること。
    pub fn add(&mut self, x: XY, y: XY, val: G::S) {
        let mut p = self.xtoi(x);
        assert!(self.key_x.get(p) == Some(&x), "登録していない x");
        while p < self.key_x.len() {
            let (off, m) = (self.indptr[p], self.indptr[p + 1] - self.indptr[p]);
            let mut j = self.ytoi(p, y);
            while j < m {
                self.dat[off + j] = G::binary_operation(&self.dat[off + j], &val);
                j = nxt(j);
            }
            p = nxt(p);
        }
    }

    /// x のノード p の y 列で [ly, ry) の和。
    fn prod_i(&self, p: usize, ly: XY, ry: XY) -> G::S {
        let off = self.indptr[p];
        let (mut l, mut r) = (self.ytoi(p, ly) as isize - 1, self.ytoi(p, ry) as isize - 1);
        let (mut pos, mut neg) = (G::identity(), G::identity());
        while l < r {
            pos = G::binary_operation(&pos, &self.dat[off + r as usize]);
            r = prv(r);
        }
        while r < l {
            neg = G::binary_operation(&neg, &self.dat[off + l as usize]);
            l = prv(l);
        }
        G::binary_operation(&pos, &G::inverse(&neg))
    }

    /// [lx, rx) × [ly, ry) の和。
    pub fn sum(&self, lx: XY, rx: XY, ly: XY, ry: XY) -> G::S {
        let (mut l, mut r) = (self.xtoi(lx) as isize - 1, self.xtoi(rx) as isize - 1);
        let (mut pos, mut neg) = (G::identity(), G::identity());
        while l < r {
            pos = G::binary_operation(&pos, &self.prod_i(r as usize, ly, ry));
            r = prv(r);
        }
        while r < l {
            neg = G::binary_operation(&neg, &self.prod_i(l as usize, ly, ry));
            l = prv(l);
        }
        G::binary_operation(&pos, &G::inverse(&neg))
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use ac_library::Additive;

    #[test]
    fn matches_naive() {
        let mut s = 1234567u64;
        let mut next = |m: u64| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % m) as i64
        };
        for n in [0usize, 1, 5, 60] {
            let xs: Vec<i64> = (0..n).map(|_| next(15) - 7).collect();
            let ys: Vec<i64> = (0..n).map(|_| next(15) - 7).collect();
            let mut wt: Vec<i64> = (0..n).map(|_| next(10)).collect();
            let mut f: FenwickTree2d<Additive<i64>, i64> = FenwickTree2d::new(&xs, &ys, &wt);
            for _ in 0..500 {
                if n > 0 && next(3) == 0 {
                    let i = next(n as u64) as usize;
                    let v = next(10) - 5;
                    f.add(xs[i], ys[i], v);
                    wt[i] += v;
                }
                let (a, b, c, d) = (next(19) - 9, next(19) - 9, next(19) - 9, next(19) - 9);
                let (lx, rx, ly, ry) = (a.min(b), a.max(b), c.min(d), c.max(d));
                let want: i64 = (0..n)
                    .filter(|&i| lx <= xs[i] && xs[i] < rx && ly <= ys[i] && ys[i] < ry)
                    .map(|i| wt[i])
                    .sum();
                assert_eq!(f.sum(lx, rx, ly, ry), want);
            }
        }
    }
}
