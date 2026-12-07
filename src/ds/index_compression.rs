//! 移植元: https://maspypy.github.io/library/ds/index_compression.hpp

// region: IndexCompression
/// 座標圧縮。値の列を 0 始まりの番号の列に置き換え、値と番号を行き来する。
/// `same`: 同じ値は同じ番号(`[2, 3, 2]` → `[0, 1, 0]`)。
/// `distinct`: 同じ値でも別の番号、同じ値どうしは元の位置順(`[2, 2, 3]` → `[0, 1, 2]`)。
/// C++ の値の範囲が小さいとき用の SMALL 版(計数ソート)は移植していない。
pub struct IndexCompression<T> {
    dat: Vec<T>,
}

impl<T: Ord + Clone> IndexCompression<T> {
    /// (圧縮器, 各要素の番号)。同じ値は同じ番号。
    pub fn same(xs: &[T]) -> (Self, Vec<usize>) {
        let mut dat = xs.to_vec();
        dat.sort();
        dat.dedup();
        let c = IndexCompression { dat };
        let idx = xs.iter().map(|x| c.val_to_idx(x)).collect();
        (c, idx)
    }

    /// (圧縮器, 各要素の番号)。値が同じでも番号は別(元の位置が前の方が小さい)。
    pub fn distinct(xs: &[T]) -> (Self, Vec<usize>) {
        let mut ord: Vec<usize> = (0..xs.len()).collect();
        ord.sort_by(|&i, &j| xs[i].cmp(&xs[j]).then(i.cmp(&j)));
        let mut idx = vec![0; xs.len()];
        for (k, &i) in ord.iter().enumerate() {
            idx[i] = k;
        }
        (
            IndexCompression {
                dat: ord.iter().map(|&i| xs[i].clone()).collect(),
            },
            idx,
        )
    }

    /// 番号の種類数(`distinct` なら要素数)。
    pub fn len(&self) -> usize {
        self.dat.len()
    }

    pub fn is_empty(&self) -> bool {
        self.dat.is_empty()
    }

    /// x 以上で最小の値の番号(lower_bound)。x が列に無くても使える。
    pub fn val_to_idx(&self, x: &T) -> usize {
        self.dat.partition_point(|v| v < x)
    }

    /// x 以下の値の個数(upper_bound)。閉区間 [lo, hi] の個数は `upper(hi) - val_to_idx(lo)`。
    pub fn upper(&self, x: &T) -> usize {
        self.dat.partition_point(|v| v <= x)
    }

    pub fn idx_to_val(&self, i: usize) -> &T {
        &self.dat[i]
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_naive() {
        let mut s = 777u64;
        let mut next = |m: u64| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % m) as i64
        };
        for n in [0usize, 1, 5, 50] {
            let xs: Vec<i64> = (0..n).map(|_| next(20) - 10).collect();
            let (c, idx) = IndexCompression::same(&xs);
            let mut uniq = xs.clone();
            uniq.sort();
            uniq.dedup();
            for (i, x) in xs.iter().enumerate() {
                assert_eq!(idx[i], uniq.iter().filter(|&&u| u < *x).count());
                assert_eq!(c.idx_to_val(idx[i]), x);
            }
            for q in -12..12 {
                assert_eq!(c.val_to_idx(&q), uniq.iter().filter(|&&u| u < q).count());
                assert_eq!(c.upper(&q), uniq.iter().filter(|&&u| u <= q).count());
            }

            let (d, idx) = IndexCompression::distinct(&xs);
            assert_eq!(d.len(), n);
            let mut seen: Vec<usize> = idx.clone();
            seen.sort();
            assert_eq!(seen, (0..n).collect::<Vec<_>>());
            for i in 0..n {
                assert_eq!(d.idx_to_val(idx[i]), &xs[i]);
                for j in 0..n {
                    assert_eq!(idx[i] < idx[j], (xs[i], i) < (xs[j], j));
                }
            }
        }
    }
}
