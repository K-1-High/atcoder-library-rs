//! 移植元: https://maspypy.github.io/library/ds/cumsum_2d.hpp

use crate::alg::group::Group;

// region: Cumsum2d requires=Group
/// 2次元累積和。可換群 `G`(和・xor・ModInt など)で、書き換えの無いグリッドの
/// 矩形 [x1, x2) × [y1, y2) の和を O(1) で答える。i64 の和だけならスニペット `prefixsum2d` で足りる。
/// 先頭に単位元の行と列を足した (H+1) × (W+1) で持つ(C++ は H × W で端を場合分け)。
pub struct Cumsum2d<G: Group> {
    h: usize,
    w: usize,
    dat: Vec<G::S>,
}

impl<G: Group> Cumsum2d<G> {
    pub fn new(h: usize, w: usize, f: impl Fn(usize, usize) -> G::S) -> Self {
        let w1 = w + 1;
        let mut dat = vec![G::identity(); (h + 1) * w1];
        for x in 0..h {
            for y in 0..w {
                // S[x+1][y+1] = S[x][y+1] + S[x+1][y] - S[x][y] + a[x][y]
                let s = G::binary_operation(&dat[x * w1 + y + 1], &dat[(x + 1) * w1 + y]);
                let s = G::binary_operation(&s, &G::inverse(&dat[x * w1 + y]));
                dat[(x + 1) * w1 + y + 1] = G::binary_operation(&s, &f(x, y));
            }
        }
        Cumsum2d { h, w, dat }
    }

    /// 2 次元いもす法。矩形 [x1, x2) × [y1, y2) に v を足す操作 `adds` をまとめて行い、
    /// 各マスの値(h × w)を返す。矩形加算をたくさん行ってから各マスを聞く問題で、
    /// 差分の 4 点を手で足さずに済む。O(HW + 操作数)
    pub fn rect_add_grid(h: usize, w: usize, adds: &[(usize, usize, usize, usize, G::S)]) -> Vec<Vec<G::S>> {
        let mut d = vec![vec![G::identity(); w + 1]; h + 1];
        for (x1, x2, y1, y2, v) in adds {
            assert!(x1 <= x2 && *x2 <= h && y1 <= y2 && *y2 <= w);
            let neg = G::inverse(v);
            for (x, y, s) in [(*x1, *y1, v), (*x1, *y2, &neg), (*x2, *y1, &neg), (*x2, *y2, v)] {
                d[x][y] = G::binary_operation(&d[x][y], s);
            }
        }
        // 差分の 2 次元累積和がそのまま各マスの値になる
        let c = Self::from_grid(&d);
        (0..h).map(|x| (0..w).map(|y| c.prefix_sum(x + 1, y + 1)).collect()).collect()
    }

    pub fn from_grid(a: &[Vec<G::S>]) -> Self {
        let w = a.first().map_or(0, |r| r.len());
        Self::new(a.len(), w, |x, y| a[x][y].clone())
    }

    /// [0, x) × [0, y) の和。
    pub fn prefix_sum(&self, x: usize, y: usize) -> G::S {
        self.dat[x * (self.w + 1) + y].clone()
    }

    /// [x1, x2) × [y1, y2) の和。
    pub fn sum(&self, x1: usize, x2: usize, y1: usize, y2: usize) -> G::S {
        assert!(x1 <= x2 && x2 <= self.h && y1 <= y2 && y2 <= self.w);
        let pos = G::binary_operation(&self.prefix_sum(x2, y2), &self.prefix_sum(x1, y1));
        let neg = G::binary_operation(&self.prefix_sum(x1, y2), &self.prefix_sum(x2, y1));
        G::binary_operation(&pos, &G::inverse(&neg))
    }

    /// 範囲がはみ出してもよい版。グリッドの外は単位元として数える。
    pub fn sum_clamped(&self, x1: i64, x2: i64, y1: i64, y2: i64) -> G::S {
        let cx = |v: i64| v.clamp(0, self.h as i64) as usize;
        let cy = |v: i64| v.clamp(0, self.w as i64) as usize;
        let (x1, x2, y1, y2) = (cx(x1), cx(x2), cy(y1), cy(y2));
        if x1 >= x2 || y1 >= y2 {
            return G::identity();
        }
        self.sum(x1, x2, y1, y2)
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use ac_library::Additive;

    #[test]
    fn rect_add_grid_matches_naive() {
        let mut s = 1357u64;
        let mut next = |m: u64| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % m) as usize
        };
        for (h, w) in [(0, 0), (1, 1), (4, 6), (7, 3)] {
            let mut adds = vec![];
            let mut a = vec![vec![0i64; w]; h];
            for _ in 0..30 {
                let (p, q) = (next(h as u64 + 1), next(h as u64 + 1));
                let (r, t) = (next(w as u64 + 1), next(w as u64 + 1));
                let v = next(21) as i64 - 10;
                adds.push((p.min(q), p.max(q), r.min(t), r.max(t), v));
                for x in p.min(q)..p.max(q) {
                    for y in r.min(t)..r.max(t) {
                        a[x][y] += v;
                    }
                }
            }
            assert_eq!(Cumsum2d::<Additive<i64>>::rect_add_grid(h, w, &adds), a);
        }
    }

    #[test]
    fn matches_naive() {
        let mut s = 2468u64;
        let mut next = |m: u64| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % m) as i64
        };
        for (h, w) in [(0, 0), (1, 1), (3, 7), (8, 5)] {
            let a: Vec<Vec<i64>> = (0..h).map(|_| (0..w).map(|_| next(21) - 10).collect()).collect();
            let c: Cumsum2d<Additive<i64>> = Cumsum2d::from_grid(&a);
            let naive = |x1: i64, x2: i64, y1: i64, y2: i64| -> i64 {
                (x1.max(0)..x2.min(h as i64))
                    .flat_map(|x| (y1.max(0)..y2.min(w as i64)).map(move |y| (x, y)))
                    .map(|(x, y)| a[x as usize][y as usize])
                    .sum()
            };
            for _ in 0..300 {
                let (p, q) = (next(h as u64 + 1), next(h as u64 + 1));
                let (r, t) = (next(w as u64 + 1), next(w as u64 + 1));
                let (x1, x2, y1, y2) = (p.min(q), p.max(q), r.min(t), r.max(t));
                assert_eq!(
                    c.sum(x1 as usize, x2 as usize, y1 as usize, y2 as usize),
                    naive(x1, x2, y1, y2)
                );
                let (x1, x2, y1, y2) = (next(14) - 3, next(14) - 3, next(14) - 3, next(14) - 3);
                assert_eq!(c.sum_clamped(x1, x2, y1, y2), naive(x1, x2, y1, y2));
            }
        }
    }
}
