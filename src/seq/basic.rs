//! 移植元: https://maspypy.github.io/library/seq/longest_increasing_subsequence.hpp
//! https://maspypy.github.io/library/seq/inversion.hpp
//! https://maspypy.github.io/library/seq/find_linear_rec.hpp

use crate::ds::mo::{Mo, MoOp};
use ac_library::{FenwickTree, Modulus, Monoid, Segtree, StaticModInt};

// region: Lis
/// 最長増加部分列の添字(STRICT = true なら狭義増加、false なら広義)。O(n log n)。
/// `rank[i]` = a[i] で終わる増加部分列の最長の長さ、も返す。
pub fn lis<T: Ord + Copy, const STRICT: bool>(a: &[T]) -> (Vec<usize>, Vec<usize>) {
    let n = a.len();
    let mut dp: Vec<T> = vec![];
    let mut rank = vec![0; n];
    for i in 0..n {
        let j = if STRICT {
            dp.partition_point(|&x| x < a[i])
        } else {
            dp.partition_point(|&x| x <= a[i])
        };
        if j == dp.len() {
            dp.push(a[i]);
        } else {
            dp[j] = a[i];
        }
        rank[i] = j + 1;
    }
    // 後ろから、長さが 1 ずつ減って値の条件を満たす添字を拾う
    let mut idx = vec![];
    let mut need = dp.len();
    let mut last: Option<T> = None;
    for i in (0..n).rev() {
        let ok = last.is_none_or(|l| if STRICT { a[i] < l } else { a[i] <= l });
        if need > 0 && rank[i] == need && ok {
            idx.push(i);
            last = Some(a[i]);
            need -= 1;
        }
    }
    idx.reverse();
    (idx, rank)
}
// endregion

// region: Inversion requires=Mo
/// 転倒数(i < j かつ a[i] > a[j] の組の数)。座標圧縮 + Fenwick 木で O(n log n)。
pub fn inversion<T: Ord + Copy>(a: &[T]) -> usize {
    let mut ks: Vec<T> = a.to_vec();
    ks.sort_unstable();
    ks.dedup();
    let mut bit = vec![0u64; ks.len() + 1];
    let mut res = 0;
    for (seen, &x) in a.iter().enumerate() {
        let k = ks.binary_search(&x).unwrap() + 1;
        // x 以下ですでに見た個数
        let (mut i, mut le) = (k, 0);
        while i > 0 {
            le += bit[i];
            i &= i - 1;
        }
        res += seen as u64 - le;
        let mut i = k;
        while i < bit.len() {
            bit[i] += 1;
            i += i & i.wrapping_neg();
        }
    }
    res as usize
}

/// 静的な列の区間転倒数クエリ。queries の (l, r) は半開区間 [l, r) で、a[l..r) の転倒数を順に返す。
/// Mo の伸び縮みで Fenwick 木を更新するので O(N √Q log N)(Library Checker の N, Q = 1e5 なら間に合う)。
pub fn range_inversions<T: Ord + Copy>(a: &[T], queries: &[(usize, usize)]) -> Vec<usize> {
    let mut ks: Vec<T> = a.to_vec();
    ks.sort_unstable();
    ks.dedup();
    let v: Vec<usize> = a.iter().map(|x| ks.binary_search(x).unwrap()).collect();
    let mut mo = Mo::new();
    for &(l, r) in queries {
        mo.add(l, r);
    }
    let mut bit = FenwickTree::new(ks.len(), 0i64);
    // len = 窓の要素数、cur = 窓の転倒数
    let (mut len, mut cur) = (0i64, 0i64);
    let mut ans = vec![0; queries.len()];
    mo.calc(|op| match op {
        // 追加は「窓の中で自分と転倒を作る個数」を足し、削除は先に自分を抜いてから同じ個数を引く
        MoOp::AddLeft(i) => {
            cur += bit.sum(0..v[i]);
            bit.add(v[i], 1);
            len += 1;
        }
        MoOp::AddRight(i) => {
            cur += len - bit.sum(0..v[i] + 1);
            bit.add(v[i], 1);
            len += 1;
        }
        MoOp::RemoveLeft(i) => {
            bit.add(v[i], -1);
            len -= 1;
            cur -= bit.sum(0..v[i]);
        }
        MoOp::RemoveRight(i) => {
            bit.add(v[i], -1);
            len -= 1;
            cur -= len - bit.sum(0..v[i] + 1);
        }
        MoOp::Query(q) => ans[q] = cur as usize,
    });
    ans
}
// endregion

// region: BerlekampMassey
/// 数列 a を生成する最短の線形漸化式 c(c[0] = 1、a[i] + c[1] a[i-1] + ... + c[d] a[i-d] = 0)。
/// Berlekamp-Massey 法 O(n^2)。C++ は half-GCD で O(n log^2 n)。2d 項あれば d 次の漸化式が求まる。
pub fn berlekamp_massey<M: Modulus>(a: &[StaticModInt<M>]) -> Vec<StaticModInt<M>> {
    let zero = StaticModInt::new(0);
    let (mut b, mut c) = (vec![StaticModInt::new(1)], vec![StaticModInt::new(1)]);
    let (mut l, mut m, mut p) = (0, 1, StaticModInt::<M>::new(1));
    for i in 0..a.len() {
        let mut d = a[i];
        for j in 1..=l {
            d += c[j] * a[i - j];
        }
        if d == zero {
            m += 1;
            continue;
        }
        let tmp = c.clone();
        let q = d / p;
        if c.len() < b.len() + m {
            c.resize(b.len() + m, zero);
        }
        for j in 0..b.len() {
            c[j + m] -= q * b[j];
        }
        if 2 * l <= i {
            b = tmp;
            l = i + 1 - l;
            m = 1;
            p = d;
        } else {
            m += 1;
        }
    }
    c.truncate(l + 1);
    c
}
// endregion

// region: LisSeg
// (価値の和の最大, それを取る添字)。同点なら LEX_MIN で添字の小さいほう、そうでなければ大きいほうを残す
pub struct MaxIdx<const LEX_MIN: bool>;
impl<const LEX_MIN: bool> Monoid for MaxIdx<LEX_MIN> {
    type S = (i64, Option<usize>);
    fn identity() -> Self::S {
        (0, None)
    }
    fn binary_operation(l: &Self::S, r: &Self::S) -> Self::S {
        let tie = if LEX_MIN { l.1 < r.1 } else { l.1 > r.1 };
        if l.0 > r.0 || (l.0 == r.0 && tie) { *l } else { *r }
    }
}

// a: 列、w: 各要素の価値（長さなら全部 1）
// STRICT: 狭義増加か、LEX_MIN: 復元を添字の辞書順最小にするか
// 戻り値: (価値の和の最大, 選んだ添字の列)
pub fn lis_seg<T: Ord, const STRICT: bool, const LEX_MIN: bool>(a: &[T], w: &[i64]) -> (i64, Vec<usize>) {
    let n = a.len();
    let mut vals: Vec<&T> = a.iter().collect();
    vals.sort();
    vals.dedup();
    let mut seg = Segtree::<MaxIdx<LEX_MIN>>::new(vals.len());
    // next[i]: i の次に選ぶ添字（なければ None）
    let mut next = vec![None; n];
    for i in (0..n).rev() {
        let r = vals.binary_search(&&a[i]).unwrap();
        let outer = seg.prod(if STRICT { r + 1 } else { r }..);
        next[i] = outer.1;
        let me = (outer.0 + w[i], Some(i));
        seg.set(r, MaxIdx::<LEX_MIN>::binary_operation(&seg.get(r), &me));
    }
    let (best, mut cur) = seg.all_prod();
    let mut ids = vec![];
    while let Some(i) = cur {
        ids.push(i);
        cur = next[i];
    }
    (best, ids)
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;
    use ac_library::ModInt998244353 as Mint;

    #[test]
    fn range_inversions_naive() {
        for _ in 0..200 {
            let n = 1 + rng(15) as usize;
            let a: Vec<u32> = (0..n).map(|_| rng(5) as u32).collect();
            let qs: Vec<(usize, usize)> = (0..20)
                .map(|_| {
                    let l = rng(n as u64 + 1) as usize;
                    (l, l + rng((n - l) as u64 + 1) as usize)
                })
                .collect();
            let want: Vec<usize> = qs.iter().map(|&(l, r)| inversion(&a[l..r])).collect();
            assert_eq!(range_inversions(&a, &qs), want);
        }
    }

    #[test]
    fn naive() {
        for _ in 0..300 {
            let n = rng(10) as usize;
            let a: Vec<u32> = (0..n).map(|_| rng(5) as u32).collect();
            for strict in [true, false] {
                let (idx, rank) = if strict {
                    lis::<_, true>(&a)
                } else {
                    lis::<_, false>(&a)
                };
                let inc = |i: usize, j: usize| if strict { a[i] < a[j] } else { a[i] <= a[j] };
                let best = (0..1u32 << n)
                    .filter(|&m| {
                        let v: Vec<usize> = (0..n).filter(|&i| m & (1 << i) != 0).collect();
                        v.windows(2).all(|w| inc(w[0], w[1]))
                    })
                    .map(|m| m.count_ones() as usize)
                    .max()
                    .unwrap();
                assert_eq!(idx.len(), best);
                assert!(idx.windows(2).all(|w| w[0] < w[1] && inc(w[0], w[1])));
                assert_eq!(rank.iter().max().copied().unwrap_or(0), best);
            }
            let inv = (0..n)
                .flat_map(|i| (i + 1..n).map(move |j| (i, j)))
                .filter(|&(i, j)| a[i] > a[j])
                .count();
            assert_eq!(inversion(&a), inv);
        }
        for _ in 0..50 {
            let d = 1 + rng(5) as usize;
            let c: Vec<Mint> = (0..d).map(|_| Mint::new(rng(100))).collect();
            let mut a: Vec<Mint> = (0..d).map(|_| Mint::new(rng(100))).collect();
            for i in d..3 * d {
                let x = (0..d).map(|j| c[j] * a[i - 1 - j]).sum::<Mint>();
                a.push(x);
            }
            let r = berlekamp_massey(&a);
            assert!(r.len() <= d + 1);
            for i in r.len() - 1..a.len() {
                let s: Mint = (0..r.len()).map(|j| r[j] * a[i - j]).sum();
                assert_eq!(s, Mint::new(0));
            }
        }
    }

    #[test]
    fn lis_seg_naive() {
        for _ in 0..3000 {
            let n = rng(9) as usize;
            let a: Vec<i64> = (0..n).map(|_| rng(5) as i64).collect();
            let w: Vec<i64> = (0..n)
                .map(|_| if rng(2) == 0 { 1 } else { rng(4) as i64 + 1 })
                .collect();
            for strict in [true, false] {
                // 全部分列の総当たり: (価値の和の最大, 辞書順最小の添字列, 辞書順最大の添字列)
                let mut cand: Vec<(i64, Vec<usize>)> = vec![];
                for m in 0..1u32 << n {
                    let v: Vec<usize> = (0..n).filter(|&i| m & (1 << i) != 0).collect();
                    if v.windows(2)
                        .all(|p| if strict { a[p[0]] < a[p[1]] } else { a[p[0]] <= a[p[1]] })
                    {
                        cand.push((v.iter().map(|&i| w[i]).sum(), v));
                    }
                }
                let best = cand.iter().map(|c| c.0).max().unwrap();
                let opt: Vec<&Vec<usize>> = cand.iter().filter(|c| c.0 == best).map(|c| &c.1).collect();
                let (mn, mx) = (opt.iter().min().unwrap(), opt.iter().max().unwrap());
                let (r1, r2) = if strict {
                    (lis_seg::<_, true, true>(&a, &w), lis_seg::<_, true, false>(&a, &w))
                } else {
                    (lis_seg::<_, false, true>(&a, &w), lis_seg::<_, false, false>(&a, &w))
                };
                assert_eq!(r1, (best, (*mn).clone()), "{a:?} {w:?} {strict}");
                assert_eq!(r2, (best, (*mx).clone()), "{a:?} {w:?} {strict}");
            }
        }
    }
}
