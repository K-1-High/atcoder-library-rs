//! maspypy の `alg/acted_monoid/` の移植。どれも `ac_library::MapMonoid` を実装しているので
//! `LazySegtree` や `Rbst`・`SplayTree` にそのまま使える。
//!
//! ACL の `mapping` は区間の長さを受け取らないので、長さが要る作用(和への加算・代入など)は
//! 値の側に個数を持たせる(`(個数, 和)` の `AddPair`、`CntSumMax` など)。要素は個数 1 で載せる。
//! 空区間を表す番兵は、相手のモノイドに合わせて `Option`(このリポジトリのモノイド)か
//! 型の最小値・最大値(ACL の `Max`・`Min`)のどちらかになる。

use crate::alg::monoid::{AddArray, AddPair, MaxIdx, MinIdx, MinMax, MinMinCnt};
use ac_library::{Additive, MapMonoid, Max, Min, Monoid};
use std::convert::Infallible;
use std::marker::PhantomData;
use std::ops::{Add, Mul};

// region: ActedCntSum requires=AddPair
/// (個数, 和) に「全部に a を足す」。移植元: cntsum_add.hpp, sum_add.hpp
pub struct CntSumAdd<E>(Infallible, PhantomData<fn() -> E>);
impl<E: Copy + Default + Add<Output = E> + Mul<Output = E>> MapMonoid for CntSumAdd<E> {
    type M = AddPair<E>;
    type F = E;
    fn identity_map() -> E {
        E::default()
    }
    fn mapping(f: &E, x: &(E, E)) -> (E, E) {
        (x.0, x.1 + x.0 * *f)
    }
    fn composition(f: &E, g: &E) -> E {
        *f + *g
    }
}

/// (個数, 和) に「全部を a x + b にする」。作用は (a, b)。移植元: cntsum_affine.hpp, sum_affine.hpp
pub struct CntSumAffine<E>(Infallible, PhantomData<fn() -> E>);
impl<E: Copy + Default + Add<Output = E> + Mul<Output = E> + From<u8>> MapMonoid for CntSumAffine<E> {
    type M = AddPair<E>;
    type F = (E, E);
    fn identity_map() -> (E, E) {
        (E::from(1), E::from(0))
    }
    fn mapping(f: &(E, E), x: &(E, E)) -> (E, E) {
        (x.0, x.1 * f.0 + x.0 * f.1)
    }
    // g のあとで f
    fn composition(f: &(E, E), g: &(E, E)) -> (E, E) {
        (g.0 * f.0, g.1 * f.0 + f.1)
    }
}

/// (個数, 和) に「全部を a にする」。作用は `Some(a)`、何もしないのが `None`。移植元: sum_assign.hpp
pub struct CntSumAssign<E>(Infallible, PhantomData<fn() -> E>);
impl<E: Copy + Default + Add<Output = E> + Mul<Output = E>> MapMonoid for CntSumAssign<E> {
    type M = AddPair<E>;
    type F = Option<E>;
    fn identity_map() -> Option<E> {
        None
    }
    fn mapping(f: &Option<E>, x: &(E, E)) -> (E, E) {
        match f {
            Some(a) => (x.0, x.0 * *a),
            None => *x,
        }
    }
    fn composition(f: &Option<E>, g: &Option<E>) -> Option<E> {
        f.or(*g)
    }
}

/// 和に「全部を a 倍する」(長さは要らない)。移植元: sum_mul.hpp
pub struct SumMul<E>(Infallible, PhantomData<fn() -> E>);
impl<E: Copy + Mul<Output = E> + From<u8>> MapMonoid for SumMul<E>
where
    Additive<E>: Monoid<S = E>,
{
    type M = Additive<E>;
    type F = E;
    fn identity_map() -> E {
        E::from(1)
    }
    fn mapping(f: &E, x: &E) -> E {
        *x * *f
    }
    fn composition(f: &E, g: &E) -> E {
        *f * *g
    }
}
// endregion

// region: ActedMinMax
macro_rules! acted_extremum {
    ($add:ident, $assign:ident, $same:ident, $other:ident, $m:ident, $am:ident, $same_op:ident, $other_op:ident, $doc:literal) => {
        #[doc = concat!("区間", $doc, "に「全部に a を足す」。空区間(単位元)はそのまま。")]
        pub struct $add<E>(Infallible, PhantomData<fn() -> E>);
        impl<E: Copy + PartialEq + Default + Add<Output = E>> MapMonoid for $add<E>
        where
            $m<E>: Monoid<S = E>,
        {
            type M = $m<E>;
            type F = E;
            fn identity_map() -> E {
                E::default()
            }
            fn mapping(f: &E, x: &E) -> E {
                if *x == <$m<E> as Monoid>::identity() {
                    *x
                } else {
                    *x + *f
                }
            }
            fn composition(f: &E, g: &E) -> E {
                *f + *g
            }
        }

        #[doc = concat!("区間", $doc, "に「全部を a にする」。作用は `Some(a)`。")]
        pub struct $assign<E>(Infallible, PhantomData<fn() -> E>);
        impl<E: Copy + PartialEq> MapMonoid for $assign<E>
        where
            $m<E>: Monoid<S = E>,
        {
            type M = $m<E>;
            type F = Option<E>;
            fn identity_map() -> Option<E> {
                None
            }
            fn mapping(f: &Option<E>, x: &E) -> E {
                // 空区間に代入しても空のまま
                match f {
                    Some(a) if *x != <$m<E> as Monoid>::identity() => *a,
                    _ => *x,
                }
            }
            fn composition(f: &Option<E>, g: &Option<E>) -> Option<E> {
                f.or(*g)
            }
        }

        #[doc = concat!("区間", $doc, "に、同じ向きの chmax / chmin(`", stringify!($same_op), "(x, a)`)。")]
        pub struct $same<E>(Infallible, PhantomData<fn() -> E>);
        impl<E: Copy + Ord> MapMonoid for $same<E>
        where
            $m<E>: Monoid<S = E>,
        {
            type M = $m<E>;
            type F = E;
            fn identity_map() -> E {
                <$m<E> as Monoid>::identity()
            }
            fn mapping(f: &E, x: &E) -> E {
                (*x).$same_op(*f)
            }
            fn composition(f: &E, g: &E) -> E {
                (*f).$same_op(*g)
            }
        }

        #[doc = concat!("区間", $doc, "に、逆向きの chmin / chmax(`", stringify!($other_op), "(x, a)`)。空区間(単位元)はそのまま。")]
        pub struct $other<E>(Infallible, PhantomData<fn() -> E>);
        impl<E: Copy + Ord> MapMonoid for $other<E>
        where
            $m<E>: Monoid<S = E>,
            $am<E>: Monoid<S = E>,
        {
            type M = $m<E>;
            type F = E;
            fn identity_map() -> E {
                <$am<E> as Monoid>::identity()
            }
            fn mapping(f: &E, x: &E) -> E {
                if *x == <$m<E> as Monoid>::identity() {
                    *x
                } else {
                    (*x).$other_op(*f)
                }
            }
            fn composition(f: &E, g: &E) -> E {
                (*f).$other_op(*g)
            }
        }
    };
}
// 移植元: max_add, max_assign, max_max, max_min / min_add, min_assign, min_min, min_max
acted_extremum!(MaxAdd, MaxAssign, MaxChmax, MaxChmin, Max, Min, max, min, "最大値");
acted_extremum!(MinAdd, MinAssign, MinChmin, MinChmax, Min, Max, min, max, "最小値");
// endregion

// region: ActedIdx requires=MaxIdx,MinIdx,MinMax,MinMinCnt
/// (最大値, その位置) に「全部に a を足す」。移植元: maxidx_add.hpp
pub struct MaxIdxAdd<E, const TIE_IS_LEFT: bool>(Infallible, PhantomData<fn() -> E>);
impl<E: Copy + Ord + Default + Add<Output = E>, const TIE_IS_LEFT: bool> MapMonoid for MaxIdxAdd<E, TIE_IS_LEFT> {
    type M = MaxIdx<E, TIE_IS_LEFT>;
    type F = E;
    fn identity_map() -> E {
        E::default()
    }
    fn mapping(f: &E, x: &Option<(E, usize)>) -> Option<(E, usize)> {
        x.map(|(v, i)| (v + *f, i))
    }
    fn composition(f: &E, g: &E) -> E {
        *f + *g
    }
}

/// (最小値, その位置) に「全部に a を足す」。移植元: minidx_add.hpp
pub struct MinIdxAdd<E, const TIE_IS_LEFT: bool>(Infallible, PhantomData<fn() -> E>);
impl<E: Copy + Ord + Default + Add<Output = E>, const TIE_IS_LEFT: bool> MapMonoid for MinIdxAdd<E, TIE_IS_LEFT> {
    type M = MinIdx<E, TIE_IS_LEFT>;
    type F = E;
    fn identity_map() -> E {
        E::default()
    }
    fn mapping(f: &E, x: &Option<(E, usize)>) -> Option<(E, usize)> {
        x.map(|(v, i)| (v + *f, i))
    }
    fn composition(f: &E, g: &E) -> E {
        *f + *g
    }
}

/// (最小値, 最大値) に「全部に a を足す」。移植元: minmax_add.hpp
pub struct MinMaxAdd<E>(Infallible, PhantomData<fn() -> E>);
impl<E: Copy + Ord + Default + Add<Output = E>> MapMonoid for MinMaxAdd<E> {
    type M = MinMax<E>;
    type F = E;
    fn identity_map() -> E {
        E::default()
    }
    fn mapping(f: &E, x: &Option<(E, E)>) -> Option<(E, E)> {
        x.map(|(lo, hi)| (lo + *f, hi + *f))
    }
    fn composition(f: &E, g: &E) -> E {
        *f + *g
    }
}

/// (最小値, 最小値の個数) に「全部に a を足す」。0 の個数(覆われていない長さ)を数えるのに使う。移植元: minmincnt_add.hpp
pub struct MinMinCntAdd<E>(Infallible, PhantomData<fn() -> E>);
impl<E: Copy + Ord + Default + Add<Output = E>> MapMonoid for MinMinCntAdd<E> {
    type M = MinMinCnt<E>;
    type F = E;
    fn identity_map() -> E {
        E::default()
    }
    fn mapping(f: &E, x: &Option<(E, usize)>) -> Option<(E, usize)> {
        x.map(|(v, c)| (v + *f, c))
    }
    fn composition(f: &E, g: &E) -> E {
        *f + *g
    }
}
// endregion

// region: ActedPowerSums requires=AddArray
/// 0, 1, ..., K-1 乗和の配列に「全部を a にする」。各要素は `[1, x, x^2, ...]` で載せる。移植元: powersums_assign.hpp
pub struct PowerSumsAssign<T, const K: usize>(Infallible, PhantomData<fn() -> T>);
impl<T: Copy + Default + Add<Output = T> + Mul<Output = T> + From<u8>, const K: usize> MapMonoid
    for PowerSumsAssign<T, K>
{
    type M = AddArray<T, K>;
    type F = Option<T>;
    fn identity_map() -> Option<T> {
        None
    }
    fn mapping(f: &Option<T>, x: &[T; K]) -> [T; K] {
        let Some(a) = f else {
            return *x;
        };
        // x[0] が個数
        let mut y = *x;
        let mut pw = T::from(1);
        for v in y.iter_mut() {
            *v = x[0] * pw;
            pw = pw * *a;
        }
        y
    }
    fn composition(f: &Option<T>, g: &Option<T>) -> Option<T> {
        f.or(*g)
    }
}
// endregion

// region: ActedCntSumMax
/// (個数, 和, 最大値)。空区間の最大値は `None`。要素は `CntSumMax::from_element(x)` で載せる。
pub struct CntSumMax<E>(Infallible, PhantomData<fn() -> E>);
impl<E: Copy + From<u8>> CntSumMax<E> {
    pub fn from_element(x: E) -> (E, E, Option<E>) {
        (E::from(1), x, Some(x))
    }
}
impl<E: Copy + Ord + Default + Add<Output = E>> Monoid for CntSumMax<E> {
    type S = (E, E, Option<E>);
    fn identity() -> Self::S {
        (E::default(), E::default(), None)
    }
    fn binary_operation(a: &Self::S, b: &Self::S) -> Self::S {
        (a.0 + b.0, a.1 + b.1, [a.2, b.2].into_iter().flatten().max())
    }
}

/// (個数, 和, 最小値)。空区間の最小値は `None`。
pub struct CntSumMin<E>(Infallible, PhantomData<fn() -> E>);
impl<E: Copy + From<u8>> CntSumMin<E> {
    pub fn from_element(x: E) -> (E, E, Option<E>) {
        (E::from(1), x, Some(x))
    }
}
impl<E: Copy + Ord + Default + Add<Output = E>> Monoid for CntSumMin<E> {
    type S = (E, E, Option<E>);
    fn identity() -> Self::S {
        (E::default(), E::default(), None)
    }
    fn binary_operation(a: &Self::S, b: &Self::S) -> Self::S {
        (a.0 + b.0, a.1 + b.1, [a.2, b.2].into_iter().flatten().min())
    }
}

macro_rules! acted_cnt_sum_ext {
    ($add:ident, $assign:ident, $m:ident, $doc:literal) => {
        #[doc = concat!("(個数, 和, ", $doc, ") に「全部に a を足す」。")]
        pub struct $add<E>(Infallible, PhantomData<fn() -> E>);
        impl<E: Copy + Ord + Default + Add<Output = E> + Mul<Output = E>> MapMonoid for $add<E> {
            type M = $m<E>;
            type F = E;
            fn identity_map() -> E {
                E::default()
            }
            fn mapping(f: &E, x: &(E, E, Option<E>)) -> (E, E, Option<E>) {
                (x.0, x.1 + x.0 * *f, x.2.map(|v| v + *f))
            }
            fn composition(f: &E, g: &E) -> E {
                *f + *g
            }
        }

        #[doc = concat!("(個数, 和, ", $doc, ") に「全部を a にする」。作用は `Some(a)`。")]
        pub struct $assign<E>(Infallible, PhantomData<fn() -> E>);
        impl<E: Copy + Ord + Default + Add<Output = E> + Mul<Output = E>> MapMonoid for $assign<E> {
            type M = $m<E>;
            type F = Option<E>;
            fn identity_map() -> Option<E> {
                None
            }
            fn mapping(f: &Option<E>, x: &(E, E, Option<E>)) -> (E, E, Option<E>) {
                match f {
                    Some(a) => (x.0, x.0 * *a, x.2.map(|_| *a)),
                    None => *x,
                }
            }
            fn composition(f: &Option<E>, g: &Option<E>) -> Option<E> {
                f.or(*g)
            }
        }
    };
}
// 移植元: summax_add, summax_assign, summin_add, summin_assign
acted_cnt_sum_ext!(CntSumMaxAdd, CntSumMaxAssign, CntSumMax, "最大値");
acted_cnt_sum_ext!(CntSumMinAdd, CntSumMinAssign, CntSumMin, "最小値");
// endregion

// region: ActedMonoid requires=ActedCntSum,ActedMinMax,ActedIdx,ActedPowerSums,ActedCntSumMax
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;
    use ac_library::LazySegtree;
    use std::fmt::Debug;

    // 遅延セグ木と、要素ごとに mapping を当てる素朴な配列を比べる(作用の分配則・合成の向きの検査になる)
    fn check<F: MapMonoid>(leaf: impl Fn(usize) -> <F::M as Monoid>::S, act: impl Fn() -> F::F)
    where
        <F::M as Monoid>::S: Clone + PartialEq + Debug,
    {
        for _ in 0..30 {
            let n = 1 + rng(12) as usize;
            let mut a: Vec<<F::M as Monoid>::S> = (0..n).map(&leaf).collect();
            let mut seg: LazySegtree<F> = a.clone().into();
            for _ in 0..60 {
                let l = rng(n as u64 + 1) as usize;
                let r = l + rng((n - l) as u64 + 1) as usize;
                if rng(2) == 0 {
                    let f = act();
                    seg.apply_range(l..r, f.clone());
                    for x in a[l..r].iter_mut() {
                        *x = F::mapping(&f, x);
                    }
                } else {
                    let want = a[l..r].iter().fold(<F::M as Monoid>::identity(), |s, x| {
                        <F::M as Monoid>::binary_operation(&s, x)
                    });
                    assert_eq!(seg.prod(l..r), want);
                }
            }
        }
    }

    fn val() -> i64 {
        rng(21) as i64 - 10
    }

    #[test]
    fn all_acted_monoids() {
        check::<CntSumAdd<i64>>(|_| (1, val()), val);
        check::<CntSumAffine<i64>>(|_| (1, val()), || (rng(3) as i64 - 1, rng(5) as i64 - 2));
        check::<CntSumAssign<i64>>(|_| (1, val()), || (rng(4) != 0).then(val));
        check::<SumMul<i64>>(|_| val(), || rng(3) as i64 - 1);
        check::<MaxAdd<i64>>(|_| val(), val);
        check::<MinAdd<i64>>(|_| val(), val);
        check::<MaxAssign<i64>>(|_| val(), || (rng(4) != 0).then(val));
        check::<MinAssign<i64>>(|_| val(), || (rng(4) != 0).then(val));
        check::<MaxChmax<i64>>(|_| val(), val);
        check::<MaxChmin<i64>>(|_| val(), val);
        check::<MinChmin<i64>>(|_| val(), val);
        check::<MinChmax<i64>>(|_| val(), val);
        check::<MaxIdxAdd<i64, true>>(|i| Some((val(), i)), val);
        check::<MaxIdxAdd<i64, false>>(|i| Some((val(), i)), val);
        check::<MinIdxAdd<i64, true>>(|i| Some((val(), i)), val);
        check::<MinMaxAdd<i64>>(|_| MinMax::from_element(val()), val);
        check::<MinMinCntAdd<i64>>(|_| Some((val(), 1)), val);
        check::<PowerSumsAssign<i64, 4>>(
            |_| {
                let x = val();
                [1, x, x * x, x * x * x]
            },
            || (rng(4) != 0).then(val),
        );
        check::<CntSumMaxAdd<i64>>(|_| CntSumMax::from_element(val()), val);
        check::<CntSumMaxAssign<i64>>(|_| CntSumMax::from_element(val()), || (rng(4) != 0).then(val));
        check::<CntSumMinAdd<i64>>(|_| CntSumMin::from_element(val()), val);
        check::<CntSumMinAssign<i64>>(|_| CntSumMin::from_element(val()), || (rng(4) != 0).then(val));
    }

    // 値として正しいことも、代表的なもので確かめる
    #[test]
    fn values() {
        let mut seg: LazySegtree<CntSumAffine<i64>> = vec![(1, 1), (1, 2), (1, 3)].into();
        seg.apply_range(0..2, (2, 1)); // 3, 5, 3
        seg.apply_range(1..3, (1, 10)); // 3, 15, 13
        assert_eq!(seg.all_prod(), (3, 31));
        let mut seg: LazySegtree<MinMinCntAdd<i64>> = vec![Some((0, 1)); 5].into();
        seg.apply_range(1..3, 1);
        assert_eq!(seg.all_prod(), Some((0, 3)));
        let mut seg: LazySegtree<MaxChmin<i64>> = vec![5, 1, 9].into();
        seg.apply_range(0..3, 4);
        assert_eq!((seg.prod(0..1), seg.prod(1..2), seg.all_prod()), (4, 1, 4));
        // 空区間は単位元のまま
        assert_eq!(seg.prod(1..1), i64::MIN);
        let mut seg: LazySegtree<PowerSumsAssign<i64, 3>> = vec![[1, 2, 4], [1, 3, 9]].into();
        seg.apply_range(0..2, Some(5));
        assert_eq!(seg.all_prod(), [2, 10, 50]);
    }
}
