//! 群(逆元を持つモノイド)。`ac_library::Monoid` に `inverse` を足しただけのトレイトと、
//! 既存のモノイドへの実装。重み付き Union-Find など、差を取る必要がある構造で使う。

use crate::alg::monoid::{AddArray, AddPair, Affine, DihedralN};
use ac_library::{Additive, Monoid};
use std::ops::{Add, Div, Mul, Neg, Sub};

// region: Group
/// 群: `binary_operation(inverse(x), x) == binary_operation(x, inverse(x)) == identity()`。
/// 演算の向きは `Monoid` と同じ(非可換なら「左のあとで右」)。
pub trait Group: Monoid {
    fn inverse(x: &Self::S) -> Self::S;
}

impl<T> Group for Additive<T>
where
    Additive<T>: Monoid<S = T>,
    T: Copy + Neg<Output = T>,
{
    fn inverse(x: &T) -> T {
        -*x
    }
}
// endregion

// region: GroupAddPair requires=Group,AddPair
impl<E> Group for AddPair<E>
where
    E: Copy + Add<Output = E> + Default + Neg<Output = E>,
{
    fn inverse(x: &(E, E)) -> (E, E) {
        (-x.0, -x.1)
    }
}
// endregion

// region: GroupAddArray requires=Group,AddArray
impl<E, const K: usize> Group for AddArray<E, K>
where
    E: Copy + Add<Output = E> + Default + Neg<Output = E>,
{
    fn inverse(x: &[E; K]) -> [E; K] {
        x.map(|v| -v)
    }
}
// endregion

// region: GroupAffine requires=Group,Affine
/// `x -> a*x + b` の逆関数 `x -> (x - b) / a`。a が 0 だと逆関数は無いので、a は可逆であること
/// (ModInt なら a ≠ 0)。
impl<K> Group for Affine<K>
where
    K: Copy + Add<Output = K> + Sub<Output = K> + Mul<Output = K> + Div<Output = K> + From<u8>,
{
    fn inverse(f: &(K, K)) -> (K, K) {
        let a = K::from(1) / f.0;
        (a, K::from(0) - a * f.1)
    }
}
// endregion

// region: GroupDihedral requires=Group,Dihedral
impl<const ID: usize> Group for DihedralN<ID> {
    fn inverse(x: &(i64, i64)) -> (i64, i64) {
        DihedralN::<ID>::inverse(x)
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use ac_library::ModInt998244353 as Mint;

    fn check<G: Group>(xs: &[G::S])
    where
        G::S: PartialEq + std::fmt::Debug,
    {
        for x in xs {
            let e = G::identity();
            assert_eq!(G::binary_operation(x, &G::inverse(x)), e);
            assert_eq!(G::binary_operation(&G::inverse(x), x), e);
        }
    }

    #[test]
    fn inverse_cancels() {
        check::<Additive<i64>>(&[0, 5, -7]);
        check::<AddPair<i64>>(&[(1, -2), (0, 0)]);
        check::<AddArray<i64, 3>>(&[[1, 2, -3]]);
        check::<Affine<Mint>>(&[(Mint::new(3), Mint::new(5)), (Mint::new(1), Mint::new(0))]);
    }
}
