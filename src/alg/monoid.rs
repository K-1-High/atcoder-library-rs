//! maspypy の `alg/monoid/` の移植。どれも `ac_library::Monoid` を実装しているので
//! `Segtree` にそのまま使える。逆元(`inverse`)は `crate::alg::group::Group` に分けた。
//! `power`(同じ元を k 回掛ける)は `crate::ds::range_assignment_segtree::monoid_pow`。

use crate::graph::tree::Tree;
use crate::modint::modint61::ModInt61;
use crate::random::rng;
use ac_library::Monoid;
use std::cell::RefCell;
use std::convert::Infallible;
use std::marker::PhantomData;
use std::ops::{Add, BitAnd, BitOr, BitXor, Mul, Not, Sub};
use std::rc::Rc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

// region: AddPair
/// (E, E) を要素ごとに加算するモノイド。単位元は `(E::default(), E::default())`、可換。
///
/// 計算量: 構築 O(n)、`prod` O(log n)。
///
/// ```
/// use ac_library::Segtree;
/// use cp_library_rs::alg::monoid::AddPair;
///
/// let seg: Segtree<AddPair<i64>> = vec![(1, 10), (2, 20), (3, 30)].into_iter().collect();
/// assert_eq!(seg.prod(0..2), (3, 30));
/// ```
pub struct AddPair<E>(Infallible, PhantomData<fn() -> E>);

impl<E> Monoid for AddPair<E>
where
    E: Copy + Add<Output = E> + Default,
{
    type S = (E, E);

    fn identity() -> Self::S {
        (E::default(), E::default())
    }

    fn binary_operation(a: &Self::S, b: &Self::S) -> Self::S {
        (a.0 + b.0, a.1 + b.1)
    }
}
// endregion

// region: AddArray
/// 長さKの配列 `[E; K]` を要素ごとに加算するモノイド。単位元は全要素 `E::default()`、可換。
///
/// 計算量: 構築 O(nK)、`prod` O(K log n)。
///
/// ```
/// use ac_library::Segtree;
/// use cp_library_rs::alg::monoid::AddArray;
///
/// let seg: Segtree<AddArray<i64, 2>> = vec![[1, 10], [2, 20], [3, 30]].into_iter().collect();
/// assert_eq!(seg.prod(0..2), [3, 30]);
/// ```
pub struct AddArray<E, const K: usize>(Infallible, PhantomData<fn() -> E>);

impl<E, const K: usize> Monoid for AddArray<E, K>
where
    E: Copy + Add<Output = E> + Default,
{
    type S = [E; K];

    fn identity() -> Self::S {
        [E::default(); K]
    }

    fn binary_operation(a: &Self::S, b: &Self::S) -> Self::S {
        let mut z = [E::default(); K];
        for i in 0..K {
            z[i] = a[i] + b[i];
        }
        z
    }
}
// endregion

// region: Gcd
/// 移植元: https://maspypy.github.io/library/alg/monoid/gcd.hpp
///
/// 最大公約数を求めるモノイド。単位元は0(`gcd(x, 0) = x`)、可換。
/// 元の実装と同様、負の値は想定しない。
pub struct Gcd<E>(Infallible, PhantomData<fn() -> E>);

impl<E: Copy + num::Integer> Monoid for Gcd<E> {
    type S = E;

    fn identity() -> Self::S {
        E::zero()
    }

    fn binary_operation(a: &Self::S, b: &Self::S) -> Self::S {
        num::integer::gcd(*a, *b)
    }
}
// endregion

// region: MaxIdx requires=Merge
/// 移植元: https://maspypy.github.io/library/alg/monoid/maxidx.hpp
///
/// (値, インデックス) の組で最大値を求めるモノイド。空区間は `None`。
/// 値が同じ場合の勝ち残りは `TIE_IS_LEFT` で決める(true なら小さいインデックス側を残す)。
/// C++ の単位元 `(-infty, -1)` は番兵なので `Option` にした。要素は `Some((x, i))` で載せる。
pub struct MaxIdx<E, const TIE_IS_LEFT: bool>(Infallible, PhantomData<fn() -> E>);

impl<E: Copy + Ord, const TIE_IS_LEFT: bool> Monoid for MaxIdx<E, TIE_IS_LEFT> {
    type S = Option<(E, usize)>;

    fn identity() -> Self::S {
        None
    }

    fn binary_operation(a: &Self::S, b: &Self::S) -> Self::S {
        merge(*a, *b, |x, y| {
            if x.0 != y.0 {
                return if x.0 > y.0 { x } else { y };
            }
            let (l, r) = if x.1 < y.1 { (x, y) } else { (y, x) };
            if TIE_IS_LEFT { l } else { r }
        })
    }
}
// endregion

// region: MinIdx requires=Merge
/// 移植元: https://maspypy.github.io/library/alg/monoid/minidx.hpp
///
/// (値, インデックス) の組で最小値を求めるモノイド。空区間は `None`。
/// 値が同じ場合の勝ち残りは `TIE_IS_LEFT` で決める。要素は `Some((x, i))` で載せる。
pub struct MinIdx<E, const TIE_IS_LEFT: bool>(Infallible, PhantomData<fn() -> E>);

impl<E: Copy + Ord, const TIE_IS_LEFT: bool> Monoid for MinIdx<E, TIE_IS_LEFT> {
    type S = Option<(E, usize)>;

    fn identity() -> Self::S {
        None
    }

    fn binary_operation(a: &Self::S, b: &Self::S) -> Self::S {
        merge(*a, *b, |x, y| {
            if x.0 != y.0 {
                return if x.0 < y.0 { x } else { y };
            }
            let (l, r) = if x.1 < y.1 { (x, y) } else { (y, x) };
            if TIE_IS_LEFT { l } else { r }
        })
    }
}
// endregion

// region: Reverse
/// 移植元: https://maspypy.github.io/library/alg/monoid/monoid_reverse.hpp
///
/// 与えたモノイド `M` の演算順序を反転するアダプタ。`M` が可換なら効果はないが、
/// 関数合成のような非可換なモノイドを逆順で使いたいときに使う。
pub struct Reverse<M>(Infallible, PhantomData<M>);

impl<M: Monoid> Monoid for Reverse<M> {
    type S = M::S;

    fn identity() -> Self::S {
        M::identity()
    }

    fn binary_operation(a: &Self::S, b: &Self::S) -> Self::S {
        M::binary_operation(b, a)
    }
}
// endregion

// region: Assign
/// 移植元: https://maspypy.github.io/library/alg/monoid/assign.hpp
///
/// 「代入」を表すモノイド。元のC++実装は「無効値」を表す整数を1つ予約する
/// (`none_val`という非型テンプレート引数)手法だったが、Rustでは `Option<E>` の
/// `None` をそのまま「代入なし(単位元)」として使えるので、そちらに合わせて
/// 作り直した(値の一部を犠牲にする必要がない)。`op(x, y)` は `y` が `Some` なら
/// `y`、`None` なら `x` を返す(右側優先・非可換)。
pub struct Assign<E>(Infallible, PhantomData<fn() -> E>);

impl<E: Copy> Monoid for Assign<E> {
    type S = Option<E>;

    fn identity() -> Self::S {
        None
    }

    fn binary_operation(a: &Self::S, b: &Self::S) -> Self::S {
        match b {
            Some(_) => *b,
            None => *a,
        }
    }
}
// endregion

// region: MinMax requires=Merge
/// 移植元: https://maspypy.github.io/library/alg/monoid/minmax.hpp
///
/// (最小値, 最大値) を同時に求めるモノイド。空区間は `None`。
pub struct MinMax<E>(Infallible, PhantomData<fn() -> E>);

impl<E: Copy> MinMax<E> {
    /// 単一の値から (最小値, 最大値) = (x, x) を作る。
    pub fn from_element(x: E) -> Option<(E, E)> {
        Some((x, x))
    }
}

impl<E: Copy + Ord> Monoid for MinMax<E> {
    type S = Option<(E, E)>;

    fn identity() -> Self::S {
        None
    }

    fn binary_operation(a: &Self::S, b: &Self::S) -> Self::S {
        merge(*a, *b, |x, y| (x.0.min(y.0), x.1.max(y.1)))
    }
}
// endregion

// region: Dummy
/// 移植元: https://maspypy.github.io/library/alg/monoid/dummy.hpp
///
/// 値を持たないダミーのモノイド。元のC++実装は `char` を使っていたが、Rustには
/// 「値を持たない」ことを表す型 `()` があるのでそちらを使う。`Segtree` の二分探索
/// 機能だけを使いたく、要素の集約結果自体は要らないときに使う。
pub struct Dummy;

impl Monoid for Dummy {
    type S = ();

    fn identity() -> Self::S {}

    fn binary_operation(_a: &Self::S, _b: &Self::S) -> Self::S {}
}
// endregion

// region: SumMax requires=Merge
/// 移植元: https://maspypy.github.io/library/alg/monoid/summax.hpp
///
/// (和, 最大値) を同時に求めるモノイド。空区間の最大値は `None`。
pub struct SumMax<E>(Infallible, PhantomData<fn() -> E>);

impl<E: Copy> SumMax<E> {
    pub fn from_element(x: E) -> (E, Option<E>) {
        (x, Some(x))
    }
}

impl<E: Copy + Ord + Add<Output = E> + Default> Monoid for SumMax<E> {
    type S = (E, Option<E>);

    fn identity() -> Self::S {
        (E::default(), None)
    }

    fn binary_operation(a: &Self::S, b: &Self::S) -> Self::S {
        (a.0 + b.0, merge(a.1, b.1, E::max))
    }
}
// endregion

// region: SumMin requires=Merge
/// 移植元: https://maspypy.github.io/library/alg/monoid/summin.hpp
///
/// (和, 最小値) を同時に求めるモノイド。空区間の最小値は `None`。
pub struct SumMin<E>(Infallible, PhantomData<fn() -> E>);

impl<E: Copy> SumMin<E> {
    pub fn from_element(x: E) -> (E, Option<E>) {
        (x, Some(x))
    }
}

impl<E: Copy + Ord + Add<Output = E> + Default> Monoid for SumMin<E> {
    type S = (E, Option<E>);

    fn identity() -> Self::S {
        (E::default(), None)
    }

    fn binary_operation(a: &Self::S, b: &Self::S) -> Self::S {
        (a.0 + b.0, merge(a.1, b.1, E::min))
    }
}
// endregion

// region: MinMinCnt requires=Merge
/// 移植元: https://maspypy.github.io/library/alg/monoid/minmincnt.hpp
///
/// (最小値, 最小値の個数) を求めるモノイド。空区間は `None`。各要素は `Some((x, 1))` で載せる。
pub struct MinMinCnt<E>(Infallible, PhantomData<fn() -> E>);

impl<E: Copy + Ord> Monoid for MinMinCnt<E> {
    type S = Option<(E, usize)>;

    fn identity() -> Self::S {
        None
    }

    fn binary_operation(a: &Self::S, b: &Self::S) -> Self::S {
        merge(*a, *b, |x, y| match x.0.cmp(&y.0) {
            std::cmp::Ordering::Less => x,
            std::cmp::Ordering::Greater => y,
            std::cmp::Ordering::Equal => (x.0, x.1 + y.1),
        })
    }
}
// endregion

// region: Affine
/// 移植元: https://maspypy.github.io/library/alg/monoid/affine.hpp
///
/// 一次関数 `x -> a*x + b` を `(a, b)` で表し、合成するモノイド。
/// `op(f, g)` は「f のあとで g」を適用する関数。非可換。
/// 逆関数は `Group` の実装(`src/alg/group.rs`)にある。
pub struct Affine<K>(Infallible, PhantomData<fn() -> K>);

impl<K> Affine<K>
where
    K: Copy + Add<Output = K> + Mul<Output = K>,
{
    /// f(x) = a*x + b を計算する。
    pub fn eval(f: &(K, K), x: K) -> K {
        f.0 * x + f.1
    }
}

impl<K> Monoid for Affine<K>
where
    K: Copy + Add<Output = K> + Mul<Output = K> + From<u8>,
{
    type S = (K, K);

    fn identity() -> Self::S {
        (K::from(1), K::from(0))
    }

    fn binary_operation(f: &Self::S, g: &Self::S) -> Self::S {
        (f.0 * g.0, f.1 * g.0 + g.1)
    }
}
// endregion

// region: BitwiseFunction
/// 移植元: https://maspypy.github.io/library/alg/monoid/bitwise_function.hpp
///
/// ビットごとの and/or/xor の合成を表すモノイド。関数を「全ビット0を入れたときの出力」と
/// 「全ビット1を入れたときの出力」の組 `(a, b)` で持つ。`op(f, g)` は f のあとで g。非可換。
pub struct BitwiseFunction<U>(Infallible, PhantomData<fn() -> U>);

impl<U> BitwiseFunction<U>
where
    U: Copy + Default + Not<Output = U> + BitAnd<Output = U> + BitOr<Output = U> + BitXor<Output = U>,
{
    pub fn eval(f: &(U, U), x: U) -> U {
        (f.0 & !x) | (f.1 & x)
    }
    pub fn func_or(x: U) -> (U, U) {
        (x, !U::default())
    }
    pub fn func_and(x: U) -> (U, U) {
        (U::default(), x)
    }
    pub fn func_xor(x: U) -> (U, U) {
        (x, !U::default() ^ x)
    }
}

impl<U> Monoid for BitwiseFunction<U>
where
    U: Copy + Default + Not<Output = U> + BitAnd<Output = U> + BitOr<Output = U> + BitXor<Output = U>,
{
    type S = (U, U);

    fn identity() -> Self::S {
        (U::default(), !U::default())
    }

    fn binary_operation(f: &Self::S, g: &Self::S) -> Self::S {
        (Self::eval(g, f.0), Self::eval(g, f.1))
    }
}
// endregion

// region: Min2
/// 移植元: https://maspypy.github.io/library/alg/monoid/min2.hpp
///
/// キーが異なる上位2つの最小値を持つモノイド(同じキーは小さい方の1つにまとめる)。
/// C++ は空きを `(infty, -1)` の番兵で表していたが、`first` / `second` を `Option<(値, キー)>` にした。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Min2Data<T, K> {
    pub first: Option<(T, K)>,
    pub second: Option<(T, K)>,
}

pub struct Min2<T, K>(Infallible, PhantomData<fn() -> (T, K)>);

impl<T, K> Min2<T, K> {
    pub fn from_element(key: K, x: T) -> Min2Data<T, K> {
        Min2Data {
            first: Some((x, key)),
            second: None,
        }
    }
}

impl<T: Copy + Ord, K: Copy + PartialEq> Monoid for Min2<T, K> {
    type S = Min2Data<T, K>;

    fn identity() -> Self::S {
        Min2Data {
            first: None,
            second: None,
        }
    }

    fn binary_operation(x: &Self::S, y: &Self::S) -> Self::S {
        // 候補は高々4つ。Vec に集めて整列すると呼ぶたびに確保が入るので、配列を1回なめるだけで済ませる。
        // 値が同じなら先に並べた方を残す(整列版の安定ソートと同じ結果)
        let cand = [x.first, x.second, y.first, y.second];
        let mut first: Option<(T, K)> = None;
        for c in cand.into_iter().flatten() {
            if first.is_none_or(|f| c.0 < f.0) {
                first = Some(c);
            }
        }
        let mut second: Option<(T, K)> = None;
        if let Some((_, k)) = first {
            for c in cand.into_iter().flatten() {
                if c.1 != k && second.is_none_or(|s| c.0 < s.0) {
                    second = Some(c);
                }
            }
        }
        Min2Data { first, second }
    }
}
// endregion

// region: AddDivide
/// 移植元: https://maspypy.github.io/library/alg/monoid/add_divide.hpp
///
/// 「x に a を足して b で割る(切り捨て)」の合成を `x -> floor((x+a)/b) + c` の
/// `(a, b, c)` で表すモノイド。`op(f, g)` は f のあとで g。非可換。
/// 割る数の積 b が `ADD_DIVIDE_INF` を超えたら上限で打ち切る。どんな x を入れても結果が
/// ほぼ c に決まる状態なので、値の範囲が `ADD_DIVIDE_INF / 2` 未満なら答えは変わらない。
pub struct AddDivide(Infallible);

pub const ADD_DIVIDE_INF: i64 = 1 << 60;

impl AddDivide {
    pub fn add(x: i64) -> (i64, i64, i64) {
        (x, 1, 0)
    }
    pub fn divide(x: i64) -> (i64, i64, i64) {
        (0, x, 0)
    }
    pub fn eval(f: &(i64, i64, i64), x: i64) -> i64 {
        let (a, b, c) = *f;
        ((x as i128 + a as i128).div_euclid(b as i128)) as i64 + c
    }
}

impl Monoid for AddDivide {
    type S = (i64, i64, i64);

    fn identity() -> Self::S {
        (0, 1, 0)
    }

    fn binary_operation(l: &Self::S, r: &Self::S) -> Self::S {
        let (a1, b1, c1) = *l;
        let (a2, b2, c2) = *r;
        let q = (c1 + a2).div_euclid(b2);
        let rem = (c1 + a2).rem_euclid(b2);
        let mut a = a1 as i128 + b1 as i128 * rem as i128;
        let b = b1 as i128 * b2 as i128;
        let mut c = q + c2;
        while a >= b {
            a -= b;
            c += 1;
        }
        let inf = ADD_DIVIDE_INF as i128;
        if b < inf {
            return (a as i64, b as i64, c);
        }
        let t = b - a;
        if a <= inf / 2 {
            (a as i64, ADD_DIVIDE_INF, c)
        } else if t <= inf / 2 {
            ((inf - t) as i64, ADD_DIVIDE_INF, c)
        } else {
            (ADD_DIVIDE_INF / 2, ADD_DIVIDE_INF, c)
        }
    }
}
// endregion

// region: Dihedral
/// 移植元: https://maspypy.github.io/library/alg/monoid/dihedral.hpp
///
/// 2面体群。長さ n の列の「回転」と「反転」の合成を `(t, k)` で表す。
/// `(1, k)` は i 番目を i+k 番目へ、`(-1, k)` は i 番目を -i+k 番目へ移す(mod n)。
/// `op(f, g)` は f のあとで g。非可換。
/// n は実行時に決まるので `Dihedral::set_n` で先に設定する。
/// 長さの違う列を同時に扱うときは `DihedralN<1>`, `DihedralN<2>` … と番号を変える(8 個まで)。
/// `Dihedral` は `DihedralN<0>` の別名。
pub struct DihedralN<const ID: usize>(Infallible);
pub type Dihedral = DihedralN<0>;

#[allow(clippy::declare_interior_mutable_const)]
const DIHEDRAL_ZERO: AtomicUsize = AtomicUsize::new(0);
static DIHEDRAL_N: [AtomicUsize; 8] = [DIHEDRAL_ZERO; 8];

impl<const ID: usize> DihedralN<ID> {
    pub fn set_n(n: usize) {
        assert!(n > 0);
        DIHEDRAL_N[ID].store(n, Ordering::Relaxed);
    }
    fn n() -> i64 {
        let n = DIHEDRAL_N[ID].load(Ordering::Relaxed);
        assert!(n > 0, "Dihedral::set_n を先に呼ぶ");
        n as i64
    }
    pub fn cyclic_shift_right(k: i64) -> (i64, i64) {
        (1, k.rem_euclid(Self::n()))
    }
    pub fn cyclic_shift_left(k: i64) -> (i64, i64) {
        Self::cyclic_shift_right(-k)
    }
    pub fn reverse() -> (i64, i64) {
        (-1, Self::n() - 1)
    }
    /// 逆元。反転を含むものは自分自身が逆元。
    pub fn inverse(x: &(i64, i64)) -> (i64, i64) {
        if x.0 == 1 {
            (1, (-x.1).rem_euclid(Self::n()))
        } else {
            *x
        }
    }
    pub fn apply<T>(f: &(i64, i64), mut a: Vec<T>) -> Vec<T> {
        let n = Self::n();
        assert_eq!(a.len() as i64, n);
        let (t, x) = *f;
        if t == 1 {
            a.rotate_right(x as usize);
        } else {
            a.reverse();
            a.rotate_left((n - 1 - x) as usize);
        }
        a
    }
}

impl<const ID: usize> Monoid for DihedralN<ID> {
    type S = (i64, i64);

    fn identity() -> Self::S {
        (1, 0)
    }

    fn binary_operation(x: &Self::S, y: &Self::S) -> Self::S {
        (x.0 * y.0, (y.0 * x.1 + y.1).rem_euclid(Self::n()))
    }
}
// endregion

// region: BinomTable
/// 二項係数表 `C(i, j)` (0 <= j <= i <= n) をスレッドごと・(T, n) ごとに1回だけ作って共有する。
/// `binary_operation` は segtree の更新などで何度も呼ばれるので、毎回 O(n^2) で作り直さないため。
/// ジェネリックな static は書けないので TypeId を鍵にした thread_local に置く。そのため T は 'static が要る。
fn binom_table<T>(n: usize) -> std::rc::Rc<Vec<Vec<T>>>
where
    T: Copy + Add<Output = T> + From<u8> + 'static,
{
    use std::any::{Any, TypeId};
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::rc::Rc;
    thread_local! {
        static CACHE: RefCell<HashMap<(TypeId, usize), Rc<dyn Any>>> = RefCell::new(HashMap::new());
    }
    CACHE.with(|c| {
        let mut c = c.borrow_mut();
        let e = c.entry((TypeId::of::<T>(), n)).or_insert_with(|| {
            let mut comb = vec![vec![T::from(0); n + 1]; n + 1];
            comb[0][0] = T::from(1);
            for i in 0..n {
                for j in 0..=i {
                    comb[i + 1][j] = comb[i + 1][j] + comb[i][j];
                    comb[i + 1][j + 1] = comb[i + 1][j + 1] + comb[i][j];
                }
            }
            Rc::new(comb)
        });
        e.clone().downcast::<Vec<Vec<T>>>().unwrap()
    })
}
// endregion

// region: FloorSum requires=BinomTable
/// 移植元: https://maspypy.github.io/library/alg/monoid/monoid_for_floor_sum.hpp
///
/// floor 関数の格子路 (x 方向 / y 方向の1歩の列) に沿って、x 方向に進むたびに
/// その時点の `x^k1 * y^k2` を足していく和 (k1 <= K1, k2 <= K2 すべて) を持つモノイド。
/// `dp[k1][k2]` が和、`(dx, dy)` がその区間で進んだ量。非可換。
/// C++ の固定長配列 `array<array<T,K2+1>,K1+1>` は const generics の式が stable で
/// 書けないため `Vec<Vec<T>>` にした。
#[derive(Clone, Debug, PartialEq)]
pub struct FloorSumData<T> {
    pub dp: Vec<Vec<T>>,
    pub dx: T,
    pub dy: T,
}

pub struct FloorSum<T, const K1: usize, const K2: usize>(Infallible, PhantomData<fn() -> T>);

impl<T, const K1: usize, const K2: usize> FloorSum<T, K1, K2>
where
    T: Copy + Add<Output = T> + Mul<Output = T> + From<u8> + 'static,
{
    pub fn to_x() -> FloorSumData<T> {
        let mut x = Self::identity();
        x.dp[0][0] = T::from(1);
        x.dx = T::from(1);
        x
    }
    pub fn to_y() -> FloorSumData<T> {
        let mut x = Self::identity();
        x.dy = T::from(1);
        x
    }
}

impl<T, const K1: usize, const K2: usize> Monoid for FloorSum<T, K1, K2>
where
    T: Copy + Add<Output = T> + Mul<Output = T> + From<u8> + 'static,
{
    type S = FloorSumData<T>;

    fn identity() -> Self::S {
        FloorSumData {
            dp: vec![vec![T::from(0); K2 + 1]; K1 + 1],
            dx: T::from(0),
            dy: T::from(0),
        }
    }

    fn binary_operation(a: &Self::S, b: &Self::S) -> Self::S {
        let comb = binom_table::<T>(K1.max(K2));
        let mut pow_x = vec![T::from(1); K1 + 1];
        let mut pow_y = vec![T::from(1); K2 + 1];
        for i in 0..K1 {
            pow_x[i + 1] = pow_x[i] * a.dx;
        }
        for i in 0..K2 {
            pow_y[i + 1] = pow_y[i] * a.dy;
        }

        let (mut a, mut b) = (a.clone(), b.clone());
        // b の y を a.dy だけずらす
        for i in 0..=K1 {
            for j in (0..=K2).rev() {
                let x = b.dp[i][j];
                for k in j + 1..=K2 {
                    b.dp[i][k] = b.dp[i][k] + comb[k][j] * pow_y[k - j] * x;
                }
            }
        }
        // b の x を a.dx だけずらして a に足す
        for j in 0..=K2 {
            for i in (0..=K1).rev() {
                for k in i..=K1 {
                    a.dp[k][j] = a.dp[k][j] + comb[k][i] * pow_x[k - i] * b.dp[i][j];
                }
            }
        }
        a.dx = a.dx + b.dx;
        a.dy = a.dy + b.dy;
        a
    }
}
// endregion

// region: FloorSumPq requires=BinomTable
/// 移植元: https://maspypy.github.io/library/alg/monoid/monoid_for_floor_sum_pq.hpp
///
/// `FloorSum` に重み `p^x q^y` を掛けたもの。x 方向に進むたびに `p^x q^y x^k1 y^k2` を足す。
/// C++ は p, q をグローバルに持つが、Rust にはジェネリックな static が無いため
/// `to_x(p)` / `to_y(q)` の引数で渡す形にした(`prod` に p や q が積み上がる)。
#[derive(Clone, Debug, PartialEq)]
pub struct FloorSumPqData<T> {
    pub dp: Vec<Vec<T>>,
    pub dx: T,
    pub dy: T,
    pub prod: T,
}

pub struct FloorSumPq<T, const K1: usize, const K2: usize>(Infallible, PhantomData<fn() -> T>);

impl<T, const K1: usize, const K2: usize> FloorSumPq<T, K1, K2>
where
    T: Copy + Add<Output = T> + Mul<Output = T> + From<u8> + 'static,
{
    pub fn to_x(p: T) -> FloorSumPqData<T> {
        let mut x = Self::identity();
        x.dp[0][0] = T::from(1);
        x.dx = T::from(1);
        x.prod = p;
        x
    }
    pub fn to_y(q: T) -> FloorSumPqData<T> {
        let mut x = Self::identity();
        x.dy = T::from(1);
        x.prod = q;
        x
    }
}

impl<T, const K1: usize, const K2: usize> Monoid for FloorSumPq<T, K1, K2>
where
    T: Copy + Add<Output = T> + Mul<Output = T> + From<u8> + 'static,
{
    type S = FloorSumPqData<T>;

    fn identity() -> Self::S {
        FloorSumPqData {
            dp: vec![vec![T::from(0); K2 + 1]; K1 + 1],
            dx: T::from(0),
            dy: T::from(0),
            prod: T::from(1),
        }
    }

    fn binary_operation(a: &Self::S, b: &Self::S) -> Self::S {
        let comb = binom_table::<T>(K1.max(K2));
        let mut pow_x = vec![T::from(1); K1 + 1];
        let mut pow_y = vec![T::from(1); K2 + 1];
        for i in 0..K1 {
            pow_x[i + 1] = pow_x[i] * a.dx;
        }
        for i in 0..K2 {
            pow_y[i + 1] = pow_y[i] * a.dy;
        }

        let (mut a, mut b) = (a.clone(), b.clone());
        for row in b.dp.iter_mut() {
            for v in row.iter_mut() {
                *v = *v * a.prod;
            }
        }
        for i in 0..=K1 {
            for j in (0..=K2).rev() {
                let x = b.dp[i][j];
                for k in j + 1..=K2 {
                    b.dp[i][k] = b.dp[i][k] + comb[k][j] * pow_y[k - j] * x;
                }
            }
        }
        for j in 0..=K2 {
            for i in (0..=K1).rev() {
                for k in i..=K1 {
                    a.dp[k][j] = a.dp[k][j] + comb[k][i] * pow_x[k - i] * b.dp[i][j];
                }
            }
        }
        a.dx = a.dx + b.dx;
        a.dy = a.dy + b.dy;
        a.prod = a.prod * b.prod;
        a
    }
}
// endregion

// region: ArithmeticExpression
/// 移植元: https://maspypy.github.io/library/alg/monoid/arithmetic_expression.hpp
///
/// 数字と `+` `*` だけの式の部分文字列を評価するためのモノイド。1文字ずつ
/// `ArithExpr::from_char` で載せ、`prod` で連結した式を `eval` する。
/// 空のオペランドは 0 として扱う(`"+5"` は 5、`"5*"` は 0)。
/// C++ の `type` 整数は enum にした。`ten` は先頭(最後の場合は末尾)の数の桁の 10 べき。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ArithExpr<T> {
    /// 空文字列
    Empty,
    /// 数だけ: a
    Num { a: T, ten: T },
    /// 積だけ: a * b * c(a は先頭の数、c は末尾の数、b は間の積)
    Prod { a: T, b: T, c: T, ten: T },
    /// 和を含む: a * b + c + d * e
    Sum { a: T, b: T, c: T, d: T, e: T, ten: T },
}

impl<T> ArithExpr<T>
where
    T: Copy + Add<Output = T> + Mul<Output = T> + From<u8>,
{
    pub fn from_char(ch: char) -> Self {
        let (z, o) = (T::from(0), T::from(1));
        match ch {
            '+' => ArithExpr::Sum {
                a: z,
                b: o,
                c: z,
                d: o,
                e: z,
                ten: o,
            },
            '*' => ArithExpr::Prod {
                a: z,
                b: o,
                c: z,
                ten: o,
            },
            '0'..='9' => ArithExpr::Num {
                a: T::from(ch as u8 - b'0'),
                ten: T::from(10),
            },
            _ => panic!("数字・+・* 以外の文字: {ch}"),
        }
    }

    pub fn eval(&self) -> T {
        match *self {
            ArithExpr::Empty => T::from(0),
            ArithExpr::Num { a, .. } => a,
            ArithExpr::Prod { a, b, c, .. } => a * b * c,
            ArithExpr::Sum { a, b, c, d, e, .. } => a * b + c + d * e,
        }
    }
}

pub struct ArithmeticExpression<T>(Infallible, PhantomData<fn() -> T>);

impl<T> Monoid for ArithmeticExpression<T>
where
    T: Copy + Add<Output = T> + Mul<Output = T> + From<u8>,
{
    type S = ArithExpr<T>;

    fn identity() -> Self::S {
        ArithExpr::Empty
    }

    fn binary_operation(l: &Self::S, r: &Self::S) -> Self::S {
        use ArithExpr::*;
        match (*l, *r) {
            (Empty, x) | (x, Empty) => x,
            (Num { a: la, ten: lt }, Num { a: ra, ten: rt }) => Num {
                a: la * rt + ra,
                ten: lt * rt,
            },
            (Num { a: la, ten: lt }, Prod { a, b, c, ten: rt }) => Prod {
                a: la * rt + a,
                b,
                c,
                ten: lt * rt,
            },
            (Num { a: la, ten: lt }, Sum { a, b, c, d, e, ten: rt }) => Sum {
                a: la * rt + a,
                b,
                c,
                d,
                e,
                ten: lt * rt,
            },
            (Prod { a, b, c, ten }, Num { a: ra, ten: rt }) => Prod {
                a,
                b,
                c: c * rt + ra,
                ten,
            },
            (
                Prod { a, b, c, ten },
                Prod {
                    a: ra,
                    b: rb,
                    c: rc,
                    ten: rt,
                },
            ) => Prod {
                a,
                b: b * (c * rt + ra) * rb,
                c: rc,
                ten,
            },
            (
                Prod { a, b, c, ten },
                Sum {
                    a: ra,
                    b: rb,
                    c: rc,
                    d,
                    e,
                    ten: rt,
                },
            ) => Sum {
                a,
                b: b * (c * rt + ra) * rb,
                c: rc,
                d,
                e,
                ten,
            },
            (Sum { a, b, c, d, e, ten }, Num { a: ra, ten: rt }) => Sum {
                a,
                b,
                c,
                d,
                e: e * rt + ra,
                ten,
            },
            (
                Sum { a, b, c, d, e, ten },
                Prod {
                    a: ra,
                    b: rb,
                    c: rc,
                    ten: rt,
                },
            ) => Sum {
                a,
                b,
                c,
                d: d * (e * rt + ra) * rb,
                e: rc,
                ten,
            },
            (
                Sum { a, b, c, d, e, ten },
                Sum {
                    a: ra,
                    b: rb,
                    c: rc,
                    d: rd,
                    e: re,
                    ten: rt,
                },
            ) => Sum {
                a,
                b,
                c: c + d * (e * rt + ra) * rb + rc,
                d: rd,
                e: re,
                ten,
            },
        }
    }
}
// endregion

// region: AddChmax requires=Merge
/// 移植元: https://maspypy.github.io/library/alg/monoid/add_chmax.hpp
///
/// `x -> max(x + a, c)` と表せる関数の合成。`(a, c)` で持ち、下限 c が無いときは `None`。
/// C++ は「下限なし」を `-infty` で表し、合成のたびに番兵か確かめてから足していた。
/// `Option` なら `None` に足し算が書けないので確認忘れが起きない。`op(f, g)` は f のあとで g。
pub struct AddChmax<E>(Infallible, PhantomData<fn() -> E>);

impl<E: Copy + Ord + Add<Output = E> + Default> AddChmax<E> {
    pub fn add(a: E) -> (E, Option<E>) {
        (a, None)
    }
    pub fn chmax(c: E) -> (E, Option<E>) {
        (E::default(), Some(c))
    }
    pub fn eval(f: &(E, Option<E>), x: E) -> E {
        let y = x + f.0;
        match f.1 {
            Some(c) => y.max(c),
            None => y,
        }
    }
}

impl<E: Copy + Ord + Add<Output = E> + Default> Monoid for AddChmax<E> {
    type S = (E, Option<E>);

    fn identity() -> Self::S {
        (E::default(), None)
    }

    fn binary_operation(x: &Self::S, y: &Self::S) -> Self::S {
        let (a, c) = *x;
        let (d, f) = *y;
        // 下限が無い側は制約にならないので、ある方だけで max を取る
        (a + d, merge(c.map(|c| c + d), f, E::max))
    }
}
// endregion

// region: AddChmin requires=Merge
/// 移植元: https://maspypy.github.io/library/alg/monoid/add_chmin.hpp
///
/// `x -> min(x + a, b)` と表せる関数の合成。`(a, b)` で持ち、上限 b が無いときは `None`。
/// `op(f, g)` は f のあとで g。
pub struct AddChmin<E>(Infallible, PhantomData<fn() -> E>);

impl<E: Copy + Ord + Add<Output = E> + Default> AddChmin<E> {
    pub fn add(a: E) -> (E, Option<E>) {
        (a, None)
    }
    pub fn chmin(b: E) -> (E, Option<E>) {
        (E::default(), Some(b))
    }
    pub fn eval(f: &(E, Option<E>), x: E) -> E {
        let y = x + f.0;
        match f.1 {
            Some(b) => y.min(b),
            None => y,
        }
    }
}

impl<E: Copy + Ord + Add<Output = E> + Default> Monoid for AddChmin<E> {
    type S = (E, Option<E>);

    fn identity() -> Self::S {
        (E::default(), None)
    }

    fn binary_operation(x: &Self::S, y: &Self::S) -> Self::S {
        let (a, b) = *x;
        let (d, e) = *y;
        (a + d, merge(b.map(|b| b + d), e, E::min))
    }
}
// endregion

// region: Merge
/// 両方あれば `f` で合成し、片方が `None`(空・制約なし)ならもう片方を返す。
/// `Option` 標準の順序 (`None < Some`) は max では空を無視し min では空が勝つ、と非対称なので
/// それには頼らず、空の扱いを max でも min でもこの関数に揃える。
fn merge<T>(a: Option<T>, b: Option<T>, f: impl FnOnce(T, T) -> T) -> Option<T> {
    match (a, b) {
        (Some(x), Some(y)) => Some(f(x, y)),
        (x, None) => x,
        (None, y) => y,
    }
}
// endregion

// region: AddChminChmax requires=Merge
/// 移植元: https://maspypy.github.io/library/alg/monoid/add_chmin_chmax.hpp
///
/// `x -> max(min(x + a, b), c)` と表せる関数の合成(足してから範囲に clamp)。
/// `(a, b, c)` で持ち、上限 b・下限 c が無いときは `None`。`op(f, g)` は f のあとで g。
pub struct AddChminChmax<E>(Infallible, PhantomData<fn() -> E>);

impl<E: Copy + Ord + Add<Output = E> + Default> AddChminChmax<E> {
    pub fn add(a: E) -> (E, Option<E>, Option<E>) {
        (a, None, None)
    }
    pub fn chmin(b: E) -> (E, Option<E>, Option<E>) {
        (E::default(), Some(b), None)
    }
    pub fn chmax(c: E) -> (E, Option<E>, Option<E>) {
        (E::default(), None, Some(c))
    }
    pub fn eval(f: &(E, Option<E>, Option<E>), x: E) -> E {
        let mut y = x + f.0;
        if let Some(b) = f.1 {
            y = y.min(b);
        }
        if let Some(c) = f.2 {
            y = y.max(c);
        }
        y
    }
}

impl<E: Copy + Ord + Add<Output = E> + Default> Monoid for AddChminChmax<E> {
    type S = (E, Option<E>, Option<E>);

    fn identity() -> Self::S {
        (E::default(), None, None)
    }

    fn binary_operation(x: &Self::S, y: &Self::S) -> Self::S {
        let (a, b, c) = *x;
        let (d, e, f) = *y;
        let b = b.map(|b| b + d);
        let c = c.map(|c| c + d);
        // 下限 c を新しい上限 e で抑える。下限が無ければ無いまま
        let c = c.map(|c| e.map_or(c, |e| c.min(e)));
        (a + d, merge(b, e, E::min), merge(c, f, E::max))
    }
}
// endregion

// region: AddChminChmaxWithCost
/// 移植元: https://maspypy.github.io/library/alg/monoid/add_chmin_chmax_with_cost.hpp
///
/// `AddChminChmax` と同じ関数の合成に加え、add / chmax / chmin それぞれで x が
/// どれだけ動いたか(コスト)も求められる。`x1` は chmax が効き始める境目(None = -∞)、
/// `x2` は chmin が効き始める境目(None = +∞)。`op(f, g)` は f のあとで g。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CostClamp<T> {
    pub a: T,
    pub b: T,
    pub c: T,
    pub x1: Option<T>,
    pub x2: Option<T>,
}

impl<T> CostClamp<T>
where
    T: Copy + Ord + Add<Output = T> + Sub<Output = T> + Default,
{
    pub fn add(a: T) -> Self {
        let z = T::default();
        CostClamp {
            a,
            b: z,
            c: z,
            x1: None,
            x2: None,
        }
    }
    pub fn chmax(l: T) -> Self {
        let z = T::default();
        CostClamp {
            a: z,
            b: z,
            c: z,
            x1: Some(l),
            x2: None,
        }
    }
    pub fn chmin(r: T) -> Self {
        let z = T::default();
        CostClamp {
            a: z,
            b: z,
            c: z,
            x1: None,
            x2: Some(r),
        }
    }
    /// (add で動いた量, chmax で上がった量, chmin で下がった量)
    pub fn eval_cost(&self, x: T) -> (T, T, T) {
        let z = T::default();
        let up = self.x1.map_or(z, |x1| (x1 - x).max(z));
        let down = self.x2.map_or(z, |x2| (x - x2).max(z));
        (self.a, self.b + up, self.c + down)
    }
    pub fn eval(&self, x: T) -> T {
        let (add, ma, mi) = self.eval_cost(x);
        x + add + ma - mi
    }
}

pub struct AddChminChmaxWithCost<T>(Infallible, PhantomData<fn() -> T>);

impl<T> Monoid for AddChminChmaxWithCost<T>
where
    T: Copy + Ord + Add<Output = T> + Sub<Output = T> + Default,
{
    type S = CostClamp<T>;

    fn identity() -> Self::S {
        CostClamp::add(T::default())
    }

    fn binary_operation(l: &Self::S, r: &Self::S) -> Self::S {
        let shift = |v: T| v - l.a - l.b + l.c;
        let (x1, x2) = (l.x1, l.x2);
        // y1 は下限側(None = -∞)、y2 は上限側(None = +∞)
        let y1 = r.x1.map(shift);
        let y2 = r.x2.map(shift);
        let lt_upper = |v: Option<T>, up: Option<T>| match (v, up) {
            (_, None) => true,
            (None, Some(_)) => true,
            (Some(v), Some(u)) => v < u,
        };
        // 下限どうしの比較(None = -∞)。Option 標準の順序と同じだが、意味を明示するために書く
        let lt_ll = |v: Option<T>, u: Option<T>| match (v, u) {
            (_, None) => false,
            (None, Some(_)) => true,
            (Some(v), Some(u)) => v < u,
        };
        let (b, m_x1) = if lt_ll(y1, x1) {
            (l.b + r.b, x1)
        } else if lt_upper(y1, x2) {
            (l.b + r.b, y1)
        } else {
            // ここに来るのは y1 >= x2 のときだけで、両方 Some
            let (y1, x2) = (y1.unwrap(), x2.unwrap());
            (l.b + r.b + y1 - x2, Some(x2))
        };
        // 上限どうしの比較(None = +∞)
        let lt_uu = |v: Option<T>, u: Option<T>| match (v, u) {
            (None, _) => false,
            (Some(_), None) => true,
            (Some(v), Some(u)) => v < u,
        };
        let (c, m_x2) = match (y2, x1) {
            (Some(y2), Some(x1)) if y2 < x1 => (l.c + r.c + x1 - y2, Some(x1)),
            _ if lt_uu(y2, x2) => (l.c + r.c, y2),
            _ => (l.c + r.c, x2),
        };
        CostClamp {
            a: l.a + r.a,
            b,
            c,
            x1: m_x1,
            x2: m_x2,
        }
    }
}
// endregion

// region: Lcm
/// 移植元: https://maspypy.github.io/library/alg/monoid/lcm.hpp
///
/// 最小公倍数のモノイド。C++ は大きすぎる値を `infty` に飽和させていたが、
/// ここでは `u64` であふれたら `None`(大きすぎる)にする。
pub struct Lcm(Infallible);

impl Monoid for Lcm {
    type S = Option<u64>;

    fn identity() -> Self::S {
        Some(1)
    }

    fn binary_operation(x: &Self::S, y: &Self::S) -> Self::S {
        let (x, y) = ((*x)?, (*y)?);
        (x / num::integer::gcd(x, y)).checked_mul(y)
    }
}
// endregion

// region: Max2
/// 移植元: https://maspypy.github.io/library/alg/monoid/max2.hpp
///
/// キーが異なる上位2つの最大値を持つモノイド。`Min2` の大小を逆にしたもの。
/// 空きは番兵 `(-infty, -1)` ではなく `None`。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Max2Data<T, K> {
    pub first: Option<(T, K)>,
    pub second: Option<(T, K)>,
}

pub struct Max2<T, K>(Infallible, PhantomData<fn() -> (T, K)>);

impl<T, K> Max2<T, K> {
    pub fn from_element(key: K, x: T) -> Max2Data<T, K> {
        Max2Data {
            first: Some((x, key)),
            second: None,
        }
    }
}

impl<T: Copy + Ord, K: Copy + PartialEq> Monoid for Max2<T, K> {
    type S = Max2Data<T, K>;

    fn identity() -> Self::S {
        Max2Data {
            first: None,
            second: None,
        }
    }

    fn binary_operation(x: &Self::S, y: &Self::S) -> Self::S {
        // 配列を1回なめるだけで上位2つを取る(Min2 と同じ。大小だけ逆)
        let cand = [x.first, x.second, y.first, y.second];
        let mut first: Option<(T, K)> = None;
        for c in cand.into_iter().flatten() {
            if first.is_none_or(|f| c.0 > f.0) {
                first = Some(c);
            }
        }
        let mut second: Option<(T, K)> = None;
        if let Some((_, k)) = first {
            for c in cand.into_iter().flatten() {
                if c.1 != k && second.is_none_or(|s| c.0 > s.0) {
                    second = Some(c);
                }
            }
        }
        Max2Data { first, second }
    }
}
// endregion

// region: RollingHash requires=ModInt61,Rng
/// 移植元: https://maspypy.github.io/library/alg/monoid/rolling_hash.hpp
///
/// ローリングハッシュのモノイド。(基数のべき, ハッシュ値) を持ち、連結すると
/// `(b1 * b2, h1 * b2 + h2)`。非可換。基数はプログラム全体で1つを実行時に乱数で決める
/// (C++ の `get_param` の static と同じ役割を `OnceLock` で持つ)。
pub struct RollingHash(Infallible);

static ROLLING_HASH_BASE: OnceLock<u64> = OnceLock::new();

impl RollingHash {
    pub fn base() -> ModInt61 {
        // 基数 0 や 1 は全文字列が同じハッシュになりうるので避ける
        ModInt61::new(*ROLLING_HASH_BASE.get_or_init(|| rng(ModInt61::MOD - 2) + 2))
    }
    /// 1文字(を数値にしたもの)から要素を作る。
    pub fn from_element(x: u64) -> (ModInt61, ModInt61) {
        (Self::base(), ModInt61::new(x))
    }
}

impl Monoid for RollingHash {
    type S = (ModInt61, ModInt61);

    fn identity() -> Self::S {
        (ModInt61::new(1), ModInt61::new(0))
    }

    fn binary_operation(x: &Self::S, y: &Self::S) -> Self::S {
        (x.0 * y.0, x.1 * y.0 + y.1)
    }
}
// endregion

// region: Diameter requires=Tree,Merge
/// 移植元: https://maspypy.github.io/library/alg/monoid/diameter.hpp
///
/// 木の頂点集合の「最も遠い2点」(直径の両端)を持つモノイド。集合 A, B の直径の両端は
/// A の両端と B の両端の計4点の中から選べる、という木の性質を使う。空集合は `None`。
/// 距離は `Diameter::set_tree` で渡した木で測る。C++ は木へのポインタを static に持つが、
/// Rust では `Rc` にした木から距離関数を作り thread_local に置く(1プログラムで木は1つ)。
pub struct Diameter(Infallible);

type DistFn = Rc<dyn Fn(usize, usize) -> usize>;

thread_local! {
    static DIAMETER_DIST: RefCell<Option<DistFn>> = RefCell::new(None);
}

impl Diameter {
    pub fn set_tree<T>(tree: Rc<Tree<T>>)
    where
        T: Copy + Default + Add<Output = T> + Sub<Output = T> + 'static,
    {
        DIAMETER_DIST.with(|d| *d.borrow_mut() = Some(Rc::new(move |a, b| tree.dist(a, b))));
    }
    fn dist(a: usize, b: usize) -> usize {
        let f = DIAMETER_DIST
            .with(|d| d.borrow().clone())
            .expect("Diameter::set_tree を先に呼ぶ");
        f(a, b)
    }
    pub fn from_vertex(v: usize) -> Option<(usize, usize)> {
        Some((v, v))
    }
    /// 直径の長さ(辺の本数)。空集合は `None`。
    pub fn eval(d: &Option<(usize, usize)>) -> Option<usize> {
        d.map(|(a, b)| Self::dist(a, b))
    }
}

impl Monoid for Diameter {
    type S = Option<(usize, usize)>;

    fn identity() -> Self::S {
        None
    }

    fn binary_operation(l: &Self::S, r: &Self::S) -> Self::S {
        merge(*l, *r, |(mut a, mut b), (c, d)| {
            for v in [c, d] {
                let (ab, av, bv) = (Self::dist(a, b), Self::dist(a, v), Self::dist(b, v));
                if av > ab && av >= bv {
                    b = v;
                } else if bv > ab && bv > av {
                    a = v;
                }
            }
            (a, b)
        })
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use ac_library::Segtree;

    fn xorshift(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    #[test]
    fn add_pair_matches_naive_prefix_sum() {
        let mut rng = 88172645463325252u64;
        let n = 50usize;
        let data: Vec<(i64, i64)> = (0..n)
            .map(|_| {
                let a = (xorshift(&mut rng) % 200) as i64 - 100;
                let b = (xorshift(&mut rng) % 200) as i64 - 100;
                (a, b)
            })
            .collect();

        let seg: Segtree<AddPair<i64>> = data.iter().copied().collect();

        for _ in 0..200 {
            let l = (xorshift(&mut rng) as usize) % (n + 1);
            let r = l + (xorshift(&mut rng) as usize) % (n + 1 - l);

            let expected = data[l..r]
                .iter()
                .fold((0i64, 0i64), |acc, x| (acc.0 + x.0, acc.1 + x.1));

            assert_eq!(seg.prod(l..r), expected);
        }
    }

    #[test]
    fn add_array_matches_naive_prefix_sum() {
        const K: usize = 3;
        let mut rng = 123456789u64;
        let n = 40usize;
        let data: Vec<[i64; K]> = (0..n)
            .map(|_| {
                let mut a = [0i64; K];
                for x in a.iter_mut() {
                    *x = (xorshift(&mut rng) % 200) as i64 - 100;
                }
                a
            })
            .collect();

        let seg: Segtree<AddArray<i64, K>> = data.iter().copied().collect();

        for _ in 0..200 {
            let l = (xorshift(&mut rng) as usize) % (n + 1);
            let r = l + (xorshift(&mut rng) as usize) % (n + 1 - l);

            let mut expected = [0i64; K];
            for row in &data[l..r] {
                for i in 0..K {
                    expected[i] += row[i];
                }
            }

            assert_eq!(seg.prod(l..r), expected);
        }
    }

    #[test]
    fn gcd_matches_naive_reduce() {
        let mut rng = 42u64;
        let n = 50usize;
        let data: Vec<i64> = (0..n).map(|_| (xorshift(&mut rng) % 1000) as i64 + 1).collect();

        let seg: Segtree<Gcd<i64>> = data.iter().copied().collect();

        for _ in 0..200 {
            let l = (xorshift(&mut rng) as usize) % (n + 1);
            let r = l + (xorshift(&mut rng) as usize) % (n + 1 - l);

            let expected = data[l..r].iter().fold(0i64, |a, &b| {
                let (mut a, mut b) = (a, b);
                while b != 0 {
                    let t = b;
                    b = a % b;
                    a = t;
                }
                a
            });

            assert_eq!(seg.prod(l..r), expected);
        }
    }

    #[test]
    fn assign_none_is_identity_some_overwrites() {
        assert_eq!(Assign::<i64>::binary_operation(&Some(1), &None), Some(1));
        assert_eq!(Assign::<i64>::binary_operation(&Some(1), &Some(2)), Some(2));
        assert_eq!(Assign::<i64>::binary_operation(&None, &Some(2)), Some(2));
        assert_eq!(Assign::<i64>::identity(), None);
    }

    #[test]
    fn assign_matches_naive_last_write_wins() {
        let mut rng = 24680u64;
        let n = 40usize;
        // Noneはxorshiftの偶奇で作り、代入なしの区間も混ぜる
        let data: Vec<Option<i64>> = (0..n)
            .map(|_| {
                if xorshift(&mut rng) % 5 == 0 {
                    None
                } else {
                    Some((xorshift(&mut rng) % 100) as i64)
                }
            })
            .collect();

        let seg: Segtree<Assign<i64>> = data.iter().copied().collect();

        for _ in 0..200 {
            let l = (xorshift(&mut rng) as usize) % (n + 1);
            let r = l + (xorshift(&mut rng) as usize) % (n + 1 - l);

            let expected = data[l..r].iter().fold(None, |acc, &x| match x {
                Some(_) => x,
                None => acc,
            });

            assert_eq!(seg.prod(l..r), expected);
        }
    }

    fn random_range(rng: &mut u64, n: usize) -> (usize, usize) {
        let l = (xorshift(rng) as usize) % (n + 1);
        let r = l + (xorshift(rng) as usize) % (n + 1 - l);
        (l, r)
    }

    #[test]
    fn affine_matches_naive_composition() {
        use ac_library::ModInt998244353 as Mint;
        let mut rng = 27182u64;
        let n = 40usize;
        let fs: Vec<(Mint, Mint)> = (0..n)
            .map(|_| {
                (
                    Mint::new(xorshift(&mut rng) % 1000),
                    Mint::new(xorshift(&mut rng) % 1000),
                )
            })
            .collect();
        let seg: Segtree<Affine<Mint>> = fs.iter().copied().collect();

        for _ in 0..200 {
            let (l, r) = random_range(&mut rng, n);
            let x = Mint::new(xorshift(&mut rng) % 1000);
            let expected = fs[l..r].iter().fold(x, |acc, f| Affine::eval(f, acc));
            assert_eq!(Affine::eval(&seg.prod(l..r), x), expected);
        }
    }

    #[test]
    fn bitwise_function_matches_naive() {
        type B = BitwiseFunction<u32>;
        let mut rng = 16180u64;
        let n = 40usize;
        let ops: Vec<(u8, u32)> = (0..n)
            .map(|_| ((xorshift(&mut rng) % 3) as u8, xorshift(&mut rng) as u32))
            .collect();
        let seg: Segtree<B> = ops
            .iter()
            .map(|&(t, v)| match t {
                0 => B::func_and(v),
                1 => B::func_or(v),
                _ => B::func_xor(v),
            })
            .collect();

        for _ in 0..200 {
            let (l, r) = random_range(&mut rng, n);
            let x = xorshift(&mut rng) as u32;
            let expected = ops[l..r].iter().fold(x, |acc, &(t, v)| match t {
                0 => acc & v,
                1 => acc | v,
                _ => acc ^ v,
            });
            assert_eq!(B::eval(&seg.prod(l..r), x), expected);
        }
    }

    #[test]
    fn add_divide_matches_naive() {
        let mut rng = 57721u64;
        let n = 60usize;
        let fs: Vec<(u8, i64)> = (0..n)
            .map(|_| match xorshift(&mut rng) % 2 {
                0 => (0, (xorshift(&mut rng) % 101) as i64 - 50),
                _ => (1, (xorshift(&mut rng) % 10) as i64 + 1),
            })
            .collect();
        let seg: Segtree<AddDivide> = fs
            .iter()
            .map(|&(t, v)| {
                if t == 0 {
                    AddDivide::add(v)
                } else {
                    AddDivide::divide(v)
                }
            })
            .collect();

        for _ in 0..300 {
            let (l, r) = random_range(&mut rng, n);
            let x = (xorshift(&mut rng) % 2_000_001) as i64 - 1_000_000;
            let expected = fs[l..r]
                .iter()
                .fold(x, |acc, &(t, v)| if t == 0 { acc + v } else { acc.div_euclid(v) });
            assert_eq!(AddDivide::eval(&seg.prod(l..r), x), expected);
        }
    }

    #[test]
    fn dihedral_matches_naive() {
        let n = 7usize;
        Dihedral::set_n(n);
        let mut rng = 69314u64;
        let m = 40usize;
        let ops: Vec<(i64, i64)> = (0..m)
            .map(|_| match xorshift(&mut rng) % 3 {
                0 => Dihedral::reverse(),
                1 => Dihedral::cyclic_shift_right((xorshift(&mut rng) % 20) as i64 - 10),
                _ => Dihedral::cyclic_shift_left((xorshift(&mut rng) % 20) as i64 - 10),
            })
            .collect();
        let seg: Segtree<Dihedral> = ops.iter().copied().collect();
        let base: Vec<usize> = (0..n).collect();

        for _ in 0..200 {
            let (l, r) = random_range(&mut rng, m);
            let expected = ops[l..r].iter().fold(base.clone(), |a, f| Dihedral::apply(f, a));
            assert_eq!(Dihedral::apply(&seg.prod(l..r), base.clone()), expected);
        }
        // 逆元と、別の長さを持つ 2 つ目のインスタンス
        type D2 = DihedralN<1>;
        D2::set_n(4);
        for &f in &ops {
            let inv = Dihedral::inverse(&f);
            assert_eq!(Dihedral::binary_operation(&f, &inv), (1, 0));
            assert_eq!(Dihedral::binary_operation(&inv, &f), (1, 0));
        }
        let f = D2::binary_operation(&D2::cyclic_shift_right(1), &D2::reverse());
        assert_eq!(D2::apply(&f, vec![0, 1, 2, 3]), vec![2, 1, 0, 3]);
        assert_eq!(
            D2::apply(&D2::inverse(&D2::cyclic_shift_right(1)), vec![0, 1, 2, 3]),
            vec![1, 2, 3, 0]
        );
        assert_eq!(Dihedral::reverse(), (-1, 6));
    }

    #[test]
    fn floor_sum_matches_naive_path_walk() {
        use ac_library::ModInt998244353 as Mint;
        type F = FloorSum<Mint, 2, 2>;
        let mut rng = 44721u64;
        let n = 40usize;
        let steps: Vec<bool> = (0..n).map(|_| xorshift(&mut rng) % 2 == 0).collect();
        let seg: Segtree<F> = steps.iter().map(|&s| if s { F::to_x() } else { F::to_y() }).collect();

        for _ in 0..200 {
            let (l, r) = random_range(&mut rng, n);
            let mut dp = vec![vec![Mint::new(0); 3]; 3];
            let (mut x, mut y) = (0u64, 0u64);
            for &s in &steps[l..r] {
                if s {
                    for (k1, row) in dp.iter_mut().enumerate() {
                        for (k2, v) in row.iter_mut().enumerate() {
                            *v += Mint::new(x.pow(k1 as u32) * y.pow(k2 as u32));
                        }
                    }
                    x += 1;
                } else {
                    y += 1;
                }
            }
            let got = seg.prod(l..r);
            assert_eq!(got.dp, dp);
            assert_eq!((got.dx, got.dy), (Mint::new(x), Mint::new(y)));
        }
    }

    #[test]
    fn floor_sum_pq_matches_naive_path_walk() {
        use ac_library::ModInt998244353 as Mint;
        type F = FloorSumPq<Mint, 2, 1>;
        let (p, q) = (Mint::new(3), Mint::new(5));
        let mut rng = 17320u64;
        let n = 40usize;
        let steps: Vec<bool> = (0..n).map(|_| xorshift(&mut rng) % 2 == 0).collect();
        let seg: Segtree<F> = steps.iter().map(|&s| if s { F::to_x(p) } else { F::to_y(q) }).collect();

        for _ in 0..200 {
            let (l, r) = random_range(&mut rng, n);
            let mut dp = vec![vec![Mint::new(0); 2]; 3];
            let (mut x, mut y) = (0u64, 0u64);
            for &s in &steps[l..r] {
                if s {
                    let w = p.pow(x) * q.pow(y);
                    for (k1, row) in dp.iter_mut().enumerate() {
                        for (k2, v) in row.iter_mut().enumerate() {
                            *v += w * Mint::new(x.pow(k1 as u32) * y.pow(k2 as u32));
                        }
                    }
                    x += 1;
                } else {
                    y += 1;
                }
            }
            let got = seg.prod(l..r);
            assert_eq!(got.dp, dp);
            assert_eq!(got.prod, p.pow(x) * q.pow(y));
        }
    }

    #[test]
    fn arithmetic_expression_matches_naive() {
        use ac_library::ModInt998244353 as Mint;
        fn naive(s: &[char]) -> Mint {
            let s: String = s.iter().collect();
            s.split('+')
                .map(|term| {
                    term.split('*')
                        .map(|f| {
                            f.chars()
                                .fold(Mint::new(0), |acc, c| acc * 10 + (c as u32 - '0' as u32))
                        })
                        .fold(Mint::new(1), |acc, x| acc * x)
                })
                .fold(Mint::new(0), |acc, x| acc + x)
        }
        let mut rng = 22360u64;
        let n = 60usize;
        let s: Vec<char> = (0..n)
            .map(|_| match xorshift(&mut rng) % 8 {
                0 => '+',
                1 => '*',
                _ => (b'0' + (xorshift(&mut rng) % 10) as u8) as char,
            })
            .collect();
        let seg: Segtree<ArithmeticExpression<Mint>> = s.iter().map(|&c| ArithExpr::from_char(c)).collect();

        for _ in 0..300 {
            let (l, r) = random_range(&mut rng, n);
            assert_eq!(seg.prod(l..r).eval(), naive(&s[l..r]), "{:?}", &s[l..r]);
        }
    }

    #[test]
    fn clamp_family_matches_naive() {
        let mut rng = 98765u64;
        let n = 60usize;
        // (種類, 値): 0=add, 1=chmin, 2=chmax
        let ops: Vec<(u8, i64)> = (0..n)
            .map(|_| ((xorshift(&mut rng) % 3) as u8, (xorshift(&mut rng) % 201) as i64 - 100))
            .collect();
        let only = |t: u8| -> Vec<(u8, i64)> {
            ops.iter()
                .map(|&(k, v)| if k == t || k == 0 { (k, v) } else { (0, 0) })
                .collect()
        };
        // (値, add 量, chmax で上がった量, chmin で下がった量)
        let apply = |ops: &[(u8, i64)], x: i64| -> (i64, i64, i64, i64) {
            ops.iter().fold((x, 0, 0, 0), |(x, a, up, down), &(t, v)| match t {
                0 => (x + v, a + v, up, down),
                1 => (x.min(v), a, up, down + (x - v).max(0)),
                _ => (x.max(v), a, up + (v - x).max(0), down),
            })
        };
        let (chmax_ops, chmin_ops) = (only(2), only(1));
        let s_max: Segtree<AddChmax<i64>> = chmax_ops
            .iter()
            .map(|&(t, v)| if t == 0 { AddChmax::add(v) } else { AddChmax::chmax(v) })
            .collect();
        let s_min: Segtree<AddChmin<i64>> = chmin_ops
            .iter()
            .map(|&(t, v)| if t == 0 { AddChmin::add(v) } else { AddChmin::chmin(v) })
            .collect();
        let s_both: Segtree<AddChminChmax<i64>> = ops
            .iter()
            .map(|&(t, v)| match t {
                0 => AddChminChmax::add(v),
                1 => AddChminChmax::chmin(v),
                _ => AddChminChmax::chmax(v),
            })
            .collect();
        let s_cost: Segtree<AddChminChmaxWithCost<i64>> = ops
            .iter()
            .map(|&(t, v)| match t {
                0 => CostClamp::add(v),
                1 => CostClamp::chmin(v),
                _ => CostClamp::chmax(v),
            })
            .collect();

        for _ in 0..500 {
            let (l, r) = random_range(&mut rng, n);
            let x = (xorshift(&mut rng) % 601) as i64 - 300;
            assert_eq!(AddChmax::eval(&s_max.prod(l..r), x), apply(&chmax_ops[l..r], x).0);
            assert_eq!(AddChmin::eval(&s_min.prod(l..r), x), apply(&chmin_ops[l..r], x).0);
            assert_eq!(AddChminChmax::eval(&s_both.prod(l..r), x), apply(&ops[l..r], x).0);
            let (y, a, up, down) = apply(&ops[l..r], x);
            let f = s_cost.prod(l..r);
            assert_eq!(f.eval_cost(x), (a, up, down), "{:?}", &ops[l..r]);
            assert_eq!(f.eval(x), y);
        }
    }

    #[test]
    fn lcm_matches_naive_and_detects_overflow() {
        let mut rng = 13579u64;
        let n = 30usize;
        let data: Vec<u64> = (0..n).map(|_| xorshift(&mut rng) % 60 + 1).collect();
        let seg: Segtree<Lcm> = data.iter().map(|&x| Some(x)).collect();

        for _ in 0..300 {
            let (l, r) = random_range(&mut rng, n);
            let mut expected: Option<u128> = Some(1);
            for &x in &data[l..r] {
                // u128 でもあふれうるので、u64 を超えた時点で None に落とす
                expected = expected.and_then(|e| {
                    let (mut a, mut b) = (e, x as u128);
                    while b != 0 {
                        (a, b) = (b, a % b);
                    }
                    Some(e / a * x as u128).filter(|&v| v <= u64::MAX as u128)
                });
            }
            assert_eq!(seg.prod(l..r), expected.map(|e| e as u64));
        }
    }

    #[test]
    fn idx_tie_break() {
        let data: Vec<Option<(i64, usize)>> = [3, 5, 5, 1, 1].iter().enumerate().map(|(i, &x)| Some((x, i))).collect();
        let l: Segtree<MaxIdx<i64, true>> = data.iter().copied().collect();
        let r: Segtree<MaxIdx<i64, false>> = data.iter().copied().collect();
        assert_eq!((l.prod(0..5), r.prod(0..5)), (Some((5, 1)), Some((5, 2))));
        let l: Segtree<MinIdx<i64, true>> = data.iter().copied().collect();
        let r: Segtree<MinIdx<i64, false>> = data.iter().copied().collect();
        assert_eq!((l.prod(0..5), r.prod(0..5)), (Some((1, 3)), Some((1, 4))));
        assert_eq!(l.prod(2..2), None);
    }

    #[test]
    fn option_min_max_family_matches_naive() {
        let mut rng = 11235u64;
        let n = 50usize;
        let data: Vec<i64> = (0..n).map(|_| (xorshift(&mut rng) % 11) as i64 - 5).collect();
        let idx: Vec<Option<(i64, usize)>> = data.iter().enumerate().map(|(i, &x)| Some((x, i))).collect();
        let smaxidx: Segtree<MaxIdx<i64, true>> = idx.iter().copied().collect();
        let sminidx: Segtree<MinIdx<i64, true>> = idx.iter().copied().collect();
        let sminmax: Segtree<MinMax<i64>> = data.iter().map(|&x| MinMax::from_element(x)).collect();
        let ssummax: Segtree<SumMax<i64>> = data.iter().map(|&x| SumMax::from_element(x)).collect();
        let ssummin: Segtree<SumMin<i64>> = data.iter().map(|&x| SumMin::from_element(x)).collect();
        let scnt: Segtree<MinMinCnt<i64>> = data.iter().map(|&x| Some((x, 1))).collect();

        for _ in 0..300 {
            let (l, r) = random_range(&mut rng, n);
            let w = &data[l..r];
            let (mn, mx) = (w.iter().copied().min(), w.iter().copied().max());
            let sum: i64 = w.iter().sum();
            // 同値なら左を残す: max は最初に現れる位置、min も最初に現れる位置
            let argmax = mx.map(|m| (m, l + w.iter().position(|&x| x == m).unwrap()));
            let argmin = mn.map(|m| (m, l + w.iter().position(|&x| x == m).unwrap()));
            assert_eq!(smaxidx.prod(l..r), argmax);
            assert_eq!(sminidx.prod(l..r), argmin);
            assert_eq!(sminmax.prod(l..r), mn.zip(mx));
            assert_eq!(ssummax.prod(l..r), (sum, mx));
            assert_eq!(ssummin.prod(l..r), (sum, mn));
            assert_eq!(scnt.prod(l..r), mn.map(|m| (m, w.iter().filter(|&&x| x == m).count())));
        }
    }

    #[test]
    fn min2_matches_naive() {
        let mut rng = 14142u64;
        let n = 50usize;
        let data: Vec<(u32, i64)> = (0..n)
            .map(|_| ((xorshift(&mut rng) % 6) as u32, (xorshift(&mut rng) % 20) as i64))
            .collect();
        let seg: Segtree<Min2<i64, u32>> = data.iter().map(|&(k, x)| Min2::from_element(k, x)).collect();

        for _ in 0..300 {
            let (l, r) = random_range(&mut rng, n);
            let mut best = std::collections::BTreeMap::new();
            for &(k, x) in &data[l..r] {
                let e = best.entry(k).or_insert(x);
                *e = (*e).min(x);
            }
            let mut mins: Vec<i64> = best.into_values().collect();
            mins.sort();
            let got = seg.prod(l..r);
            // 同値のキーはどちらが残ってもよいので値だけ比べる
            assert_eq!(got.first.map(|p| p.0), mins.first().copied());
            assert_eq!(got.second.map(|p| p.0), mins.get(1).copied());
            if let (Some(a), Some(b)) = (got.first, got.second) {
                assert_ne!(a.1, b.1);
            }
        }
    }

    #[test]
    fn max2_matches_naive() {
        let mut rng = 17171u64;
        let n = 50usize;
        let data: Vec<(u32, i64)> = (0..n)
            .map(|_| ((xorshift(&mut rng) % 6) as u32, (xorshift(&mut rng) % 20) as i64))
            .collect();
        let seg: Segtree<Max2<i64, u32>> = data.iter().map(|&(k, x)| Max2::from_element(k, x)).collect();

        for _ in 0..300 {
            let (l, r) = random_range(&mut rng, n);
            let mut best = std::collections::BTreeMap::new();
            for &(k, x) in &data[l..r] {
                let e = best.entry(k).or_insert(x);
                *e = (*e).max(x);
            }
            let mut maxs: Vec<i64> = best.into_values().collect();
            maxs.sort_by(|a, b| b.cmp(a));
            let got = seg.prod(l..r);
            assert_eq!(got.first.map(|p| p.0), maxs.first().copied());
            assert_eq!(got.second.map(|p| p.0), maxs.get(1).copied());
            if let (Some(a), Some(b)) = (got.first, got.second) {
                assert_ne!(a.1, b.1);
            }
        }
    }

    #[test]
    fn rolling_hash_matches_naive_polynomial() {
        let mut rng = 31337u64;
        let n = 60usize;
        // 同じ部分文字列が出やすいよう、2文字の小さなアルファベットにする
        let s: Vec<u64> = (0..n).map(|_| xorshift(&mut rng) % 2 + 1).collect();
        let seg: Segtree<RollingHash> = s.iter().map(|&c| RollingHash::from_element(c)).collect();
        let b = RollingHash::base();

        for _ in 0..500 {
            let (l1, r1) = random_range(&mut rng, n);
            let (l2, r2) = random_range(&mut rng, n);
            let naive = s[l1..r1]
                .iter()
                .fold(ModInt61::new(0), |h, &c| h * b + ModInt61::new(c));
            let (h1, h2) = (seg.prod(l1..r1), seg.prod(l2..r2));
            assert_eq!(h1, (b.pow(((r1 - l1) as u64) as usize), naive));
            assert_eq!(h1 == h2, s[l1..r1] == s[l2..r2]);
        }
    }

    #[test]
    fn diameter_matches_naive() {
        use crate::graph::base::Graph;
        let mut rng = 27183u64;
        let n = 40usize;
        let mut g: Graph<i64, false> = Graph::new(n);
        for i in 1..n {
            g.add((xorshift(&mut rng) as usize) % i, i, 1);
        }
        g.build();
        let tree = Rc::new(Tree::new(&g, 0));
        Diameter::set_tree(tree.clone());
        let seg: Segtree<Diameter> = (0..n).map(Diameter::from_vertex).collect();

        for _ in 0..200 {
            let (l, r) = random_range(&mut rng, n);
            let naive = (l..r)
                .flat_map(|a| (l..r).map(move |b| (a, b)))
                .map(|(a, b)| tree.dist(a, b))
                .max();
            assert_eq!(Diameter::eval(&seg.prod(l..r)), naive);
        }
    }

    #[test]
    fn dummy_always_returns_unit() {
        let seg: Segtree<Dummy> = vec![(); 5].into_iter().collect();
        assert_eq!(seg.prod(1..4), ());
        assert_eq!(Dummy::identity(), ());
    }

    #[test]
    fn reverse_flips_noncommutative_op_order() {
        // AddPairは可換なのでReverseで包んでも結果は変わらないはずのテスト、
        // 非可換な例として「文字列連結」を模した最小のモノイドをここで定義する。
        struct Concat;
        impl Monoid for Concat {
            type S = Vec<i64>;
            fn identity() -> Self::S {
                Vec::new()
            }
            fn binary_operation(a: &Self::S, b: &Self::S) -> Self::S {
                let mut v = a.clone();
                v.extend(b.iter().copied());
                v
            }
        }

        let a: Vec<i64> = vec![1];
        let b: Vec<i64> = vec![2];
        assert_eq!(Concat::binary_operation(&a, &b), vec![1, 2]);
        assert_eq!(<Reverse<Concat> as Monoid>::binary_operation(&a, &b), vec![2, 1]);
    }

    // 旧実装(呼ぶたびに二項係数表とべき表を作る版)をそのまま残した基準。
    // k1, k2 は実行時の値。scale が 1 なら FloorSum、a.prod なら FloorSumPq の本体
    fn old_floor_sum_op(
        k1: usize,
        k2: usize,
        a: (&Vec<Vec<i128>>, i128, i128),
        b: &Vec<Vec<i128>>,
        bd: (i128, i128),
        scale: i128,
    ) -> (Vec<Vec<i128>>, i128, i128) {
        let n = k1.max(k2);
        let mut comb = vec![vec![0i128; n + 1]; n + 1];
        comb[0][0] = 1;
        for i in 0..n {
            for j in 0..=i {
                comb[i + 1][j] += comb[i][j];
                comb[i + 1][j + 1] += comb[i][j];
            }
        }
        let mut pow_x = vec![1i128; k1 + 1];
        let mut pow_y = vec![1i128; k2 + 1];
        for i in 0..k1 {
            pow_x[i + 1] = pow_x[i] * a.1;
        }
        for i in 0..k2 {
            pow_y[i + 1] = pow_y[i] * a.2;
        }
        let mut ad = a.0.clone();
        let mut b = b.clone();
        for row in b.iter_mut() {
            for v in row.iter_mut() {
                *v *= scale;
            }
        }
        for i in 0..=k1 {
            for j in (0..=k2).rev() {
                let x = b[i][j];
                for k in j + 1..=k2 {
                    b[i][k] += comb[k][j] * pow_y[k - j] * x;
                }
            }
        }
        for j in 0..=k2 {
            for i in (0..=k1).rev() {
                for k in i..=k1 {
                    ad[k][j] += comb[k][i] * pow_x[k - i] * b[i][j];
                }
            }
        }
        (ad, a.1 + bd.0, a.2 + bd.1)
    }

    #[test]
    fn floor_sum_matches_old_per_call_tables() {
        let mut rng = 12345u64;
        let mut r = || (xorshift(&mut rng) % 7) as i128;
        for _ in 0..200 {
            let mk = |r: &mut dyn FnMut() -> i128| FloorSumPqData::<i128> {
                dp: (0..3).map(|_| (0..4).map(|_| r()).collect()).collect(),
                dx: r(),
                dy: r(),
                prod: r() + 1,
            };
            let (a, b) = (mk(&mut r), mk(&mut r));
            let (dp, dx, dy) = old_floor_sum_op(2, 3, (&a.dp, a.dx, a.dy), &b.dp, (b.dx, b.dy), 1);
            let got = FloorSum::<i128, 2, 3>::binary_operation(
                &FloorSumData { dp: a.dp.clone(), dx: a.dx, dy: a.dy },
                &FloorSumData { dp: b.dp.clone(), dx: b.dx, dy: b.dy },
            );
            assert_eq!((got.dp, got.dx, got.dy), (dp, dx, dy));
            let (dp, dx, dy) = old_floor_sum_op(2, 3, (&a.dp, a.dx, a.dy), &b.dp, (b.dx, b.dy), a.prod);
            let got = FloorSumPq::<i128, 2, 3>::binary_operation(&a, &b);
            assert_eq!((got.dp, got.dx, got.dy, got.prod), (dp, dx, dy, a.prod * b.prod));
        }
    }

    #[test]
    fn min2_max2_match_old_sort_version() {
        let mut rng = 777u64;
        let mut mk = || {
            let mut o = || {
                let v = xorshift(&mut rng);
                (v % 3 != 0).then(|| ((v >> 8) as i64 % 5, (v >> 16) as u8 % 3))
            };
            let (f, s) = (o(), o());
            (f, s)
        };
        for _ in 0..2000 {
            let (x, y) = (mk(), mk());
            let c: Vec<(i64, u8)> = [x.0, x.1, y.0, y.1].into_iter().flatten().collect();
            for max in [false, true] {
                let mut c = c.clone();
                if max {
                    c.sort_by(|a, b| b.0.cmp(&a.0));
                } else {
                    c.sort_by(|a, b| a.0.cmp(&b.0));
                }
                let first = c.first().copied();
                let second = first.and_then(|(_, k)| c.iter().copied().find(|e| e.1 != k));
                if max {
                    let r = Max2::<i64, u8>::binary_operation(
                        &Max2Data { first: x.0, second: x.1 },
                        &Max2Data { first: y.0, second: y.1 },
                    );
                    assert_eq!((r.first, r.second), (first, second));
                } else {
                    let r = Min2::<i64, u8>::binary_operation(
                        &Min2Data { first: x.0, second: x.1 },
                        &Min2Data { first: y.0, second: y.1 },
                    );
                    assert_eq!((r.first, r.second), (first, second));
                }
            }
        }
    }
}
