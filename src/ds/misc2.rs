//! 移植元: https://maspypy.github.io/library/ds/decremental_fastset.hpp
//! ほか incremental_rectangle_union.hpp, monotone/prefix_add_append_get_max.hpp, point_set_range_sum_sqrt.hpp,
//! power_query.hpp, range_max_change.hpp, range_min_change.hpp, range_mex_change.hpp,
//! sparse_table/sparse_table_on_segtree.hpp, sparse_table/xor_disjoint_sparse_table.hpp,
//! static_range_product_group.hpp, prefix_sum.hpp, sum_over_bit_positions.hpp, unionfind/dynamic_unionfind.hpp,
//! sortable_array.hpp, sqrt_tree.hpp

use crate::alg::group::Group;
use crate::ds::bit_array::BitArray;
use crate::ds::dynamic_array::DynamicArray;
use crate::ds::fastset::FastSet;
use crate::ds::sparse_table::{DisjointSparseTable, SparseTable};
use ac_library::{Dsu, Min, Monoid, Segtree};
use std::collections::BTreeMap;
use std::ops::{Add, AddAssign};

// region: DecrementalFastSet
/// 削除だけできる集合 {0, ..., n-1}。`next` / `prev` がならしでほぼ O(1)(64 個ずつの語と UnionFind)。
pub struct DecrementalFastSet {
    n: usize,
    words: usize,
    dat: Vec<u64>,
    uf: Dsu,
    lo: Vec<usize>,
    hi: Vec<usize>,
}

impl DecrementalFastSet {
    /// 0, ..., n-1 が全部入った状態で始める。
    pub fn new(n: usize) -> Self {
        let words = n.div_ceil(64);
        let mut dat = vec![!0u64; words];
        if words > 0 {
            *dat.last_mut().unwrap() = !0u64 >> (64 * words - n);
        }
        DecrementalFastSet {
            n,
            words,
            dat,
            uf: Dsu::new(words + 2),
            lo: (0..words + 2).collect(),
            hi: (0..words + 2).collect(),
        }
    }

    pub fn contains(&self, i: usize) -> bool {
        self.dat[i / 64] & (1 << (i & 63)) != 0
    }

    pub fn remove(&mut self, i: usize) {
        let (a, b) = (i / 64, i & 63);
        if self.dat[a] & (1 << b) == 0 {
            return;
        }
        self.dat[a] &= !(1u64 << b);
        if self.dat[a] == 0 {
            // 語 a が空になった。番兵のぶん 1 ずらした添字で、左隣の組に併合する
            let i = a + 1;
            let (l, r) = (self.lo[self.uf.leader(i - 1)], self.hi[self.uf.leader(i)]);
            self.uf.merge(i, i - 1);
            let root = self.uf.leader(i);
            self.lo[root] = l;
            self.hi[root] = r;
        }
    }

    /// i 以下で最大の要素。
    pub fn prev(&mut self, i: usize) -> Option<usize> {
        if self.n == 0 {
            return None;
        }
        let i = i.min(self.n - 1);
        let (a, b) = (i / 64, i & 63);
        let x = self.dat[a] & (!0u64 >> (63 - b));
        if x != 0 {
            return Some(64 * a + x.ilog2() as usize);
        }
        // a - 1 以下で空でない語
        let w = self.lo[self.uf.leader(a)];
        (w > 0).then(|| 64 * (w - 1) + self.dat[w - 1].ilog2() as usize)
    }

    /// i 以上で最小の要素。
    pub fn next(&mut self, i: usize) -> Option<usize> {
        if i >= self.n {
            return None;
        }
        let (a, b) = (i / 64, i & 63);
        let x = self.dat[a] >> b;
        if x != 0 {
            return Some(i + x.trailing_zeros() as usize);
        }
        // a + 1 以上で空でない語
        let w = self.hi[self.uf.leader(a + 1)];
        (w < self.words).then(|| 64 * w + self.dat[w].trailing_zeros() as usize)
    }
}
// endregion

// region: IncrementalRectangleUnion
/// 長方形 [0, x] × [0, y] を足していき、和集合の面積を保つ。階段の形を BTreeMap で持つ。
pub struct IncrementalRectangleUnion {
    /// 段の右端 -> 高さ
    mp: BTreeMap<i64, i64>,
    area: i64,
}

impl Default for IncrementalRectangleUnion {
    fn default() -> Self {
        Self::new()
    }
}

impl IncrementalRectangleUnion {
    const INF: i64 = 1 << 60;

    pub fn new() -> Self {
        IncrementalRectangleUnion {
            mp: BTreeMap::from([(0, Self::INF), (Self::INF, 0)]),
            area: 0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    pub fn area(&self) -> i64 {
        self.area
    }

    /// [0, x] × [0, y] を足し、足したあとの面積を返す。
    pub fn add(&mut self, x: i64, y: i64) -> i64 {
        assert!((0..Self::INF).contains(&x) && (0..Self::INF).contains(&y));
        if x == 0 || y == 0 {
            return self.area;
        }
        let (&rx, &ry) = self.mp.range(x..).next().unwrap();
        if ry >= y {
            return self.area;
        }
        if x < rx {
            self.mp.insert(x, ry);
        }
        let mut cur = x;
        loop {
            let y2 = self.mp.remove(&cur).unwrap();
            let (&x1, &y1) = self.mp.range(..cur).next_back().unwrap();
            self.area -= (cur - x1) * y2;
            cur = x1;
            if y1 >= y {
                break;
            }
        }
        self.mp.insert(x, y);
        self.area += (x - cur) * y;
        self.area
    }
}
// endregion

// region: PrefixAddAppendGetMax
/// 列に対する「接頭辞への加算(x >= 0)」「末尾への追加」「全体の max」。ならしでほぼ O(1)。
/// 接頭辞 max が更新される位置と、その増分だけを持つ。
pub struct PrefixAddAppendGetMax {
    uf: Dsu,
    range: Vec<(usize, usize)>,
    dat: Vec<i64>,
    max: i64,
}

impl PrefixAddAppendGetMax {
    /// 多くとも `max_n` 個まで追加できる。
    pub fn new(max_n: usize) -> Self {
        PrefixAddAppendGetMax {
            uf: Dsu::new(max_n),
            range: vec![(0, 0); max_n],
            dat: Vec::with_capacity(max_n),
            max: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.dat.len()
    }

    pub fn is_empty(&self) -> bool {
        self.dat.is_empty()
    }

    pub fn append(&mut self, x: i64) {
        let i = self.dat.len();
        self.range[i] = (i, i + 1);
        if i == 0 {
            self.max = x;
            self.dat.push(x);
        } else if x > self.max {
            self.dat.push(x - self.max);
            self.max = x;
        } else {
            self.dat.push(0);
            self.merge(i);
        }
    }

    fn merge(&mut self, i: usize) {
        let (a, b) = (self.uf.leader(i - 1), self.uf.leader(i));
        let c = self.uf.merge(a, b);
        self.range[c] = (self.range[a].0, self.range[b].1);
    }

    /// [0, i) に x を足す。x >= 0。
    pub fn prefix_add(&mut self, i: usize, mut x: i64) {
        assert!(i <= self.dat.len() && x >= 0);
        if i == 0 {
            return;
        }
        self.dat[0] += x;
        self.max += x;
        if i == self.dat.len() {
            return;
        }
        while x > 0 {
            let (l, r) = self.range[self.uf.leader(i)];
            let p = if l == i { l } else { r };
            if p == self.dat.len() {
                return;
            }
            let z = x.min(self.dat[p]);
            self.dat[p] -= z;
            x -= z;
            self.max -= z;
            if self.dat[p] == 0 {
                self.merge(p);
            }
        }
    }

    /// 全体の max。空なら `None`。
    pub fn get_max(&self) -> Option<i64> {
        (!self.dat.is_empty()).then_some(self.max)
    }
}
// endregion

// region: PointSetRangeSumSqrt requires=Group
/// 1 点更新 O(1)・区間和 O(sqrt N) の平方分割。更新が区間和よりずっと多いときに使う。可換群。
pub struct PointSetRangeSumSqrt<G: Group> {
    n: usize,
    b_sz: usize,
    a: Vec<G::S>,
    b: Vec<G::S>,
    total: G::S,
}

impl<G: Group> PointSetRangeSumSqrt<G> {
    /// ブロック幅 256。
    pub fn new(v: Vec<G::S>) -> Self {
        Self::with_block_size(v, 256)
    }

    /// ブロック幅は sqrt(N / 2) が目安。
    pub fn with_block_size(mut a: Vec<G::S>, b_sz: usize) -> Self {
        let n = a.len();
        let b_num = n.div_ceil(b_sz);
        a.resize(b_sz * b_num, G::identity());
        let b: Vec<G::S> = a
            .chunks(b_sz)
            .map(|c| c.iter().fold(G::identity(), |x, y| G::binary_operation(&x, y)))
            .collect();
        let total = b.iter().fold(G::identity(), |x, y| G::binary_operation(&x, y));
        PointSetRangeSumSqrt { n, b_sz, a, b, total }
    }

    pub fn sum_all(&self) -> G::S {
        self.total.clone()
    }

    /// [l, r) の和。
    pub fn sum(&self, l: usize, r: usize) -> G::S {
        assert!(l <= r && r <= self.n);
        let (mut add, mut sub) = (G::identity(), G::identity());
        let op = |x: &mut G::S, y: &G::S| *x = G::binary_operation(x, y);
        // 端の半端なブロックは、近い側の境界から足す(または引く)ので 1 回で高々 b_sz / 2 個で済む
        let (mut b1, k1) = (l / self.b_sz, l % self.b_sz);
        if k1 <= self.b_sz / 2 {
            self.a[b1 * self.b_sz..l].iter().for_each(|y| op(&mut sub, y));
        } else {
            b1 += 1;
            self.a[l..b1 * self.b_sz].iter().for_each(|y| op(&mut add, y));
        }
        let (mut b2, k2) = (r / self.b_sz, r % self.b_sz);
        if k2 <= self.b_sz / 2 {
            self.a[b2 * self.b_sz..r].iter().for_each(|y| op(&mut add, y));
        } else {
            b2 += 1;
            self.a[r..b2 * self.b_sz].iter().for_each(|y| op(&mut sub, y));
        }
        if b2 - b1 <= self.b.len() / 2 {
            self.b[b1..b2].iter().for_each(|y| op(&mut add, y));
        } else {
            op(&mut add, &self.total);
            self.b[..b1].iter().for_each(|y| op(&mut sub, y));
            self.b[b2..].iter().for_each(|y| op(&mut sub, y));
        }
        G::binary_operation(&add, &G::inverse(&sub))
    }

    pub fn add(&mut self, k: usize, x: &G::S) {
        assert!(k < self.n);
        self.total = G::binary_operation(&self.total, x);
        self.a[k] = G::binary_operation(&self.a[k], x);
        self.b[k / self.b_sz] = G::binary_operation(&self.b[k / self.b_sz], x);
    }

    pub fn set(&mut self, k: usize, x: &G::S) {
        let d = G::binary_operation(x, &G::inverse(&self.a[k]));
        self.add(k, &d);
    }

    pub fn get(&self, k: usize) -> G::S {
        self.a[k].clone()
    }
}
// endregion

// region: PowerQuery
/// 決まった底 a のべき乗 a^n を何度も聞く。B 進の桁ごとに a^(r B^k) を前計算し、1 回を桁数ぶんの積で答える。
pub struct PowerQuery<M: Monoid, const B: usize = 1024> {
    dat: Vec<Vec<M::S>>,
}

impl<M: Monoid, const B: usize> PowerQuery<M, B> {
    pub fn new(a: M::S) -> Self {
        assert!(B >= 2);
        PowerQuery {
            dat: vec![Self::make_pow(&a)],
        }
    }

    fn make_pow(a: &M::S) -> Vec<M::S> {
        let mut res = Vec::with_capacity(B + 1);
        res.push(M::identity());
        for i in 0..B {
            res.push(M::binary_operation(&res[i], a));
        }
        res
    }

    /// a^n
    pub fn pow(&mut self, n: usize) -> M::S {
        self.get_list(n)
            .iter()
            .fold(M::identity(), |x, y| M::binary_operation(&x, y))
    }

    /// 掛けると a^n になる要素の列(行列をベクトルに順に掛けるときなどに使う)。
    pub fn get_list(&mut self, n: usize) -> Vec<M::S> {
        let mut n = n as u64;
        let mut lst = vec![];
        let mut k = 0;
        while n > 0 {
            let r = (n % B as u64) as usize;
            n /= B as u64;
            if self.dat.len() == k {
                let nxt = Self::make_pow(&self.dat[k - 1][B]);
                self.dat.push(nxt);
            }
            lst.push(self.dat[k][r].clone());
            k += 1;
        }
        lst
    }
}
// endregion

// region: RangeMaxChange
type LeftEvent<T> = (usize, usize, usize, Option<T>, T);

/// 端 p を 1 つずつ右へ動かしたときに、区間 max の表がどう変わるかを区間ごとの変更として列挙する
/// (`MAX = false` なら min)。変更の個数は全体で O(N)。`RangeMaxChange<T>` / `RangeMinChange<T>` として使う。
/// - `right_change`: ANS[i] = max(A[i..p]) を管理(右端が伸びる)
/// - `left_change`: ANS[i] = max(A[p..i]) を管理(左端が縮む)。先に `left_init` を呼ぶ
///
/// 空区間の値は `None`。
pub struct RangeExtChange<T, const MAX: bool> {
    a: Vec<T>,
    pl: usize,
    pr: usize,
    prepared: bool,
    st_right: Vec<(usize, T)>,
    event_left: Vec<LeftEvent<T>>,
}
pub type RangeMaxChange<T> = RangeExtChange<T, true>;
pub type RangeMinChange<T> = RangeExtChange<T, false>;

impl<T: Copy + PartialOrd, const MAX: bool> RangeExtChange<T, MAX> {
    pub fn new(a: Vec<T>) -> Self {
        RangeExtChange {
            a,
            pl: 0,
            pr: 0,
            prepared: false,
            st_right: vec![],
            event_left: vec![],
        }
    }

    /// x が y に負ける(y 以下 / y 以上)。
    #[inline]
    fn beaten(x: T, y: T) -> bool {
        if MAX { x <= y } else { x >= y }
    }

    /// p = i から p = i + 1 へ。i ∈ [l, r) の ANS[i] が before から after に変わるたびに `f(l, r, before, after)`。
    pub fn right_change(&mut self, i: usize, mut f: impl FnMut(usize, usize, Option<T>, T)) {
        assert!(i < self.a.len() && self.pr == i);
        self.pr += 1;
        let x = self.a[i];
        let mut r = i;
        f(i, i + 1, None, x);
        while let Some(&(l, v)) = self.st_right.last() {
            if !Self::beaten(v, x) {
                break;
            }
            self.st_right.pop();
            if v != x {
                f(l, r, Some(v), x);
            }
            r = l;
        }
        self.st_right.push((r, x));
    }

    /// p = 0 のときの表 ANS[i] = max(A[0..i])(i ∈ [0, N])を、`f(l, r, 値)` で区間ごとに渡す。
    pub fn left_init(&mut self, mut f: impl FnMut(usize, usize, Option<T>)) {
        assert!(!self.prepared);
        self.prepared = true;
        let n = self.a.len();
        let mut st: Vec<(usize, T)> = vec![];
        for i in (0..n).rev() {
            let x = self.a[i];
            let mut r = i + 2;
            self.event_left.push((i, i + 1, r, None, x));
            while let Some(&(rr, v)) = st.last() {
                if !Self::beaten(v, x) {
                    break;
                }
                st.pop();
                if v != x {
                    self.event_left.push((i, r, rr, Some(v), x));
                }
                r = rr;
            }
            st.push((r, x));
        }
        f(0, 1, None);
        let mut l = 1;
        for &(r, x) in st.iter().rev() {
            f(l, r, Some(x));
            l = r;
        }
    }

    /// p = i から p = i + 1 へ。i ∈ [l, r) の ANS[i] が before から after に変わるたびに `f(l, r, before, after)`。
    pub fn left_change(&mut self, i: usize, mut f: impl FnMut(usize, usize, T, Option<T>)) {
        assert!(i < self.a.len() && self.pl == i && self.prepared);
        self.pl += 1;
        while let Some(&(j, l, r, a, b)) = self.event_left.last() {
            if j != i {
                break;
            }
            self.event_left.pop();
            f(l, r, b, a);
        }
    }
}
// endregion

// region: RangeMexChange
/// A[i] を順に足していき、j ごとの mex(A[j..=i]) がどの区間でどう変わるかを列挙する。
/// 変更の個数は全体で O(N)。まだ足していない j の値は 0 とみなす。
pub struct RangeMexChange {
    n: usize,
    last: Vec<i32>,
    seg: Segtree<Min<i32>>,
    nxt_i: usize,
}

impl RangeMexChange {
    pub fn new(n: usize) -> Self {
        let last = vec![-1; n + 1];
        RangeMexChange {
            n,
            seg: Segtree::from(last.clone()),
            last,
            nxt_i: 0,
        }
    }

    /// A[i] = x を足す。j ∈ [l, r) の mex が before から after に変わるたびに `change(l, r, before, after)`。
    pub fn add(&mut self, i: usize, x: usize, mut change: impl FnMut(usize, usize, usize, usize)) {
        assert!(i == self.nxt_i && i < self.n);
        self.nxt_i += 1;
        let x = x.min(self.n);
        let p = self.last[x];
        let mut r = if x == 0 { i as i32 + 1 } else { self.seg.prod(0..x) + 1 };
        self.last[x] = i as i32;
        self.seg.set(x, i as i32);
        while p + 1 < r {
            let y = self.seg.max_right(x + 1, |&v| v >= r - 1);
            let l = (p + 1).max(self.last[y] + 1);
            change(l as usize, r as usize, x, y);
            r = l;
        }
    }
}
// endregion

// region: SparseTableOnSegtree requires=SparseTable,DisjointSparseTable
/// `SparseTableOnSegtree` に載せられる静的な区間積の構造。
pub trait StaticRangeProd: From<Vec<<Self::M as Monoid>::S>> {
    type M: Monoid;
    fn range_prod(&self, l: usize, r: usize) -> <Self::M as Monoid>::S;
}
impl<M: Monoid> StaticRangeProd for SparseTable<M> {
    type M = M;
    fn range_prod(&self, l: usize, r: usize) -> M::S {
        self.prod(l, r)
    }
}
impl<M: Monoid> StaticRangeProd for DisjointSparseTable<M> {
    type M = M;
    fn range_prod(&self, l: usize, r: usize) -> M::S {
        self.prod(l, r)
    }
}

/// 書き換えの無い H × W の表の長方形の積。行方向のセグ木の各ノードに、列方向の sparse table を載せる。
/// 構築 O(HW log W)、1 回 O(log H)。可換モノイド(`SparseTable` を載せるなら冪等)。
pub struct SparseTableOnSegtree<ST: StaticRangeProd> {
    h: usize,
    w: usize,
    dat: Vec<ST>,
}

impl<ST: StaticRangeProd> SparseTableOnSegtree<ST> {
    pub fn new(v: &[Vec<<ST::M as Monoid>::S>]) -> Self {
        let h = v.len();
        let w = if h == 0 { 0 } else { v[0].len() };
        let mut rows: Vec<Vec<<ST::M as Monoid>::S>> = vec![vec![]; 2 * h];
        for i in 0..h {
            rows[h + i] = v[i].clone();
        }
        for i in (1..h).rev() {
            rows[i] = (0..w)
                .map(|j| ST::M::binary_operation(&rows[2 * i][j], &rows[2 * i + 1][j]))
                .collect();
        }
        SparseTableOnSegtree {
            h,
            w,
            dat: rows.into_iter().map(ST::from).collect(),
        }
    }

    /// [xl, xr) x [yl, yr) の積。
    pub fn prod(&self, xl: usize, xr: usize, yl: usize, yr: usize) -> <ST::M as Monoid>::S {
        assert!(xl <= xr && xr <= self.h && yl <= yr && yr <= self.w);
        let mut res = ST::M::identity();
        let (mut xl, mut xr) = (xl + self.h, xr + self.h);
        while xl < xr {
            if xl & 1 == 1 {
                res = ST::M::binary_operation(&res, &self.dat[xl].range_prod(yl, yr));
                xl += 1;
            }
            if xr & 1 == 1 {
                xr -= 1;
                res = ST::M::binary_operation(&res, &self.dat[xr].range_prod(yl, yr));
            }
            xl >>= 1;
            xr >>= 1;
        }
        res
    }
}
// endregion

// region: XorDisjointSparseTable
/// 書き換えの無い長さ 2^k の列で、添字に xor をかけた並びの区間積 a[x^l] a[x^(l+1)] ... a[x^(r-1)] を
/// O(log N) で答える。非可換でもよい。メモリ O(N log N)。
pub struct XorDisjointSparseTable<M: Monoid> {
    log: usize,
    /// dat[k][i] = a[i^0] a[i^1] ... a[i^(2^k - 1)]
    dat: Vec<Vec<M::S>>,
}

impl<M: Monoid> XorDisjointSparseTable<M> {
    pub fn new(v: Vec<M::S>) -> Self {
        assert!(v.len().is_power_of_two());
        let log = v.len().trailing_zeros() as usize;
        let mut dat = vec![v];
        for k in 0..log {
            let nxt: Vec<M::S> = (0..1usize << log)
                .map(|i| M::binary_operation(&dat[k][i], &dat[k][i ^ (1 << k)]))
                .collect();
            dat.push(nxt);
        }
        XorDisjointSparseTable { log, dat }
    }

    pub fn prod(&self, mut l: usize, mut r: usize, xor_val: usize) -> M::S {
        assert!(l <= r && r <= 1 << self.log && xor_val < 1 << self.log);
        let (mut xl, mut xr) = (M::identity(), M::identity());
        for k in 0..=self.log {
            if l >= r {
                break;
            }
            if l & (1 << k) != 0 {
                xl = M::binary_operation(&xl, &self.dat[k][l ^ xor_val]);
                l += 1 << k;
            }
            if r & (1 << k) != 0 {
                r -= 1 << k;
                xr = M::binary_operation(&self.dat[k][r ^ xor_val], &xr);
            }
        }
        M::binary_operation(&xl, &xr)
    }
}
// endregion

// region: StaticRangeProductGroup requires=Group
/// 累積積。群(逆元がある)の列の区間積を O(1) で答える。和なら累積和そのもの。
pub struct StaticRangeProductGroup<G: Group> {
    dat: Vec<G::S>,
}

impl<G: Group> StaticRangeProductGroup<G> {
    pub fn new(a: &[G::S]) -> Self {
        let mut dat = Vec::with_capacity(a.len() + 1);
        dat.push(G::identity());
        for (i, x) in a.iter().enumerate() {
            dat.push(G::binary_operation(&dat[i], x));
        }
        StaticRangeProductGroup { dat }
    }

    pub fn prod(&self, l: usize, r: usize) -> G::S {
        assert!(l <= r && r < self.dat.len());
        G::binary_operation(&G::inverse(&self.dat[l]), &self.dat[r])
    }
}
// endregion

// region: SumOverBitPositions requires=BitArray
/// 重み wt[i] の列に対して、ビット列 x の立っている位置の重みの和 Σ x[i] wt[i] を区間で求める。
/// 11 ビットごとの表を引くので、1 語(64 ビット)あたり 6 回の足し算で済む。メモリは N / 64 × 6 × 2048 要素。
pub struct SumOverBitPositions<T> {
    n: usize,
    base: Vec<T>,
    table: Vec<T>,
}

impl<T: Copy + Default + Add<Output = T>> SumOverBitPositions<T> {
    pub fn new(wt: &[T]) -> Self {
        let n = wt.len();
        let nb = n.div_ceil(64);
        let mut table = vec![T::default(); (nb * 6) << 11];
        for block in 0..nb {
            for k in 0..6 {
                let b = (6 * block + k) << 11;
                for i in 0..11 {
                    let idx = 64 * block + 11 * k + i;
                    let x = if (k < 5 || i < 9) && idx < n {
                        wt[idx]
                    } else {
                        T::default()
                    };
                    for s in 0..1usize << i {
                        table[b + (s | 1 << i)] = table[b + s] + x;
                    }
                }
            }
        }
        SumOverBitPositions {
            n,
            base: wt.to_vec(),
            table,
        }
    }

    /// x の [l, r) で立っている位置の重みの和。
    pub fn query<S: Default + AddAssign + From<T>>(&self, x: &BitArray, mut l: usize, mut r: usize) -> S {
        assert!(l <= r && r <= self.n);
        let mut ans = S::default();
        while l < r && l & 63 != 0 {
            if x.get(l) {
                ans += self.base[l].into();
            }
            l += 1;
        }
        while l < r && r & 63 != 0 {
            r -= 1;
            if x.get(r) {
                ans += self.base[r].into();
            }
        }
        for b in l / 64..r / 64 {
            let s = x.dat[b];
            for k in 0..6 {
                ans += self.table[((b * 6 + k) << 11) + (s >> (11 * k) & 2047) as usize].into();
            }
        }
        ans
    }
}
// endregion

// region: DynamicUnionFind requires=DynamicArray
/// 永続配列の上の UnionFind(経路圧縮なし、サイズによる併合)。根(版)を `usize` で持ち回る。
/// `PERSISTENT = true` なら `merge` が新しい版を返し、古い版も使える。
pub struct DynamicUnionFind<const PERSISTENT: bool> {
    pa: DynamicArray<i32, PERSISTENT>,
}

impl<const PERSISTENT: bool> Default for DynamicUnionFind<PERSISTENT> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const PERSISTENT: bool> DynamicUnionFind<PERSISTENT> {
    pub fn new() -> Self {
        DynamicUnionFind {
            pa: DynamicArray::new(-1),
        }
    }

    /// 全頂点がばらばらの版。
    pub fn new_root(&mut self) -> usize {
        self.pa.new_root()
    }

    pub fn root(&self, c: usize, mut x: usize) -> usize {
        loop {
            let p = self.pa.get(c, x);
            if p < 0 {
                return x;
            }
            x = p as usize;
        }
    }

    /// 併合したあとの版と、実際に併合したかどうか。
    pub fn merge(&mut self, c: usize, x: usize, y: usize) -> (usize, bool) {
        let (mut x, mut y) = (self.root(c, x), self.root(c, y));
        if x == y {
            return (c, false);
        }
        if -self.pa.get(c, x) < -self.pa.get(c, y) {
            std::mem::swap(&mut x, &mut y);
        }
        let new_sz = self.pa.get(c, x) + self.pa.get(c, y);
        let c = self.pa.set(c, x, new_sz);
        let c = self.pa.set(c, y, x as i32);
        (c, true)
    }

    pub fn size(&self, c: usize, x: usize) -> usize {
        (-self.pa.get(c, self.root(c, x))) as usize
    }
}
// endregion

// region: SortableArray requires=FastSet
/// 区間を昇順・降順に並べ替えられる整数列(値は 0 以上 `key_max` 未満、重複してよい)。
/// 並べ替えた区間を値の動的セグ木 1 本にまとめる。並べ替えはならし O(log key_max)。
pub struct SortableArray {
    n: usize,
    key_max: usize,
    /// (個数, 左の子, 右の子)。0 番は「ノードなし」
    node: Vec<(u32, u32, u32)>,
    ss: FastSet,
    root: Vec<u32>,
    rev: Vec<bool>,
}

impl SortableArray {
    pub fn new(key_max: usize, key: &[usize]) -> Self {
        let n = key.len();
        let mut s = SortableArray {
            n,
            key_max,
            node: vec![(0, 0, 0)],
            ss: FastSet::from_fn(n, |_| true),
            root: vec![0; n],
            rev: vec![false; n],
        };
        for (i, &k) in key.iter().enumerate() {
            assert!(k < key_max);
            s.root[i] = s.new_node(0);
            s.set_rec(s.root[i], 0, key_max, k);
        }
        s
    }

    pub fn set(&mut self, i: usize, key: usize) {
        assert!(key < self.key_max);
        self.split_at(i);
        self.split_at(i + 1);
        self.rev[i] = false;
        self.root[i] = self.new_node(0);
        self.set_rec(self.root[i], 0, self.key_max, key);
    }

    pub fn sort_inc(&mut self, l: usize, r: usize) {
        assert!(l <= r && r <= self.n);
        if l == r {
            return;
        }
        self.split_at(l);
        self.split_at(r);
        loop {
            let i = self.ss.next(l + 1).unwrap_or(self.n);
            if i == r {
                break;
            }
            self.root[l] = self.merge(0, self.key_max, self.root[l], self.root[i]);
            self.ss.remove(i);
        }
        self.rev[l] = false;
    }

    pub fn sort_dec(&mut self, l: usize, r: usize) {
        if l == r {
            return;
        }
        self.sort_inc(l, r);
        self.rev[l] = true;
    }

    pub fn get_all(&self) -> Vec<usize> {
        let mut key = Vec::with_capacity(self.n);
        for i in 0..self.n {
            if self.ss.contains(i) {
                self.collect(self.root[i], 0, self.key_max, self.rev[i], &mut key);
            }
        }
        key
    }

    pub fn get(&self, idx: usize) -> usize {
        let i = self.ss.prev(idx).unwrap();
        let mut k = (idx - i) as u32;
        let mut c = self.root[i] as usize;
        if self.rev[i] {
            k = self.node[c].0 - 1 - k;
        }
        let (mut l, mut r) = (0, self.key_max);
        while r > l + 1 {
            let m = (l + r) / 2;
            let s = self.node[self.node[c].1 as usize].0;
            if k < s {
                c = self.node[c].1 as usize;
                r = m;
            } else {
                k -= s;
                c = self.node[c].2 as usize;
                l = m;
            }
        }
        l
    }

    fn collect(&self, c: u32, l: usize, r: usize, rev: bool, key: &mut Vec<usize>) {
        let (size, cl, cr) = self.node[c as usize];
        if c == 0 || size == 0 {
            return;
        }
        if r == l + 1 {
            key.extend(std::iter::repeat_n(l, size as usize));
            return;
        }
        let m = (l + r) / 2;
        if !rev {
            self.collect(cl, l, m, rev, key);
            self.collect(cr, m, r, rev, key);
        } else {
            self.collect(cr, m, r, rev, key);
            self.collect(cl, l, m, rev, key);
        }
    }

    fn split_at(&mut self, x: usize) {
        if x == self.n || self.ss.contains(x) {
            return;
        }
        let a = self.ss.prev(x).unwrap();
        let b = self.ss.next(a + 1).unwrap_or(self.n);
        self.ss.insert(x);
        if !self.rev[a] {
            let (nl, nr) = self.split(self.root[a], 0, self.key_max, (x - a) as u32);
            self.root[a] = nl;
            self.root[x] = nr;
            self.rev[x] = false;
        } else {
            let (nl, nr) = self.split(self.root[a], 0, self.key_max, (b - x) as u32);
            self.root[a] = nr;
            self.root[x] = nl;
            self.rev[x] = true;
        }
    }

    fn new_node(&mut self, size: u32) -> u32 {
        self.node.push((size, 0, 0));
        self.node.len() as u32 - 1
    }

    fn split(&mut self, n: u32, l: usize, r: usize, k: u32) -> (u32, u32) {
        if k == 0 {
            return (0, n);
        }
        let (size, nl0, nr0) = self.node[n as usize];
        if k == size {
            return (n, 0);
        }
        if r == l + 1 {
            self.node[n as usize].0 = k;
            let b = self.new_node(size - k);
            return (n, b);
        }
        let s = self.node[nl0 as usize].0;
        let b = self.new_node(0);
        let m = (l + r) / 2;
        if k <= s {
            let (a, c) = self.split(nl0, l, m, k);
            self.node[b as usize].1 = c;
            self.node[b as usize].2 = nr0;
            self.node[n as usize].1 = a;
            self.node[n as usize].2 = 0;
        } else {
            let (a, c) = self.split(nr0, m, r, k - s);
            self.node[n as usize].2 = a;
            self.node[b as usize].2 = c;
        }
        self.update(n);
        self.update(b);
        (n, b)
    }

    fn merge(&mut self, l: usize, r: usize, a: u32, b: u32) -> u32 {
        if a == 0 {
            return b;
        }
        if b == 0 {
            return a;
        }
        if r == l + 1 {
            self.node[a as usize].0 += self.node[b as usize].0;
            return a;
        }
        let m = (l + r) / 2;
        let cl = self.merge(l, m, self.node[a as usize].1, self.node[b as usize].1);
        let cr = self.merge(m, r, self.node[a as usize].2, self.node[b as usize].2);
        self.node[a as usize].1 = cl;
        self.node[a as usize].2 = cr;
        self.update(a);
        a
    }

    fn update(&mut self, n: u32) {
        let (_, l, r) = self.node[n as usize];
        if l == 0 && r == 0 {
            return;
        }
        self.node[n as usize].0 = self.node[l as usize].0 + self.node[r as usize].0;
    }

    fn set_rec(&mut self, n: u32, l: usize, r: usize, k: usize) {
        if r == l + 1 {
            self.node[n as usize].0 = 1;
            return;
        }
        let m = (l + r) / 2;
        if k < m {
            if self.node[n as usize].1 == 0 {
                let c = self.new_node(0);
                self.node[n as usize].1 = c;
            }
            self.set_rec(self.node[n as usize].1, l, m, k);
        } else {
            if self.node[n as usize].2 == 0 {
                let c = self.new_node(0);
                self.node[n as usize].2 = c;
            }
            self.set_rec(self.node[n as usize].2, m, r, k);
        }
        self.update(n);
    }
}
// endregion

// region: SqrtTree
/// 書き換えの無い列の区間積を O(1)(演算 2 回まで)で答える。冪等でなくてよい。長さは 2^24 まで。
/// 幅 8・64・4096 の 3 段のブロックで、ブロック内の接頭辞積・接尾辞積と、ブロックどうしの間の積を持つ。
pub struct SqrtTree<M: Monoid> {
    a: Vec<M::S>,
    pref: Vec<Vec<M::S>>,
    suff: Vec<Vec<M::S>>,
    between: Vec<Vec<M::S>>,
}

impl<M: Monoid> SqrtTree<M> {
    const SZ: [usize; 3] = [8, 64, 4096];

    pub fn new(a: Vec<M::S>) -> Self {
        let n = a.len();
        assert!(n <= 1 << 24);
        let mut pref = vec![a.clone(); 3];
        let mut suff = vec![a.clone(); 3];
        let mut between = vec![vec![]; 3];
        for k in 0..3 {
            let mask = Self::SZ[k] - 1;
            for i in 0..n {
                if i & mask != 0 {
                    pref[k][i] = M::binary_operation(&pref[k][i - 1], &a[i]);
                }
            }
            for i in (0..n).rev() {
                if i & mask != 0 {
                    suff[k][i - 1] = M::binary_operation(&a[i - 1], &suff[k][i]);
                }
            }
            let sz = Self::SZ[k];
            let mut s = 0;
            for r in 0..n / sz {
                if r % sz == 0 {
                    s = r;
                }
                between[k].push(suff[k][sz * r].clone());
                for l in (s..r).rev() {
                    let v = M::binary_operation(&suff[k][sz * l], between[k].last().unwrap());
                    between[k].push(v);
                }
            }
        }
        SqrtTree { a, pref, suff, between }
    }

    pub fn prod(&self, l: usize, r: usize) -> M::S {
        assert!(l <= r && r <= self.a.len());
        if l == r {
            return M::identity();
        }
        if l + 1 == r {
            return self.a[l].clone();
        }
        let r = r - 1;
        let top = (l ^ r).ilog2();
        let k = match top {
            0..=2 => {
                // 幅 8 のブロックに収まっている
                return self.a[l + 1..=r]
                    .iter()
                    .fold(self.a[l].clone(), |x, y| M::binary_operation(&x, y));
            }
            3..=5 => 0,
            6..=11 => 1,
            _ => 2,
        };
        let sz = Self::SZ[k];
        let (a, b) = (l / sz, r / sz);
        let (x1, x2) = (&self.suff[k][l], &self.pref[k][r]);
        if a + 1 == b {
            return M::binary_operation(x1, x2);
        }
        let (a, b) = (a + 1, b - 1);
        let m = a / sz;
        let (a, b) = (a & (sz - 1), b & (sz - 1));
        let idx = m * (sz / 2) * (sz + 1) + (b + 1) * (b + 2) / 2 - 1 - a;
        M::binary_operation(x1, &M::binary_operation(&self.between[k][idx], x2))
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alg::monoid::Affine;
    use crate::random::rng;
    use ac_library::{Additive, Max, ModInt998244353 as Mint};

    type A = Affine<Mint>;

    fn range(n: usize) -> (usize, usize) {
        let (a, b) = (rng(n as u64 + 1) as usize, rng(n as u64 + 1) as usize);
        (a.min(b), a.max(b))
    }

    fn affine() -> (Mint, Mint) {
        ((1 + rng(9)).into(), rng(100).into())
    }

    fn prod(a: &[(Mint, Mint)]) -> (Mint, Mint) {
        a.iter().fold(A::identity(), |x, y| A::binary_operation(&x, y))
    }

    #[test]
    fn decremental_fastset_matches_naive() {
        for _ in 0..200 {
            let n = rng(400) as usize;
            let mut a = vec![true; n];
            let mut s = DecrementalFastSet::new(n);
            for _ in 0..500 {
                if n > 0 {
                    let i = if rng(3) == 0 {
                        rng(n as u64) as usize
                    } else {
                        (rng(8) * 64 + rng(64)) as usize % n
                    };
                    a[i] = false;
                    s.remove(i);
                    assert!(!s.contains(i));
                }
                let i = rng(n as u64 + 2) as usize;
                assert_eq!(s.next(i), (i..n).find(|&j| a[j]));
                assert_eq!(s.prev(i), (0..n.min(i + 1)).rev().find(|&j| a[j]));
            }
        }
    }

    #[test]
    fn incremental_rectangle_union_matches_naive() {
        for _ in 0..300 {
            const L: usize = 12;
            let mut g = [[false; L]; L];
            let mut s = IncrementalRectangleUnion::new();
            for _ in 0..20 {
                let (x, y) = (rng(L as u64 + 1) as usize, rng(L as u64 + 1) as usize);
                for i in 0..x {
                    for j in 0..y {
                        g[i][j] = true;
                    }
                }
                let want = g.iter().flatten().filter(|&&b| b).count() as i64;
                assert_eq!(s.add(x as i64, y as i64), want);
            }
        }
    }

    #[test]
    fn prefix_add_append_get_max_matches_naive() {
        for _ in 0..500 {
            let n = rng(30) as usize;
            let mut a: Vec<i64> = vec![];
            let mut s = PrefixAddAppendGetMax::new(n);
            assert_eq!(s.get_max(), None);
            for _ in 0..80 {
                if a.len() < n && rng(3) == 0 {
                    let x = rng(60) as i64 - 30;
                    a.push(x);
                    s.append(x);
                } else {
                    let i = rng(a.len() as u64 + 1) as usize;
                    let x = rng(15) as i64;
                    a[..i].iter_mut().for_each(|v| *v += x);
                    s.prefix_add(i, x);
                }
                assert_eq!(s.get_max(), a.iter().copied().max());
            }
        }
    }

    #[test]
    fn point_set_range_sum_sqrt_matches_naive() {
        for _ in 0..300 {
            let n = rng(60) as usize;
            let mut a: Vec<i64> = (0..n).map(|_| rng(100) as i64).collect();
            let mut s = PointSetRangeSumSqrt::<Additive<i64>>::with_block_size(a.clone(), 1 + rng(9) as usize);
            for _ in 0..60 {
                if n > 0 {
                    let (i, x) = (rng(n as u64) as usize, rng(100) as i64);
                    if rng(2) == 0 {
                        a[i] += x;
                        s.add(i, &x);
                    } else {
                        a[i] = x;
                        s.set(i, &x);
                    }
                    assert_eq!(s.get(i), a[i]);
                }
                let (l, r) = range(n);
                assert_eq!(s.sum(l, r), a[l..r].iter().sum::<i64>());
            }
            assert_eq!(s.sum_all(), a.iter().sum::<i64>());
        }
    }

    #[test]
    fn power_query_matches_naive() {
        let a = affine();
        let mut p = PowerQuery::<A, 7>::new(a);
        let mut cur = A::identity();
        for n in 0..500u64 {
            assert_eq!(p.pow(n as usize), cur);
            cur = A::binary_operation(&cur, &a);
        }
        let mut q = PowerQuery::<Additive<u64>>::new(3);
        assert_eq!(q.pow(1 << 40), 3 << 40);
    }

    fn run_ext_change<const MAX: bool>() {
        for _ in 0..500 {
            let n = rng(20) as usize;
            let a: Vec<i64> = (0..n).map(|_| rng(8) as i64).collect();
            let ext = |s: &[i64]| {
                if MAX {
                    s.iter().copied().max()
                } else {
                    s.iter().copied().min()
                }
            };
            // 右端を伸ばす
            let mut s = RangeExtChange::<i64, MAX>::new(a.clone());
            let mut ans: Vec<Option<i64>> = vec![None; n + 1];
            for p in 0..n {
                s.right_change(p, |l, r, before, after| {
                    for v in &mut ans[l..r] {
                        assert_eq!(*v, before);
                        *v = Some(after);
                    }
                });
                for i in 0..=n {
                    assert_eq!(ans[i], if i <= p { ext(&a[i..p + 1]) } else { None });
                }
            }
            // 左端を縮める
            let mut ans: Vec<Option<Option<i64>>> = vec![None; n + 1];
            s.left_init(|l, r, x| ans[l..r].iter_mut().for_each(|v| *v = Some(x)));
            for i in 0..=n {
                assert_eq!(ans[i], Some(ext(&a[..i])));
            }
            for p in 0..n {
                s.left_change(p, |l, r, before, after| {
                    for v in &mut ans[l..r] {
                        assert_eq!(*v, Some(Some(before)));
                        *v = Some(after);
                    }
                });
                for i in p + 1..=n {
                    assert_eq!(ans[i], Some(ext(&a[p + 1..i])));
                }
            }
        }
    }

    #[test]
    fn range_ext_change_matches_naive() {
        run_ext_change::<true>();
        run_ext_change::<false>();
    }

    #[test]
    fn range_mex_change_matches_naive() {
        for _ in 0..500 {
            let n = 1 + rng(20) as usize;
            let a: Vec<usize> = (0..n).map(|_| rng(n as u64 + 3) as usize).collect();
            let mut s = RangeMexChange::new(n);
            let mut ans = vec![0usize; n];
            for i in 0..n {
                s.add(i, a[i], |l, r, x, y| {
                    for v in &mut ans[l..r] {
                        assert_eq!(*v, x);
                        *v = y;
                    }
                });
                for j in 0..=i {
                    let mex = (0..).find(|m| !a[j..=i].contains(m)).unwrap();
                    assert_eq!(ans[j], mex);
                }
            }
        }
    }

    #[test]
    fn sparse_table_on_segtree_matches_naive() {
        for _ in 0..200 {
            let (h, w) = (1 + rng(8) as usize, 1 + rng(8) as usize);
            let a: Vec<Vec<i64>> = (0..h).map(|_| (0..w).map(|_| rng(100) as i64).collect()).collect();
            let s = SparseTableOnSegtree::<SparseTable<Max<i64>>>::new(&a);
            let t = SparseTableOnSegtree::<DisjointSparseTable<Additive<i64>>>::new(&a);
            for _ in 0..30 {
                let ((xl, xr), (yl, yr)) = (range(h), range(w));
                let cells = || (xl..xr).flat_map(|x| a[x][yl..yr].iter().copied());
                assert_eq!(s.prod(xl, xr, yl, yr), cells().max().unwrap_or(i64::MIN));
                assert_eq!(t.prod(xl, xr, yl, yr), cells().sum::<i64>());
            }
        }
    }

    #[test]
    fn xor_disjoint_sparse_table_matches_naive() {
        for _ in 0..200 {
            let n = 1usize << rng(7);
            let a: Vec<(Mint, Mint)> = (0..n).map(|_| affine()).collect();
            let s = XorDisjointSparseTable::<A>::new(a.clone());
            for _ in 0..40 {
                let (l, r) = range(n);
                let x = rng(n as u64) as usize;
                let want = (l..r).fold(A::identity(), |acc, i| A::binary_operation(&acc, &a[i ^ x]));
                assert_eq!(s.prod(l, r, x), want);
            }
        }
    }

    #[test]
    fn static_range_product_group_matches_naive() {
        let a: Vec<i64> = (0..50).map(|_| rng(100) as i64 - 50).collect();
        let s = StaticRangeProductGroup::<Additive<i64>>::new(&a);
        for _ in 0..200 {
            let (l, r) = range(a.len());
            assert_eq!(s.prod(l, r), a[l..r].iter().sum::<i64>());
        }
    }

    #[test]
    fn sum_over_bit_positions_matches_naive() {
        for _ in 0..100 {
            let n = rng(400) as usize;
            let wt: Vec<u32> = (0..n).map(|_| rng(1000) as u32).collect();
            let s = SumOverBitPositions::new(&wt);
            let mut x = BitArray::new(n, false);
            for i in 0..n {
                x.set(i, rng(2) == 0);
            }
            for _ in 0..50 {
                let (l, r) = range(n);
                let want: u64 = (l..r).filter(|&i| x.get(i)).map(|i| wt[i] as u64).sum();
                assert_eq!(s.query::<u64>(&x, l, r), want);
            }
        }
    }

    #[test]
    fn dynamic_unionfind_matches_naive() {
        for _ in 0..200 {
            let n = 1 + rng(15) as usize;
            let mut uf = DynamicUnionFind::<true>::new();
            let mut roots = vec![uf.new_root()];
            let mut comps: Vec<Vec<usize>> = vec![(0..n).collect()];
            for _ in 0..30 {
                let t = rng(roots.len() as u64) as usize;
                let (x, y) = (rng(n as u64) as usize, rng(n as u64) as usize);
                let mut c = comps[t].clone();
                let (cx, cy) = (c[x], c[y]);
                let (root, merged) = uf.merge(roots[t], x, y);
                assert_eq!(merged, cx != cy);
                c.iter_mut().for_each(|v| {
                    if *v == cy {
                        *v = cx
                    }
                });
                roots.push(root);
                comps.push(c);
                let t = rng(roots.len() as u64) as usize;
                for v in 0..n {
                    assert_eq!(uf.root(roots[t], v) == uf.root(roots[t], x), comps[t][v] == comps[t][x]);
                    assert_eq!(
                        uf.size(roots[t], v),
                        comps[t].iter().filter(|&&c| c == comps[t][v]).count()
                    );
                }
            }
        }
    }

    #[test]
    fn sortable_array_matches_naive() {
        for _ in 0..300 {
            let n = rng(25) as usize;
            let key_max = 1 + rng(10) as usize;
            let mut a: Vec<usize> = (0..n).map(|_| rng(key_max as u64) as usize).collect();
            let mut s = SortableArray::new(key_max, &a);
            for _ in 0..60 {
                let (l, r) = range(n);
                match rng(4) {
                    0 => {
                        a[l..r].sort();
                        s.sort_inc(l, r);
                    }
                    1 => {
                        a[l..r].sort_by(|x, y| y.cmp(x));
                        s.sort_dec(l, r);
                    }
                    2 if l < n => {
                        a[l] = rng(key_max as u64) as usize;
                        s.set(l, a[l]);
                    }
                    _ => {}
                }
                if n > 0 {
                    let i = rng(n as u64) as usize;
                    assert_eq!(s.get(i), a[i]);
                }
                if rng(4) == 0 {
                    assert_eq!(s.get_all(), a);
                }
            }
        }
    }

    #[test]
    fn sqrt_tree_matches_naive() {
        for &n in &[0usize, 1, 7, 8, 9, 63, 64, 65, 200, 4095, 4097, 9000] {
            let a: Vec<(Mint, Mint)> = (0..n).map(|_| affine()).collect();
            let s = SqrtTree::<A>::new(a.clone());
            let mut pre = vec![A::identity()];
            for x in &a {
                pre.push(A::binary_operation(pre.last().unwrap(), x));
            }
            for _ in 0..3000 {
                let (l, r) = if rng(2) == 0 {
                    range(n)
                } else {
                    let l = rng(n as u64 + 1) as usize;
                    (l, (l + rng(80) as usize).min(n))
                };
                // 接頭辞積から区間積を復元: pre[r] = pre[l] ∘ prod(l, r) なので、合成して確かめる
                assert_eq!(A::binary_operation(&pre[l], &s.prod(l, r)), pre[r]);
                if r - l <= 100 {
                    assert_eq!(s.prod(l, r), prod(&a[l..r]));
                }
            }
        }
    }
}
