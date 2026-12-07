//! 移植元: https://maspypy.github.io/library/ds/segtree/segtree_2d_dense.hpp
//! ほか dual_segtree_2d_dense.hpp, xor_segtree.hpp, prefix_max_segtree.hpp,
//! range_add_make_increasing.hpp, range_add_make_decreasing.hpp, greedy_subtract_segtree.hpp

use crate::ds::dual_segtree::DualSegtree;
use crate::ds::fastset::FastSet;
use ac_library::{Additive, Monoid};

// region: Segtree2dDense
/// H x W の表をそのまま持つ 2 次元セグ木。可換モノイド。
pub struct Segtree2dDense<M: Monoid> {
    h: usize,
    w: usize,
    dat: Vec<M::S>,
}

impl<M: Monoid> Segtree2dDense<M> {
    pub fn new(h: usize, w: usize) -> Self {
        Segtree2dDense {
            h,
            w,
            dat: vec![M::identity(); 4 * h * w],
        }
    }

    pub fn from_vec(v: &[Vec<M::S>]) -> Self {
        let h = v.len();
        let w = if h == 0 { 0 } else { v[0].len() };
        let mut s = Self::new(h, w);
        let idx = |x: usize, y: usize| x * 2 * w + y;
        for x in 0..h {
            for y in 0..w {
                s.dat[idx(h + x, w + y)] = v[x][y].clone();
            }
        }
        for y in w..2 * w {
            for x in (0..h).rev() {
                s.dat[idx(x, y)] = M::binary_operation(&s.dat[idx(2 * x, y)], &s.dat[idx(2 * x + 1, y)]);
            }
        }
        for x in 0..2 * h {
            for y in (0..w).rev() {
                s.dat[idx(x, y)] = M::binary_operation(&s.dat[idx(x, 2 * y)], &s.dat[idx(x, 2 * y + 1)]);
            }
        }
        s
    }

    #[inline]
    fn idx(&self, x: usize, y: usize) -> usize {
        x * 2 * self.w + y
    }

    pub fn get(&self, x: usize, y: usize) -> M::S {
        self.dat[self.idx(x + self.h, y + self.w)].clone()
    }

    pub fn set(&mut self, x: usize, y: usize, e: M::S) {
        let (x, y) = (x + self.h, y + self.w);
        let k = self.idx(x, y);
        self.dat[k] = e;
        let mut i = x >> 1;
        while i > 0 {
            let k = self.idx(i, y);
            self.dat[k] = M::binary_operation(&self.dat[self.idx(2 * i, y)], &self.dat[self.idx(2 * i + 1, y)]);
            i >>= 1;
        }
        let mut i = x;
        while i > 0 {
            let mut j = y >> 1;
            while j > 0 {
                let k = self.idx(i, j);
                self.dat[k] = M::binary_operation(&self.dat[self.idx(i, 2 * j)], &self.dat[self.idx(i, 2 * j + 1)]);
                j >>= 1;
            }
            i >>= 1;
        }
    }

    /// [xl, xr) x [yl, yr) の積。
    pub fn prod(&self, xl: usize, xr: usize, yl: usize, yr: usize) -> M::S {
        assert!(xl <= xr && xr <= self.h && yl <= yr && yr <= self.w);
        let mut res = M::identity();
        let (mut xl, mut xr) = (xl + self.h, xr + self.h);
        while xl < xr {
            if xl & 1 == 1 {
                res = M::binary_operation(&res, &self.prod_x(xl, yl, yr));
                xl += 1;
            }
            if xr & 1 == 1 {
                xr -= 1;
                res = M::binary_operation(&res, &self.prod_x(xr, yl, yr));
            }
            xl >>= 1;
            xr >>= 1;
        }
        res
    }

    fn prod_x(&self, x: usize, yl: usize, yr: usize) -> M::S {
        let mut res = M::identity();
        let (mut yl, mut yr) = (yl + self.w, yr + self.w);
        while yl < yr {
            if yl & 1 == 1 {
                res = M::binary_operation(&res, &self.dat[self.idx(x, yl)]);
                yl += 1;
            }
            if yr & 1 == 1 {
                yr -= 1;
                res = M::binary_operation(&res, &self.dat[self.idx(x, yr)]);
            }
            yl >>= 1;
            yr >>= 1;
        }
        res
    }
}
// endregion

// region: DualSegtree2dDense
/// H x W の表の双対 2 次元セグ木(長方形への作用と 1 点の取得)。可換モノイド。
pub struct DualSegtree2dDense<M: Monoid> {
    h: usize,
    w: usize,
    dat: Vec<M::S>,
}

impl<M: Monoid> DualSegtree2dDense<M> {
    pub fn new(h: usize, w: usize) -> Self {
        DualSegtree2dDense {
            h,
            w,
            dat: vec![M::identity(); 4 * h * w],
        }
    }

    #[inline]
    fn idx(&self, x: usize, y: usize) -> usize {
        x * 2 * self.w + y
    }

    pub fn get(&self, x: usize, y: usize) -> M::S {
        let mut t = M::identity();
        let mut a = x + self.h;
        while a > 0 {
            let mut b = y + self.w;
            while b > 0 {
                t = M::binary_operation(&t, &self.dat[self.idx(a, b)]);
                b >>= 1;
            }
            a >>= 1;
        }
        t
    }

    /// 全点の値。作用を葉まで押し下げるので O(HW)。
    pub fn get_all(&mut self) -> Vec<Vec<M::S>> {
        let (h, w) = (self.h, self.w);
        for x in 1..h {
            for y in 1..2 * w {
                let v = std::mem::replace(&mut self.dat[x * 2 * w + y], M::identity());
                for c in [2 * x, 2 * x + 1] {
                    self.dat[c * 2 * w + y] = M::binary_operation(&self.dat[c * 2 * w + y], &v);
                }
            }
        }
        for x in h..2 * h {
            for y in 1..w {
                let v = std::mem::replace(&mut self.dat[x * 2 * w + y], M::identity());
                for c in [2 * y, 2 * y + 1] {
                    self.dat[x * 2 * w + c] = M::binary_operation(&self.dat[x * 2 * w + c], &v);
                }
            }
        }
        (0..h)
            .map(|x| (0..w).map(|y| self.dat[(x + h) * 2 * w + y + w].clone()).collect())
            .collect()
    }

    /// [xl, xr) x [yl, yr) に t を掛ける。
    pub fn apply(&mut self, xl: usize, xr: usize, yl: usize, yr: usize, t: &M::S) {
        assert!(xl <= xr && xr <= self.h && yl <= yr && yr <= self.w);
        let (mut xl, mut xr) = (xl + self.h, xr + self.h);
        while xl < xr {
            if xl & 1 == 1 {
                self.apply_x(xl, yl, yr, t);
                xl += 1;
            }
            if xr & 1 == 1 {
                xr -= 1;
                self.apply_x(xr, yl, yr, t);
            }
            xl >>= 1;
            xr >>= 1;
        }
    }

    fn apply_x(&mut self, x: usize, yl: usize, yr: usize, t: &M::S) {
        let (mut yl, mut yr) = (yl + self.w, yr + self.w);
        while yl < yr {
            if yl & 1 == 1 {
                let k = self.idx(x, yl);
                self.dat[k] = M::binary_operation(&self.dat[k], t);
                yl += 1;
            }
            if yr & 1 == 1 {
                yr -= 1;
                let k = self.idx(x, yr);
                self.dat[k] = M::binary_operation(&self.dat[k], t);
            }
            yl >>= 1;
            yr >>= 1;
        }
    }
}
// endregion

// region: XorSegtree
/// 添字に xor をかけた並びでの区間積 a[l^x] a[(l+1)^x] ... a[(r-1)^x] を答えるセグ木。
/// 長さは 2 冪。`set` も `prod` も O(sqrt N)。可換なら普通のセグ木で足りる(区間が高々 log 個に割れる)。
pub struct XorSegtree<M: Monoid> {
    n: usize,
    h: usize,
    dat: Vec<Vec<M::S>>,
}

impl<M: Monoid> XorSegtree<M> {
    pub fn new(v: Vec<M::S>) -> Self {
        let n = v.len();
        assert!(n.is_power_of_two());
        let h = n.trailing_zeros() as usize / 2;
        let mut dat = vec![v; h + 1];
        for k in 1..=h {
            for i in 0..n >> k {
                Self::update(&mut dat, k, i);
            }
        }
        XorSegtree { n, h, dat }
    }

    fn update(dat: &mut [Vec<M::S>], h: usize, i: usize) {
        let cnt = 1 << (h - 1);
        let a = i << h;
        let b = a + cnt;
        let (lo, hi) = dat.split_at_mut(h);
        let (prev, cur) = (&lo[h - 1], &mut hi[0]);
        for k in 0..cnt {
            cur[a + k] = M::binary_operation(&prev[a + k], &prev[b + k]);
            cur[b + k] = M::binary_operation(&prev[b + k], &prev[a + k]);
        }
    }

    pub fn get(&self, i: usize) -> M::S {
        self.dat[0][i].clone()
    }

    pub fn set(&mut self, i: usize, x: M::S) {
        assert!(i < self.n);
        self.dat[0][i] = x;
        let mut i = i;
        for h in 1..=self.h {
            i /= 2;
            Self::update(&mut self.dat, h, i);
        }
    }

    pub fn multiply(&mut self, i: usize, x: &M::S) {
        let v = M::binary_operation(&self.dat[0][i], x);
        self.set(i, v);
    }

    /// a[l ^ x] a[(l+1) ^ x] ... a[(r-1) ^ x]
    pub fn prod(&self, mut l: usize, mut r: usize, xor_val: usize) -> M::S {
        assert!(l <= r && r <= self.n && xor_val < self.n.max(1));
        let (mut x1, mut x2) = (M::identity(), M::identity());
        for h in 0..self.h {
            if l >= r {
                break;
            }
            if l & (1 << h) != 0 {
                x1 = M::binary_operation(&x1, &self.dat[h][l ^ xor_val]);
                l += 1 << h;
            }
            if r & (1 << h) != 0 {
                r -= 1 << h;
                x2 = M::binary_operation(&self.dat[h][r ^ xor_val], &x2);
            }
        }
        while l < r {
            x1 = M::binary_operation(&x1, &self.dat[self.h][l ^ xor_val]);
            l += 1 << self.h;
        }
        M::binary_operation(&x1, &x2)
    }
}
// endregion

// region: PrefixMaxSegtree
/// キー key[i] とモノイドの値 x[i] の列。`prod(l, r)` は、l から右を見たときに「見える」
/// (key[i] が key[l..=i] の最大)i についての x[i] の積。1 点更新つき。
pub struct PrefixMaxSegtree<K, M: Monoid> {
    n: usize,
    size: usize,
    key: Vec<Option<K>>,
    prod: Vec<M::S>,
    rprod: Vec<M::S>,
}

impl<K: Ord + Copy, M: Monoid> PrefixMaxSegtree<K, M> {
    /// キーなし(どこからも見えない)・単位元で始める。
    pub fn new(n: usize) -> Self {
        let size = n.next_power_of_two();
        PrefixMaxSegtree {
            n,
            size,
            key: vec![None; 2 * size],
            prod: vec![M::identity(); 2 * size],
            rprod: vec![M::identity(); 2 * size],
        }
    }

    pub fn from_vec(v: Vec<(K, M::S)>) -> Self {
        let mut s = Self::new(v.len());
        for (i, (k, x)) in v.into_iter().enumerate() {
            s.key[s.size + i] = Some(k);
            s.prod[s.size + i] = x;
        }
        for i in (1..s.size).rev() {
            s.update(i);
        }
        s
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    pub fn set(&mut self, i: usize, k: K, x: M::S) {
        let mut i = i + self.size;
        self.key[i] = Some(k);
        self.prod[i] = x;
        while i > 1 {
            i /= 2;
            self.update(i);
        }
    }

    pub fn get(&self, i: usize) -> (Option<K>, M::S) {
        (self.key[self.size + i], self.prod[self.size + i].clone())
    }

    pub fn all_prod(&self) -> M::S {
        self.prod[1].clone()
    }

    pub fn prod(&self, l: usize, r: usize) -> M::S {
        assert!(l <= r && r <= self.n);
        let mut k: Option<K> = None;
        let mut suff = vec![];
        let (mut l, mut r) = (l + self.size, r + self.size);
        let mut prod = M::identity();
        while l < r {
            if l & 1 == 1 {
                prod = M::binary_operation(&prod, &self.dfs(l, k));
                k = k.max(self.key[l]);
                l += 1;
            }
            if r & 1 == 1 {
                r -= 1;
                suff.push(r);
            }
            l /= 2;
            r /= 2;
        }
        for &v in suff.iter().rev() {
            prod = M::binary_operation(&prod, &self.dfs(v, k));
            k = k.max(self.key[v]);
        }
        prod
    }

    fn update(&mut self, i: usize) {
        self.key[i] = self.key[2 * i].max(self.key[2 * i + 1]);
        self.rprod[i] = self.dfs(2 * i + 1, self.key[2 * i]);
        self.prod[i] = M::binary_operation(&self.prod[2 * i], &self.rprod[i]);
    }

    /// 手前にキー k があるとしたときの、部分木 v の値。
    fn dfs(&self, mut v: usize, k: Option<K>) -> M::S {
        let mut tail = vec![];
        while v < self.size {
            if k <= self.key[2 * v] {
                tail.push(v);
                v *= 2;
            } else {
                v = 2 * v + 1;
            }
        }
        let mut res = if self.key[v].is_some() && k <= self.key[v] {
            self.prod[v].clone()
        } else {
            M::identity()
        };
        for &u in tail.iter().rev() {
            res = M::binary_operation(&res, &self.rprod[u]);
        }
        res
    }
}
// endregion

// region: RangeAddMakeMonotonic requires=DualSegtree,FastSet
/// 区間加算・区間代入と、「区間を左から見て単調増加になるように直す」(a[i] を a[l..=i] の max にする)。
/// `INC = false` なら単調減少(min)。`RangeAddMakeIncreasing` / `RangeAddMakeDecreasing` として使う。
/// 同じ値が続く区間を 1 つにまとめて持つ。計算量はならしで O(log N)。
pub struct RangeAddMakeMonotonic<const INC: bool> {
    n: usize,
    s: FastSet,
    bad: FastSet,
    seg: DualSegtree<Additive<i64>>,
}
pub type RangeAddMakeIncreasing = RangeAddMakeMonotonic<true>;
pub type RangeAddMakeDecreasing = RangeAddMakeMonotonic<false>;

impl<const INC: bool> RangeAddMakeMonotonic<INC> {
    /// 全部 0 で始める。
    pub fn new(n: usize) -> Self {
        Self::from_slice(&vec![0; n])
    }

    pub fn from_slice(v: &[i64]) -> Self {
        let n = v.len();
        let mut bad = FastSet::new(n + 1);
        for i in 1..n {
            if (INC && v[i - 1] > v[i]) || (!INC && v[i - 1] < v[i]) {
                bad.insert(i);
            }
        }
        RangeAddMakeMonotonic {
            n,
            s: FastSet::from_fn(n, |_| true),
            bad,
            seg: v.to_vec().into(),
        }
    }

    pub fn get(&mut self, i: usize) -> i64 {
        let p = self.s.prev(i).unwrap();
        self.seg.get(p)
    }

    pub fn get_all(&mut self) -> Vec<i64> {
        let mut a = self.seg.get_all();
        let mut p = 0;
        for i in 0..self.n {
            if self.s.contains(i) {
                p = i;
            }
            a[i] = a[p];
        }
        a
    }

    pub fn set(&mut self, i: usize, x: i64) {
        self.split(i);
        self.split(i + 1);
        self.seg.set(i, x);
        self.bad.insert(i);
        self.bad.insert(i + 1);
    }

    pub fn range_add(&mut self, l: usize, r: usize, x: i64) {
        self.split(l);
        self.split(r);
        if (INC && x < 0) || (!INC && x > 0) {
            self.bad.insert(l);
        }
        if (INC && x > 0) || (!INC && x < 0) {
            self.bad.insert(r);
        }
        self.seg.apply(l, r, x);
    }

    pub fn range_assign(&mut self, l: usize, r: usize, x: i64) {
        if l == r {
            return;
        }
        self.split(l);
        self.split(r);
        self.bad.insert(l);
        self.bad.insert(r);
        let inner: Vec<usize> = self.s.range(l, r).collect();
        for i in inner {
            self.s.remove(i);
        }
        self.s.insert(l);
        self.seg.set(l, x);
    }

    /// [l, r) を、a[i] = max(a[l..=i])(`INC = false` なら min)に直す。
    pub fn make_monotonic(&mut self, l: usize, r: usize) {
        self.split(l);
        self.split(r);
        // a[r-1] が動くので、r での順序が崩れうる
        self.bad.insert(r);
        let mut cur = self.bad.next(l + 1);
        while let Some(start) = cur {
            if start >= r {
                break;
            }
            let bound = self.get(start - 1);
            let mut i = start;
            while i < r {
                self.bad.remove(i);
                let now = self.get(i);
                if (INC && bound < now) || (!INC && bound > now) {
                    break;
                }
                self.s.remove(i);
                i = self.s.next(i).unwrap_or(self.n);
            }
            cur = self.bad.next(start + 1);
        }
    }

    fn split(&mut self, p: usize) {
        if p == 0 || p == self.n || self.s.contains(p) {
            return;
        }
        let v = self.get(p);
        self.seg.set(p, v);
        self.s.insert(p);
    }
}
// endregion

// region: GreedySubtractSegtree
/// 位置 i に、値段 cost[i] の品が cnt[i] 個と、モノイドの値 x[i] がある。
/// 所持金 x から始めて i = l, l+1, ..., r-1 の順に買えるだけ買い、買った個数ぶん x[i] を掛けた積を求める。
/// 値段は 2^log_cost 未満。1 回 O(log_cost * log N)。
pub struct GreedySubtractSegtree<M: Monoid> {
    n: usize,
    size: usize,
    lg: usize,
    cost: Vec<i64>,
    cnt: Vec<i64>,
    element: Vec<M::S>,
    /// 値段 2^k 未満の品を全部買う途中で、2^k 以上の品が 1 つ買えてしまう最小の所持金
    sm_a: Vec<i64>,
    /// 値段 2^k 未満の品を全部買うのに要る金額
    sm_b: Vec<i64>,
    prod_b: Vec<M::S>,
}

impl<M: Monoid> GreedySubtractSegtree<M> {
    const INF: i64 = 1 << 60;

    /// `items[i]` = (値段, 個数, 値)。
    pub fn new(log_cost: usize, items: Vec<(i64, i64, M::S)>) -> Self {
        let n = items.len();
        let size = n.next_power_of_two();
        let w = log_cost + 1;
        let mut s = GreedySubtractSegtree {
            n,
            size,
            lg: log_cost,
            cost: vec![0; size],
            cnt: vec![0; size],
            element: vec![M::identity(); size],
            sm_a: vec![Self::INF; 2 * size * w],
            sm_b: vec![0; 2 * size * w],
            prod_b: vec![M::identity(); 2 * size * w],
        };
        for (i, (c, k, x)) in items.into_iter().enumerate() {
            assert!(0 <= c && c < 1 << log_cost && k >= 0);
            s.cost[i] = c;
            s.cnt[i] = k;
            s.element[i] = x;
        }
        for i in (1..2 * size).rev() {
            s.update(i);
        }
        s
    }

    fn pow(x: &M::S, mut k: i64) -> M::S {
        let mut res = M::identity();
        let mut b = x.clone();
        while k > 0 {
            if k & 1 == 1 {
                res = M::binary_operation(&res, &b);
            }
            b = M::binary_operation(&b, &b);
            k >>= 1;
        }
        res
    }

    fn update(&mut self, idx: usize) {
        let w = self.lg + 1;
        if idx >= self.size {
            let i = idx - self.size;
            for k in 0..w {
                let p = idx * w + k;
                if i < self.n && self.cnt[i] > 0 && self.cost[i] < 1 << k {
                    self.sm_a[p] = Self::INF;
                    self.sm_b[p] = self.cost[i] * self.cnt[i];
                    self.prod_b[p] = Self::pow(&self.element[i], self.cnt[i]);
                } else {
                    self.sm_a[p] = if i < self.n && self.cnt[i] > 0 {
                        self.cost[i]
                    } else {
                        Self::INF
                    };
                    self.sm_b[p] = 0;
                    self.prod_b[p] = M::identity();
                }
            }
            return;
        }
        let (l, r) = (2 * idx, 2 * idx + 1);
        for k in 0..w {
            self.sm_a[idx * w + k] = self.sm_a[l * w + k].min(self.sm_b[l * w + k] + self.sm_a[r * w + k]);
            self.sm_b[idx * w + k] = self.sm_b[l * w + k] + self.sm_b[r * w + k];
            self.prod_b[idx * w + k] = M::binary_operation(&self.prod_b[l * w + k], &self.prod_b[r * w + k]);
        }
    }

    pub fn set(&mut self, i: usize, cost: i64, cnt: i64, x: M::S) {
        assert!(i < self.n && 0 <= cost && cost < 1 << self.lg && cnt >= 0);
        self.cost[i] = cost;
        self.cnt[i] = cnt;
        self.element[i] = x;
        let mut i = i + self.size;
        while i >= 1 {
            self.update(i);
            i /= 2;
        }
    }

    /// 所持金 x で [l, r) を順に買う。戻り値は (残金, 積)。
    pub fn query(&self, l: usize, r: usize, x: i64) -> (i64, M::S) {
        assert!(l <= r && r <= self.n && x >= 0);
        let mut st = (x, self.lg, M::identity());
        Self::fix_k(&mut st);
        if self.n > 0 {
            self.dfs(1, 0, self.size, l, r, &mut st);
        }
        (st.0, st.2)
    }

    pub fn query_all(&self, x: i64) -> (i64, M::S) {
        self.query(0, self.n, x)
    }

    fn fix_k(st: &mut (i64, usize, M::S)) {
        while st.1 > 0 && st.0 < 1 << (st.1 - 1) {
            st.1 -= 1;
        }
    }

    fn dfs(&self, idx: usize, nl: usize, nr: usize, ql: usize, qr: usize, st: &mut (i64, usize, M::S)) {
        if nr <= ql || qr <= nl {
            return;
        }
        let w = self.lg + 1;
        if idx >= self.size {
            let i = idx - self.size;
            let take = if self.cost[i] == 0 {
                self.cnt[i]
            } else {
                (st.0 / self.cost[i]).min(self.cnt[i])
            };
            st.0 -= take * self.cost[i];
            st.2 = M::binary_operation(&st.2, &Self::pow(&self.element[i], take));
            Self::fix_k(st);
            return;
        }
        if ql <= nl && nr <= qr {
            let k = st.1;
            if k == 0 {
                st.2 = M::binary_operation(&st.2, &self.prod_b[idx * w]);
                return;
            }
            if self.sm_b[idx * w + k] <= st.0 {
                st.0 -= self.sm_b[idx * w + k];
                st.2 = M::binary_operation(&st.2, &self.prod_b[idx * w + k]);
                Self::fix_k(st);
                return;
            }
            if st.0 < self.sm_a[idx * w + k - 1] && st.0 >= self.sm_b[idx * w + k - 1] {
                st.0 -= self.sm_b[idx * w + k - 1];
                st.2 = M::binary_operation(&st.2, &self.prod_b[idx * w + k - 1]);
                Self::fix_k(st);
                return;
            }
        }
        let nm = (nl + nr) / 2;
        self.dfs(2 * idx, nl, nm, ql, qr, st);
        self.dfs(2 * idx + 1, nm, nr, ql, qr, st);
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alg::monoid::Affine;
    use crate::random::rng;
    use ac_library::{Max, ModInt998244353 as Mint};

    type A = Affine<Mint>;

    fn range(n: usize) -> (usize, usize) {
        let (a, b) = (rng(n as u64 + 1) as usize, rng(n as u64 + 1) as usize);
        (a.min(b), a.max(b))
    }

    #[test]
    fn dense_2d_matches_naive() {
        for _ in 0..200 {
            let (h, w) = (1 + rng(7) as usize, 1 + rng(7) as usize);
            let mut a: Vec<Vec<i64>> = (0..h).map(|_| (0..w).map(|_| rng(100) as i64).collect()).collect();
            let mut s = Segtree2dDense::<Max<i64>>::from_vec(&a);
            let mut d = DualSegtree2dDense::<Additive<i64>>::new(h, w);
            let mut b = vec![vec![0i64; w]; h];
            for _ in 0..40 {
                if h > 0 {
                    let (x, y, v) = (rng(h as u64) as usize, rng(w as u64) as usize, rng(100) as i64);
                    a[x][y] = v;
                    s.set(x, y, v);
                    assert_eq!(s.get(x, y), v);
                }
                let ((xl, xr), (yl, yr)) = (range(h), range(w));
                let want = (xl..xr)
                    .flat_map(|x| a[x][yl..yr].iter().copied())
                    .max()
                    .unwrap_or(i64::MIN);
                assert_eq!(s.prod(xl, xr, yl, yr), want);
                let ((xl, xr), (yl, yr)) = (range(h), range(w));
                let v = rng(100) as i64;
                d.apply(xl, xr, yl, yr, &v);
                for x in xl..xr {
                    for y in yl..yr {
                        b[x][y] += v;
                    }
                }
                if h > 0 {
                    let (x, y) = (rng(h as u64) as usize, rng(w as u64) as usize);
                    assert_eq!(d.get(x, y), b[x][y]);
                }
                if rng(5) == 0 {
                    assert_eq!(d.get_all(), b);
                }
            }
        }
    }

    #[test]
    fn xor_segtree_matches_naive() {
        for _ in 0..200 {
            let n = 1usize << rng(7);
            let mut a: Vec<(Mint, Mint)> = (0..n).map(|_| ((1 + rng(9)).into(), rng(100).into())).collect();
            let mut s = XorSegtree::<A>::new(a.clone());
            for _ in 0..40 {
                let i = rng(n as u64) as usize;
                a[i] = ((1 + rng(9)).into(), rng(100).into());
                s.set(i, a[i]);
                let (l, r) = range(n);
                let x = rng(n as u64) as usize;
                let want = (l..r).fold(A::identity(), |acc, i| A::binary_operation(&acc, &a[i ^ x]));
                assert_eq!(s.prod(l, r, x), want);
            }
        }
    }

    #[test]
    fn prefix_max_segtree_matches_naive() {
        for _ in 0..300 {
            let n = rng(30) as usize;
            let mut a: Vec<(i64, (Mint, Mint))> = (0..n)
                .map(|_| (rng(10) as i64, ((1 + rng(9)).into(), rng(100).into())))
                .collect();
            let mut s = PrefixMaxSegtree::<i64, A>::from_vec(a.clone());
            for _ in 0..40 {
                if n > 0 {
                    let i = rng(n as u64) as usize;
                    a[i] = (rng(10) as i64, ((1 + rng(9)).into(), rng(100).into()));
                    s.set(i, a[i].0, a[i].1);
                }
                let (l, r) = range(n);
                let mut want = A::identity();
                let mut mx = i64::MIN;
                for i in l..r {
                    if a[i].0 >= mx {
                        want = A::binary_operation(&want, &a[i].1);
                        mx = a[i].0;
                    }
                }
                assert_eq!(s.prod(l, r), want);
            }
        }
    }

    fn run_monotonic<const INC: bool>() {
        for _ in 0..300 {
            let n = rng(30) as usize;
            let mut a: Vec<i64> = (0..n).map(|_| rng(20) as i64 - 10).collect();
            let mut s = RangeAddMakeMonotonic::<INC>::from_slice(&a);
            for _ in 0..60 {
                let (l, r) = range(n);
                let x = rng(20) as i64 - 10;
                match rng(5) {
                    0 => {
                        a[l..r].iter_mut().for_each(|v| *v += x);
                        s.range_add(l, r, x);
                    }
                    1 => {
                        a[l..r].iter_mut().for_each(|v| *v = x);
                        s.range_assign(l, r, x);
                    }
                    2 if l < n => {
                        a[l] = x;
                        s.set(l, x);
                    }
                    3 => {
                        for i in l + 1..r {
                            a[i] = if INC { a[i].max(a[i - 1]) } else { a[i].min(a[i - 1]) };
                        }
                        s.make_monotonic(l, r);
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
    fn make_monotonic_matches_naive() {
        run_monotonic::<true>();
        run_monotonic::<false>();
    }

    #[test]
    fn greedy_subtract_matches_naive() {
        for _ in 0..500 {
            let n = rng(20) as usize;
            let lg = 1 + rng(6) as usize;
            let item = |_: ()| {
                (
                    rng(1 << lg) as i64,
                    rng(4) as i64,
                    ((1 + rng(9)).into(), rng(100).into()),
                )
            };
            let mut a: Vec<(i64, i64, (Mint, Mint))> = (0..n).map(|_| item(())).collect();
            let mut s = GreedySubtractSegtree::<A>::new(lg, a.clone());
            for _ in 0..40 {
                if n > 0 && rng(3) == 0 {
                    let i = rng(n as u64) as usize;
                    a[i] = item(());
                    s.set(i, a[i].0, a[i].1, a[i].2);
                }
                let (l, r) = range(n);
                let x0 = rng(4 << lg) as i64;
                let mut x = x0;
                let mut want = A::identity();
                for i in l..r {
                    for _ in 0..a[i].1 {
                        if a[i].0 <= x {
                            x -= a[i].0;
                            want = A::binary_operation(&want, &a[i].2);
                        }
                    }
                }
                assert_eq!(s.query(l, r, x0), (x, want));
            }
        }
    }
}
