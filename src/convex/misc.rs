//! 移植元: https://maspypy.github.io/library/convex/nth_element_from_sorted_lists.hpp
//!         https://maspypy.github.io/library/convex/nth_element_from_sorted_matrix.hpp
//!         https://maspypy.github.io/library/convex/path_independent_set.hpp
//!         https://maspypy.github.io/library/convex/cht_monotone_F.hpp
//!         https://maspypy.github.io/library/convex/cht.hpp (CHT_XY)
//!         https://maspypy.github.io/library/convex/line_min_function.hpp
//!         https://maspypy.github.io/library/convex/lower_integer_hull.hpp
//!         https://maspypy.github.io/library/convex/lattice_point_count.hpp
//!         https://maspypy.github.io/library/convex/fenchel.hpp
//!         https://maspypy.github.io/library/convex/minplus_convolution_of_triples.hpp

use crate::convex::monotone::minplus_convolution_arbitrary_convex;
use rustc_hash::FxHashMap;
use std::cell::Cell;
use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap, VecDeque};
use std::marker::PhantomData;

// region: NthElementFromSortedLists
/// ヒープの比較キー。(範囲外か, 値)
type Key<T> = (bool, Option<T>);

/// 各行が昇順に並んだ N 本の列(行 i の長さ s[i]、要素は f(i, j))から、小さい順に k 個取る。
/// 返り値は「行 i から先頭何個取るか」。$O(N (\log N + \log K))$ 時間、f の呼び出しは $O(N \log K)$ 回。
pub fn nth_element_from_sorted_lists<T: Ord + Copy>(s: &[i64], k: i64, mut f: impl FnMut(usize, i64) -> T) -> Vec<i64> {
    fn rec<T: Ord + Copy>(s: &[i64], mut k: i64, f: &mut impl FnMut(usize, i64) -> T, sh: u32) -> Vec<i64> {
        let n = s.len();
        let sm: i64 = s.iter().map(|&x| x >> sh).sum();
        assert!(0 <= k && k <= sm);
        if k == 0 {
            return vec![0; n];
        }
        if k == sm {
            return s.iter().map(|&x| x >> sh).collect();
        }
        let row = s.iter().filter(|&&x| x >= 1 << sh).count() as i64;
        let mut a = vec![0i64; n];
        if k > row {
            a = rec(s, (k - row) / 2, f, sh + 1);
            for x in a.iter_mut() {
                *x *= 2;
            }
            k -= (k - row) / 2 * 2;
        }
        // 行の終わりは (true, None) にして、どの値よりも大きく扱う
        let mut g = |i: usize, j: i64| -> (bool, Option<T>) {
            let j = ((j + 1) << sh) - 1;
            if j >= s[i] {
                (true, None)
            } else {
                (false, Some(f(i, j)))
            }
        };
        let mut que: BinaryHeap<Reverse<(Key<T>, usize)>> = (0..n).map(|i| Reverse((g(i, a[i]), i))).collect();
        while k > 0 {
            k -= 1;
            let Reverse((_, i)) = que.pop().unwrap();
            a[i] += 1;
            if k > 0 {
                que.push(Reverse((g(i, a[i]), i)));
            }
        }
        a
    }
    rec(s, k, &mut f, 0)
}
// endregion

// region: NthElementFromSortedMatrix
/// 行方向にも列方向にも昇順な N × M 行列(要素は f(i, j))から、小さい順に k 個取る。
/// 返り値は「行 i から先頭何個取るか」(広義単調減少になる)。f の呼び出しは $O(\min(N, M) \log)$ 回程度。
pub fn nth_element_from_sorted_matrix<T: Ord + Copy>(
    n: usize,
    m: usize,
    k: i64,
    mut f: impl FnMut(usize, usize) -> T,
) -> Vec<i64> {
    #[allow(clippy::too_many_arguments)]
    fn rec<T: Ord + Copy>(
        n: usize,
        m: usize,
        mut k: i64,
        f: &mut impl FnMut(usize, usize) -> T,
        k1: u32,
        k2: u32,
        tr: bool,
    ) -> Vec<i64> {
        if k == 0 {
            return vec![0; n];
        }
        if n > m {
            let a = rec(m, n, k, f, k2, k1, !tr);
            let mut b = vec![0i64; n + 1];
            for i in 0..m {
                b[0] += 1;
                b[a[i] as usize] -= 1;
            }
            for i in 0..n {
                b[i + 1] += b[i];
            }
            b.pop();
            return b;
        }
        let mut a = vec![0i64; n];
        if k > n as i64 {
            a = rec(n, m / 2, (k - n as i64) / 2, f, k1, k2 + 1, tr);
            for x in a.iter_mut() {
                *x *= 2;
            }
            k -= (k - n as i64) / 2 * 2;
        }
        let mut g = |i: usize, j: i64| -> T {
            let i = ((i + 1) << k1) - 1;
            let j = ((j as usize + 1) << k2) - 1;
            if tr { f(j, i) } else { f(i, j) }
        };
        let mut que = BinaryHeap::new();
        if a[0] < m as i64 {
            que.push(Reverse((g(0, a[0]), 0)));
        }
        for i in 1..n {
            if a[i] < a[i - 1] {
                que.push(Reverse((g(i, a[i]), i)));
            }
        }
        while k > 0 {
            k -= 1;
            let Reverse((_, i)) = que.pop().unwrap();
            a[i] += 1;
            if k == 0 {
                break;
            }
            if a[i] < m as i64 && (i == 0 || a[i - 1] > a[i]) {
                que.push(Reverse((g(i, a[i]), i)));
            }
            if i + 1 < n && a[i + 1] == a[i] - 1 {
                que.push(Reverse((g(i + 1, a[i + 1]), i + 1)));
            }
        }
        a
    }
    assert!(0 <= k && k as u128 <= n as u128 * m as u128);
    rec(n, m, k, &mut f, 0, 0, false)
}
// endregion

// region: PathIndependentSet
/// 列から隣り合わないように k 個選ぶときの和の最大値(`MINIMIZE = true` なら最小値)を、すべての k について求める。
/// 「選んだものを取り消して両隣を選ぶ」操作をヒープで貪欲に進める。$O(N \log N)$。
pub struct PathIndependentSet<const MINIMIZE: bool> {
    n: usize,
    /// ans[k] = k 個選ぶときの最適値。選べる個数まで。
    pub ans: Vec<i64>,
    history: Vec<(usize, usize)>,
}

impl<const MINIMIZE: bool> PathIndependentSet<MINIMIZE> {
    pub fn new(a: &[i64]) -> Self {
        let n = a.len();
        let sign = if MINIMIZE { -1 } else { 1 };
        let mut rest = vec![true; n + 2];
        rest[0] = false;
        rest[n + 1] = false;
        let mut range = vec![(0usize, 0usize); n + 2];
        // 番兵の 0 と n + 1 を含む連結リスト。left[0] は使わない
        let mut left: Vec<usize> = (0..n + 2).map(|i| i.wrapping_sub(1)).collect();
        let mut right: Vec<usize> = (0..n + 2).map(|i| i + 1).collect();
        let mut val = vec![0i64; n + 2];
        let mut que = BinaryHeap::new();
        for i in 0..n {
            val[i + 1] = sign * a[i];
            range[i + 1] = (i, i + 1);
            que.push((val[i + 1], i + 1));
        }
        let mut ans = vec![0i64];
        let mut history = Vec::new();
        while let Some((add, i)) = que.pop() {
            if !rest[i] {
                continue;
            }
            ans.push(ans.last().unwrap() + add);
            let (l, r) = (left[i], right[i]);
            history.push(range[i]);
            if 1 <= l {
                right[left[l]] = i;
                left[i] = left[l];
            }
            if r <= n {
                left[right[r]] = i;
                right[i] = right[r];
            }
            if rest[l] && rest[r] {
                val[i] = val[l] + val[r] - val[i];
                que.push((val[i], i));
                range[i] = (range[l].0, range[r].1);
            } else {
                rest[i] = false;
            }
            rest[l] = false;
            rest[r] = false;
        }
        for x in ans.iter_mut() {
            *x *= sign;
        }
        Self { n, ans, history }
    }

    /// k 個選ぶ最適解の位置(昇順)。
    pub fn restore(&self, k: usize) -> Vec<usize> {
        let mut f = vec![0i32; self.n + 1];
        for &(a, b) in &self.history[..k] {
            f[a] += 1;
            f[b] -= 1;
        }
        let mut cur = 0;
        (0..self.n)
            .filter(|&i| {
                cur += f[i];
                cur & 1 == 1
            })
            .collect()
    }
}
// endregion

// region: ChtMonotoneF
/// 直線でない関数の convex hull trick。どの2つの関数も高々1回しか交わらず、
/// 「x が大きい側で勝つ関数」を後ろに、「小さい側で勝つ関数」を前に足していく。定義域は整数の [l, r)。
/// `MINIMIZE = true` なら最小値、`false` なら最大値を答える。
pub struct ChtMonotoneF<T, F, const MINIMIZE: bool> {
    l: i64,
    r: i64,
    /// (関数, その関数が最適な区間の左端, 右端)。
    pub dat: VecDeque<(F, i64, i64)>,
    last: usize,
    _marker: PhantomData<T>,
}

impl<T: PartialOrd, F: Fn(i64) -> T + Clone, const MINIMIZE: bool> ChtMonotoneF<T, F, MINIMIZE> {
    pub fn new(l: i64, r: i64) -> Self {
        Self {
            l,
            r,
            dat: VecDeque::new(),
            last: 0,
            _marker: PhantomData,
        }
    }

    // x で右側の関数 g を採るか
    fn select_right(f: &F, g: &F, x: i64) -> bool {
        if MINIMIZE { !(f(x) < g(x)) } else { f(x) < g(x) }
    }

    fn find_by_bisect(f: &F, g: &F, a: i64, b: i64) -> i64 {
        let (mut ok, mut ng) = (b, a);
        while ok - ng > 1 {
            let x = ng + (ok - ng) / 2;
            if Self::select_right(f, g, x) {
                ok = x;
            } else {
                ng = x;
            }
        }
        ok
    }

    /// 交点を二分探索で求める。関数の呼び出しは $O(\log(r - l))$ 回。
    pub fn push_back(&mut self, g: F) {
        self.push_back_with_find(g, Self::find_by_bisect);
    }

    pub fn push_front(&mut self, f: F) {
        self.push_front_with_find(f, Self::find_by_bisect);
    }

    /// `find(f, g, a, b)`: a では f、b では g を採るとき、g を採る最小の x を返す。
    pub fn push_back_with_find(&mut self, g: F, find: impl Fn(&F, &F, i64, i64) -> i64) {
        loop {
            let Some((f, a, b)) = self.dat.back().cloned() else {
                self.dat.push_back((g, self.l, self.r));
                break;
            };
            if Self::select_right(&f, &g, a) {
                self.dat.pop_back();
                if let Some(d) = self.dat.back_mut() {
                    d.2 = b;
                }
                continue;
            }
            if !Self::select_right(&f, &g, b - 1) {
                break;
            }
            let x = find(&f, &g, a, b - 1);
            self.dat.back_mut().unwrap().2 = x;
            self.dat.push_back((g, x, b));
            break;
        }
    }

    pub fn push_front_with_find(&mut self, f: F, find: impl Fn(&F, &F, i64, i64) -> i64) {
        loop {
            let Some((g, a, b)) = self.dat.front().cloned() else {
                self.dat.push_front((f, self.l, self.r));
                break;
            };
            if !Self::select_right(&f, &g, b - 1) {
                self.dat.pop_front();
                if let Some(d) = self.dat.front_mut() {
                    d.1 = self.l;
                }
                continue;
            }
            if Self::select_right(&f, &g, a) {
                break;
            }
            let x = find(&f, &g, a, b - 1);
            self.dat.front_mut().unwrap().1 = x;
            self.dat.push_front((f, a, x));
            break;
        }
    }

    /// 点 x での最適値。$O(\log N)$。
    pub fn query(&self, x: i64) -> T {
        assert!(!self.dat.is_empty() && self.l <= x && x < self.r);
        let k = self.dat.partition_point(|d| d.1 <= x) - 1;
        (self.dat[k].0)(x)
    }

    /// 前回の位置から区間を1つずつ動かして探す。x が単調に動くとき、ならし $O(1)$。
    pub fn query_monotone(&mut self, x: i64) -> T {
        assert!(!self.dat.is_empty() && self.l <= x && x < self.r);
        self.last = self.last.min(self.dat.len() - 1);
        loop {
            let (_, l, r) = &self.dat[self.last];
            if x < *l {
                self.last -= 1;
            } else if *r <= x {
                self.last += 1;
            } else {
                break;
            }
        }
        (self.dat[self.last].0)(x)
    }
}
// endregion

// region: ChtXy
// 交点の座標 num / den(den >= 0、den == 0 は +∞)
#[derive(Clone, Copy)]
struct XyFrac(i64, i64);

impl XyFrac {
    const INF: Self = XyFrac(1, 0);
    fn new(num: i64, den: i64) -> Self {
        if den < 0 { XyFrac(-num, -den) } else { XyFrac(num, den) }
    }
    fn cmp(self, o: Self) -> std::cmp::Ordering {
        (self.0 as i128 * o.1 as i128).cmp(&(o.0 as i128 * self.1 as i128))
    }
}

struct XyLine {
    k: i64,
    m: i64,
    p: Cell<XyFrac>,
    q: bool,
}

impl XyLine {
    fn key(k: i64) -> Self {
        Self {
            k,
            m: 0,
            p: Cell::new(XyFrac::INF),
            q: false,
        }
    }
}

impl PartialEq for XyLine {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o).is_eq()
    }
}
impl Eq for XyLine {}
impl PartialOrd for XyLine {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for XyLine {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        if self.q || o.q {
            self.p.get().cmp(o.p.get())
        } else {
            self.k.cmp(&o.k)
        }
    }
}

// 直線 k z + m の最大値を、有理数の点 z で引ける集合。LineContainer と同じ手順で、交点を分数のまま持つ
#[derive(Default)]
struct XyHull {
    set: BTreeSet<XyLine>,
}

impl XyHull {
    fn add(&mut self, k: i64, m: i64) {
        use std::ops::Bound::{Excluded, Unbounded};
        if let Some(e) = self.set.get(&XyLine::key(k)) {
            if e.m >= m {
                return;
            }
            self.set.remove(&XyLine::key(k));
        }
        let (z, py) = loop {
            let Some(z) = self.set.range((Excluded(XyLine::key(k)), Unbounded)).next() else {
                break (None, XyFrac::INF);
            };
            let p = XyFrac::new(z.m - m, k - z.k);
            if p.cmp(z.p.get()).is_lt() {
                break (Some((z.k, z.m)), p);
            }
            let zk = z.k;
            self.set.remove(&XyLine::key(zk));
        };
        let Some(x) = self.set.range(..XyLine::key(k)).next_back() else {
            self.set.insert(XyLine {
                k,
                m,
                p: Cell::new(py),
                q: false,
            });
            return;
        };
        let (xk, xm) = (x.k, x.m);
        let px = XyFrac::new(m - xm, xk - k);
        let (right, mut yk, mut yp);
        if px.cmp(py).is_ge() {
            let np = match z {
                Some((zk, zm)) => XyFrac::new(zm - xm, xk - zk),
                None => XyFrac::INF,
            };
            x.p.set(np);
            (right, yk, yp) = (z, xk, np);
        } else {
            x.p.set(px);
            self.set.insert(XyLine {
                k,
                m,
                p: Cell::new(py),
                q: false,
            });
            (right, yk, yp) = (Some((k, m)), xk, px);
        }
        loop {
            let Some(x) = self.set.range(..XyLine::key(yk)).next_back() else {
                break;
            };
            if x.p.get().cmp(yp).is_lt() {
                break;
            }
            let xk = x.k;
            let np = match right {
                Some((rk, rm)) => XyFrac::new(rm - x.m, xk - rk),
                None => XyFrac::INF,
            };
            x.p.set(np);
            self.set.remove(&XyLine::key(yk));
            (yk, yp) = (xk, np);
        }
    }

    // z = num / den(den > 0)で最大になる直線 (k, m)
    fn query(&self, num: i64, den: i64) -> (i64, i64) {
        let key = XyLine {
            k: 0,
            m: 0,
            p: Cell::new(XyFrac(num, den)),
            q: true,
        };
        let l = self.set.range(key..).next().unwrap();
        (l.k, l.m)
    }
}

/// 点 (a, b) を足していき、向き (x, y) について a x + b y の最大・最小とその点の番号を答える。
/// 元の実装は long double の直線集合を使うが、ここでは交点を分数で持つので整数のまま正確に求まる。
#[derive(Default)]
pub struct ChtXy {
    cht_min: XyHull,
    cht_max: XyHull,
    b_max: Option<(i64, usize)>,
    b_min: Option<(i64, usize)>,
    mp: FxHashMap<(i64, i64), usize>,
}

impl ChtXy {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        *self = Self::default();
    }

    /// 点 (a, b) を番号 i で足す。同じ点を足し直すと番号は新しい方になる。
    pub fn add(&mut self, a: i64, b: i64, i: usize) {
        self.cht_min.add(-b, -a);
        self.cht_max.add(b, a);
        self.mp.insert((a, b), i);
        if self.b_max.is_none_or(|x| x.0 < b) {
            self.b_max = Some((b, i));
        }
        if self.b_min.is_none_or(|x| x.0 > b) {
            self.b_min = Some((b, i));
        }
    }

    /// (a x + b y の最大値, その点の番号)。点が無ければ `None`。
    pub fn get_max(&self, x: i64, y: i64) -> Option<(i64, usize)> {
        let (b_max, b_min) = (self.b_max?, self.b_min?);
        if x == 0 {
            return Some(if b_max.0 * y > b_min.0 * y {
                (b_max.0 * y, b_max.1)
            } else {
                (b_min.0 * y, b_min.1)
            });
        }
        let (a, b) = if x > 0 {
            let (k, m) = self.cht_max.query(y, x);
            (m, k)
        } else {
            let (k, m) = self.cht_min.query(-y, -x);
            (-m, -k)
        };
        Some((a * x + b * y, self.mp[&(a, b)]))
    }

    /// (a x + b y の最小値, その点の番号)。
    pub fn get_min(&self, x: i64, y: i64) -> Option<(i64, usize)> {
        self.get_max(-x, -y).map(|(f, i)| (-f, i))
    }
}
// endregion

// region: LineMinFunction
/// 天井割り算(符号が混ざっても切り上げ)。`/` は 0 方向への丸めなので、負の商でそのまま使うと 1 小さくなる。
pub(crate) fn lmf_ceil(a: i128, b: i128) -> i128 {
    let (q, r) = (a / b, a % b);
    q + (r != 0 && (r < 0) == (b < 0)) as i128
}

/// 床割り算(符号が混ざっても切り捨て)。
#[allow(dead_code)]
pub(crate) fn lmf_floor(a: i128, b: i128) -> i128 {
    let (q, r) = (a / b, a % b);
    q - (r != 0 && (r < 0) != (b < 0)) as i128
}

/// 点列の下側凸包(x ごとに y が最小の点だけを見て、凸包の頂点を x の昇順に)。
fn lmf_lower_hull(mut p: Vec<(i64, i64)>) -> Vec<(i64, i64)> {
    p.sort_unstable();
    p.dedup_by_key(|q| q.0);
    let mut h: Vec<(i64, i64)> = Vec::new();
    for c in p {
        while h.len() >= 2 {
            let (a, b) = (h[h.len() - 2], h[h.len() - 1]);
            let det = (b.0 - a.0) as i128 * (c.1 - a.1) as i128 - (b.1 - a.1) as i128 * (c.0 - a.0) as i128;
            if det > 0 {
                break;
            }
            h.pop();
        }
        h.push(c);
    }
    h
}

/// 直線 y = a x + b たちの最小値を、実数の区間ごとに (l, r, a, b) の列で返す(l, r は ±∞ を含む)。
pub fn line_min_function_real(lines: &[(i64, i64)]) -> Vec<(f64, f64, i64, i64)> {
    assert!(!lines.is_empty());
    let mut point = lmf_lower_hull(lines.to_vec());
    point.reverse(); // 傾きの大きい方から
    let mut l = f64::NEG_INFINITY;
    let mut ans = Vec::new();
    for i in 0..point.len() {
        let (a, b) = point[i];
        let mut r = f64::INFINITY;
        if i + 1 < point.len() {
            let (c, d) = point[i + 1];
            r = ((d - b) as f64 / (a - c) as f64).max(l);
        }
        if l < r {
            ans.push((l, r, a, b));
            l = r;
        }
    }
    ans
}

/// 直線たちの最大値を (l, r, a, b) の列で返す。
pub fn line_max_function_real(lines: &[(i64, i64)]) -> Vec<(f64, f64, i64, i64)> {
    let neg: Vec<(i64, i64)> = lines.iter().map(|&(a, b)| (-a, -b)).collect();
    line_min_function_real(&neg)
        .into_iter()
        .map(|(l, r, a, b)| (l, r, -a, -b))
        .collect()
}

/// y = (a x + b) / c(c > 0)たちの最小値を、整数の点 x ∈ [l, r) について (l, r, a, b, c) の列で返す。
/// 掛け算は 128 bit で行う。
pub fn line_min_function_rational(lines: &[(i64, i64, i64)], l: i64, r: i64) -> Vec<(i64, i64, i64, i64, i64)> {
    let mut lines = lines.to_vec();
    // 傾きの降順
    lines.sort_by(|x, y| (y.0 as i128 * x.2 as i128).cmp(&(x.0 as i128 * y.2 as i128)));
    let mut ans: Vec<(i64, i64, i64, i64, i64)> = Vec::new();
    for (a2, b2, c2) in lines {
        loop {
            let Some(&(l1, _, a1, b1, c1)) = ans.last() else {
                ans.push((l, r, a2, b2, c2));
                break;
            };
            let s = c2 as i128 * a1 as i128 - a2 as i128 * c1 as i128; // >= 0
            let t = b2 as i128 * c1 as i128 - b1 as i128 * c2 as i128;
            if s == 0 {
                // 平行なので小さい方だけを残す
                if t >= 0 {
                    break;
                }
                ans.pop();
                if let Some(e) = ans.last_mut() {
                    e.1 = r;
                }
                continue;
            }
            // x 以上で 2 の方が下に来る
            let x = lmf_ceil(t, s);
            if x <= l1 as i128 {
                ans.pop();
                continue;
            }
            if x < r as i128 {
                ans.last_mut().unwrap().1 = x as i64;
                ans.push((x as i64, r, a2, b2, c2));
            }
            break;
        }
    }
    ans
}

pub fn line_max_function_rational(lines: &[(i64, i64, i64)], l: i64, r: i64) -> Vec<(i64, i64, i64, i64, i64)> {
    let neg: Vec<(i64, i64, i64)> = lines.iter().map(|&(a, b, c)| (-a, -b, c)).collect();
    line_min_function_rational(&neg, l, r)
        .into_iter()
        .map(|(l, r, a, b, c)| (l, r, -a, -b, c))
        .collect()
}

/// y = a x + b たちの最小値を、整数の点 x ∈ [l, r) について (l, r, a, b) の列で返す。
pub fn line_min_function_integer(lines: &[(i64, i64)], l: i64, r: i64) -> Vec<(i64, i64, i64, i64)> {
    let with_c: Vec<(i64, i64, i64)> = lines.iter().map(|&(a, b)| (a, b, 1)).collect();
    line_min_function_rational(&with_c, l, r)
        .into_iter()
        .map(|(l, r, a, b, _)| (l, r, a, b))
        .collect()
}

pub fn line_max_function_integer(lines: &[(i64, i64)], l: i64, r: i64) -> Vec<(i64, i64, i64, i64)> {
    let neg: Vec<(i64, i64)> = lines.iter().map(|&(a, b)| (-a, -b)).collect();
    line_min_function_integer(&neg, l, r)
        .into_iter()
        .map(|(l, r, a, b)| (l, r, -a, -b))
        .collect()
}

/// 2つの区分関数 (l, r, a, b) の列を共通の区間に切り分け、f(l, r, a1, b1, a2, b2) を呼ぶ。
pub fn merge_46(
    a: &[(i64, i64, i64, i64)],
    b: &[(i64, i64, i64, i64)],
    mut f: impl FnMut(i64, i64, i64, i64, i64, i64),
) {
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        let ((l1, r1, a1, b1), (l2, r2, a2, b2)) = (a[i], b[j]);
        let (l, r) = (l1.max(l2), r1.min(r2));
        if l < r {
            f(l, r, a1, b1, a2, b2);
        }
        if r1 < r2 {
            i += 1;
        } else {
            j += 1;
        }
    }
}

/// `merge_46` の (l, r, a, b, c) 版。f(l, r, a1, b1, c1, a2, b2, c2) を呼ぶ。
pub fn merge_58(
    a: &[(i64, i64, i64, i64, i64)],
    b: &[(i64, i64, i64, i64, i64)],
    mut f: impl FnMut(i64, i64, i64, i64, i64, i64, i64, i64),
) {
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        let ((l1, r1, a1, b1, c1), (l2, r2, a2, b2, c2)) = (a[i], b[j]);
        let (l, r) = (l1.max(l2), r1.min(r2));
        if l < r {
            f(l, r, a1, b1, c1, a2, b2, c2);
        }
        if r1 < r2 {
            i += 1;
        } else {
            j += 1;
        }
    }
}
// endregion

// region: LowerIntegerHull requires=LineMinFunction
/// 点集合を、傾きが整数の直線だけで下から押さえたときの包絡線の頂点(x の昇順、高々 2n - 1 点、座標は整数)。
pub fn lower_integer_hull(point: &[(i64, i64)]) -> Vec<(i64, i64)> {
    assert!(!point.is_empty());
    const INF: i64 = 1 << 60;
    let lp = *point.iter().min().unwrap();
    let rp = *point.iter().min_by_key(|p| (Reverse(p.0), p.1)).unwrap();
    if lp.0 == rp.0 {
        return vec![lp];
    }
    let line: Vec<(i64, i64)> = point.iter().map(|&(x, y)| (-x, y)).collect();
    let dat = line_min_function_integer(&line, -INF, INF);
    let mut ans = vec![lp];
    let mut add = |x: i64, y: i64| {
        if ans.last().unwrap().0 < x {
            ans.push((x, y));
        }
    };
    for i in 0..dat.len() - 1 {
        let (_, a1, p1, q1) = dat[i];
        let (a2, yy, p2, q2) = dat[i + 1];
        let a1 = a1 - 1;
        let (b1, b2) = (p1 * a1 + q1, p2 * a2 + q2);
        let x = (b1 - b2) / (a2 - a1);
        add(x, a1 * x + b1);
        if i == dat.len() - 2 {
            break;
        }
        let (a1, a2) = (a2, yy - 1);
        let (b1, b2) = (p2 * a1 + q2, p2 * a2 + q2);
        if a1 < a2 {
            let x = (b1 - b2) / (a2 - a1);
            add(x, a1 * x + b1);
        }
    }
    add(rp.0, rp.1);
    ans
}
// endregion

// region: LatticePointCount requires=LineMinFunction
// Σ_{x ∈ [l, r)} floor((a x + b) / m)。modint::linear の同名関数の 128 bit 版
fn lpc_floor_sum(l: i128, r: i128, mut a: i128, mut b: i128, mut m: i128) -> i128 {
    let mut res = 0i128;
    b += l * a;
    let mut n = r - l;
    if b < 0 {
        let k = lmf_ceil(-b, m);
        b += k * m;
        res -= n * k;
    }
    while n > 0 {
        let q = a.div_euclid(m);
        a = a.rem_euclid(m);
        res += if n & 1 == 1 {
            n * ((n - 1) / 2) * q
        } else {
            (n / 2) * (n - 1) * q
        };
        if b >= m {
            res += n * (b / m);
            b %= m;
        }
        let t = a * n + b;
        (n, b) = (t / m, t % m);
        (a, m) = (m, a);
    }
    res
}

/// 半平面 a x + b y <= c すべてに入る格子点の数。領域が有界でなければ 0 を返す。
/// 入力が 10^18 以下なら桁あふれしないように 128 bit で計算する。
pub fn lattice_point_count(line: &[(i64, i64, i64)]) -> i128 {
    let (mut l, mut r) = (i64::MIN as i128, i64::MAX as i128);
    let (mut line1, mut line2) = (Vec::new(), Vec::new());
    for &(a, b, c) in line {
        if b == 0 {
            assert!(a != 0);
            if a > 0 {
                r = r.min(lmf_floor(c as i128, a as i128) + 1);
            } else {
                l = l.max(lmf_ceil(-(c as i128), -(a as i128)));
            }
        } else if b > 0 {
            line2.push((-a, c, b));
        } else {
            line1.push((a, -c, -b));
        }
    }
    if l >= r || line1.is_empty() || line2.is_empty() {
        return 0;
    }
    let (l, r) = (l as i64, r as i64);
    let lower = line_max_function_rational(&line1, l, r);
    let upper = line_min_function_rational(&line2, l, r);
    let mut ans = 0i128;
    let mut bad = false;
    merge_58(&lower, &upper, |l, r, a1, b1, c1, a2, b2, c2| {
        let (mut l, mut r) = (l as i128, r as i128);
        let (a1, b1, c1, a2, b2, c2) = (a1 as i128, b1 as i128, c1 as i128, a2 as i128, b2 as i128, c2 as i128);
        // 下側 <= 上側 となるのは s x >= t のとき
        let s = a2 * c1 - a1 * c2;
        let t = b1 * c2 - b2 * c1;
        if s == 0 && t > 0 {
            return;
        }
        if s > 0 {
            l = l.max(lmf_ceil(t, s));
        }
        if s < 0 {
            r = r.min(lmf_floor(-t, -s) + 1);
        }
        if l >= r {
            return;
        }
        if l == i64::MIN as i128 || r == i64::MAX as i128 {
            bad = true;
            return;
        }
        ans += lpc_floor_sum(l, r, a2, b2, c2);
        ans -= lpc_floor_sum(l, r, a1, b1 - 1, c1);
    });
    if bad { 0 } else { ans }
}
// endregion

// region: FenchelTransform requires=LineMinFunction
/// 点集合の下側の接線。返り値 (l, r, x, y) は「整数の傾き s ∈ [l, r) では、y - s x が最小になる点が (x, y)」。
/// 両端の l, r は `-(1 << 60)` / `1 << 60`。
pub fn fenchel_transform_lower(xy: &[(i64, i64)]) -> Vec<(i64, i64, i64, i64)> {
    const INF: i64 = 1 << 60;
    let h = lmf_lower_hull(xy.to_vec());
    let mut res = Vec::new();
    let mut lo = -INF;
    for i in 0..h.len() {
        let mut hi = INF;
        if i + 1 < h.len() {
            hi = hi.min(lmf_floor((h[i + 1].1 - h[i].1) as i128, (h[i + 1].0 - h[i].0) as i128) as i64 + 1);
        }
        if lo < hi {
            res.push((lo, hi, h[i].0, h[i].1));
        }
        lo = hi;
    }
    res
}

/// 上側の接線。(l, r, x, y) は「整数の傾き s ∈ [l, r) では、y - s x が最大になる点が (x, y)」。
pub fn fenchel_transform_upper(xy: &[(i64, i64)]) -> Vec<(i64, i64, i64, i64)> {
    const INF: i64 = 1 << 60;
    let neg: Vec<(i64, i64)> = xy.iter().map(|&(x, y)| (x, -y)).collect();
    let mut res: Vec<(i64, i64, i64, i64)> = fenchel_transform_lower(&neg)
        .into_iter()
        .map(|(l, r, a, b)| {
            (
                if r == INF { -INF } else { 1 - r },
                if l == -INF { INF } else { 1 - l },
                a,
                -b,
            )
        })
        .collect();
    res.reverse();
    res
}
// endregion

// region: MinplusConvolutionOfTriples requires=MinPlusConvolution
/// 長さ 3 の列 (x0, x1, x2) たちの min-plus 畳み込み。「品物 i を 0, 1, 2 個取る費用」が与えられ、
/// 合計 k 個取るときの最小費用をすべての k について求める。$O(N \log N)$。
#[derive(Default)]
pub struct MinplusConvolutionOfTriples {
    sm0: i64,
    dat: Vec<[i64; 3]>,
    dp1: Vec<i64>,
    dp2: Vec<i64>,
    /// dp[k] = 合計 k 個のときの最小費用(`solve` のあと)。
    pub dp: Vec<i64>,
    i1: Vec<usize>,
    i2: Vec<usize>,
}

impl MinplusConvolutionOfTriples {
    const INF: i64 = 1 << 60;

    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, x0: i64, x1: i64, x2: i64) {
        self.sm0 += x0;
        self.dat.push([x0, x1, x2]);
    }

    pub fn solve(&mut self) {
        let dat = &self.dat;
        (self.i1, self.i2) = (0..dat.len()).partition(|&i| dat[i][1] - dat[i][0] <= dat[i][2] - dat[i][1]);
        self.i2.sort_by_key(|&i| dat[i][2] - dat[i][0]);
        // 凸な品物: 1個目・2個目の増分を全部まとめて小さい順に取る
        let mut d: Vec<i64> = self
            .i1
            .iter()
            .flat_map(|&i| [dat[i][1] - dat[i][0], dat[i][2] - dat[i][1]])
            .collect();
        d.sort_unstable();
        self.dp1 = vec![0];
        for x in d {
            self.dp1.push(self.dp1.last().unwrap() + x);
        }
        // 凸でない品物: ほとんどが 0 個か 2 個になる。2個ぶんの費用の小さい順に並べてある
        let n = self.i2.len();
        let id = &self.i2;
        let mut dp2 = vec![Self::INF; 2 * n + 1];
        dp2[0] = 0;
        for i in 0..n {
            dp2[2 * i + 2] = dp2[2 * i] + dat[id[i]][2] - dat[id[i]][0];
        }
        // 奇数個: 前から取ったうちの1つを 1 個に減らす
        let mut ma = -Self::INF;
        for i in 0..n {
            ma = ma.max(dat[id[i]][2] - dat[id[i]][1]);
            dp2[2 * i + 1] = dp2[2 * i + 1].min(dp2[2 * i + 2] - ma);
        }
        // 奇数個: 後ろの1つを 1 個だけ足す
        let mut mi = Self::INF;
        for i in (0..n).rev() {
            mi = mi.min(dat[id[i]][1] - dat[id[i]][0]);
            dp2[2 * i + 1] = dp2[2 * i + 1].min(dp2[2 * i] + mi);
        }
        self.dp2 = dp2;
        self.dp = minplus_convolution_arbitrary_convex(&self.dp2, &self.dp1);
        for x in self.dp.iter_mut() {
            *x += self.sm0;
        }
    }

    /// 合計 k 個の最適解で、各品物を何個取るか。
    pub fn restore(&self, k: usize) -> Vec<usize> {
        let (k1, k2) = (0..=k)
            .map(|i| (i, k - i))
            .find(|&(i, j)| {
                i < self.dp1.len() && j < self.dp2.len() && self.dp1[i] + self.dp2[j] + self.sm0 == self.dp[k]
            })
            .unwrap();
        let (dat, id) = (&self.dat, &self.i2);
        let mut x = vec![0usize; dat.len()];
        let mut a: Vec<(i64, usize)> = self
            .i1
            .iter()
            .flat_map(|&i| [(dat[i][1] - dat[i][0], i), (dat[i][2] - dat[i][1], i)])
            .collect();
        a.sort_unstable();
        for &(_, i) in &a[..k1] {
            x[i] += 1;
        }
        if k2 % 2 == 0 {
            for &i in &id[..k2 / 2] {
                x[i] = 2;
            }
            return x;
        }
        let head = k2.div_ceil(2);
        let ma = id[..head]
            .iter()
            .map(|&i| (dat[i][2] - dat[i][1], Reverse(i)))
            .max()
            .unwrap();
        if self.dp2[k2] == self.dp2[k2 + 1] - ma.0 {
            for &i in &id[..head] {
                x[i] = 2;
            }
            x[ma.1.0] -= 1;
            return x;
        }
        let mi = id[k2 / 2..].iter().map(|&i| (dat[i][1] - dat[i][0], i)).min().unwrap();
        assert_eq!(self.dp2[k2], self.dp2[k2 - 1] + mi.0);
        for &i in &id[..k2 / 2] {
            x[i] = 2;
        }
        x[mi.1] = 1;
        x
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    fn rnd(lo: i64, hi: i64) -> i64 {
        lo + rng((hi - lo) as u64) as i64
    }

    #[test]
    fn nth_lists() {
        for _ in 0..3000 {
            let n = rng(5) as usize;
            let rows: Vec<Vec<i64>> = (0..n)
                .map(|_| {
                    let mut r: Vec<i64> = (0..rng(if rng(5) == 0 { 40 } else { 6 })).map(|_| rnd(0, 30)).collect();
                    r.sort_unstable();
                    r
                })
                .collect();
            let s: Vec<i64> = rows.iter().map(|r| r.len() as i64).collect();
            let total: i64 = s.iter().sum();
            let k = rnd(0, total + 1);
            let a = nth_element_from_sorted_lists(&s, k, |i, j| rows[i][j as usize]);
            assert_eq!(a.iter().sum::<i64>(), k);
            assert!((0..n).all(|i| 0 <= a[i] && a[i] <= s[i]));
            let ma = (0..n).filter(|&i| a[i] > 0).map(|i| rows[i][a[i] as usize - 1]).max();
            let mi = (0..n).filter(|&i| a[i] < s[i]).map(|i| rows[i][a[i] as usize]).min();
            if let (Some(ma), Some(mi)) = (ma, mi) {
                assert!(ma <= mi);
            }
        }
    }

    #[test]
    fn nth_matrix() {
        for _ in 0..3000 {
            let (n, m) = (1 + rng(7) as usize, 1 + rng(if rng(4) == 0 { 30 } else { 7 }) as usize);
            let (n, m) = if rng(2) == 0 { (n, m) } else { (m, n) };
            // 行・列とも昇順: 非負の増分の2次元累積和
            let mut mat = vec![vec![0i64; m]; n];
            for i in 0..n {
                for j in 0..m {
                    let up = if i > 0 { mat[i - 1][j] } else { 0 };
                    let left = if j > 0 { mat[i][j - 1] } else { 0 };
                    mat[i][j] = up.max(left) + rnd(0, 3);
                }
            }
            let k = rnd(0, (n * m) as i64 + 1);
            let a = nth_element_from_sorted_matrix(n, m, k, |i, j| mat[i][j]);
            assert_eq!(a.iter().sum::<i64>(), k);
            assert!((0..n).all(|i| 0 <= a[i] && a[i] <= m as i64));
            let ma = (0..n).filter(|&i| a[i] > 0).map(|i| mat[i][a[i] as usize - 1]).max();
            let mi = (0..n).filter(|&i| a[i] < m as i64).map(|i| mat[i][a[i] as usize]).min();
            if let (Some(ma), Some(mi)) = (ma, mi) {
                assert!(ma <= mi);
            }
        }
    }

    fn run_path_independent<const MINIMIZE: bool>() {
        for _ in 0..2000 {
            let n = rng(11) as usize;
            let a: Vec<i64> = (0..n).map(|_| rnd(-20, 21)).collect();
            let mut best: Vec<Option<i64>> = vec![None; n + 1];
            for s in 0u32..1 << n {
                if s & (s >> 1) != 0 {
                    continue;
                }
                let sum: i64 = (0..n).filter(|&i| s & (1 << i) != 0).map(|i| a[i]).sum();
                let k = s.count_ones() as usize;
                best[k] = Some(best[k].map_or(sum, |b| if MINIMIZE { b.min(sum) } else { b.max(sum) }));
            }
            let x = PathIndependentSet::<MINIMIZE>::new(&a);
            let want: Vec<i64> = best.into_iter().flatten().collect();
            assert_eq!(x.ans, want);
            for k in 0..want.len() {
                let id = x.restore(k);
                assert_eq!(id.len(), k);
                assert!(id.windows(2).all(|w| w[0] + 1 < w[1]));
                assert_eq!(id.iter().map(|&i| a[i]).sum::<i64>(), want[k]);
            }
        }
    }

    #[test]
    fn path_independent_brute() {
        run_path_independent::<false>();
        run_path_independent::<true>();
    }

    fn run_cht_f<const MINIMIZE: bool>() {
        for _ in 0..2000 {
            let (l, r) = (rnd(-10, 0), rnd(1, 11));
            let n = 1 + rng(8) as usize;
            let mut lines: Vec<(i64, i64)> = (0..n).map(|_| (rnd(-5, 6), rnd(-20, 21))).collect();
            // 前ほど x が小さい側で勝つ: 最小なら傾きの降順、最大なら昇順
            lines.sort_unstable();
            if MINIMIZE {
                lines.reverse();
            }
            let mk = |(a, b): (i64, i64)| move |x: i64| a * x + b;
            let mut cht = ChtMonotoneF::<i64, _, MINIMIZE>::new(l, r);
            let (mut lo, mut hi) = (rng(n as u64) as usize, 0);
            hi += lo;
            cht.push_back(mk(lines[lo]));
            let mut added = vec![lines[lo]];
            while lo > 0 || hi + 1 < n {
                if hi + 1 < n && (lo == 0 || rng(2) == 0) {
                    hi += 1;
                    cht.push_back(mk(lines[hi]));
                    added.push(lines[hi]);
                } else {
                    lo -= 1;
                    cht.push_front(mk(lines[lo]));
                    added.push(lines[lo]);
                }
                let brute = |x: i64| {
                    let it = added.iter().map(|&(a, b)| a * x + b);
                    if MINIMIZE { it.min().unwrap() } else { it.max().unwrap() }
                };
                for x in l..r {
                    assert_eq!(cht.query(x), brute(x));
                }
                if rng(2) == 0 {
                    for x in l..r {
                        assert_eq!(cht.query_monotone(x), brute(x));
                    }
                } else {
                    for x in (l..r).rev() {
                        assert_eq!(cht.query_monotone(x), brute(x));
                    }
                }
            }
        }
    }

    #[test]
    fn cht_monotone_f_brute() {
        run_cht_f::<true>();
        run_cht_f::<false>();
    }

    #[test]
    fn cht_xy_brute() {
        for _ in 0..1000 {
            let mut cht = ChtXy::new();
            assert_eq!(cht.get_max(1, 1), None);
            let mut pts: Vec<(i64, i64)> = Vec::new();
            let lim = if rng(2) == 0 { 4 } else { 1000 };
            for i in 0..1 + rng(15) as usize {
                let (a, b) = (rnd(-lim, lim + 1), rnd(-lim, lim + 1));
                cht.add(a, b, i);
                pts.push((a, b));
                for _ in 0..10 {
                    let (x, y) = (rnd(-lim, lim + 1), rnd(-lim, lim + 1));
                    let (v, id) = cht.get_max(x, y).unwrap();
                    assert_eq!(v, pts.iter().map(|&(a, b)| a * x + b * y).max().unwrap());
                    assert_eq!(pts[id].0 * x + pts[id].1 * y, v);
                    let (v, id) = cht.get_min(x, y).unwrap();
                    assert_eq!(v, pts.iter().map(|&(a, b)| a * x + b * y).min().unwrap());
                    assert_eq!(pts[id].0 * x + pts[id].1 * y, v);
                }
            }
        }
    }

    #[test]
    fn line_min_functions() {
        for _ in 0..3000 {
            let n = 1 + rng(8) as usize;
            let lines: Vec<(i64, i64, i64)> = (0..n).map(|_| (rnd(-6, 7), rnd(-20, 21), rnd(1, 4))).collect();
            let (l, r) = (rnd(-15, 0), rnd(1, 16));
            for is_min in [true, false] {
                let pieces = if is_min {
                    line_min_function_rational(&lines, l, r)
                } else {
                    line_max_function_rational(&lines, l, r)
                };
                assert_eq!(pieces[0].0, l);
                assert_eq!(pieces.last().unwrap().1, r);
                assert!(pieces.windows(2).all(|w| w[0].1 == w[1].0));
                for &(pl, pr, a, b, c) in &pieces {
                    assert!(pl < pr);
                    for x in pl..pr {
                        // 分数の比較は通分して
                        for &(a2, b2, c2) in &lines {
                            let (u, v) = ((a * x + b) * c2, (a2 * x + b2) * c);
                            assert!(if is_min { u <= v } else { u >= v });
                        }
                    }
                }
            }
            let ilines: Vec<(i64, i64)> = lines.iter().map(|&(a, b, _)| (a, b)).collect();
            for is_min in [true, false] {
                let pieces = if is_min {
                    line_min_function_integer(&ilines, l, r)
                } else {
                    line_max_function_integer(&ilines, l, r)
                };
                let mut covered = 0;
                for &(pl, pr, a, b) in &pieces {
                    for x in pl..pr {
                        let it = ilines.iter().map(|&(a, b)| a * x + b);
                        assert_eq!(a * x + b, if is_min { it.min().unwrap() } else { it.max().unwrap() });
                        covered += 1;
                    }
                }
                assert_eq!(covered, r - l);
                let pieces = if is_min {
                    line_min_function_real(&ilines)
                } else {
                    line_max_function_real(&ilines)
                };
                assert_eq!(pieces[0].0, if pieces[0].0 < 0.0 { f64::NEG_INFINITY } else { 0.0 });
                assert_eq!(pieces.last().unwrap().1, f64::INFINITY);
                for x in -30..=30 {
                    let it = ilines.iter().map(|&(a, b)| a * x + b);
                    let want = if is_min { it.min().unwrap() } else { it.max().unwrap() };
                    let xf = x as f64;
                    let (_, _, a, b) = *pieces.iter().find(|p| p.0 - 1e-9 <= xf && xf <= p.1 + 1e-9).unwrap();
                    assert_eq!(a * x + b, want);
                }
            }
            // merge_46: 区間ごとに両方の関数が正しい
            let (a, b) = (
                line_min_function_integer(&ilines, l, r),
                line_max_function_integer(&ilines, l, r),
            );
            let mut covered = 0;
            merge_46(&a, &b, |pl, pr, a1, b1, a2, b2| {
                for x in pl..pr {
                    assert_eq!(a1 * x + b1, ilines.iter().map(|&(a, b)| a * x + b).min().unwrap());
                    assert_eq!(a2 * x + b2, ilines.iter().map(|&(a, b)| a * x + b).max().unwrap());
                    covered += 1;
                }
            });
            assert_eq!(covered, r - l);
        }
    }

    #[test]
    fn lower_integer_hull_brute() {
        for _ in 0..3000 {
            let n = 1 + rng(7) as usize;
            let pts: Vec<(i64, i64)> = (0..n).map(|_| (rnd(-8, 9), rnd(-20, 21))).collect();
            let hull = lower_integer_hull(&pts);
            assert!(hull.len() < 2 * n);
            assert!(hull.windows(2).all(|w| w[0].0 < w[1].0));
            let (xl, xr) = (
                pts.iter().map(|p| p.0).min().unwrap(),
                pts.iter().map(|p| p.0).max().unwrap(),
            );
            assert_eq!((hull[0].0, hull.last().unwrap().0), (xl, xr));
            // h(x) = max_{整数 s} (s x + min_p (p.y - s p.x))
            let h = |x: i64| {
                (-100..=100)
                    .map(|s| s * x + pts.iter().map(|p| p.1 - s * p.0).min().unwrap())
                    .max()
                    .unwrap()
            };
            assert_eq!(hull[0].1, h(xl));
            for w in hull.windows(2) {
                let ((x0, y0), (x1, y1)) = (w[0], w[1]);
                assert_eq!((y1 - y0) % (x1 - x0), 0);
                let s = (y1 - y0) / (x1 - x0);
                for x in x0..=x1 {
                    assert_eq!(y0 + s * (x - x0), h(x));
                }
            }
            // 傾きは真に増える
            let slopes: Vec<i64> = hull.windows(2).map(|w| (w[1].1 - w[0].1) / (w[1].0 - w[0].0)).collect();
            assert!(slopes.windows(2).all(|w| w[0] < w[1]));
        }
    }

    #[test]
    fn lattice_point_count_brute() {
        for _ in 0..3000 {
            let bx = rnd(1, 8);
            // 箱 |x|, |y| <= bx の制約で有界にする
            let mut lines = vec![(1, 0, bx), (-1, 0, bx), (0, 1, bx), (0, -1, bx)];
            for _ in 0..rng(5) {
                let (a, b) = (rnd(-5, 6), rnd(-5, 6));
                if (a, b) != (0, 0) {
                    lines.push((a, b, rnd(-20, 21)));
                }
            }
            let mut want = 0;
            for x in -bx..=bx {
                for y in -bx..=bx {
                    if lines.iter().all(|&(a, b, c)| a * x + b * y <= c) {
                        want += 1;
                    }
                }
            }
            assert_eq!(lattice_point_count(&lines), want);
        }
        // 有界でない
        assert_eq!(lattice_point_count(&[(1, 1, 5), (-1, -1, 5)]), 0);
        assert_eq!(lattice_point_count(&[(0, 1, 5), (0, -1, 5), (1, 0, 3)]), 0);
        // 大きい値: 0 <= x, y かつ x + y <= 10^9
        let n = 1_000_000_000i128;
        assert_eq!(
            lattice_point_count(&[(-1, 0, 0), (0, -1, 0), (1, 1, n as i64)]),
            (n + 1) * (n + 2) / 2
        );
    }

    #[test]
    fn fenchel_brute() {
        for _ in 0..3000 {
            let n = 1 + rng(8) as usize;
            let pts: Vec<(i64, i64)> = (0..n).map(|_| (rnd(-6, 7), rnd(-20, 21))).collect();
            let lower = fenchel_transform_lower(&pts);
            let upper = fenchel_transform_upper(&pts);
            for res in [&lower, &upper] {
                assert_eq!((res[0].0, res.last().unwrap().1), (-(1 << 60), 1 << 60));
                assert!(res.windows(2).all(|w| w[0].1 == w[1].0));
            }
            for s in -50..=50 {
                let &(_, _, x, y) = lower.iter().find(|p| p.0 <= s && s < p.1).unwrap();
                assert!(pts.contains(&(x, y)));
                assert_eq!(y - s * x, pts.iter().map(|p| p.1 - s * p.0).min().unwrap());
                let &(_, _, x, y) = upper.iter().find(|p| p.0 <= s && s < p.1).unwrap();
                assert!(pts.contains(&(x, y)));
                assert_eq!(y - s * x, pts.iter().map(|p| p.1 - s * p.0).max().unwrap());
            }
        }
    }

    #[test]
    fn triples_brute() {
        for _ in 0..3000 {
            let n = rng(7) as usize;
            let dat: Vec<[i64; 3]> = (0..n).map(|_| [rnd(-10, 11), rnd(-10, 11), rnd(-10, 11)]).collect();
            let mut dp = vec![0i64];
            for d in &dat {
                let mut nx = vec![i64::MAX; dp.len() + 2];
                for (k, &v) in dp.iter().enumerate() {
                    for c in 0..3 {
                        nx[k + c] = nx[k + c].min(v + d[c]);
                    }
                }
                dp = nx;
            }
            let mut x = MinplusConvolutionOfTriples::new();
            for d in &dat {
                x.add(d[0], d[1], d[2]);
            }
            x.solve();
            assert_eq!(x.dp, dp);
            for k in 0..=2 * n {
                let cnt = x.restore(k);
                assert_eq!(cnt.iter().sum::<usize>(), k);
                assert_eq!((0..n).map(|i| dat[i][cnt[i]]).sum::<i64>(), dp[k]);
            }
        }
    }
}
