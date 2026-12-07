//! 移植元: https://maspypy.github.io/library/other/all_but_one_products.hpp
//!         https://maspypy.github.io/library/other/mex.hpp
//!         https://maspypy.github.io/library/other/dyadic_intervals.hpp
//!         https://maspypy.github.io/library/other/reduce_intervals.hpp
//!         https://maspypy.github.io/library/other/golden_search.hpp
//!         https://maspypy.github.io/library/other/fibonacci_search.hpp
//!         https://maspypy.github.io/library/other/exp_search.hpp
//!         https://maspypy.github.io/library/other/binary_search_real_abs_rel.hpp
//!         https://maspypy.github.io/library/other/knight_distance.hpp
//!         https://maspypy.github.io/library/other/manhattan_path.hpp
//!         https://maspypy.github.io/library/other/count_seq_with_fixed_xor_value.hpp
//!         https://maspypy.github.io/library/other/dice.hpp

use crate::graph::base::Graph;
use ac_library::{Modulus, Monoid, StaticModInt};

// region: AllButOneProducts
/// res[i] = a[i] 以外の全部の積(順序は保つ)。割り算を使わず、左からの積と右からの積を合わせる。
pub fn all_but_one_products<M: Monoid>(a: &[M::S]) -> Vec<M::S> {
    let n = a.len();
    let mut res = vec![M::identity(); n];
    for i in 0..n.saturating_sub(1) {
        res[i + 1] = M::binary_operation(&res[i], &a[i]);
    }
    let mut x = M::identity();
    for i in (0..n).rev() {
        res[i] = M::binary_operation(&res[i], &x);
        x = M::binary_operation(&a[i], &x);
    }
    res
}
// endregion

// region: Mex
/// 列に現れない最小の非負整数。
pub fn mex(a: &[usize]) -> usize {
    let n = a.len();
    let mut has = vec![false; n + 1];
    for &x in a {
        if x < n {
            has[x] = true;
        }
    }
    (0..=n).find(|&i| !has[i]).unwrap()
}
// endregion

// region: Intervals2
/// 区間 [l, r) を、「長さが 2 の冪で、始点がその長さの倍数」の区間に分けて f(l, r) で渡す。
/// 高々 2 × 64 個。渡す順は昇順とは限らない(両端から交互に出る)。
pub fn dyadic_intervals(mut l: usize, mut r: usize, mut f: impl FnMut(usize, usize)) {
    for k in 0..64 {
        if l == r {
            break;
        }
        let b = 1usize << k;
        if l & b != 0 {
            f(l, l + b);
            l += b;
        }
        if r & b != 0 {
            f(r - b, r);
            r -= b;
        }
    }
}

/// 区間の集まりから、他の区間との包含関係で不要なものを除き、残す区間の番号を左端の順に返す。
/// `rm_included = true`: 他の区間に含まれる区間を消す(極大なものを残す)。
/// `rm_included = false`: 他の区間を含む区間を消す(極小なものを残す)。同じ区間は1つだけ残す。
pub fn reduce_intervals<T: Ord + Copy>(l: &[T], r: &[T], rm_included: bool) -> Vec<usize> {
    let n = l.len();
    let mut idx: Vec<usize> = (0..n).collect();
    let mut ans: Vec<usize> = Vec::new();
    // 並べた順に見て、直前に残した区間と比べるだけで包含を判定できる
    if rm_included {
        idx.sort_by(|&a, &b| l[a].cmp(&l[b]).then(r[b].cmp(&r[a])));
        for j in idx {
            if ans.last().is_some_and(|&i| r[j] <= r[i]) {
                continue;
            }
            ans.push(j);
        }
    } else {
        idx.sort_by(|&a, &b| r[a].cmp(&r[b]).then(l[b].cmp(&l[a])));
        for j in idx {
            if ans.last().is_some_and(|&i| l[j] <= l[i]) {
                continue;
            }
            ans.push(j);
        }
    }
    ans
}
// endregion

// region: Search
/// 実数の単峰関数の最小(`MINIMIZE = false` なら最大)を黄金分割探索で。返り値は (f(x), x)。
/// f を呼ぶのは 2 + iter 回で、1回ごとに幅が 1/φ 倍になる(44 回で 1e-9 倍)。
pub fn golden_search<const MINIMIZE: bool>(mut f: impl FnMut(f64) -> f64, lx: f64, rx: f64, iter: usize) -> (f64, f64) {
    assert!(lx <= rx);
    let inv_phi = (5f64.sqrt() - 1.0) * 0.5;
    let inv_phi_2 = inv_phi * inv_phi;
    let (mut x1, mut x4) = (lx, rx);
    let mut x2 = x1 + inv_phi_2 * (x4 - x1);
    let mut x3 = x1 + inv_phi * (x4 - x1);
    let (mut y2, mut y3) = (f(x2), f(x3));
    let better = |a: f64, b: f64| if MINIMIZE { a < b } else { a > b };
    for _ in 0..iter {
        if better(y2, y3) {
            (x4, x3, y3) = (x3, x2, y2);
            x2 = x1 + inv_phi_2 * (x4 - x1);
            y2 = f(x2);
        } else {
            (x1, x2, y2) = (x2, x3, y3);
            x3 = x1 + inv_phi * (x4 - x1);
            y3 = f(x3);
        }
    }
    if better(y2, y3) { (y2, x2) } else { (y3, x3) }
}

/// 実数の単峰関数の最小(`MINIMIZE = false` なら最大)を三分探索で。区間の幅が eps 以下になるまで続ける。
/// 反復回数でなく誤差で止めたいとき用(AtCoder の「絶対誤差 eps」にそのまま合わせられる)。
/// 返り値は (f(x), x)。1回ごとに幅が 2/3 倍になり、f を 2 回呼ぶ。
pub fn ternary_search<const MINIMIZE: bool>(mut f: impl FnMut(f64) -> f64, mut lx: f64, mut rx: f64, eps: f64) -> (f64, f64) {
    assert!(lx <= rx && eps > 0.0);
    let better = |a: f64, b: f64| if MINIMIZE { a < b } else { a > b };
    // eps が浮動小数点の刻みより小さいと幅が縮まなくなるので、回数にも上限をつける
    for _ in 0..200 {
        if rx - lx <= eps {
            break;
        }
        let (m1, m2) = (lx + (rx - lx) / 3.0, rx - (rx - lx) / 3.0);
        if better(f(m1), f(m2)) { rx = m2 } else { lx = m1 }
    }
    let x = (lx + rx) * 0.5;
    (f(x), x)
}

/// 整数の区間 [l, r) で、f の極小(`MINIMIZE = false` なら極大)を1つ求める。返り値は (f(x), x)。
/// 単峰なら最小になる。f を呼ぶのは $O(\log(r - l))$ 回で、同じ点を2回評価しない。
pub fn fibonacci_search<const MINIMIZE: bool>(mut f: impl FnMut(i64) -> i64, l: i64, r: i64) -> (i64, i64) {
    assert!(l < r);
    let r = r - 1;
    let (mut a, mut b, mut c, mut d) = (l, l + 1, l + 2, l + 3);
    let mut n = 0;
    while d < r {
        (b, c, d) = (c, d, c + d - a);
        n += 1;
    }
    // 範囲の外は +∞ として扱う(None を「何よりも大きい」とする)
    let mut get = |x: i64| -> Option<i64> { (x <= r).then(|| if MINIMIZE { f(x) } else { -f(x) }) };
    let le = |p: Option<i64>, q: Option<i64>| match (p, q) {
        (Some(p), Some(q)) => p <= q,
        (Some(_), None) => true,
        (None, q) => q.is_none(),
    };
    let (mut ya, mut yb, mut yc, mut yd) = (get(a), get(b), get(c), get(d));
    for _ in 0..n {
        if le(yb, yc) {
            (d, c, yd, yc) = (c, b, yc, yb);
            b = a + d - c;
            yb = get(b);
        } else {
            (a, b, ya, yb) = (b, c, yb, yc);
            c = a + d - b;
            yc = get(c);
        }
    }
    let (mut x, mut y) = (a, ya.unwrap());
    for (xi, yi) in [(b, yb), (c, yc), (d, yd)] {
        if let Some(v) = yi {
            if v < y {
                (x, y) = (xi, v);
            }
        }
    }
    (if MINIMIZE { y } else { -y }, x)
}

/// `check(x)` が true である最大の x を、ok から倍々に広げて探す(上限が分からない二分探索)。
/// check(ok) は true で、ある所から先はずっと false であること。
pub fn exp_search(mut check: impl FnMut(i64) -> bool, mut ok: i64) -> i64 {
    let mut d = 1;
    while check(ok + d) {
        ok += d;
        d += d;
    }
    let mut ng = ok + d;
    while ok + 1 < ng {
        let x = (ok + ng) / 2;
        if check(x) {
            ok = x;
        } else {
            ng = x;
        }
    }
    ok
}

/// 実数の二分探索で、絶対誤差か相対誤差のどちらかが eps 以下になれば止める。ok, ng は非負。
/// 答えが 1 以上なら幾何平均で刻む(相対誤差に対して回数が少なくて済む)。
pub fn binary_search_real_abs_rel(mut check: impl FnMut(f64) -> bool, ok: f64, ng: f64, eps: f64) -> f64 {
    let l_is_ok = ok <= ng;
    let (mut l, mut r) = if l_is_ok { (ok, ng) } else { (ng, ok) };
    let mut upd = |x: f64, l: &mut f64, r: &mut f64| {
        if check(x) ^ l_is_ok {
            *r = x;
        } else {
            *l = x;
        }
    };
    if l <= 1.0 && 1.0 <= r {
        upd(1.0, &mut l, &mut r);
    }
    if 1.0 <= l {
        while r / l > 1.0 + eps {
            upd(l.sqrt() * r.sqrt(), &mut l, &mut r);
        }
        l.sqrt() * r.sqrt()
    } else {
        while r - l > eps {
            upd((l + r) / 2.0, &mut l, &mut r);
        }
        (l + r) / 2.0
    }
}
// endregion

// region: KnightDistance
/// 無限に広い盤で、ナイトが (0, 0) から (x, y) へ行く最小手数。
pub fn knight_distance(x: i64, y: i64) -> i64 {
    let (x, y) = (x.abs(), y.abs());
    if x + y == 0 {
        return 0;
    }
    if x + y == 1 {
        return 3;
    }
    if x == 2 && y == 2 {
        return 4;
    }
    let mut step = ((x.max(y) + 1) / 2).max((x + y + 2) / 3);
    step += (step ^ x ^ y) & 1;
    step
}
// endregion

// region: ManhattanPath
/// 格子点の列 a[0] = s, ..., a[n] = t で、隣り合う2点のマンハッタン距離がちょうど d[i] になるものを作る。
/// なければ `None`。
/// https://atcoder.jp/contests/abc135/tasks/abc135_e
pub fn manhattan_path(s: (i64, i64), t: (i64, i64), d: &[i64]) -> Option<Vec<(i64, i64)>> {
    let n = d.len();
    let total: i64 = d.iter().sum();
    let (a, b) = (t.0 - s.0, t.1 - s.1);
    if (total + a + b) % 2 != 0 {
        return None;
    }
    // 目的地からの距離が [l, r](偶奇は固定)にいて、d 進んだあとにいられる距離の範囲
    let nxt_range = |l: i64, r: i64, d: i64| -> (i64, i64) {
        if r <= d {
            (d - r, d + r)
        } else if d <= l {
            (l - d, r + d)
        } else {
            let hi = r + d;
            (hi & 1, hi)
        }
    };
    let (mut lo, mut hi) = (vec![0; n + 1], vec![0; n + 1]);
    lo[0] = a.abs() + b.abs();
    hi[0] = lo[0];
    for i in 0..n {
        (lo[i + 1], hi[i + 1]) = nxt_range(lo[i], hi[i], d[i]);
    }
    if lo[n] != 0 {
        return None;
    }
    // need[i] = i 歩目のあとにいるべき、目的地からの距離(後ろから決める)
    let mut need = vec![0; n + 1];
    for i in (0..n).rev() {
        let (s2, _) = nxt_range(need[i + 1], need[i + 1], d[i]);
        need[i] = lo[i].max(s2);
    }
    // 目的地から見て (a, b) にいる。x 進んで、目的地からの距離を y にする変位
    fn step(a: i64, b: i64, x: i64, y: i64) -> (i64, i64) {
        if a < 0 {
            let (dx, dy) = step(-a, b, x, y);
            return (-dx, dy);
        }
        if b < 0 {
            let (dx, dy) = step(a, -b, x, y);
            return (dx, -dy);
        }
        if a > b {
            let (dx, dy) = step(b, a, x, y);
            return (dy, dx);
        }
        let k = (a + b + x - y) / 2;
        if k <= b {
            let dy = -k;
            return (x - dy.abs(), dy);
        }
        let dx = b - k;
        (dx, -(x - dx.abs()))
    }
    let mut point = vec![(0i64, 0i64)];
    for i in 0..n {
        let (x, y) = point[i];
        let (dx, dy) = step(x - a, y - b, d[i], need[i + 1]);
        point.push((x + dx, y + dy));
    }
    Some(point.into_iter().map(|(x, y)| (x + s.0, y + s.1)).collect())
}
// endregion

// region: CountSeqWithFixedXor
/// [0, lim) の整数を n 個並べた列のうち、全体の xor が x になるものの個数。$O(\log lim \cdot \log n)$。
pub fn count_seq_with_fixed_xor<M: Modulus>(n: u64, lim: u64, x: u64) -> StaticModInt<M> {
    type Mi<M> = StaticModInt<M>;
    assert!(lim >= 1);
    let lim = lim - 1;
    if lim == 0 {
        return Mi::<M>::new((x == 0) as u32);
    }
    let log = 64 - lim.leading_zeros();
    if log < 64 && x >> log != 0 {
        return Mi::<M>::new(0);
    }
    let inv2 = Mi::<M>::new(2).inv();
    let mut res = Mi::<M>::new(0);
    let mut ok = true;
    // 上から k ビット目ではじめて「上限より真に小さい数」が1つ以上ある場合を数える
    for k in (0..log).rev() {
        let (lim1, x1) = (lim >> k & 1, x >> k & 1);
        if lim1 == 1 {
            let mk = lim - (lim >> k << k);
            let (p, q) = (Mi::<M>::new(2).pow(k as u64), Mi::<M>::new(mk + 1));
            let (a, b) = ((p + q).pow(n), (p - q).pow(n));
            let (a, b) = ((a + b) * inv2, (a - b) * inv2);
            let mut now = if x1 == 1 { b } else { a };
            if n & 1 == x1 {
                now -= Mi::<M>::new(mk + 1).pow(n);
            }
            res += now / Mi::<M>::new(2).pow(k as u64);
        }
        if lim1 * (n & 1) != x1 {
            ok = false;
            break;
        }
    }
    if ok {
        res += Mi::<M>::new(1);
    }
    res
}

/// `count_seq_with_fixed_xor` を n = 0, 1, ..., nmax についてまとめて。
pub fn count_seq_with_fixed_xor_iota<M: Modulus>(nmax: usize, lim: u64, x: u64) -> Vec<StaticModInt<M>> {
    type Mi<M> = StaticModInt<M>;
    assert!(lim >= 1);
    let lim = lim - 1;
    let mut res = vec![Mi::<M>::new(0); nmax + 1];
    if lim == 0 {
        if x == 0 {
            res.fill(Mi::<M>::new(1));
        }
        return res;
    }
    let log = 64 - lim.leading_zeros();
    if log < 64 && x >> log != 0 {
        return res;
    }
    let mut ok = vec![true; nmax + 1];
    let inv2 = Mi::<M>::new(2).inv();
    let mut px2 = inv2.pow(log as u64);
    for k in (0..log).rev() {
        px2 += px2;
        let (lim1, x1) = (lim >> k & 1, x >> k & 1);
        if lim1 == 1 {
            let mk = lim - (lim >> k << k);
            let (p, q) = (Mi::<M>::new(2).pow(k as u64), Mi::<M>::new(mk + 1));
            let (a, b) = (p + q, p - q);
            let (mut pa, mut pb, mut pc) = (Mi::<M>::new(1), Mi::<M>::new(1), Mi::<M>::new(1));
            for n in 0..=nmax {
                if ok[n] {
                    let mut v = (if x1 == 1 { pa - pb } else { pa + pb }) * inv2;
                    if (n as u64 & 1) == x1 {
                        v -= pc;
                    }
                    res[n] += v * px2;
                }
                pa *= a;
                pb *= b;
                pc *= q;
            }
        }
        for n in 0..=nmax {
            if lim1 * (n as u64 & 1) != x1 {
                ok[n] = false;
            }
        }
    }
    for n in 0..=nmax {
        if ok[n] {
            res[n] += Mi::<M>::new(1);
        }
    }
    res
}
// endregion

// region: Dice requires=Graph
/// サイコロ。面は「上・前・右・左・後・下」の順(U F R L B D)で、i 番目と 5 - i 番目が向かい合う。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dice<X> {
    pub a: [X; 6],
}

impl<X: Copy> Dice<X> {
    pub fn new(a: [X; 6]) -> Self {
        Self { a }
    }

    pub fn top(&self) -> X {
        self.a[0]
    }
    pub fn front(&self) -> X {
        self.a[1]
    }
    pub fn right(&self) -> X {
        self.a[2]
    }
    pub fn left(&self) -> X {
        self.a[3]
    }
    pub fn back(&self) -> X {
        self.a[4]
    }
    pub fn bottom(&self) -> X {
        self.a[5]
    }

    /// 転がす。上の面が移る先を F R L B で、または方角 S E W N で指定する。U / D は上下を軸にした回転。
    pub fn rotate(&mut self, c: impl Into<char>) {
        let a = self.a;
        self.a = match c.into() {
            'F' | 'S' => [a[4], a[0], a[2], a[3], a[5], a[1]],
            'R' | 'E' => [a[3], a[1], a[0], a[5], a[4], a[2]],
            'L' | 'W' => [a[2], a[1], a[5], a[0], a[4], a[3]],
            'B' | 'N' => [a[1], a[5], a[2], a[3], a[0], a[4]],
            'U' => [a[0], a[2], a[4], a[1], a[3], a[5]],
            'D' => [a[0], a[3], a[1], a[4], a[2], a[5]],
            _ => panic!("向きは F R L B U D(または S E W N)"),
        };
    }

    /// 24 通りの向きすべて。
    pub fn gen_all(&self) -> Vec<[X; 6]> {
        // (a, b, c) = 上・前・右に来る元の面の番号。4 通りから、巡回で 12 通り、さらに 24 通りに増やす(右手系は保たれ、鏡像は入らない)
        let mut tmp = vec![(0usize, 1usize, 2usize), (0, 4, 3), (5, 1, 3), (5, 4, 2)];
        for i in 0..4 {
            let (a, b, c) = tmp[i];
            tmp.push((b, c, a));
        }
        for i in 0..4 {
            let (a, b, c) = tmp[i];
            tmp.push((c, a, b));
        }
        for i in 0..12 {
            let (a, b, c) = tmp[i];
            tmp.push((5 - b, a, c));
        }
        let x = &self.a;
        tmp.iter()
            .map(|&(a, b, c)| [x[a], x[b], x[c], x[5 - c], x[5 - b], x[5 - a]])
            .collect()
    }
}

impl<X: Copy + PartialEq> Dice<X> {
    /// `gen_all` の 24 通りを頂点、1 回の `rotate`(U F R L B D)を辺とする無向グラフ(重み 1)。
    /// 面の値がすべて違うことが前提。
    pub fn to_graph(&self) -> Graph<i64, false> {
        let dat = self.gen_all();
        let mut g = Graph::<i64, false>::new(24);
        for (i, &a) in dat.iter().enumerate() {
            for &ch in b"UFRLBD" {
                let mut d = Dice::new(a);
                d.rotate(ch);
                let idx = dat.iter().position(|x| *x == d.a).unwrap();
                if i < idx {
                    g.add(i, idx, 1);
                }
            }
        }
        g.build();
        g
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;
    use ac_library::{Additive, Mod998244353, ModInt998244353 as Mint};

    fn rnd(lo: i64, hi: i64) -> i64 {
        lo + rng((hi - lo) as u64) as i64
    }

    #[test]
    fn small_things() {
        for _ in 0..300 {
            let n = rng(8) as usize;
            let a: Vec<i64> = (0..n).map(|_| rnd(-9, 10)).collect();
            let got = all_but_one_products::<Additive<i64>>(&a);
            assert_eq!(got, (0..n).map(|i| a.iter().sum::<i64>() - a[i]).collect::<Vec<_>>());
            let b: Vec<usize> = (0..n).map(|_| rng(8) as usize).collect();
            assert_eq!(mex(&b), (0..).find(|x| !b.contains(x)).unwrap());

            let (x, y) = (rng(200) as usize, rng(200) as usize);
            let (l, r) = (x.min(y), x.max(y));
            let mut cover = vec![0; 200];
            let mut cnt = 0;
            dyadic_intervals(l, r, |a, b| {
                let len = b - a;
                assert!(len.is_power_of_two() && a % len == 0);
                (a..b).for_each(|i| cover[i] += 1);
                cnt += 1;
            });
            assert!((0..200).all(|i| cover[i] == (l <= i && i < r) as i32));
            assert!(cnt <= 16);

            let m = rng(8) as usize;
            let ls: Vec<i64> = (0..m).map(|_| rnd(0, 8)).collect();
            let rs: Vec<i64> = (0..m).map(|i| ls[i] + rnd(0, 6)).collect();
            for rm in [true, false] {
                let keep = reduce_intervals(&ls, &rs, rm);
                // i が j に含まれ、かつ等しくない
                let inside = |i: usize, j: usize| ls[j] <= ls[i] && rs[i] <= rs[j] && (ls[i], rs[i]) != (ls[j], rs[j]);
                let mut want: Vec<(i64, i64)> = (0..m)
                    .filter(|&i| (0..m).all(|j| if rm { !inside(i, j) } else { !inside(j, i) }))
                    .map(|i| (ls[i], rs[i]))
                    .collect();
                want.sort_unstable();
                want.dedup();
                assert_eq!(keep.iter().map(|&i| (ls[i], rs[i])).collect::<Vec<_>>(), want);
            }
        }
    }

    #[test]
    fn searches() {
        for _ in 0..300 {
            let c = rnd(-50, 50) as f64 / 7.0;
            let (y, x) = golden_search::<true>(|x| (x - c) * (x - c) + 3.0, -10.0, 10.0, 60);
            assert!((x - c).abs() < 1e-6 && (y - 3.0).abs() < 1e-9);
            let (y, x) = golden_search::<false>(|x| -(x - c).abs(), -10.0, 10.0, 60);
            assert!((x - c).abs() < 1e-6 && y.abs() < 1e-6);

            let (y, x) = ternary_search::<true>(|x| (x - c) * (x - c) + 3.0, -10.0, 10.0, 1e-9);
            assert!((x - c).abs() < 1e-6 && (y - 3.0).abs() < 1e-9);
            let (y, x) = ternary_search::<false>(|x| -(x - c).abs(), -10.0, 10.0, 1e-9);
            assert!((x - c).abs() < 1e-6 && y.abs() < 1e-6);

            let (l, r) = (rnd(-30, 30), rnd(-30, 30));
            let (l, r) = (l.min(r), l.max(r) + 1);
            let p = rnd(-40, 40);
            let f = |x: i64| (x - p) * (x - p) + x;
            let (y, x) = fibonacci_search::<true>(f, l, r);
            assert_eq!(y, (l..r).map(f).min().unwrap());
            assert!(l <= x && x < r && f(x) == y);
            let (y, x) = fibonacci_search::<false>(|x| -f(x), l, r);
            assert_eq!((y, -f(x)), (-(l..r).map(f).min().unwrap(), y));

            let lim = rnd(0, 100000);
            let start = rnd(-5, lim + 1).min(lim);
            assert_eq!(exp_search(|x| x <= lim, start), lim);

            let target = [0.0003, 0.5, 1.0, 7.25, 123456.7][rng(5) as usize];
            let got = binary_search_real_abs_rel(|x| x <= target, 0.0, 1e9, 1e-9);
            assert!((got - target).abs() <= 2e-9 * target.max(1.0));
            let got = binary_search_real_abs_rel(|x| x >= target, 1e9, 0.0, 1e-9);
            assert!((got - target).abs() <= 2e-9 * target.max(1.0));
        }
    }

    #[test]
    fn knight() {
        // 十分広い盤の BFS
        let w = 60i64;
        let mut dist = vec![vec![-1i64; (2 * w + 1) as usize]; (2 * w + 1) as usize];
        let mut que = std::collections::VecDeque::new();
        dist[w as usize][w as usize] = 0;
        que.push_back((0i64, 0i64));
        while let Some((x, y)) = que.pop_front() {
            for (dx, dy) in [(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)] {
                let (nx, ny) = (x + dx, y + dy);
                if nx.abs() <= w && ny.abs() <= w && dist[(nx + w) as usize][(ny + w) as usize] < 0 {
                    dist[(nx + w) as usize][(ny + w) as usize] = dist[(x + w) as usize][(y + w) as usize] + 1;
                    que.push_back((nx, ny));
                }
            }
        }
        for x in -40..=40i64 {
            for y in -40..=40i64 {
                assert_eq!(
                    knight_distance(x, y),
                    dist[(x + w) as usize][(y + w) as usize],
                    "{} {}",
                    x,
                    y
                );
            }
        }
    }

    #[test]
    fn manhattan() {
        for _ in 0..3000 {
            let n = rng(5) as usize;
            let d: Vec<i64> = (0..n).map(|_| rnd(0, 5)).collect();
            let (s, t) = ((rnd(-3, 4), rnd(-3, 4)), (rnd(-6, 7), rnd(-6, 7)));
            // 到達できる点の集合を順に広げる
            let w = 30i64;
            let mut cur = vec![vec![false; (2 * w + 1) as usize]; (2 * w + 1) as usize];
            cur[(s.0 + w) as usize][(s.1 + w) as usize] = true;
            for &di in &d {
                let mut nxt = vec![vec![false; (2 * w + 1) as usize]; (2 * w + 1) as usize];
                for x in -w..=w {
                    for y in -w..=w {
                        if !cur[(x + w) as usize][(y + w) as usize] {
                            continue;
                        }
                        for dx in -di..=di {
                            for dy in [di - dx.abs(), -(di - dx.abs())] {
                                let (nx, ny) = (x + dx, y + dy);
                                if nx.abs() <= w && ny.abs() <= w {
                                    nxt[(nx + w) as usize][(ny + w) as usize] = true;
                                }
                            }
                        }
                    }
                }
                cur = nxt;
            }
            let can = cur[(t.0 + w) as usize][(t.1 + w) as usize];
            let got = manhattan_path(s, t, &d);
            assert_eq!(got.is_some(), can, "{:?} {:?} {:?}", s, t, d);
            if let Some(p) = got {
                assert_eq!((p[0], p[n], p.len()), (s, t, n + 1));
                for i in 0..n {
                    assert_eq!((p[i].0 - p[i + 1].0).abs() + (p[i].1 - p[i + 1].1).abs(), d[i]);
                }
            }
        }
    }

    #[test]
    fn fixed_xor() {
        for lim in 1..=9u64 {
            for x in 0..12u64 {
                // cnt[n][v] = 長さ n で xor が v の列の数
                let mut cnt = vec![0u64; 16];
                cnt[0] = 1;
                let iota = count_seq_with_fixed_xor_iota::<Mod998244353>(6, lim, x);
                for n in 0..=6u64 {
                    assert_eq!(
                        count_seq_with_fixed_xor::<Mod998244353>(n, lim, x),
                        Mint::new(cnt[x as usize]),
                        "{} {} {}",
                        n,
                        lim,
                        x
                    );
                    assert_eq!(iota[n as usize], Mint::new(cnt[x as usize]));
                    let mut nxt = vec![0u64; 16];
                    for v in 0..16 {
                        for a in 0..lim as usize {
                            nxt[v ^ a] += cnt[v];
                        }
                    }
                    cnt = nxt;
                }
            }
        }
    }

    #[test]
    fn dice() {
        let d = Dice::new([1, 2, 3, 4, 5, 6]);
        let all = d.gen_all();
        let mut uniq = all.clone();
        uniq.sort_unstable();
        uniq.dedup();
        assert_eq!(uniq.len(), 24);
        // 転がして届く向きの全体と一致する
        let mut seen = vec![d.a];
        let mut i = 0;
        while i < seen.len() {
            for c in *b"FRLBUD" {
                let mut e = Dice::new(seen[i]);
                e.rotate(c);
                assert_eq!(e.top() + e.bottom(), 7);
                assert_eq!(e.front() + e.back(), 7);
                assert_eq!(e.left() + e.right(), 7);
                if !seen.contains(&e.a) {
                    seen.push(e.a);
                }
            }
            i += 1;
        }
        seen.sort_unstable();
        assert_eq!(seen, uniq);
        // 4 回転がすと元に戻り、逆向きで打ち消す
        for (c, r) in [(b'F', b'B'), (b'R', b'L'), (b'U', b'D'), (b'S', b'N'), (b'E', b'W')] {
            let mut e = d;
            e.rotate(c);
            e.rotate(r);
            assert_eq!(e, d);
            (0..4).for_each(|_| e.rotate(c));
            assert_eq!(e, d);
        }
        // to_graph: 24 頂点、どの頂点からも 6 本(回転とその逆で 2 重に数えるので辺は 72 本)
        let g = d.to_graph();
        assert_eq!((g.n(), g.m()), (24, 72));
        for (i, &a) in all.iter().enumerate() {
            let mut want: Vec<usize> = b"UFRLBD"
                .iter()
                .map(|&c| {
                    let mut e = Dice::new(a);
                    e.rotate(c);
                    all.iter().position(|x| *x == e.a).unwrap()
                })
                .collect();
            want.sort_unstable();
            let mut got: Vec<usize> = g[i].iter().map(|e| e.to).collect();
            got.sort_unstable();
            assert_eq!(got, want);
        }
    }
}
