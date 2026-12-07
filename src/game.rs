//! 移植元: https://maspypy.github.io/library/game/ の
//! dyadic_rational, number_and_star, solve_partizan_game, graph_game, graph_path_game

use ac_library::MfGraph;
use std::collections::{BTreeMap, VecDeque};
use std::ops::{Add, AddAssign, Neg, Sub, SubAssign};

// region: PartizanGame
/// 2 進有理数 a + b / 2^61(0 <= b < 2^61)。組合せゲームの「数」を誤差なしで持つ。
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Default)]
pub struct DyadicRational {
    pub a: i64,
    pub b: i64,
}

impl DyadicRational {
    const M: u32 = 61;

    /// 整数 a。
    pub fn new(a: i64) -> Self {
        Self { a, b: 0 }
    }

    /// x + y / z。z は 2^61 以下の 2 の冪。
    pub fn from_frac(x: i64, y: i64, z: i64) -> Self {
        assert!(z > 0 && z & (z - 1) == 0);
        Self {
            a: x + y.div_euclid(z),
            b: y.rem_euclid(z) * ((1i64 << Self::M) / z),
        }
    }

    pub fn from_ab(a: i64, b: i64) -> Self {
        Self { a, b }
    }

    pub fn infinity() -> Self {
        Self { a: 1 << Self::M, b: 0 }
    }

    /// x と y の間にある最も単純な数(生まれた日が最も早い数)。`include_x` / `include_y` なら端点も含める。
    /// 整数があれば絶対値が最小の整数、なければ分母が最小のもの。
    pub fn simplest(mut x: Self, mut y: Self, include_x: bool, include_y: bool) -> Self {
        // 端点を含めるときは、最小の刻みの 2 倍だけ外へずらして開区間にする
        if include_x && x != -Self::infinity() {
            x = x - Self::from_ab(0, 2);
        }
        if include_y && y != Self::infinity() {
            y = y + Self::from_ab(0, 2);
        }
        assert!(x < y);
        if y.a < 0 {
            return -Self::simplest(-y, -x, false, false);
        }
        {
            let l = x.a + 1;
            let r = if y.b == 0 { y.a - 1 } else { y.a };
            if l <= 0 && 0 <= r {
                return Self::new(0);
            }
            if l <= r && 0 <= l {
                return Self::new(l);
            }
            if l <= r && r <= 0 {
                return Self::new(r);
            }
        }
        // 整数がない: 同じ整数部の中で、下位ビットが最も多く 0 になるもの
        let l = x.b + 1;
        let r = if y.b == 0 { (1i64 << Self::M) - 1 } else { y.b - 1 };
        if l == r {
            return Self::from_ab(x.a, l);
        }
        let k = (l ^ r).ilog2();
        Self::from_ab(x.a, r & !((1i64 << k) - 1))
    }
}

impl Add for DyadicRational {
    type Output = Self;
    fn add(self, y: Self) -> Self {
        let (mut a, mut b) = (self.a + y.a, self.b + y.b);
        if b >= 1 << Self::M {
            a += 1;
            b -= 1 << Self::M;
        }
        Self { a, b }
    }
}

impl Sub for DyadicRational {
    type Output = Self;
    fn sub(self, y: Self) -> Self {
        let (mut a, mut b) = (self.a - y.a, self.b - y.b);
        if b < 0 {
            a -= 1;
            b += 1 << Self::M;
        }
        Self { a, b }
    }
}

impl Neg for DyadicRational {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(0) - self
    }
}

impl AddAssign for DyadicRational {
    fn add_assign(&mut self, y: Self) {
        *self = *self + y;
    }
}

impl SubAssign for DyadicRational {
    fn sub_assign(&mut self, y: Self) {
        *self = *self - y;
    }
}

/// 既約分数 "y/z" の形。
impl std::fmt::Display for DyadicRational {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (mut y, mut z) = (self.b as i128, 1i128 << Self::M);
        while y % 2 == 0 && z % 2 == 0 {
            y /= 2;
            z /= 2;
        }
        write!(f, "{}/{}", y + self.a as i128 * z, z)
    }
}

/// 組合せゲームの値のうち「数 + ニム数」の形のもの: a + *b。
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct NumberAndStar {
    pub a: DyadicRational,
    pub b: u32,
}

impl NumberAndStar {
    pub fn new(a: DyadicRational, b: u32) -> Self {
        Self { a, b }
    }

    /// 左の選択肢の値と右の選択肢の値から、このゲームの値を求める。数 + ニム数の形に収まらなければ `None`。
    pub fn from_options(left: &[Self], right: &[Self]) -> Option<Self> {
        // 左は数が最大の選択肢だけ、右は最小の選択肢だけが効く
        let (mut xl, mut xr) = (-DyadicRational::infinity(), DyadicRational::infinity());
        let (mut lb, mut rb) = (vec![], vec![]);
        for t in left {
            if t.a > xl {
                xl = t.a;
                lb.clear();
            }
            if t.a == xl {
                lb.push(t.b);
            }
        }
        for t in right {
            if t.a < xr {
                xr = t.a;
                rb.clear();
            }
            if t.a == xr {
                rb.push(t.b);
            }
        }
        let mex = |v: &mut Vec<u32>| {
            v.sort_unstable();
            v.dedup();
            v.iter()
                .enumerate()
                .find(|&(i, &x)| i as u32 != x)
                .map_or(v.len() as u32, |(i, _)| i as u32)
        };
        let (lm, rm) = (mex(&mut lb), mex(&mut rb));
        if xl < xr {
            // 端点の選択肢が x + *k(k >= 1)だけなら x 自身も候補(x + *k は x と比較できないので)
            return Some(Self::new(DyadicRational::simplest(xl, xr, lm == 0, rm == 0), 0));
        }
        (xl == xr && lm == rm).then(|| Self::new(xl, lm))
    }

    /// (左が先手のとき左が勝つか, 右が先手のとき右が勝つか)。
    pub fn outcome(&self) -> (bool, bool) {
        let zero = DyadicRational::new(0);
        if self.a > zero {
            (true, false)
        } else if self.a < zero {
            (false, true)
        } else {
            (self.b != 0, self.b != 0)
        }
    }
}

impl Add for NumberAndStar {
    type Output = Self;
    fn add(self, p: Self) -> Self {
        Self::new(self.a + p.a, self.b ^ p.b)
    }
}

impl Sub for NumberAndStar {
    type Output = Self;
    fn sub(self, p: Self) -> Self {
        Self::new(self.a - p.a, self.b ^ p.b)
    }
}

impl Neg for NumberAndStar {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.a, self.b)
    }
}

impl std::fmt::Display for NumberAndStar {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} + *{}", self.a, self.b)
    }
}

/// 非不偏ゲームの各状態の値を、「数 + ニム数」の形で求める。`get_options(状態)` は (左の手で行ける状態, 右の手で行ける状態)。
/// どこかで数 + ニム数に収まらなければ `None`。独立な部分ゲームの和の値は、各値を `+` で足せばよい。
/// https://qoj.ac/contest/1828/problem/9567
pub fn solve_partizan_game<S: Ord + Clone>(
    states: &[S],
    mut get_options: impl FnMut(&S) -> (Vec<S>, Vec<S>),
) -> Option<BTreeMap<S, NumberAndStar>> {
    type Options<S> = (Vec<S>, Vec<S>);
    fn dfs<S: Ord + Clone>(
        s: &S,
        mp: &mut BTreeMap<S, NumberAndStar>,
        get_options: &mut dyn FnMut(&S) -> Options<S>,
    ) -> Option<NumberAndStar> {
        if let Some(&x) = mp.get(s) {
            return Some(x);
        }
        let (lop, rop) = get_options(s);
        let mut left = Vec::with_capacity(lop.len());
        for t in &lop {
            left.push(dfs(t, mp, get_options)?);
        }
        let mut right = Vec::with_capacity(rop.len());
        for t in &rop {
            right.push(dfs(t, mp, get_options)?);
        }
        let x = NumberAndStar::from_options(&left, &right)?;
        mp.insert(s.clone(), x);
        Some(x)
    }
    let mut mp = BTreeMap::new();
    for s in states {
        dfs(s, &mut mp, &mut get_options)?;
    }
    Some(mp)
}
// endregion

// region: GraphGame
/// 有向グラフの上で駒を交互に動かし、動かせなくなったほうが負けのゲームの勝敗(後退解析)。
/// `win[v]` / `lose[v]`: v から動かす側が勝つ / 負ける(どちらでもなければ引き分け = 終わらない)。
/// `end_turn[v]`: 勝つ側は最短、負ける側は最長を目指したときの手数。`best_strategy[v]`: そのときの動かし先。
pub struct GraphGame {
    pub win: Vec<bool>,
    pub lose: Vec<bool>,
    pub end_turn: Vec<Option<usize>>,
    pub best_strategy: Vec<Option<usize>>,
}

impl GraphGame {
    pub fn new(n: usize, edges: &[(usize, usize)]) -> Self {
        let (mut out, mut rev) = (vec![vec![]; n], vec![vec![]; n]);
        for &(a, b) in edges {
            out[a].push(b);
            rev[b].push(a);
        }
        let mut outdeg: Vec<usize> = out.iter().map(|o| o.len()).collect();
        let (mut win, mut lose) = (vec![false; n], vec![false; n]);
        let (mut end_turn, mut best) = (vec![None; n], vec![None; n]);
        let mut que: VecDeque<usize> = (0..n).filter(|&v| outdeg[v] == 0).collect();
        while let Some(v) = que.pop_front() {
            if win[v] || lose[v] {
                continue;
            }
            if out[v].iter().any(|&u| lose[u]) {
                win[v] = true;
                // 負けの相手のうち、最短で終わるところへ
                let u = *out[v]
                    .iter()
                    .filter(|&&u| lose[u])
                    .min_by_key(|&&u| end_turn[u])
                    .unwrap();
                end_turn[v] = end_turn[u].map(|t: usize| t + 1);
                best[v] = Some(u);
            } else {
                debug_assert!(out[v].iter().all(|&u| win[u]));
                lose[v] = true;
                end_turn[v] = Some(0);
                // 最長で粘る。max_by_key は同点で最後を返すので、rev で最初(min_by_key と同じ向き)にそろえる
                if let Some(&u) = out[v].iter().rev().max_by_key(|&&u| end_turn[u]) {
                    end_turn[v] = end_turn[u].map(|t: usize| t + 1);
                    best[v] = Some(u);
                }
            }
            for &u in &rev[v] {
                outdeg[u] -= 1;
                if lose[v] || outdeg[u] == 0 {
                    que.push_back(u);
                }
            }
        }
        Self {
            win,
            lose,
            end_turn,
            best_strategy: best,
        }
    }
}
// endregion

// region: GraphPathGame
/// 二部グラフの上で、駒を隣へ交互に動かすゲーム。頂点 v には通算 `a[v]` 回までしか駒を置けず、動かせなくなったほうが負け。
/// 最初に駒を置く頂点 v(これも 1 回に数える)として、置いた側が勝つ頂点を昇順に返す。
/// v を使いきらない最大マッチング(頂点の容量つき)があることと同じ。二部グラフでなければ `None`。
/// https://qoj.ac/contest/1576/problem/8507
pub fn graph_path_game(n: usize, edges: &[(usize, usize)], a: &[i64]) -> Option<Vec<usize>> {
    // 2 色に塗る
    let mut adj = vec![vec![]; n];
    for &(x, y) in edges {
        adj[x].push(y);
        adj[y].push(x);
    }
    let mut color = vec![2u8; n];
    for s in 0..n {
        if color[s] != 2 {
            continue;
        }
        color[s] = 0;
        let mut st = vec![s];
        while let Some(v) = st.pop() {
            for &u in &adj[v] {
                if color[u] == 2 {
                    color[u] = color[v] ^ 1;
                    st.push(u);
                } else if color[u] == color[v] {
                    return None;
                }
            }
        }
    }
    const INF: i64 = 1 << 60;
    let (s, t) = (n, n + 1);
    let mut f = MfGraph::<i64>::new(n + 2);
    for v in 0..n {
        if color[v] == 0 {
            f.add_edge(s, v, a[v]);
        } else {
            f.add_edge(v, t, a[v]);
        }
    }
    for &(x, y) in edges {
        let (x, y) = if color[x] == 0 { (x, y) } else { (y, x) };
        f.add_edge(x, y, INF);
    }
    f.flow(s, t);
    // 残余グラフで s から行ける左の頂点と、t へ行ける右の頂点
    let (mut fwd, mut bwd) = (vec![vec![]; n + 2], vec![vec![]; n + 2]);
    for e in f.edges() {
        if e.cap - e.flow > 0 {
            fwd[e.from].push(e.to);
            bwd[e.to].push(e.from);
        }
        if e.flow > 0 {
            fwd[e.to].push(e.from);
            bwd[e.from].push(e.to);
        }
    }
    let reach = |g: &[Vec<usize>], from: usize| {
        let mut vis = vec![false; n + 2];
        vis[from] = true;
        let mut st = vec![from];
        while let Some(v) = st.pop() {
            for &u in &g[v] {
                if !std::mem::replace(&mut vis[u], true) {
                    st.push(u);
                }
            }
        }
        vis
    };
    let (rs, rt) = (reach(&fwd, s), reach(&bwd, t));
    Some((0..n).filter(|&v| if color[v] == 0 { rs[v] } else { rt[v] }).collect())
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    fn d(num: i64, den_log: u32) -> DyadicRational {
        DyadicRational::from_frac(0, num, 1 << den_log)
    }

    #[test]
    fn dyadic() {
        const K: u32 = 5;
        for _ in 0..3000 {
            let (x, y) = (rng(400) as i64 - 200, rng(400) as i64 - 200);
            let (dx, dy) = (d(x, K), d(y, K));
            assert_eq!(dx + dy, d(x + y, K));
            assert_eq!(dx - dy, d(x - y, K));
            assert_eq!(-dx, d(-x, K));
            assert_eq!(dx.cmp(&dy), x.cmp(&y));
            assert_eq!(d(x * 2, K + 1), dx);
            let g = {
                let (mut num, mut den) = (x, 1i64 << K);
                while num % 2 == 0 && den > 1 {
                    num /= 2;
                    den /= 2;
                }
                format!("{num}/{den}")
            };
            assert_eq!(dx.to_string(), g);
            if x == y {
                continue;
            }
            let (lo, hi) = (x.min(y), x.max(y));
            for (il, ih) in [(false, false), (true, false), (false, true), (true, true)] {
                // 候補を分母 2^{K+2} まで全部見て、最も単純なもの(整数なら絶対値最小、そうでなければ分母最小)を選ぶ
                let scale = 4;
                let cand = (lo * scale..=hi * scale).filter(|&c| (c > lo * scale || il) && (c < hi * scale || ih));
                let key = |c: i64| {
                    let unit = (1i64 << K) * scale;
                    if c % unit == 0 {
                        (0, (c / unit).abs())
                    } else {
                        (1 + (K + 2 - c.trailing_zeros()) as i64, 0)
                    }
                };
                let best = cand.min_by_key(|&c| key(c)).unwrap();
                let got = DyadicRational::simplest(d(lo, K), d(hi, K), il, ih);
                assert_eq!(got, d(best, K + 2), "({lo}, {hi}) {il} {ih}");
            }
        }
        assert_eq!(
            DyadicRational::simplest(-DyadicRational::infinity(), DyadicRational::infinity(), false, false),
            DyadicRational::new(0)
        );
        assert_eq!(
            DyadicRational::simplest(d(5, 1), DyadicRational::infinity(), false, false),
            DyadicRational::new(3)
        );
        assert_eq!(
            DyadicRational::simplest(-DyadicRational::infinity(), d(-5, 1), false, false),
            DyadicRational::new(-3)
        );
    }

    // 赤青ハッケンブッシュの 1 本の茎の値: 最初の同じ色の連は ±1 ずつ、色が変わってからは ±1/2, ±1/4, ...
    fn stalk_value(s: &[u8]) -> DyadicRational {
        let sign = |c: u8| if c == b'L' { 1 } else { -1 };
        let mut v = DyadicRational::new(0);
        let mut k = 0;
        for &c in s {
            if k == 0 && c != s[0] {
                k = 1;
            }
            v += DyadicRational::from_frac(0, sign(c), 1 << k);
            if k > 0 {
                k += 1;
            }
        }
        v
    }

    #[test]
    fn partizan() {
        // 状態 = (茎, ニムの山)。左は青(L)の辺を、右は赤(R)の辺を切る(上も落ちる)。山はどちらも減らせる
        let states: Vec<(Vec<u8>, u32)> = (0..300)
            .map(|_| {
                (
                    (0..rng(8)).map(|_| if rng(2) == 0 { b'L' } else { b'R' }).collect(),
                    rng(6) as u32,
                )
            })
            .collect();
        let options = |st: &(Vec<u8>, u32)| {
            let (s, h) = st;
            let cut = |c: u8| -> Vec<(Vec<u8>, u32)> {
                (0..s.len())
                    .filter(|&i| s[i] == c)
                    .map(|i| (s[..i].to_vec(), *h))
                    .collect()
            };
            let nim: Vec<(Vec<u8>, u32)> = (0..*h).map(|k| (s.clone(), k)).collect();
            ([cut(b'L'), nim.clone()].concat(), [cut(b'R'), nim].concat())
        };
        let mp = solve_partizan_game(&states, options).unwrap();
        for st in &states {
            let x = mp[st];
            assert_eq!(
                x,
                NumberAndStar::new(stalk_value(&st.0), st.1),
                "{:?}",
                String::from_utf8_lossy(&st.0)
            );
            // 和は、茎だけの値と山だけの値を足したもの
            let (p, q) = (mp[&(st.0.clone(), 0)], mp[&(vec![], st.1)]);
            assert_eq!(p + q, x);
            assert_eq!(x - q, p);
            assert_eq!(-(-x), x);
        }
        assert_eq!(mp[&(b"LR".to_vec(), 0)].to_string(), "1/2 + *0");
        assert_eq!(mp[&(b"RLL".to_vec(), 3)].to_string(), "-1/4 + *3");
        assert_eq!(mp[&(vec![], 0)].outcome(), (false, false));
        assert_eq!(mp[&(vec![], 2)].outcome(), (true, true));
        assert_eq!(mp[&(b"L".to_vec(), 2)].outcome(), (true, false));
        // 数 + ニム数にならない例: { 1 | -1 }(どちらも動きたい「熱い」ゲーム)
        let hot = solve_partizan_game(&[0i32], |&s| match s {
            0 => (vec![1], vec![-1]),
            1 => (vec![10], vec![]),
            -1 => (vec![], vec![10]),
            _ => (vec![], vec![]),
        });
        assert!(hot.is_none());
    }

    #[test]
    fn graph_game() {
        for it in 0..500 {
            let n = 1 + it % 9;
            let edges: Vec<(usize, usize)> = (0..rng(2 * n as u64 + 1))
                .map(|_| (rng(n as u64) as usize, rng(n as u64) as usize))
                .collect();
            let mut out = vec![vec![]; n];
            edges.iter().for_each(|&(a, b)| out[a].push(b));
            // 手数ごとに確定させていく
            let mut state: Vec<Option<(bool, usize)>> = vec![None; n];
            for k in 0..=n {
                let prev = state.clone();
                for v in 0..n {
                    if prev[v].is_some() {
                        continue;
                    }
                    if k == 0 {
                        if out[v].is_empty() {
                            state[v] = Some((false, 0));
                        }
                    } else if out[v].iter().any(|&u| prev[u] == Some((false, k - 1))) {
                        state[v] = Some((true, k));
                    } else if out[v].iter().all(|&u| matches!(prev[u], Some((true, _))))
                        && out[v].iter().any(|&u| prev[u] == Some((true, k - 1)))
                    {
                        state[v] = Some((false, k));
                    }
                }
            }
            let g = GraphGame::new(n, &edges);
            for v in 0..n {
                assert_eq!(
                    (g.win[v], g.lose[v]),
                    (
                        matches!(state[v], Some((true, _))),
                        matches!(state[v], Some((false, _)))
                    ),
                    "{edges:?} v = {v}"
                );
                assert_eq!(g.end_turn[v], state[v].map(|s| s.1));
                match g.best_strategy[v] {
                    Some(u) => assert!(out[v].contains(&u) && g.end_turn[u].map(|t| t + 1) == g.end_turn[v]),
                    None => assert!(out[v].is_empty() || state[v].is_none()),
                }
            }
        }
    }

    #[test]
    fn path_game() {
        for it in 0..400 {
            let n = 1 + it % 7;
            // 二部グラフ: 番号の偶奇で分ける
            let edges: Vec<(usize, usize)> = (0..rng(10))
                .map(|_| (rng(n as u64) as usize, rng(n as u64) as usize))
                .filter(|&(a, b)| a % 2 != b % 2)
                .collect();
            let a: Vec<i64> = (0..n).map(|_| rng(3) as i64).collect();
            let mut adj = vec![vec![]; n];
            for &(x, y) in &edges {
                adj[x].push(y);
                adj[y].push(x);
            }
            // 今 v に駒があり、残り回数が rest。動かす側が勝つか
            fn mover_wins(adj: &[Vec<usize>], rest: &mut Vec<i64>, v: usize) -> bool {
                for &u in &adj[v] {
                    if rest[u] > 0 {
                        rest[u] -= 1;
                        let w = mover_wins(adj, rest, u);
                        rest[u] += 1;
                        if !w {
                            return true;
                        }
                    }
                }
                false
            }
            let want: Vec<usize> = (0..n)
                .filter(|&v| {
                    let mut rest = a.clone();
                    rest[v] > 0 && {
                        rest[v] -= 1;
                        !mover_wins(&adj, &mut rest, v)
                    }
                })
                .collect();
            assert_eq!(graph_path_game(n, &edges, &a), Some(want), "{edges:?} {a:?}");
        }
        assert_eq!(graph_path_game(3, &[(0, 1), (1, 2), (2, 0)], &[1, 1, 1]), None);
    }
}
